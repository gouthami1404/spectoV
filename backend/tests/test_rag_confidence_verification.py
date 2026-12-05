"""Tests for all 8 RAG separation, unified retrieval counts, confidence calibration, verification, correction, and escalation scenarios."""

from __future__ import annotations

import asyncio
import io
import pymupdf
import pytest
from fastapi.testclient import TestClient

import backend.nodes.retrieval as ret_mod
import backend.storage.db as db_mod
from backend.config import RuntimeSettings
from backend.executor.runner import run_neuroroute
from backend.main import app
from backend.schemas import RouteRequest


def _make_pdf(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((50, 72), text, fontsize=12)
    raw = doc.tobytes()
    doc.close()
    return raw


@pytest.fixture
def isolated_env(monkeypatch, tmp_path):
    db_file = tmp_path / "rag_conf_test.db"
    monkeypatch.setattr(db_mod, "DB_PATH", db_file)
    db_mod.init_db(db_file)

    store = ret_mod.LocalVectorStore()
    monkeypatch.setattr(ret_mod, "_VECTOR_STORE", store)
    import backend.executor.runner as runner_mod
    runner_mod.NODE_REGISTRY["retrieval"].store = store
    store.ensure_loaded()

    with TestClient(app) as client:
        yield client, store


def _assert_retrieval_and_confidence_agree(data: dict) -> None:
    """Common invariant helper verifying retrieval counts, evidence sources, confidence, DAG, and escalations match."""
    ret = data["retrieval_result"]
    rag = data["rag_decision"]
    conf = data["confidence"]
    graph = data["graph"]

    assert ret is not None and rag is not None
    # Single source of truth for chunk counts across RetrievalTelemetry, RAGDecision, and Retrieval Node
    assert ret["total_retrieved_count"] == len(ret["chunks"])
    assert rag["retrieved_chunk_count"] == ret["total_retrieved_count"]
    assert rag["prompt_included_count"] == ret["prompt_included_count"]
    assert rag["uploaded_chunk_count"] == ret["uploaded_chunk_count"]
    assert rag["kb_chunk_count"] == ret["kb_chunk_count"]

    ret_nodes = [m for m in data["node_metrics"] if m["node_type"] == "retrieval"]
    if ret["activate_rag"]:
        assert any(n["id"] == "retrieval" and n["included"] for n in graph["nodes"])
        assert len(ret_nodes) >= 1
        assert ret_nodes[-1]["metadata"]["retrieved_chunk_count"] == ret["total_retrieved_count"]
        assert ret_nodes[-1]["metadata"]["uploaded_chunk_count"] == ret["uploaded_chunk_count"]
        assert ret_nodes[-1]["metadata"]["kb_chunk_count"] == ret["kb_chunk_count"]
    else:
        assert ret["total_retrieved_count"] == 0
        assert ret["prompt_included_count"] == 0

    ret_sig = next(s for s in conf["signals"] if s["name"] == "retrieval_similarity")
    if ret["prompt_included_count"] == 0 and not (rag["state"] == "no_relevant_evidence" and rag["strict_doc_only"]):
        assert ret_sig["active"] is False
        assert ret_sig["score"] is None
        assert ret_sig["status"] == "not_applicable"
    elif ret["prompt_included_count"] > 0:
        assert ret_sig["active"] is True
        assert ret_sig["score"] is not None
        assert ret_sig["details"]["prompt_included_count"] == ret["prompt_included_count"]

    ver_sig = next(s for s in conf["signals"] if s["name"] == "verifier_agreement")
    if data["verifier_model"] is not None:
        assert ver_sig["active"] is True
        assert ver_sig["score"] is not None
        assert ver_sig["score"] < 1.0  # Never blind 100%
    else:
        assert ver_sig["active"] is False
        assert ver_sig["score"] is None

    # Normalized confidence weight check
    active_wt_sum = sum(s["effective_weight"] for s in conf["signals"] if s["active"])
    assert active_wt_sum == pytest.approx(1.0, abs=1e-3)
    assert conf["is_calibrated"] is False
    assert data["escalation_triggered"] == (len(data["escalations"]) > 0)


def test_01_no_pdf_uploaded_ordinary_question(isolated_env):
    client, _ = isolated_env
    res = client.post(
        "/api/route",
        json={"query": "What is the capital of France?", "session_id": "s-nopdf", "mode": "mock"},
    )
    assert res.status_code == 200
    data = res.json()
    _assert_retrieval_and_confidence_agree(data)

    ret = data["retrieval_result"]
    assert ret["uploaded_doc_rag_active"] is False
    assert ret["kb_rag_active"] is False
    assert ret["rag_mode"] == "none"
    assert ret["total_retrieved_count"] == 0
    assert ret["document_context_included"] is False
    assert data["escalation_triggered"] is False
    assert len(data["escalations"]) == 0
    assert "Paris" in data["answer"]


def test_02_relevant_pdf_uploaded_answered_from_pdf(isolated_env):
    client, _ = isolated_env
    pdf = _make_pdf([
        "Project Aurora Clinical Audit 2026\n"
        "Primary outcome: Clinic wait time fell by 47% to 11.4 minutes across 618 enrolled patients.\n"
        "Secondary audit note: Patient satisfaction score rose from 72% to 94%."
    ])
    up = client.post(
        "/api/upload",
        data={"session_id": "s-relpdf", "mode": "mock"},
        files={"file": ("aurora_audit.pdf", pdf, "application/pdf")},
    )
    assert up.status_code == 200
    doc_id = up.json()["doc_id"]

    res = client.post(
        "/api/route",
        json={
            "query": "What was the clinic wait time reduction and sample size in aurora_audit.pdf?",
            "session_id": "s-relpdf",
            "active_doc_id": doc_id,
            "use_document_rag": True,
            "mode": "mock",
        },
    )
    assert res.status_code == 200
    data = res.json()
    _assert_retrieval_and_confidence_agree(data)

    ret = data["retrieval_result"]
    assert data["operating_mode"] == "STRICT_DOCUMENT_GROUNDED"
    assert data["document_grounded_answer_available"] is True
    assert ret["uploaded_doc_rag_active"] is True
    assert ret["kb_rag_active"] is False
    assert ret["relevant_doc_chunks_found"] is True
    assert ret["document_context_included"] is True
    assert ret["uploaded_chunk_count"] >= 1
    assert all(
        c["source_type"] == "uploaded_document" and c["doc_id"] == doc_id and c["included_in_prompt"] is True
        for c in ret["chunks"]
    )
    assert "47%" in data["answer"] or "618" in data["answer"]
    # Verify exact Mode B Case A DAG nodes exist & order matches Document Pipeline
    active_ids = [n["id"] for n in data["graph"]["nodes"] if n["included"]]
    for expected in ("input", "doc_extraction", "embedding", "retrieval", "evidence_validation", "confidence", "output"):
        assert expected in active_ids


def test_03_irrelevant_pdf_hard_evidence_gate_and_external_consent_flow(isolated_env):
    client, _ = isolated_env
    pdf = _make_pdf([
        "Hospital Admission Confirmation\n"
        "Patient admitted to Ward 4B for observation on 2026-09-12.\n"
        "Attending physician: Dr. Elena Vance. Discharge planned within 24 hours."
    ])
    up = client.post(
        "/api/upload",
        data={"session_id": "s-irrel", "mode": "mock"},
        files={"file": ("hospital_confirmation.pdf", pdf, "application/pdf")},
    )
    assert up.status_code == 200
    doc_id = up.json()["doc_id"]

    # Step 1: Hard Evidence Gate BEFORE Gemini -> blocks general LLM call on unrelated question
    r_gate = client.post(
        "/api/route",
        json={
            "query": "What is machine learning?",
            "session_id": "s-irrel",
            "active_doc_id": doc_id,
            "use_document_rag": True,
            "mode": "mock",
        },
    )
    assert r_gate.status_code == 200
    d_gate = r_gate.json()
    _assert_retrieval_and_confidence_agree(d_gate)
    assert d_gate["operating_mode"] == "STRICT_DOCUMENT_GROUNDED"
    assert d_gate["rag_decision"]["rag_status"] == "NO_RELEVANT_EVIDENCE"
    assert d_gate["retrieval_result"]["uploaded_chunk_count"] == 0
    assert d_gate["retrieval_result"]["document_context_included"] is False
    assert d_gate["document_grounded_answer_available"] is False
    assert d_gate["awaiting_external_consent"] is True
    assert d_gate["external_fallback_available"] is True
    assert d_gate["external_answer_used"] is False
    assert d_gate["model_calls"] == []  # NO Gemini LLM called before consent!
    assert "does not contain sufficient information" in d_gate["answer"]
    assert "Ward 4B" not in d_gate["answer"]
    assert d_gate["escalation_triggered"] is True
    gate_ids = [n["id"] for n in d_gate["graph"]["nodes"] if n["included"]]
    assert "evidence_validation" in gate_ids and "external_escalation" in gate_ids
    assert not any(n["id"] in ("small", "medium", "large") and n["included"] for n in d_gate["graph"]["nodes"])

    # Step 2: User declines external fallback -> returns strictly document evidence-missing response, 0 LLM calls
    r_dec = client.post(
        "/api/route",
        json={
            "query": "What is machine learning?",
            "session_id": "s-irrel",
            "active_doc_id": doc_id,
            "use_document_rag": True,
            "allow_external_fallback": False,
            "mode": "mock",
        },
    )
    assert r_dec.status_code == 200
    d_dec = r_dec.json()
    _assert_retrieval_and_confidence_agree(d_dec)
    assert d_dec["external_fallback_declined"] is True
    assert d_dec["awaiting_external_consent"] is False
    assert d_dec["external_answer_used"] is False
    assert d_dec["model_calls"] == []
    assert "does not contain sufficient information" in d_dec["answer"]

    # Step 3: User accepts external fallback -> ML-driven Gemini runs, NEVER uses PDF, explicitly labeled!
    r_acc = client.post(
        "/api/route",
        json={
            "query": "What is machine learning?",
            "session_id": "s-irrel",
            "active_doc_id": doc_id,
            "use_document_rag": True,
            "allow_external_fallback": True,
            "mode": "mock",
        },
    )
    assert r_acc.status_code == 200
    d_acc = r_acc.json()
    _assert_retrieval_and_confidence_agree(d_acc)
    assert d_acc["operating_mode"] == "EXTERNAL_FALLBACK"
    assert d_acc["document_grounded_answer_available"] is False
    assert d_acc["external_answer_used"] is True
    assert d_acc["retrieval_result"]["uploaded_chunk_count"] == 0
    assert d_acc["retrieval_result"]["document_context_included"] is False
    assert d_acc["answer"].startswith("External AI Answer – Not Found in Uploaded Document.")
    assert "Ward 4B" not in d_acc["answer"]
    assert len(d_acc["model_calls"]) >= 1
    assert d_acc["escalation_triggered"] is True


def test_04_strict_doc_mode_partial_evidence_no_general_kb_supplement(isolated_env):
    client, _ = isolated_env
    pdf = _make_pdf([
        "Patient Case File #904: Patient takes 5 mg daily warfarin for atrial fibrillation."
    ])
    up = client.post(
        "/api/upload",
        data={"session_id": "s-partial", "mode": "mock"},
        files={"file": ("patient_case_904.pdf", pdf, "application/pdf")},
    )
    assert up.status_code == 200
    doc_id = up.json()["doc_id"]

    # Ask about both warfarin (present in PDF) and physical therapy rehabilitation timeline (absent in PDF)
    res = client.post(
        "/api/route",
        json={
            "query": "In patient_case_904.pdf, what is the warfarin dosage and physical therapy rehabilitation timeline?",
            "session_id": "s-partial",
            "active_doc_id": doc_id,
            "use_document_rag": True,
            "mode": "mock",
        },
    )
    assert res.status_code == 200
    data = res.json()
    _assert_retrieval_and_confidence_agree(data)

    ret = data["retrieval_result"]
    assert data["operating_mode"] == "STRICT_DOCUMENT_GROUNDED"
    assert ret["rag_mode"] == "uploaded_doc"
    assert ret["kb_rag_active"] is False  # Never silently supplements with general KB in Strict Doc Mode
    assert ret["kb_chunk_count"] == 0
    assert ret["uploaded_chunk_count"] >= 1
    assert ret["partial_evidence"] is True
    assert "Page 1" in data["answer"] or "patient_case_904.pdf" in data["answer"]
    assert "5 mg daily warfarin" in data["answer"]
    assert "Partial Evidence Disclosure" in data["answer"] or "not present" in data["answer"].lower()


def test_05_pdf_removed_or_replaced_new_question(isolated_env):
    client, _ = isolated_env
    pdf_a = _make_pdf(["Quarterly Memo A: Facility alpha budget is $310,000 for cooling upgrades."])
    pdf_b = _make_pdf(["Quarterly Memo B: Facility beta budget is $845,000 for turbine overhaul."])

    up_a = client.post(
        "/api/upload",
        data={"session_id": "s-replace", "mode": "mock"},
        files={"file": ("memo_a.pdf", pdf_a, "application/pdf")},
    )
    assert up_a.status_code == 200
    doc_a = up_a.json()["doc_id"]

    # Remove PDF A
    del_res = client.delete(f"/api/uploads/{doc_a}")
    assert del_res.status_code == 200

    # Ask about PDF A after deletion -> zero uploaded chunks
    after_del = client.post(
        "/api/route",
        json={"query": "What was the facility alpha budget in memo_a.pdf?", "session_id": "s-replace", "mode": "mock"},
    )
    assert after_del.status_code == 200
    d_del = after_del.json()
    _assert_retrieval_and_confidence_agree(d_del)
    assert d_del["retrieval_result"]["uploaded_chunk_count"] == 0
    assert d_del["retrieval_result"]["document_context_included"] is False
    assert "$310,000" not in d_del["answer"]

    # Upload replacement PDF B and query it -> returns PDF B without leaking PDF A
    up_b = client.post(
        "/api/upload",
        data={"session_id": "s-replace", "mode": "mock"},
        files={"file": ("memo_b.pdf", pdf_b, "application/pdf")},
    )
    assert up_b.status_code == 200
    doc_b = up_b.json()["doc_id"]

    after_rep = client.post(
        "/api/route",
        json={
            "query": "What is the facility beta budget in memo_b.pdf?",
            "session_id": "s-replace",
            "active_doc_id": doc_b,
            "use_document_rag": True,
            "mode": "mock",
        },
    )
    assert after_rep.status_code == 200
    d_rep = after_rep.json()
    _assert_retrieval_and_confidence_agree(d_rep)
    assert d_rep["retrieval_result"]["uploaded_chunk_count"] >= 1
    assert all(c["doc_id"] == doc_b for c in d_rep["retrieval_result"]["chunks"] if c["source_type"] == "uploaded_document")
    assert "$845,000" in d_rep["answer"]
    assert "$310,000" not in d_rep["answer"]


def test_06_low_confidence_triggers_escalation_separately(isolated_env):
    client, _ = isolated_env
    res = client.post(
        "/api/route",
        json={
            "query": "What is the capital of France?",
            "session_id": "s-esc",
            "mode": "mock",
            "simulate_low_confidence": True,
        },
    )
    assert res.status_code == 200
    data = res.json()
    _assert_retrieval_and_confidence_agree(data)

    assert data["escalation_triggered"] is True
    assert len(data["escalations"]) >= 1
    assert data["initial_tier"] < data["final_tier"]
    assert data["verifier_included_initially"] is False
    assert data["initial_confidence"] is not None
    assert data["final_confidence"] is not None
    assert data["initial_confidence"] < data["confidence"]["threshold"]
    assert data["escalation_model"] is not None
    assert len(data["model_calls"]) >= 2


def test_07_high_risk_medical_with_initial_verifier_not_escalation(isolated_env):
    client, _ = isolated_env
    res = client.post(
        "/api/route",
        json={
            "query": "Can a patient taking warfarin safely take ibuprofen? Explain the bleeding risks.",
            "session_id": "s-med",
            "mode": "mock",
        },
    )
    assert res.status_code == 200
    data = res.json()
    _assert_retrieval_and_confidence_agree(data)

    # Large + Verifier selected initially -> NOT an escalation!
    assert data["initial_tier"] == 3
    assert data["verifier_included_initially"] is True
    assert data["escalation_triggered"] is False
    assert len(data["escalations"]) == 0
    assert data["verifier_model"] is not None
    assert data["verifier_model"]["included_in_initial_pathway"] is True
    assert data["verifier_model"]["agreement_score"] < 1.0  # Never blind 100%

    # Medical validation: KB & answer must not claim plasma albumin displacement or guaranteed INR elevation
    ans_low = data["answer"].lower()
    assert "albumin" not in ans_low
    assert "guarantees elevated inr" not in ans_low
    assert "variable" in ans_low or "not guaranteed" in ans_low
    assert any(w in ans_low for w in ("physician", "clinician", "pharmacist"))


def test_08_verifier_detects_factual_error_and_triggers_correction_stage(isolated_env, monkeypatch):
    import backend.nodes.models as models_mod

    # Inject a flawed initial Large-tier response containing guaranteed INR & unsupported mechanism errors
    async def flawed_large_call(**kwargs):
        return {
            "answer": (
                "Ibuprofen always increases INR and guarantees a spike by displacing warfarin from albumin, "
                "and it is completely safe to take daily without any medical advice."
            ),
            "tokens_in": 64,
            "tokens_out": 28,
            "latency_ms": 110.0,
            "cost_usd": 0.0004,
            "model_name": "mock-large",
            "configured_model_id": "mock-large",
            "confirmed_api_model_id": None,
            "provider": "mock",
            "finish_reason": "STOP",
            "logprob_available": False,
            "logprob_score": None,
            "injected_chunk_ids": [str(p.get("chunk_id") or p.get("id") or "") for p in kwargs.get("passages", [])],
            "document_context_included": False,
            "error": None,
        }

    monkeypatch.setattr(models_mod, "call_llm_tier", flawed_large_call)

    client, _ = isolated_env
    res = client.post(
        "/api/route",
        json={
            "query": "Can a patient taking warfarin safely take ibuprofen? Explain the bleeding risks.",
            "session_id": "s-corr",
            "mode": "mock",
        },
    )
    assert res.status_code == 200
    data = res.json()
    _assert_retrieval_and_confidence_agree(data)

    # Verifier caught the factual/safety errors and triggered Correction stage (not escalation)
    assert data["verifier_model"] is not None
    assert data["verifier_model"]["verdict_status"] in ("FAIL", "NEEDS_CORRECTION")
    assert data["verifier_model"]["corrections_required"] is True
    assert len(data["verifier_model"]["factual_issues"]) >= 1
    assert data["correction_applied"] is True
    assert data["correction_info"] is not None
    assert data["escalation_triggered"] is False
    assert len(data["escalations"]) == 0

    # DAG & executed stages MUST include Answer Correction node & edge
    assert any(n["id"] == "correction" and n["included"] and n["status"] == "completed" for n in data["graph"]["nodes"])
    assert any(e["source"] == "verifier" and e["target"] == "correction" for e in data["graph"]["edges"])
    assert any(st["stage"] == "Answer Correction" for st in data["executed_models"])
    assert any(mc["model_tier"] == "CORRECTION" for mc in data["model_calls"])

    # Final delivered answer was corrected cleanly
    assert "always increases inr" not in data["answer"].lower()
    assert "consult a prescribing clinician" in data["answer"].lower() or "pharmacist" in data["answer"].lower()
