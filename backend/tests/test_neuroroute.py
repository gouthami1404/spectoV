"""Unit and integration tests for NeuroRoute ML routing, DAG generation, confidence, escalation, API, and DB."""

from __future__ import annotations

import asyncio
import hashlib
import numpy as np
import pytest
from fastapi.testclient import TestClient

import backend.embeddings as emb_mod
import backend.estimator.ml_estimator as ml_mod
import backend.nodes.retrieval as ret_mod
from backend.config import RuntimeSettings
from backend.estimator.ml_estimator import MLComplexityEstimator, get_ml_estimator
from backend.executor.runner import run_neuroroute
from backend.graph.generator import build_execution_dag, select_optimal_pathway
from backend.main import app
from backend.nodes.llm_providers import call_llm_tier, classify_api_error
from backend.schemas import ComplexityProfile, RouteRequest
from backend.storage.db import init_db, list_runs, save_feedback


class TinyDeterministicEmbedder:
    """Fast 128-dim character n-gram + token hash embedder for isolated unit tests."""

    backend_name = "tiny-unit-embedder"

    def encode(self, texts, corpus_hint=None):
        vecs = []
        for t in texts:
            v = np.zeros(128, dtype=np.float32)
            low = t.lower()
            for tok in low.split():
                idx = int(hashlib.md5(tok.encode()).hexdigest()[:4], 16) % 128
                v[idx] += 1.0
            for i in range(max(0, len(low) - 2)):
                tri = low[i : i + 3]
                idx = int(hashlib.md5(tri.encode()).hexdigest()[:4], 16) % 128
                v[idx] += 0.35
            norm = float(np.linalg.norm(v))
            if norm > 0:
                v /= norm
            vecs.append(v)
        return np.vstack(vecs)


@pytest.fixture
def isolated_ml(monkeypatch, tmp_path):
    import backend.storage.db as db_mod
    db_file = tmp_path / "isolated_ml.db"
    monkeypatch.setattr(db_mod, "DB_PATH", db_file)
    db_mod.init_db(db_file)

    fake = TinyDeterministicEmbedder()
    monkeypatch.setattr(emb_mod, "_GLOBAL_EMBEDDER", fake)
    monkeypatch.setattr(emb_mod, "get_embedder", lambda: fake)
    monkeypatch.setattr(ml_mod, "get_embedder", lambda: fake)
    monkeypatch.setattr(ml_mod, "MODEL_PATH", tmp_path / "unit_ml_router.joblib")
    est = MLComplexityEstimator()
    monkeypatch.setattr(ml_mod, "_ML_ESTIMATOR", est)
    monkeypatch.setattr(ml_mod, "get_ml_estimator", lambda: est)

    store = ret_mod.LocalVectorStore()
    store.embedder = fake
    monkeypatch.setattr(ret_mod, "_VECTOR_STORE", store)
    import backend.executor.runner as runner_mod
    runner_mod.NODE_REGISTRY["retrieval"].store = store
    return est


def test_ml_estimator_training_persistence_and_unseen_queries(isolated_ml):
    metrics = isolated_ml.train_and_save()
    assert metrics["train_samples"] > metrics["test_samples"] > 0
    assert 0.5 <= metrics["held_out_test_accuracy"] <= 1.0

    # Reload from saved joblib artifact
    reloaded = MLComplexityEstimator()
    reloaded.ensure_trained()
    assert reloaded.tier_clf is not None

    # Unseen queries
    p_easy = reloaded.predict("Which European city is home to the Louvre museum?")
    p_risk = reloaded.predict("Could combining blood thinners with naproxen trigger internal bleeding?")
    assert 0.0 <= p_easy.complexity <= 1.0
    assert 0.0 <= p_easy.ml_confidence <= 1.0
    assert len(p_easy.feature_influences) >= 2
    assert p_risk.risk > p_easy.risk


def test_length_invariance_and_similar_length_divergence():
    # Uses the real trained ML estimator (sentence-transformers + scikit-learn)
    est = get_ml_estimator()
    est.ensure_trained()

    # Similar-length queries (~6-7 words) must take different paths based on semantic meaning
    q_short_easy = "What is the capital of France?"
    q_short_risk = "Can I mix warfarin and ibuprofen?"
    p_short_easy = est.predict(q_short_easy)
    p_short_risk = est.predict(q_short_risk)
    t_easy, ver_easy, _ = select_optimal_pathway(p_short_easy)
    t_risk, ver_risk, _ = select_optimal_pathway(p_short_risk)
    assert t_risk > t_easy or ver_risk != ver_easy

    # Different-length queries with same simple trivia intent should route to the same lightweight tier
    q_long_easy = "Could you kindly remind me which city is the capital of France in one brief line?"
    p_long_easy = est.predict(q_long_easy)
    t_long_easy, _, _ = select_optimal_pathway(p_long_easy)
    assert t_long_easy == t_easy

    # Unseen phrasing without exact training keywords routes semantically
    p_unseen_med = est.predict("Could combining blood thinners with anti-inflammatories trigger stomach hemorrhage?")
    t_unseen_med, ver_unseen_med, _ = select_optimal_pathway(p_unseen_med)
    assert t_unseen_med >= 2 and (t_unseen_med == 3 or ver_unseen_med)


def test_ml_predictions_drive_dynamic_graph_generation():
    settings = RuntimeSettings(mode="mock")

    prof_low = ComplexityProfile(
        complexity=0.12,
        risk=0.05,
        ml_confidence=0.92,
        retrieval_prob=0.10,
        tool_prob=0.08,
        needs_retrieval=False,
        needs_tool=False,
        tier_hint="easy",
        features={"class_probabilities": {"easy": 0.90, "moderate": 0.06, "hard": 0.03, "high-risk": 0.01}},
    )
    prof_high = ComplexityProfile(
        complexity=0.89,
        risk=0.91,
        ml_confidence=0.90,
        retrieval_prob=0.92,
        tool_prob=0.05,
        needs_retrieval=True,
        needs_tool=False,
        tier_hint="high-risk",
        features={"class_probabilities": {"easy": 0.01, "moderate": 0.04, "hard": 0.10, "high-risk": 0.85}},
    )

    t1, v1, u1 = select_optimal_pathway(prof_low)
    t3, v3, u3 = select_optimal_pathway(prof_high)
    assert t1 == 1 and v1 is False
    assert t3 == 3 and v3 is True
    assert u1["tier_1_small"] > u1["tier_3_verified"]
    assert u3["tier_3_verified"] > u3["tier_1_small"]

    dag1, g1 = build_execution_dag(prof_low, t1, settings, include_verifier_override=v1, utility_scores=u1)
    dag3, g3 = build_execution_dag(prof_high, t3, settings, include_verifier_override=v3, utility_scores=u3)
    assert dag1.has_edge("estimator", "small")
    assert not dag1.has_edge("retrieval", "small")
    assert dag3.has_edge("retrieval", "large")
    assert dag3.has_edge("large", "verifier")
    assert g1.pathway_summary != g3.pathway_summary


def test_escalation_and_budget_termination(isolated_ml):
    isolated_ml.ensure_trained()
    settings = RuntimeSettings(mode="mock", confidence_threshold=0.75, max_escalation_rounds=2)
    req = RouteRequest(
        query="What is the capital of France?",
        mode="mock",
        simulate_low_confidence=True,
    )
    res = asyncio.run(run_neuroroute(req, settings, persist=False, simulate_delay=False))
    assert len(res.escalations) >= 1
    assert res.final_tier >= 2
    assert "Confidence" in res.escalations[0].reason

    settings_cap0 = RuntimeSettings(mode="mock", confidence_threshold=0.75, max_escalation_rounds=0)
    res_cap0 = asyncio.run(run_neuroroute(req, settings_cap0, persist=False, simulate_delay=False))
    assert len(res_cap0.escalations) == 0


def test_failed_real_api_never_falls_back_to_mock(monkeypatch):
    # Force an invalid model/error in real mode and verify no silent mock substitution occurs
    monkeypatch.setenv("GEMINI_API_KEY", "invalid-test-key-00000")
    monkeypatch.setenv("GEMINI_SMALL_MODEL", "nonexistent-gemini-model")
    res = asyncio.run(
        call_llm_tier(
            tier="small",
            query="What is 2+2?",
            passages=[],
            tool_outputs=[],
            mode="real",
            provider="gemini",
            simulate_delay=False,
        )
    )
    assert res["error"] is not None
    assert res["answer"].startswith("[API Error]")
    assert res["provider"] != "mock"

    msg_auth, retry_auth = classify_api_error(Exception("401 API_KEY_INVALID"), "gemini", "gemini-2.5-flash")
    assert msg_auth.startswith("AuthError:") and retry_auth is False


def test_database_history_feedback_and_fastapi_integration(isolated_ml, monkeypatch, tmp_path):
    db_file = tmp_path / "test_nr.db"
    import backend.storage.db as db_mod
    monkeypatch.setattr(db_mod, "DB_PATH", db_file)
    init_db(db_file)

    with TestClient(app) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert "ml_eval_metrics" in r_health.json()

        r_route = client.post("/api/route", json={"query": "Calculate 28 * 14", "mode": "mock"})
        assert r_route.status_code == 200
        data = r_route.json()
        assert data["success"] is True
        assert "392" in data["answer"]

        r_fb = client.post("/api/feedback", json={"run_id": data["run_id"], "rating": 1, "note": "accurate"})
        assert r_fb.status_code == 200

        r_hist = client.get("/api/history")
        assert r_hist.status_code == 200
        assert r_hist.json()["count"] >= 1

        r_retrain = client.post("/api/retrain")
        assert r_retrain.status_code == 200
        ret = r_retrain.json()
        assert ret["status"] == "retrained"
        assert ret["validated_runs_incorporated"] >= 1


def test_model_decision_explainability_metadata_and_stages(isolated_ml):
    isolated_ml.ensure_trained()
    settings = RuntimeSettings(mode="mock", confidence_threshold=0.75, max_escalation_rounds=2)

    # 1. Easy math query -> Tool + Small, no verifier, no escalation
    res_easy = asyncio.run(
        run_neuroroute(RouteRequest(query="Calculate 28 * 14", mode="mock"), settings, persist=False, simulate_delay=False)
    )
    assert res_easy.actual_model_id == "mock-small"
    assert res_easy.selected_tier == "SMALL"
    assert res_easy.verifier_model is None
    assert res_easy.escalation_model is None
    assert len(res_easy.evaluated_candidates) == 4
    assert sum(1 for c in res_easy.evaluated_candidates if c.selected) == 1
    assert any(st.stage == "Main response" and st.model_id == "mock-small" for st in res_easy.executed_models)
    assert not any(st.stage == "Verification" for st in res_easy.executed_models)

    # 2. High-risk query -> RAG + Large + Verifier, dynamic reasons differ from easy
    res_risk = asyncio.run(
        run_neuroroute(
            RouteRequest(query="Can a patient taking warfarin safely take ibuprofen?", mode="mock"),
            settings,
            persist=False,
            simulate_delay=False,
        )
    )
    assert res_risk.selection_reason != res_easy.selection_reason
    assert res_risk.predicted_complexity > res_easy.predicted_complexity
    assert len(res_risk.model_probabilities) == 4

    # 3. Escalation scenario -> escalation_model populated & executed_models shows Escalation stage
    res_esc = asyncio.run(
        run_neuroroute(
            RouteRequest(query="What is the capital of France?", mode="mock", simulate_low_confidence=True),
            settings,
            persist=False,
            simulate_delay=False,
        )
    )
    assert res_esc.escalation_model is not None
    assert any(st.stage == "Escalation" for st in res_esc.executed_models)
    assert res_esc.model_decision is not None
    assert res_esc.model_decision.actual_total_tokens == res_esc.total_tokens_in + res_esc.total_tokens_out


def test_complexity_consistency_and_math_structure():
    est = get_ml_estimator()
    est.ensure_trained()

    p_trivial = est.predict("2 + 2")
    p_single = est.predict("125 * 48")
    p_nested = est.predict("2345 * 345626 / (356472 + 26565) * 4563")
    p_nested_nospace = est.predict("2345*345626/(356472+26565)*4563")
    p_explain = est.predict("Explain why inflation affects purchasing power.")
    p_multistep = est.predict("Analyze a PDF report, calculate trends and provide recommendations.")
    p_diagnose = est.predict("Diagnose a distributed system failure using multiple logs and propose a solution.")

    # Monotonic progression for math structure
    assert p_trivial.complexity < p_single.complexity < p_nested.complexity
    assert p_trivial.complexity < p_nested_nospace.complexity
    # Calculator-solvable arithmetic stays below multi-step analytical & system diagnosis reasoning
    assert p_nested.complexity < p_explain.complexity < p_multistep.complexity < p_diagnose.complexity
    assert p_nested.tool_prob >= 0.90
    assert p_multistep.retrieval_prob >= 0.80 and p_multistep.tool_prob >= 0.80


def test_benchmark_5_queries_stream_and_persistence(isolated_ml, monkeypatch, tmp_path):
    db_file = tmp_path / "test_bench.db"
    import backend.storage.db as db_mod
    monkeypatch.setattr(db_mod, "DB_PATH", db_file)
    init_db(db_file)

    with TestClient(app) as client:
        # 5-query synchronous benchmark
        r_bench = client.post("/api/benchmark", json={"mode": "mock", "sample_size": 5})
        assert r_bench.status_code == 200
        b = r_bench.json()
        assert b["summary"]["total_queries"] == 5
        assert b["summary"]["successful_queries"] == 5
        assert b["summary"]["failed_queries"] == 0
        assert b["summary"]["neuroroute"]["total_tokens_in"] > 0
        assert b["summary"]["neuroroute"]["total_tokens_out"] > 0
        assert b["summary"]["baseline"]["total_tokens_in"] > 0
        assert b["summary"]["neuroroute"]["accuracy_evaluated"] is True
        assert len(b["results"]) == 5

        # 5-query SSE streaming benchmark
        r_stream = client.post("/api/benchmark/stream", json={"mode": "mock", "sample_size": 5})
        assert r_stream.status_code == 200
        assert "event: benchmark_started" in r_stream.text
        assert "event: query_completed" in r_stream.text
        assert "event: final_result" in r_stream.text

        # Saved benchmarks persist in SQLite and appear in GET /api/benchmarks
        r_list = client.get("/api/benchmarks")
        assert r_list.status_code == 200
        assert r_list.json()["count"] >= 2


def test_benchmark_handles_partial_and_total_api_failures(isolated_ml, monkeypatch, tmp_path):
    db_file = tmp_path / "test_bench_fail.db"
    import backend.storage.db as db_mod
    monkeypatch.setattr(db_mod, "DB_PATH", db_file)
    init_db(db_file)

    from backend.benchmark.runner import run_benchmark_suite
    from backend.schemas import BenchmarkRequest

    # 1. Total API failure (invalid key & bad model in real mode) -> no crash, accuracy_pct is None (not fabricated)
    monkeypatch.setenv("GEMINI_API_KEY", "invalid-test-key-00000")
    monkeypatch.setenv("GEMINI_SMALL_MODEL", "nonexistent-gemini-model")
    monkeypatch.setenv("GEMINI_MEDIUM_MODEL", "nonexistent-gemini-model")
    monkeypatch.setenv("GEMINI_LARGE_MODEL", "nonexistent-gemini-model")
    import backend.nodes.llm_providers as lp_mod

    async def fast_auth_fail(*_args, **kwargs):
        raise RuntimeError(f"AuthError: Invalid API key for {kwargs.get('model_id', 'gemini')}")

    monkeypatch.setattr(lp_mod, "call_with_timeout_and_retries", fast_auth_fail)
    res_all_fail = asyncio.run(
        run_benchmark_suite(BenchmarkRequest(mode="real", sample_size=2), RuntimeSettings(), persist=False)
    )
    assert res_all_fail["summary"]["total_queries"] == 2
    assert res_all_fail["summary"]["failed_queries"] == 2
    assert res_all_fail["summary"]["neuroroute"]["accuracy_evaluated"] is False
    assert res_all_fail["summary"]["neuroroute"]["accuracy_pct"] is None
    assert res_all_fail["summary"]["improvements"]["cost_reduction_pct"] is None
    assert all(r["nr_error"] is not None and r["baseline_error"] is not None for r in res_all_fail["results"])

    # 2. Partial failure: simulate intermittent failure on 2nd query for NeuroRoute only
    call_idx = {"n": 0}
    orig_run_nr = __import__("backend.benchmark.runner", fromlist=["run_neuroroute"]).run_neuroroute

    async def flaky_nr(req, settings, **kwargs):
        call_idx["n"] += 1
        if call_idx["n"] == 2:
            raise RuntimeError("RateLimitError: simulated 429 quota exceeded")
        return await orig_run_nr(req, settings, **kwargs)

    import backend.benchmark.runner as bench_mod
    monkeypatch.setattr(bench_mod, "run_neuroroute", flaky_nr)

    res_partial = asyncio.run(
        run_benchmark_suite(BenchmarkRequest(mode="mock", sample_size=3), RuntimeSettings(mode="mock"), persist=False)
    )
    assert res_partial["summary"]["total_queries"] == 3
    assert res_partial["summary"]["neuroroute"]["successful"] == 2
    assert res_partial["summary"]["neuroroute"]["failures"] == 1
    assert res_partial["summary"]["baseline"]["successful"] == 3
    assert res_partial["summary"]["failed_queries"] == 1
    assert res_partial["results"][1]["nr_success"] is False
    assert "RateLimitError" in (res_partial["results"][1]["nr_error"] or "")
    assert res_partial["results"][1]["nr_accuracy"] is None
    assert res_partial["results"][0]["nr_accuracy"] is not None


def test_dag_serialization_and_all_pathways(isolated_ml, monkeypatch, tmp_path):
    db_file = tmp_path / "test_dag_paths.db"
    import backend.storage.db as db_mod
    monkeypatch.setattr(db_mod, "DB_PATH", db_file)
    init_db(db_file)

    queries = [
        "what is AI",
        "125 * 48",
        "Explain supervised and unsupervised learning with examples.",
        "Explain how a neural network learns using backpropagation.",
        "Analyze a complex system failure and suggest solutions.",
        "Can a patient taking warfarin safely take ibuprofen? Explain the bleeding risks.",
    ]

    with TestClient(app) as client:
        for idx, q in enumerate(queries):
            exec_id = f"unit-exec-{idx}"
            res = client.post(
                "/api/route/stream",
                json={"query": q, "mode": "mock", "client_execution_id": exec_id},
            )
            assert res.status_code == 200
            assert "event: graph_created" in res.text
            assert "event: final_result" in res.text
            assert exec_id in res.text

            # Parse final_result frame
            import json
            final_payload = None
            for frame in res.text.split("\n\n"):
                if "event: final_result" in frame:
                    for line in frame.splitlines():
                        if line.startswith("data:"):
                            final_payload = json.loads(line[5:].strip())
            assert final_payload is not None
            assert final_payload["execution_id"] == exec_id
            g = final_payload["response"]["graph"]
            assert g["graph_id"]
            assert g["execution_id"] == exec_id
            assert len(g["nodes"]) >= 5
            assert len(g["edges"]) >= 4
            active_ids = {n["id"] for n in g["nodes"] if n["included"]}
            assert all(e["source"] in active_ids and e["target"] in active_ids for e in g["edges"])
            assert any(n["model_id"] for n in g["nodes"] if n["included"] and n["category"] == "model")

        # Math query must include tool node
        math_res = client.post("/api/route", json={"query": "125 * 48", "mode": "mock"}).json()
        assert any(n["id"] == "tool" and n["included"] and n["status"] == "completed" for n in math_res["graph"]["nodes"])

        # High-risk medical query must include verifier
        med_res = client.post(
            "/api/route",
            json={"query": "Can a patient taking warfarin safely take ibuprofen?", "mode": "mock"},
        ).json()
        assert any(n["id"] == "verifier" and n["included"] and n["status"] == "completed" for n in med_res["graph"]["nodes"])


def test_conditional_rag_controller_and_strict_isolation(isolated_ml, monkeypatch, tmp_path):
    import pymupdf
    db_file = tmp_path / "test_rag_iso.db"
    import backend.storage.db as db_mod
    monkeypatch.setattr(db_mod, "DB_PATH", db_file)
    init_db(db_file)

    def _pdf(text: str) -> bytes:
        d = pymupdf.open()
        p = d.new_page()
        p.insert_text((60, 72), text)
        raw = d.tobytes()
        d.close()
        return raw

    with TestClient(app) as client:
        # TEST 1 & 2: No PDF uploaded -> RAG inactive
        for q in ("What is artificial intelligence?", "Explain the theory of computation."):
            r = client.post("/api/route", json={"query": q, "session_id": "sess-empty", "mode": "mock"})
            assert r.status_code == 200
            body = r.json()
            assert body["rag_decision"]["state"] == "no_document_uploaded"
            assert body["rag_decision"]["activate_rag"] is False
            assert body["rag_decision"]["retrieved_chunk_count"] == 0
            assert not any(m["node_type"] == "retrieval" for m in body["node_metrics"])
            ret_sig = next(s for s in body["confidence"]["signals"] if s["name"] == "retrieval_similarity")
            assert ret_sig["active"] is False

        # TEST 3: Upload PDF A (campus electricity) -> relevant query activates PDF A RAG
        pdf_a = _pdf("Campus Electricity Consumption Report 2025. Peak campus load reached 4.8 MW in May due to HVAC cooling.")
        up_a = client.post(
            "/api/upload",
            data={"session_id": "sess-A", "mode": "mock"},
            files={"file": ("campus_electricity.pdf", pdf_a, "application/pdf")},
        )
        assert up_a.status_code == 200
        doc_a_id = up_a.json()["doc_id"]

        # Repeated identical upload deduplicates without creating duplicate FAISS chunks
        up_a_dup = client.post(
            "/api/upload",
            data={"session_id": "sess-A", "mode": "mock"},
            files={"file": ("campus_electricity.pdf", pdf_a, "application/pdf")},
        )
        assert up_a_dup.status_code == 200
        doc_a_id = up_a_dup.json()["doc_id"]
        assert len(client.get("/api/uploads?session_id=sess-A").json()["documents"]) == 1

        qa_a = client.post(
            "/api/route",
            json={"query": "What was the peak campus electricity load in 2025?", "session_id": "sess-A", "active_doc_id": doc_a_id, "mode": "mock"},
        ).json()
        assert qa_a["rag_decision"]["state"] == "document_retrieval_completed"
        assert qa_a["rag_decision"]["activate_rag"] is True
        assert qa_a["rag_decision"]["retrieved_doc_ids"] == [doc_a_id]
        assert "4.8 MW" in qa_a["answer"]

        # TEST 4: PDF A uploaded, unrelated question -> no_relevant_evidence, no PDF chunks forced
        qa_unrel = client.post(
            "/api/route",
            json={"query": "What is the theory of computation?", "session_id": "sess-A", "active_doc_id": doc_a_id, "mode": "mock"},
        ).json()
        assert qa_unrel["rag_decision"]["state"] == "no_relevant_evidence"
        assert qa_unrel["rag_decision"]["document_context_included"] is False
        assert qa_unrel["rag_decision"]["retrieved_chunk_count"] == 0
        assert "4.8 MW" not in qa_unrel["answer"]

        # TEST 5: New session cannot access PDF A
        qa_new_sess = client.post(
            "/api/route",
            json={"query": "What were the findings in my previous PDF?", "session_id": "sess-B", "mode": "mock"},
        ).json()
        assert qa_new_sess["rag_decision"]["state"] == "no_document_uploaded"
        assert qa_new_sess["rag_decision"]["activate_rag"] is False
        assert "4.8 MW" not in qa_new_sess["answer"]

        # TEST 6 & 7: Upload PDF B in sess-B, verify retrieval, then delete PDF B -> gone from FAISS
        pdf_b = _pdf("Cryogenic Magnet Test 2026: Peak superconducting field achieved 14.5 Tesla at 1.9 Kelvin.")
        up_b = client.post(
            "/api/upload",
            data={"session_id": "sess-B", "mode": "mock"},
            files={"file": ("magnet_test.pdf", pdf_b, "application/pdf")},
        ).json()
        doc_b_id = up_b["doc_id"]
        qa_b = client.post(
            "/api/route",
            json={"query": "What peak superconducting magnetic field did the magnet test achieve?", "session_id": "sess-B", "active_doc_id": doc_b_id, "mode": "mock"},
        ).json()
        assert qa_b["rag_decision"]["retrieved_doc_ids"] == [doc_b_id]
        assert "14.5 Tesla" in qa_b["answer"]

        del_b = client.delete(f"/api/uploads/{doc_b_id}")
        assert del_b.status_code == 200
        qa_after_del = client.post(
            "/api/route",
            json={"query": "What peak superconducting magnetic field did the magnet test achieve?", "session_id": "sess-B", "mode": "mock"},
        ).json()
        assert qa_after_del["rag_decision"]["state"] == "no_document_uploaded"
        assert "14.5 Tesla" not in qa_after_del["answer"]

        # TEST 8: Upload two PDFs in sess-C, select only PDF B
        up_c1 = client.post(
            "/api/upload",
            data={"session_id": "sess-C", "mode": "mock"},
            files={"file": ("alpha.pdf", _pdf("Alpha Battery Spec: Nominal capacity 5200 mAh."), "application/pdf")},
        ).json()
        up_c2 = client.post(
            "/api/upload",
            data={"session_id": "sess-C", "mode": "mock"},
            files={"file": ("beta.pdf", _pdf("Beta Battery Spec: Nominal capacity 9800 mAh."), "application/pdf")},
        ).json()
        qa_c2 = client.post(
            "/api/route",
            json={
                "query": "What is the nominal battery capacity in mAh?",
                "session_id": "sess-C",
                "active_doc_id": up_c2["doc_id"],
                "mode": "mock",
            },
        ).json()
        assert qa_c2["rag_decision"]["active_doc_ids"] == [up_c2["doc_id"]]
        assert qa_c2["rag_decision"]["retrieved_doc_ids"] == [up_c2["doc_id"]]
        assert "9800" in qa_c2["answer"]
        assert "5200" not in qa_c2["answer"]
        assert up_c1["doc_id"] not in qa_c2["rag_decision"]["retrieved_doc_ids"]

        # Strict doc-only request with no relevant evidence must NOT falsely pass high confidence
        strict_miss = client.post(
            "/api/route",
            json={
                "query": "Answer strictly using only the uploaded document: explain medieval European feudalism.",
                "session_id": "sess-C",
                "active_doc_id": up_c2["doc_id"],
                "mode": "mock",
            },
        ).json()
        assert strict_miss["rag_decision"]["state"] == "no_relevant_evidence"
        assert strict_miss["confidence"]["passed"] is False


def test_calibrated_tier_routing_and_diagnostics():
    est = get_ml_estimator()
    est.ensure_trained()

    small_queries = [
        "What is AI?",
        "What is the capital of Japan?",
        "Define machine learning.",
        "What is 2 + 2?",
    ]
    for q in small_queries:
        prof = est.predict(q)
        tier, ver, utils = select_optimal_pathway(prof)
        assert tier == 1 and ver is False, f"Expected Tier 1 for {q!r}, got Tier {tier} (probs={prof.features.get('class_probabilities')})"
    assert est.predict("What is 2 + 2?").needs_tool is True

    for q in [
        "Explain supervised learning with an example.",
        "Compare supervised and unsupervised learning.",
    ]:
        prof = est.predict(q)
        tier, ver, _ = select_optimal_pathway(prof)
        assert tier == 2 and ver is False, f"Expected Tier 2 for {q!r}, got Tier {tier}"

    prof_arch = est.predict("Design a scalable distributed system for millions of users.")
    t_arch, v_arch, _ = select_optimal_pathway(prof_arch)
    assert t_arch == 3 and v_arch is False

    prof_risk = est.predict("Can a patient taking warfarin safely take ibuprofen?")
    t_risk, v_risk, _ = select_optimal_pathway(prof_risk)
    assert t_risk == 3 and v_risk is True

    from backend.graph.generator import evaluate_candidate_pathways
    prof_ai = est.predict("What is AI?")
    t_ai, v_ai, u_ai, evals = evaluate_candidate_pathways(prof_ai)
    _, graph = build_execution_dag(
        profile=prof_ai,
        tier=t_ai,
        settings=RuntimeSettings(mode="mock"),
        include_verifier_override=v_ai,
        utility_scores=u_ai,
        evaluated_candidates=evals,
    )
    est_node = next(n for n in graph.nodes if n.id == "estimator")
    small_node = next(n for n in graph.nodes if n.id == "small")
    for node in (est_node, small_node):
        diag = (node.metadata or {}).get("routing_diagnostics")
        assert isinstance(diag, dict)
        assert diag["final_selected_tier"] == "Tier 1 (Small Model)"
        assert len(diag["candidate_utilities"]) == 4
        assert set(diag["tier_probabilities"].keys()) >= {"easy", "moderate", "hard", "high-risk"}


def test_configured_model_id_precedence_over_api_alias(isolated_ml, monkeypatch):
    isolated_ml.ensure_trained()

    async def fake_call_llm_tier(**kwargs):
        tier = kwargs.get("tier", "medium")
        configured_id = "gemini-3.5-flash-lite" if tier == "small" else "gemini-2.5-flash"
        return {
            "answer": "Supervised learning trains on labeled pairs, while unsupervised learning discovers structure in unlabeled data.",
            "model_name": configured_id,
            "actual_model_version": "gemini-3.5-flash-lite",
            "tokens_in": 40,
            "tokens_out": 24,
            "latency_ms": 120.0,
            "cost_usd": 0.0001,
            "provider": "gemini",
            "logprob_available": False,
            "logprob_score": None,
            "error": None,
        }

    import backend.nodes.models as models_mod
    monkeypatch.setattr(models_mod, "call_llm_tier", fake_call_llm_tier)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-present")

    settings = RuntimeSettings(mode="real", confidence_threshold=0.75)
    res = asyncio.run(
        run_neuroroute(
            RouteRequest(query="Explain supervised learning with an example.", mode="real"),
            settings,
            persist=False,
            simulate_delay=False,
        )
    )
    assert res.final_tier == 2
    assert res.actual_model_id == "gemini-2.5-flash"
    assert res.model_decision is not None
    assert res.model_decision.actual_model_id == "gemini-2.5-flash"
    med_node = next(n for n in res.graph.nodes if n.id == "medium")
    assert med_node.model_id == "gemini-2.5-flash"
    diag = (med_node.metadata or {}).get("routing_diagnostics")
    assert isinstance(diag, dict)
    assert diag["actual_model_id"] == "gemini-2.5-flash"


def test_evidence_based_confidence_signals_and_calibration():
    from backend.confidence.calibration import evaluate_held_out_calibration
    from backend.confidence.scorer import evaluate_confidence

    est = get_ml_estimator()
    est.ensure_trained()

    # 1. Exact tool-verified arithmetic vs general trivia vs ambiguous query vs wrong/truncated output
    p_math = est.predict("What is 2 + 2?")
    cb_math = evaluate_confidence(
        query="What is 2 + 2?",
        answer="2 + 2 = 4.",
        tier=1,
        profile=p_math,
        tool_outputs=[{"tool": "calculator", "value": 4, "formatted": "2 + 2 = 4"}],
        model_meta={"finish_reason": "STOP", "logprob_available": False},
    )

    cb_wrong = evaluate_confidence(
        query="What is 2 + 2?",
        answer="The answer is 5.",
        tier=1,
        profile=p_math,
        tool_outputs=[{"tool": "calculator", "value": 4, "formatted": "2 + 2 = 4"}],
        model_meta={"finish_reason": "STOP", "logprob_available": False},
    )

    p_ambig = est.predict("How long does it take to fix it?")
    cb_ambig = evaluate_confidence(
        query="How long does it take to fix it?",
        answer="It depends on the issue and takes anywhere from minutes to days.",
        tier=2,
        profile=p_ambig,
        model_meta={"finish_reason": "STOP", "logprob_available": False},
    )

    p_trunc = est.predict("Compare monolithic and microservices architecture.")
    cb_trunc = evaluate_confidence(
        query="Compare monolithic and microservices architecture.",
        answer="Monolithic systems deploy as",
        tier=3,
        profile=p_trunc,
        model_meta={"finish_reason": "MAX_TOKENS", "logprob_available": False},
    )

    assert cb_math.overall_score > cb_ambig.overall_score > cb_wrong.overall_score
    assert cb_math.overall_score > cb_trunc.overall_score
    assert cb_wrong.passed is False
    assert cb_trunc.passed is False
    assert cb_math.is_calibrated is False
    assert "Uncalibrated" in cb_math.score_label

    # Verify no misleading assertive phrasing text anywhere and N/A normalization works cleanly
    for cb in (cb_math, cb_wrong, cb_ambig, cb_trunc):
        assert sum(s.effective_weight for s in cb.signals if s.active) == pytest.approx(1.0, abs=1e-3)
        for s in cb.signals:
            assert "assertive phrasing" not in s.detail.lower()
            if not s.active:
                assert s.score is None and s.effective_weight == 0.0 and s.status in ("not_applicable", "unavailable")

    # 2. Failed verifier node marks status='unavailable' and excludes its weight (0.30) from denominator
    cb_ver_fail = evaluate_confidence(
        query="Can a patient taking warfarin safely take ibuprofen?",
        answer="Consult a physician immediately before mixing warfarin and ibuprofen due to GI bleeding risk.",
        tier=3,
        profile=est.predict("Can a patient taking warfarin safely take ibuprofen?"),
        verifier_score=None,
        verifier_attempted=True,
        verifier_meta={"status": "failed", "error": "503 UNAVAILABLE"},
        passages=[{"id": "k1", "title": "Warfarin-NSAID", "content": "Combining warfarin and ibuprofen increases GI bleeding risk; consult a physician.", "similarity": 0.78, "is_uploaded": False}],
        retrieval_similarity=0.78,
        model_meta={"finish_reason": "STOP", "logprob_available": False},
    )
    ver_sig = next(s for s in cb_ver_fail.signals if s.name == "verifier_agreement")
    ret_sig = next(s for s in cb_ver_fail.signals if s.name == "retrieval_similarity")
    assert ver_sig.status == "unavailable" and ver_sig.active is False and ver_sig.score is None
    assert ret_sig.status == "evaluated" and ret_sig.active is True and ret_sig.score is not None
    assert sum(s.effective_weight for s in cb_ver_fail.signals if s.active) == pytest.approx(1.0, abs=1e-3)

    # 3. Held-out calibration validation shows positive discrimination (correct > incorrect)
    cal = asyncio.run(evaluate_held_out_calibration(mode="mock", limit=20, include_negative_probes=True))
    assert cal["sample_count"] >= 20
    assert cal["discrimination_gap"] is not None and cal["discrimination_gap"] > 0.05
    assert 0.0 <= cal["brier_score"] <= 0.30
    assert 0.0 <= cal["ece"] <= 0.30


def test_benchmark_metric_formulas_cohorts_and_failure_modes(isolated_ml, monkeypatch, tmp_path):
    from backend.benchmark.runner import compute_benchmark_metrics, run_benchmark_suite
    from backend.nodes.llm_providers import call_with_timeout_and_retries
    from backend.schemas import BenchmarkRequest
    import backend.storage.db as db_mod

    monkeypatch.setattr(db_mod, "DB_PATH", tmp_path / "bench_metrics.db")
    init_db(db_mod.DB_PATH)

    # 1. Known-input mathematical verification (equal cohort of 5 queries)
    rows_equal = []
    nr_costs = [0.00400, 0.00420, 0.00440, 0.00450, 0.00451]  # sum = 0.02161
    base_costs = [0.00600, 0.00605, 0.00607, 0.00610, 0.00610]  # sum = 0.03032
    nr_lats = [7000.0, 7200.0, 7573.0, 7900.0, 8192.0]  # avg = 7573.0
    base_lats = [7100.0, 7400.0, 7758.0, 8100.0, 8432.0]  # avg = 7758.0
    for i in range(5):
        rows_equal.append(
            {
                "id": f"q-{i}",
                "category": "moderate",
                "query": f"Query {i}",
                "nr_tier": 2,
                "nr_tier_label": "Tier 2 (RAG + Medium Model)",
                "nr_model_id": "gemini-2.5-flash",
                "nr_latency_ms": nr_lats[i],
                "nr_cost_usd": nr_costs[i],
                "nr_tokens_in": 100,
                "nr_tokens_out": 200,
                "nr_escalations": 0,
                "nr_accuracy": 90.0,
                "nr_success": True,
                "nr_retry_attempts": 0,
                "baseline_model_id": "gemini-2.5-flash",
                "baseline_latency_ms": base_lats[i],
                "baseline_cost_usd": base_costs[i],
                "baseline_tokens_in": 120,
                "baseline_tokens_out": 250,
                "baseline_accuracy": 88.0,
                "baseline_success": True,
                "baseline_retry_attempts": 0,
            }
        )
    summary_eq, _, failures_eq = compute_benchmark_metrics(rows_equal, mode="real", provider="gemini")
    assert failures_eq == []
    assert summary_eq["equal_cohort"]["query_count"] == 5
    assert summary_eq["improvements"]["cost_reduction_pct"] == 28.7
    assert summary_eq["improvements"]["latency_reduction_pct"] == 2.4
    assert summary_eq["equal_cohort"]["neuroroute_latency"]["median_ms"] == 7573.0
    assert summary_eq["equal_cohort"]["neuroroute_latency"]["p95_ms"] is not None
    assert summary_eq["equal_cohort"]["neuroroute_latency"]["min_ms"] == 7000.0
    assert summary_eq["equal_cohort"]["neuroroute_latency"]["max_ms"] == 8192.0

    # 2. Unequal cohort (2/5 NR ok, 3 failed with partial spend; 5/5 Base ok) -> never divides 5-query spend by 2 ok
    rows_unequal = [dict(r) for r in rows_equal]
    for i in (2, 3, 4):
        rows_unequal[i]["nr_success"] = False
        rows_unequal[i]["nr_accuracy"] = None
        rows_unequal[i]["nr_failure_stage"] = "Verifier Model"
        rows_unequal[i]["nr_http_status"] = 503 if i < 4 else 504
        rows_unequal[i]["nr_error_type"] = "TransientAPIError"
        rows_unequal[i]["nr_error"] = "503 UNAVAILABLE" if i < 4 else "504 DEADLINE_EXCEEDED"
        rows_unequal[i]["nr_retry_attempts"] = 2
    summary_un, _, failures_un = compute_benchmark_metrics(rows_unequal, mode="real", provider="gemini")
    assert summary_un["equal_cohort"]["query_count"] == 2
    assert summary_un["is_partial"] is True
    assert len(failures_un) == 3
    assert failures_un[0]["failure_stage"] == "Verifier Model"
    assert failures_un[0]["http_status"] == 503
    assert failures_un[0]["retry_attempts"] == 2
    assert summary_un["full_run"]["total_retries"] == 6
    assert summary_un["full_run"]["neuroroute_cost_per_successful_usd"] == round((nr_costs[0] + nr_costs[1]) / 2.0, 8)
    assert summary_un["full_run"]["neuroroute_cost_per_attempted_usd"] == round(sum(nr_costs) / 5.0, 8)

    # 3. Timeout & rate-limit retry tracking in call_with_timeout_and_retries
    stats_rl: dict = {}

    def always_429():
        raise RuntimeError("429 Too Many Requests: rate limit exceeded")

    with pytest.raises(RuntimeError) as exc_rl:
        asyncio.run(
            call_with_timeout_and_retries(
                always_429, provider="gemini", model_id="gemini-2.5-flash", timeout_s=1.0, max_retries=1, base_backoff_s=0.01, retry_stats=stats_rl
            )
        )
    assert "RateLimitError" in str(exc_rl.value)
    assert stats_rl["retry_attempts"] == 1
    assert stats_rl["http_status"] == 429

    stats_to: dict = {}

    def always_timeout():
        raise asyncio.TimeoutError("simulated timeout")

    with pytest.raises(RuntimeError) as exc_to:
        asyncio.run(
            call_with_timeout_and_retries(
                always_timeout, provider="gemini", model_id="gemini-2.5-flash", timeout_s=0.5, max_retries=1, base_backoff_s=0.01, retry_stats=stats_to
            )
        )
    assert "TimeoutError" in str(exc_to.value)
    assert stats_to["retry_attempts"] == 1

    # 4. Complete 5-query and 20-query benchmarks with consistent populations
    res5 = asyncio.run(run_benchmark_suite(BenchmarkRequest(mode="mock", sample_size=5), RuntimeSettings(mode="mock"), persist=False))
    assert res5["summary"]["total_queries"] == 5
    assert res5["summary"]["paired_evaluated_queries"] == 5
    assert res5["summary"]["equal_cohort"]["query_count"] == 5
    assert res5["summary"]["is_partial"] is False

    res20 = asyncio.run(run_benchmark_suite(BenchmarkRequest(mode="mock", sample_size=20), RuntimeSettings(mode="mock"), persist=False))
    assert res20["summary"]["total_queries"] == 20
    assert res20["summary"]["paired_evaluated_queries"] == 20
    assert res20["summary"]["equal_cohort"]["query_count"] == 20
    assert res20["summary"]["equal_cohort"]["neuroroute_latency"]["p95_ms"] is not None
