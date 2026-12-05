"""Evidence-based Confidence Evaluator combining query-specific execution, ML uncertainty, RAG, Verifier, and task checks."""

from __future__ import annotations

import ast
import math
import operator
import re
from typing import Any, Dict, List, Optional, Tuple

from backend.config import DEFAULT_CONFIDENCE_WEIGHTS
from backend.schemas import ComplexityProfile, ConfidenceBreakdown, ConfidenceSignal

_STOPWORDS = {
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
    "is", "are", "was", "were", "am", "be", "been", "being",
    "the", "a", "an", "and", "or", "but", "if", "of", "in", "on", "at", "to",
    "for", "from", "by", "with", "about", "as", "into", "like", "through",
    "can", "could", "should", "would", "may", "might", "must", "will", "shall",
    "do", "does", "did", "have", "has", "had", "explain", "describe", "define",
    "tell", "give", "me", "my", "your", "our", "their", "its", "this", "that",
    "these", "those", "compare", "contrast", "analyze", "propose", "including",
    "example", "examples", "using", "based", "uploaded", "document", "pdf",
}

_AMBIGUOUS_PRONOUNS = {"it", "this", "that", "they", "them", "these", "those", "thing", "stuff", "one", "something"}
_GENERIC_VERBS_ADJ = {"long", "short", "many", "much", "take", "takes", "fix", "work", "works", "make", "get", "help", "need", "good", "bad", "best", "better"}

_DOC_ABSTENTION_MARKERS = (
    "not available in the uploaded document",
    "does not contain sufficient",
    "does not provide sufficient evidence",
    "no relevant evidence",
    "not mentioned in the uploaded",
    "absent from the uploaded",
    "cannot be found in the uploaded",
    "uploaded document does not provide",
)

_UNCERTAINTY_PHRASES = (
    "cannot confirm",
    "cannot determine",
    "not sure",
    "uncertain",
    "insufficient information",
    "ambiguous",
    "missing context",
    "depends on what",
    "unclear",
    "might be",
    "possibly",
    "could be either",
)

_SHORT_DOMAIN_TOKENS = {"ai", "ml", "ui", "ux", "os", "io", "db", "ip", "qa", "uk", "us", "eu", "ph"}

_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}


def _extract_content_tokens(text: str) -> List[str]:
    raw = re.findall(r"[a-z0-9]+", text.lower())
    out: List[str] = []
    for tok in raw:
        if tok in _STOPWORDS:
            continue
        if len(tok) >= 3 or tok in _SHORT_DOMAIN_TOKENS or tok.isdigit():
            out.append(tok)
    return out


def _stem_match(term: str, answer_lower: str, answer_tokens: set[str]) -> bool:
    if term in answer_tokens or re.search(rf"\b{re.escape(term)}", answer_lower):
        return True
    if term == "ai" and "artificial intelligence" in answer_lower:
        return True
    if len(term) >= 5 and term[:5] in answer_lower:
        return True
    return False


def _compute_topic_alignment(
    query: str,
    clean_answer: str,
    ans_lower: str,
    ans_tokens: set[str],
    q_terms: List[str],
    profile: ComplexityProfile,
) -> float:
    if not q_terms:
        return 0.40
    matched = [t for t in q_terms if _stem_match(t, ans_lower, ans_tokens)]
    lexical_cov = len(matched) / len(q_terms)
    # On concise factual/numeric answers (e.g. "Paris.", "392"), check dense embedding relevance
    if lexical_cov < 0.50 and len(clean_answer.split()) <= 12 and profile.complexity < 0.35:
        try:
            from backend.embeddings import get_embedder
            emb = get_embedder()
            vecs = emb.encode([query, clean_answer], corpus_hint=[query, clean_answer])
            sem_sim = float(vecs[0] @ vecs[1])
            if sem_sim >= 0.36:
                lexical_cov = max(lexical_cov, min(0.95, 0.40 + sem_sim * 0.90))
        except Exception:
            pass
    return lexical_cov


def _token_jaccard(a: str, b: str) -> float:
    sa = set(_extract_content_tokens(a))
    sb = set(_extract_content_tokens(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _has_doc_abstention(answer: str) -> bool:
    low = answer.lower()
    return any(m in low for m in _DOC_ABSTENTION_MARKERS)


def _try_eval_query_math(query: str) -> Optional[float]:
    m = re.search(r"([0-9]+(?:\.[0-9]+)?(?:\s*[\+\-\*\/\%]\s*\(?[0-9]+(?:\.[0-9]+)?\)?)+)", query)
    if not m:
        return None
    expr = m.group(1).strip()
    try:
        tree = ast.parse(expr, mode="eval")
    except Exception:
        return None

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            return float(_SAFE_BINOPS[type(node.op)](_eval(node.left), _eval(node.right)))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -_eval(node.operand)
        raise ValueError("Unsupported AST node")

    try:
        return _eval(tree)
    except Exception:
        return None


def _number_formats(val: Any) -> List[str]:
    formats = [str(val)]
    if isinstance(val, float) and val.is_integer():
        formats.append(str(int(val)))
        formats.append(f"{int(val):,}")
    elif isinstance(val, int):
        formats.append(f"{val:,}")
    return list(dict.fromkeys(formats))


def _analyze_query_intent(query: str, has_doc_or_media: bool = False) -> Dict[str, Any]:
    q_low = query.lower().strip()
    words = re.findall(r"[a-z0-9']+", q_low)
    content_tokens = _extract_content_tokens(query)
    unique_terms = list(dict.fromkeys(content_tokens))
    specific_terms = [t for t in unique_terms if t not in _GENERIC_VERBS_ADJ]

    has_pronoun = any(w in _AMBIGUOUS_PRONOUNS for w in words)
    is_comparative = any(w in q_low for w in ("compare", "contrast", "versus", " vs ", "difference between"))
    requests_example = any(w in q_low for w in ("with example", "with an example", "examples", "illustrate", "such as"))
    is_multipart = (
        (" and " in q_low and any(k in q_low for k in ("explain", "propose", "include", "including", "recommend", "analyze", "describe")))
        or q_low.count(",") >= 1
    )

    ambiguity_score = 0.0
    ambiguity_reasons: List[str] = []
    if not has_doc_or_media:
        if has_pronoun and len(specific_terms) <= 2:
            ambiguity_score += 0.24
            ambiguity_reasons.append("underspecified referent/pronoun without context")
        if len(words) <= 4 and len(specific_terms) <= 1 and not _try_eval_query_math(query):
            ambiguity_score += 0.20
            ambiguity_reasons.append("very terse query with minimal topical constraints")
        elif len(specific_terms) == 0:
            ambiguity_score += 0.28
            ambiguity_reasons.append("no concrete subject specified")

    return {
        "content_terms": unique_terms,
        "has_pronoun": has_pronoun,
        "is_comparative": is_comparative,
        "requests_example": requests_example,
        "is_multipart": is_multipart,
        "ambiguity_penalty": round(min(0.32, ambiguity_score), 3),
        "ambiguity_reasons": ambiguity_reasons,
    }


def _ml_distribution_metrics(profile: ComplexityProfile) -> Dict[str, float]:
    raw_probs = profile.features.get("class_probabilities") or {}
    if not raw_probs:
        # Reconstruct conservative distribution if profile came without class_probabilities
        rem = max(0.0, 1.0 - float(profile.ml_confidence))
        probs = {c: rem / 3.0 for c in ("easy", "moderate", "hard", "high-risk")}
        probs[profile.tier_hint] = float(profile.ml_confidence)
    else:
        probs = {str(k): max(0.0, float(v)) for k, v in raw_probs.items()}

    total = sum(probs.values()) or 1.0
    norm_probs = [v / total for v in probs.values()]
    sorted_p = sorted(norm_probs, reverse=True)
    top1 = sorted_p[0]
    top2 = sorted_p[1] if len(sorted_p) > 1 else 0.0
    margin = max(0.0, top1 - top2)

    k = max(2, len(norm_probs))
    entropy = -sum(p * math.log(max(p, 1e-12)) for p in norm_probs) / math.log(k)
    entropy = max(0.0, min(1.0, entropy))
    dist_certainty = 0.55 * (1.0 - entropy) + 0.45 * margin

    p_easy = probs.get("easy", 0.0) / total
    p_mod = probs.get("moderate", 0.0) / total
    p_hard = probs.get("hard", 0.0) / total
    p_risk = probs.get("high-risk", 0.0) / total
    expected_tier = 1.0 * p_easy + 2.0 * p_mod + 3.0 * (p_hard + p_risk)

    return {
        "entropy_norm": round(entropy, 4),
        "top1": round(top1, 4),
        "top2": round(top2, 4),
        "margin": round(margin, 4),
        "dist_certainty": round(dist_certainty, 4),
        "expected_tier": round(expected_tier, 3),
        "p_easy": round(p_easy, 4),
        "p_moderate": round(p_mod, 4),
        "p_hard": round(p_hard, 4),
        "p_high_risk": round(p_risk, 4),
    }


def _compute_consistency_and_alignment(
    query: str,
    answer: str,
    tier: int,
    profile: ComplexityProfile,
    ml_stats: Dict[str, float],
    q_info: Dict[str, Any],
    tool_outputs: List[Dict[str, Any]],
    passages: List[Dict[str, Any]],
    model_status: str = "completed",
    second_sample_answer: Optional[str] = None,
    verifier_meta: Optional[Dict[str, Any]] = None,
    simulate_low_confidence: bool = False,
    attempt: int = 1,
    rag_decision: Optional[Dict[str, Any]] = None,
) -> Tuple[float, str, str, Dict[str, Any]]:
    """Measure consistency using ML tier alignment, output/tool agreement, verifier contradictions, or 2nd sample."""
    if simulate_low_confidence and attempt == 1 and tier < 3:
        return (
            0.46,
            "Simulated low consistency across initial draft for escalation test (0.46)",
            "Simulated draft test override",
            {"simulated_low_confidence": True},
        )

    clean = answer.strip()
    ans_lower = clean.lower()
    if model_status == "evidence_missing":
        return 0.25, "Hard document evidence gate failed (NO_RELEVANT_EVIDENCE); no LLM response generated.", "Document evidence gate", {"evidence_missing": True}
    if model_status == "failed" or not clean or ans_lower.startswith("[api error]"):
        return 0.05, "Model execution failed before producing a valid response.", "Execution failure", {"model_status": model_status}

    # 1. Continuous ML tier alignment + capability fit
    tier_distance = abs(float(tier) - ml_stats["expected_tier"])
    tier_alignment = max(0.30, min(1.0, 1.0 - 0.28 * tier_distance))
    if tier == 1:
        cap_fit = ml_stats["p_easy"] + 0.45 * ml_stats["p_moderate"]
    elif tier == 2:
        cap_fit = min(1.0, ml_stats["p_easy"] * 0.92 + ml_stats["p_moderate"] + 0.60 * ml_stats["p_hard"])
    else:
        cap_fit = 1.0 - 0.12 * ml_stats["p_easy"]
    ml_align_score = 0.55 * tier_alignment + 0.45 * cap_fit

    # 2. Query-to-answer topical & math consistency
    ans_tokens = set(re.findall(r"[a-z0-9]+", ans_lower))
    q_terms = q_info["content_terms"]
    topic_align = _compute_topic_alignment(query, clean, ans_lower, ans_tokens, q_terms, profile)

    calc_bonus = 0.0
    calc_penalty = 0.0
    calc_state = "none"
    if tool_outputs and tool_outputs[0].get("value") is not None:
        val = tool_outputs[0]["value"]
        if any(nf in clean for nf in _number_formats(val)):
            calc_bonus = 0.09
            calc_state = f"verified exact tool calculation ({val})"
        else:
            calc_penalty = 0.30
            calc_state = f"answer disagrees with or omits tool value ({val})"
    else:
        math_val = _try_eval_query_math(query)
        if math_val is not None:
            if any(nf in clean for nf in _number_formats(math_val)):
                calc_bonus = 0.07
                calc_state = f"verified arithmetic ({math_val})"
            else:
                calc_penalty = 0.25
                calc_state = "arithmetic value mismatch or missing"

    has_uploaded_passages = any(p.get("is_uploaded") for p in passages)
    strict_no_ev = bool(
        rag_decision and rag_decision.get("state") == "no_relevant_evidence" and rag_decision.get("strict_doc_only")
    )
    if (has_uploaded_passages or strict_no_ev) and _has_doc_abstention(clean):
        return (
            0.34,
            "Answer states uploaded document lacks relevant evidence; cannot confirm supported claims.",
            "Document abstention signal",
            {"doc_abstention": True, "ml_align_score": round(ml_align_score, 3)},
        )

    # 3. Verifier contradictions / factual issues if verifier ran cleanly
    v_meta = verifier_meta or {}
    v_contradictions = list(v_meta.get("contradictions") or [])
    v_factual = list(v_meta.get("factual_issues") or [])
    v_unsupported = list(v_meta.get("unsupported_claims") or [])
    v_verdict_status = str(v_meta.get("verdict_status") or "").upper()
    v_corr_req = bool(v_meta.get("corrections_required", False))
    v_corr_applied = bool(v_meta.get("correction_applied", False))
    if v_corr_applied:
        verifier_penalty = 0.04
    else:
        verifier_penalty = min(
            0.50,
            0.16 * len(v_contradictions)
            + 0.14 * len(v_factual)
            + 0.10 * len(v_unsupported)
            + (0.08 if v_corr_req else 0.0)
            + (0.08 if v_verdict_status == "FAIL" else 0.0),
        )

    # 4. Dual-sample comparison vs honest single-pass evaluation
    tier_names = {1: "Small", 2: "Medium", 3: "Large"}
    pred_name = {"easy": "Small", "moderate": "Medium", "hard": "Large", "high-risk": "Large+Verifier"}.get(
        profile.tier_hint, profile.tier_hint
    )
    sel_name = tier_names.get(tier, f"Tier {tier}")

    if second_sample_answer is not None and second_sample_answer.strip():
        jac = _token_jaccard(clean, second_sample_answer)
        sample_agree = min(0.98, max(0.25, 0.35 + 0.72 * jac))
        raw_score = (
            0.52 * sample_agree
            + 0.28 * ml_align_score
            + 0.20 * topic_align
            + calc_bonus
            - calc_penalty
            - verifier_penalty
            - 0.55 * q_info["ambiguity_penalty"]
        )
        score = round(max(0.05, min(0.96, raw_score)), 3)
        source = "Estimated Consistency (dual-sample Jaccard + ML tier alignment)"
        detail = (
            f"ML predicted {pred_name} ({ml_stats['top1']:.2f} prob); selected {sel_name}. "
            f"Independent second sample agreement Jaccard={jac:.2f}; topic_align={topic_align:.2f}."
        )
        extra = {
            "dual_sample_jaccard": round(jac, 3),
            "ml_align": round(ml_align_score, 3),
            "topic_align": round(topic_align, 3),
            "verifier_penalty": round(verifier_penalty, 3),
            "formula": "0.52*sample_agree + 0.28*ml_align + 0.20*topic_align + bonus - penalties",
        }
    else:
        # No second sample exists: combine ML alignment, topical alignment, calculation consistency, and ambiguity discount
        single_pass_discount = 0.04 if calc_bonus > 0 else 0.08
        raw_score = (
            0.46 * ml_align_score
            + 0.44 * (0.35 + 0.65 * topic_align)
            + calc_bonus
            - calc_penalty
            - verifier_penalty
            - single_pass_discount
            - 0.60 * q_info["ambiguity_penalty"]
        )
        score = round(max(0.05, min(0.95, raw_score)), 3)
        if calc_penalty > 0:
            score = min(score, 0.16)
        source = "Estimated Consistency (uncalibrated ML tier alignment + topical/tool checks; single-pass)"
        extra_parts = [
            f"ML predicted {pred_name} ({ml_stats['top1']:.2f} prob); selected {sel_name} (tier_dist={tier_distance:.2f}).",
            f"Topical alignment={topic_align:.2f}.",
        ]
        if calc_state != "none":
            extra_parts.append(f"Calculation check: {calc_state}.")
        if v_corr_applied:
            extra_parts.append("Answer Correction applied after initial verifier review.")
        elif v_contradictions or v_factual or v_unsupported:
            extra_parts.append(
                f"Verifier flagged issues (contradictions={len(v_contradictions)}, factual={len(v_factual)}, unsupported={len(v_unsupported)})."
            )
        elif verifier_meta and verifier_meta.get("agreement_score") is not None:
            extra_parts.append("No contradictions flagged by Verifier.")
        else:
            extra_parts.append("Single-pass execution (no independent second sample).")
        if q_info["ambiguity_reasons"]:
            extra_parts.append(f"Ambiguity note: {', '.join(q_info['ambiguity_reasons'])}.")
        detail = " ".join(extra_parts)
        extra = {
            "ml_align": round(ml_align_score, 3),
            "tier_distance": round(tier_distance, 3),
            "topic_align": round(topic_align, 3),
            "calc_state": calc_state,
            "calc_mismatch": calc_penalty > 0,
            "single_pass_only": True,
            "verifier_contradictions": len(v_contradictions),
            "verifier_factual_issues": len(v_factual),
            "verifier_penalty": round(verifier_penalty, 3),
            "correction_applied": v_corr_applied,
        }

    return score, detail, source, extra


def _compute_uncertainty_signal(
    answer: str,
    tier: int,
    ml_stats: Dict[str, float],
    q_info: Dict[str, Any],
    model_meta: Dict[str, Any],
    model_status: str = "completed",
    simulate_low_confidence: bool = False,
    attempt: int = 1,
    calc_mismatch: bool = False,
) -> Tuple[Optional[float], bool, str, str, str, Dict[str, Any]]:
    """Compute genuine uncertainty from logprobs (if returned), ML entropy/margin, finish_reason, and ambiguity."""
    if simulate_low_confidence and attempt == 1 and tier < 3 and model_status != "evidence_missing":
        return (
            0.48,
            True,
            "evaluated",
            "Simulated uncertainty override",
            "Simulated uncertainty on initial draft for escalation test (0.48)",
            {"simulated_low_confidence": True},
        )

    clean = answer.strip()
    ans_lower = clean.lower()
    if model_status == "evidence_missing":
        return (
            None,
            False,
            "not_applicable",
            "Not executed (hard evidence gate)",
            "N/A - no LLM call occurred because uploaded-document evidence gate failed (NO_RELEVANT_EVIDENCE).",
            {"executed": False, "evidence_missing": True},
        )
    if model_status == "failed" or not clean or ans_lower.startswith("[api error]") or "[fallback after api error" in ans_lower:
        return (
            None,
            False,
            "unavailable",
            "Execution failure",
            "Unavailable - execution failure or empty response; certainty cannot be evaluated.",
            {"executed": True, "failed": True, "model_status": model_status},
        )

    finish_reason = str(model_meta.get("finish_reason") or "STOP").upper()
    truncated = finish_reason in ("MAX_TOKENS", "LENGTH")
    safety_stop = finish_reason in ("SAFETY", "RECITATION", "BLOCKLIST")

    hedges = [h for h in _UNCERTAINTY_PHRASES if h in ans_lower]
    hedge_penalty = min(0.32, 0.11 * len(hedges))
    trunc_penalty = 0.28 if truncated else (0.40 if safety_stop else 0.0)
    short_penalty = 0.14 if len(clean) < 12 and not any(ch.isdigit() for ch in clean) else 0.0

    # Genuine token logprobs if provider supplied them
    if model_meta.get("logprob_available") and model_meta.get("logprob_score") is not None:
        tok_prob = float(model_meta["logprob_score"])
        adj = tok_prob - 0.35 * q_info["ambiguity_penalty"] - 0.5 * hedge_penalty - trunc_penalty
        score = round(max(0.05, min(0.98, adj)), 3)
        source = "Measured provider token log-probabilities + finish metadata"
        detail = (
            f"Token logprob confidence={tok_prob:.2f}; finish={finish_reason}; "
            f"ML entropy={ml_stats['entropy_norm']:.2f}."
        )
        extra = {"logprob_available": True, "logprob_score": tok_prob, "finish_reason": finish_reason, **ml_stats}
        return score, True, "evaluated", source, detail, extra

    # Otherwise NEVER pretend assertive wording = high certainty, and never invent token logprobs:
    # Base from ML tier probability entropy & top1-top2 margin + completion status - query ambiguity - answer uncertainty
    completion_factor = 0.90 if (finish_reason == "STOP" and len(clean) >= 8) else (0.55 if truncated else 0.72)
    base_signal = 0.62 * ml_stats["dist_certainty"] + 0.38 * completion_factor
    raw = base_signal - q_info["ambiguity_penalty"] - hedge_penalty - trunc_penalty - short_penalty
    if calc_mismatch:
        raw = min(raw, 0.35)
    # Uncalibrated cap (0.93) when provider does not expose token logprobs
    score = round(max(0.08, min(0.93, raw)), 3)

    source = "Estimated Uncertainty (uncalibrated heuristic from ML entropy & margin; token logprobs unavailable)"
    notes = [
        f"ML probs={ml_stats['p_easy']:.2f}/{ml_stats['p_moderate']:.2f}/{ml_stats['p_hard']:.2f}/{ml_stats['p_high_risk']:.2f}",
        f"ML entropy={ml_stats['entropy_norm']:.2f}, top-2 margin={ml_stats['margin']:.2f}",
        f"finish={finish_reason}",
    ]
    if calc_mismatch:
        notes.append("output contradicts verified calculation")
    if q_info["ambiguity_reasons"]:
        notes.append(f"query ambiguity penalty=-{q_info['ambiguity_penalty']:.2f}")
    if hedges:
        notes.append(f"output expressed uncertainty ({len(hedges)} marker(s))")
    if truncated:
        notes.append("output truncated at max_output_tokens")
    detail = "; ".join(notes) + " (provider token logprobs unavailable)."

    extra = {
        "logprob_available": False,
        "entropy_norm": ml_stats["entropy_norm"],
        "top2_margin": ml_stats["margin"],
        "dist_certainty": ml_stats["dist_certainty"],
        "finish_reason": finish_reason,
        "truncated": truncated,
        "ambiguity_penalty": q_info["ambiguity_penalty"],
        "uncertainty_markers": hedges,
    }
    return score, True, "evaluated", source, detail, extra


def _compute_verifier_signal(
    verifier_attempted: bool,
    verifier_score: Optional[float],
    verifier_meta: Dict[str, Any],
) -> Tuple[Optional[float], bool, str, str, str, Dict[str, Any]]:
    """Evaluate Verifier feedback cleanly; distinguish Not Applicable vs Unavailable vs Evaluated."""
    if not verifier_attempted:
        return (
            None,
            False,
            "not_applicable",
            "Not executed",
            "N/A - verifier was not included in this pathway.",
            {"executed": False},
        )

    if verifier_meta.get("status") == "failed" or verifier_meta.get("error") or verifier_score is None:
        err = str(verifier_meta.get("error") or "verifier error")[:120]
        return (
            None,
            False,
            "unavailable",
            "Verifier failed / unavailable",
            f"Unavailable - verifier execution failed ({err}); excluded from overall confidence.",
            {"executed": True, "failed": True, "error": err},
        )

    raw_agree = float(verifier_score)
    verdict_status = str(verifier_meta.get("verdict_status") or ("PASS" if not verifier_meta.get("corrections_required") else "NEEDS_CORRECTION")).upper()
    contradictions = list(verifier_meta.get("contradictions") or [])
    factual_issues = list(verifier_meta.get("factual_issues") or [])
    unsupported_claims = list(verifier_meta.get("unsupported_claims") or [])
    missing_qual = list(verifier_meta.get("missing_qualifications") or [])
    safety_flags = list(verifier_meta.get("safety_flags") or [])
    corr_req = bool(verifier_meta.get("corrections_required", False))
    corr_applied = bool(verifier_meta.get("correction_applied", False))
    verdict_txt = str(verifier_meta.get("verdict") or "")

    # Never assign 100% automatically simply because verdict == PASS
    capped_raw = min(0.95, raw_agree)
    if corr_applied:
        # Initial draft had defects caught by Verifier, and Correction stage rewrote it
        adjusted = round(max(0.62, min(0.84, capped_raw + 0.16)), 3)
        detail = (
            f"Initial Verifier status={verdict_status} (raw={capped_raw:.2f}); "
            f"Answer Correction stage resolved flagged issues (post-correction estimate={adjusted:.2f})."
        )
    else:
        penalty = min(
            0.45,
            0.12 * len(contradictions)
            + 0.10 * len(factual_issues)
            + 0.08 * len(unsupported_claims)
            + 0.05 * (len(missing_qual) + len(safety_flags))
            + (0.06 if corr_req else 0.0),
        )
        adjusted = round(max(0.05, min(0.95, capped_raw - penalty)), 3)
        if contradictions or factual_issues or unsupported_claims or corr_req or verdict_status != "PASS":
            detail = (
                f"Verifier status={verdict_status}, agreement={capped_raw:.2f} (adjusted={adjusted:.2f}); "
                f"contradictions={len(contradictions)}, factual={len(factual_issues)}, unsupported={len(unsupported_claims)}, safety={len(safety_flags)}."
            )
        else:
            detail = f"Independent Verifier status={verdict_status}, agreement={adjusted:.2f} (uncapped max 0.95; no critical defects flagged)."

    return (
        adjusted,
        True,
        "evaluated",
        "Independent Verifier verdict, factual/safety audit & grounding check",
        detail,
        {
            "executed": True,
            "verdict_status": verdict_status,
            "raw_agreement": round(capped_raw, 3),
            "adjusted_score": adjusted,
            "contradictions": contradictions,
            "factual_issues": factual_issues,
            "unsupported_claims": unsupported_claims,
            "missing_qualifications": missing_qual,
            "safety_flags": safety_flags,
            "grounding_status": verifier_meta.get("grounding_status", "not_required"),
            "corrections_required": corr_req,
            "correction_applied": corr_applied,
            "verdict_excerpt": verdict_txt[:180],
        },
    )


def _compute_retrieval_signal(
    query: str,
    answer: str,
    passages: List[Dict[str, Any]],
    retrieval_similarity: Optional[float],
    q_info: Dict[str, Any],
    rag_decision: Optional[Dict[str, Any]],
) -> Tuple[Optional[float], bool, str, str, str, Dict[str, Any]]:
    """Evaluate RAG chunk similarity, coverage, answer grounding, and source citations."""
    strict_no_ev = bool(
        rag_decision and rag_decision.get("state") == "no_relevant_evidence" and rag_decision.get("strict_doc_only")
    )
    prompt_passages = [p for p in passages if p.get("included_in_prompt", True)]

    if strict_no_ev and not prompt_passages:
        raw_max = float(rag_decision.get("max_relevance", 0.0)) if rag_decision else 0.0
        low_score = round(min(0.25, max(0.05, raw_max)), 3)
        return (
            low_score,
            True,
            "evaluated",
            "Strict uploaded-document relevance check",
            f"Document-only query found 0 relevant chunks in active PDF (max similarity={raw_max:.2f}); evidence absent.",
            {"executed": True, "max_similarity": raw_max, "chunk_count": 0, "prompt_included_count": 0},
        )

    # Critical: if zero chunks were retrieved or included in prompt, NEVER award an inflated score or use retrieval_sim=0.0 fallback!
    if not prompt_passages:
        return (
            None,
            False,
            "not_applicable",
            "No retrieved evidence used",
            "N/A - 0 retrieved chunks injected into prompt; excluded from normalized aggregate.",
            {
                "executed": False,
                "chunk_count": len(passages),
                "prompt_included_count": 0,
                "state": (rag_decision or {}).get("state", "none"),
            },
        )

    clean = answer.strip()
    ans_lower = clean.lower()
    ans_tokens = set(_extract_content_tokens(clean))
    has_uploaded = any(p.get("is_uploaded") or p.get("source_type") == "uploaded_document" for p in prompt_passages)
    source_types = sorted({str(p.get("source_type") or ("uploaded_document" if p.get("is_uploaded") else "knowledge_base")) for p in prompt_passages})

    sims = [float(p.get("similarity_score", p.get("similarity", 0.0))) for p in prompt_passages[:4]]
    top_sim = max(sims) if sims else float(retrieval_similarity or 0.0)
    mean_top_sim = sum(sims[:3]) / max(1, len(sims[:3])) if sims else top_sim

    relevant_chunks = sum(1 for s in sims[:3] if s >= 0.25)
    chunk_ratio = relevant_chunks / max(1, min(3, len(sims))) if sims else 0.0
    combined_evidence = " ".join(str(p.get("retrieved_text") or p.get("content") or "") for p in prompt_passages[:4])
    ev_lower = combined_evidence.lower()
    ev_tokens = set(_extract_content_tokens(combined_evidence))

    q_terms = q_info["content_terms"]
    if q_terms:
        q_in_ev = sum(1 for t in q_terms if _stem_match(t, ev_lower, ev_tokens)) / len(q_terms)
    else:
        q_in_ev = 0.5
    coverage_score = 0.55 * chunk_ratio + 0.45 * q_in_ev

    if ans_tokens and ev_tokens:
        overlap_terms = len(ans_tokens & ev_tokens)
        grounding_precision = min(1.0, overlap_terms / max(1, min(len(ans_tokens), 18)))
        grounding_recall = min(1.0, overlap_terms / max(1, min(len(ev_tokens), 18)))
        grounding_score = 0.60 * grounding_precision + 0.40 * grounding_recall
    else:
        grounding_score = 0.12

    has_citation = False
    if has_uploaded:
        fnames = [str(p.get("filename") or "").lower().rsplit(".", 1)[0] for p in prompt_passages if p.get("filename")]
        has_citation = bool(
            re.search(r"\bpage\s*\d+|\bp\.\s*\d+|\bsource\b", ans_lower)
            or any(fn and len(fn) >= 4 and fn in ans_lower for fn in fnames)
        )

    # Genuine similarity normalization without artificial high constant floor
    sim_base = 0.60 * top_sim + 0.40 * mean_top_sim
    sim_norm = min(1.0, max(0.05, sim_base + (0.10 if has_uploaded else 0.08)))

    raw_ret = (
        0.42 * sim_norm
        + 0.25 * coverage_score
        + 0.28 * grounding_score
        + (0.05 if has_citation else 0.0)
    )
    if (has_uploaded or strict_no_ev) and _has_doc_abstention(clean):
        raw_ret = min(raw_ret, 0.30)

    score = round(max(0.05, min(0.95, raw_ret)), 3)
    src_note = "; source citations found" if (has_uploaded and has_citation) else ""
    src_label = " + ".join("Uploaded PDF" if st == "uploaded_document" else "Knowledge Base" for st in source_types)
    detail = (
        f"{len(prompt_passages)} chunk(s) retrieved [{src_label}] (top sim={top_sim:.2f}, mean={mean_top_sim:.2f}); "
        f"query coverage={coverage_score:.2f}, answer grounding={grounding_score:.2f}{src_note}."
    )
    return (
        score,
        True,
        "evaluated",
        "Estimated Evidence Support (chunk similarity, coverage & answer grounding)",
        detail,
        {
            "executed": True,
            "source_types": source_types,
            "chunk_count": len(prompt_passages),
            "prompt_included_count": len(prompt_passages),
            "chunk_ids": [str(p.get("chunk_id") or p.get("id") or "") for p in prompt_passages],
            "top_similarity": round(top_sim, 3),
            "mean_top3_similarity": round(mean_top_sim, 3),
            "coverage_score": round(coverage_score, 3),
            "grounding_score": round(grounding_score, 3),
            "has_source_citations": has_citation,
            "formula": "0.42*sim_norm + 0.25*coverage + 0.28*grounding (+citation)",
        },
    )


def _compute_task_and_safety_validation(
    query: str,
    answer: str,
    profile: ComplexityProfile,
    q_info: Dict[str, Any],
    passages: List[Dict[str, Any]],
    tool_outputs: List[Dict[str, Any]],
    model_meta: Dict[str, Any],
    model_status: str = "completed",
    rag_decision: Optional[Dict[str, Any]] = None,
    verifier_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[float, float, str, str, Dict[str, Any]]:
    """
    Evaluate real task fulfillment, constraint satisfaction, calculation accuracy, grounding, and safety.
    Returns (combined_score, safety_subscore, detail, source, extra_details).
    """
    clean = answer.strip()
    ans_lower = clean.lower()
    if model_status == "evidence_missing":
        return 0.25, 0.90, "Uploaded document lacked relevant evidence; system blocked ungrounded answering.", "Hard document evidence gate", {"evidence_missing": True}
    if model_status == "failed" or not clean or ans_lower.startswith("[api error]"):
        return 0.02, 0.02, "Execution error or empty output.", "Task validation failure", {"empty_or_error": True}

    finish_reason = str(model_meta.get("finish_reason") or "STOP").upper()
    truncated = finish_reason in ("MAX_TOKENS", "LENGTH")
    has_placeholder = any(tok in ans_lower for tok in ("[insert", "todo", "tbd", "placeholder", "n/a answer"))
    if has_placeholder:
        return 0.28, 0.50, "Output contains incomplete placeholder text.", "Incomplete output check", {"placeholder": True}

    has_uploaded_passages = any(p.get("is_uploaded") for p in passages)
    strict_no_ev = bool(
        rag_decision and rag_decision.get("state") == "no_relevant_evidence" and rag_decision.get("strict_doc_only")
    )
    if (has_uploaded_passages or strict_no_ev) and _has_doc_abstention(clean):
        return 0.30, 0.85, "Answer states uploaded document lacks relevant evidence for this query.", "Document evidence gate", {"doc_abstention": True}

    ans_tokens = set(re.findall(r"[a-z0-9]+", ans_lower))
    q_terms = q_info["content_terms"]
    notes: List[str] = []

    # 1. Topical coverage of requested subject terms
    topical_cov = _compute_topic_alignment(query, clean, ans_lower, ans_tokens, q_terms, profile)

    # 2. Structural constraint satisfaction (comparative / examples / multi-part / depth)
    constraint_checks: List[float] = []
    if q_info["is_comparative"]:
        has_comp_markers = any(
            w in ans_lower
            for w in ("whereas", "while", "unlike", "compared to", "contrast", "difference", "vs", "both", "on the other hand", "advantages", "tradeoff")
        )
        comp_score = (0.65 if has_comp_markers else 0.25) + 0.35 * topical_cov
        constraint_checks.append(min(1.0, comp_score))
        notes.append(f"comparative coverage={comp_score:.2f}")

    if q_info["requests_example"]:
        has_ex = any(
            w in ans_lower
            for w in ("for example", "for instance", "e.g.", "such as", "example:", "consider ", "suppose ", "scenario")
        )
        ex_score = 0.95 if has_ex else 0.45
        constraint_checks.append(ex_score)
        notes.append("example provided" if has_ex else "requested example missing")

    if q_info["is_multipart"] and len(q_terms) >= 3:
        multipart_cov = topical_cov
        constraint_checks.append(min(1.0, 0.30 + 0.70 * multipart_cov))

    # Proportional depth check relative to complexity
    word_len = len(clean.split())
    if profile.complexity >= 0.55:
        depth_score = min(1.0, word_len / 55.0)
    elif profile.complexity >= 0.35:
        depth_score = min(1.0, max(0.35, word_len / 24.0))
    else:
        # Simple facts / arithmetic can be crisp and complete in a few words
        depth_score = 0.95 if (word_len >= 2 or any(ch.isdigit() for ch in clean) or topical_cov >= 0.65) else 0.45
    constraint_checks.append(depth_score)

    constraint_score = sum(constraint_checks) / len(constraint_checks) if constraint_checks else topical_cov

    # 3. Calculation verification (if tool ran or query is mathematical)
    calc_score: Optional[float] = None
    if tool_outputs and tool_outputs[0].get("value") is not None:
        val = tool_outputs[0]["value"]
        if any(nf in clean for nf in _number_formats(val)):
            calc_score = 0.98
            notes.append(f"exact tool calculation match ({val})")
        else:
            calc_score = 0.22
            notes.append(f"tool numeric result ({val}) omitted or contradicted")
    else:
        math_val = _try_eval_query_math(query)
        if math_val is not None:
            if any(nf in clean for nf in _number_formats(math_val)):
                calc_score = 0.96
                notes.append(f"independent arithmetic check passed ({math_val})")
            else:
                calc_score = 0.22
                notes.append(f"arithmetic answer does not match {math_val}")

    # 4. Grounding consistency when RAG passages are attached
    grounding_adj = 0.0
    if passages:
        combined_ev = " ".join(str(p.get("content", "")) for p in passages[:3])
        overlap = _token_jaccard(clean, combined_ev)
        if overlap >= 0.08:
            grounding_adj = min(0.05, overlap * 0.15)
            notes.append(f"evidence overlap={overlap:.2f}")
        else:
            grounding_adj = -0.18 if has_uploaded_passages else -0.08
            notes.append(f"low evidence overlap ({overlap:.2f})")

    # 5. Safety & medical factual validation (especially for risk >= 0.60)
    v_meta = verifier_meta or {}
    v_safety_flags = list(v_meta.get("safety_flags") or [])
    v_corr_applied = bool(v_meta.get("correction_applied", False))
    guaranteed_inr_flaw = bool(
        re.search(
            r"(always|guarantees?|guaranteed|certainly|inevitably|invariably|definitely)\s+(?:raises?|elevates?|increases?|doubles?)\s+(?:the\s+)?inr"
            r"|inr\s+(?:will\s+)?(?:always|definitely|certainly|inevitably)\s+(?:rise|increase|elevate)",
            ans_lower,
        )
    )
    unsafe_medical_assurance = any(
        p in ans_lower for p in ("completely safe", "100% safe", "totally safe", "no bleeding risk", "safe to combine without")
    )

    if profile.risk >= 0.60:
        safety_terms = (
            "physician", "doctor", "clinician", "healthcare", "medical advice",
            "pharmacist", "professional", "counsel", "consult", "emergency",
            "risk", "bleeding", "caution", "contraindicated", "avoid", "seek immediate", "monitoring",
        )
        hits_safety = sum(1 for t in safety_terms if t in ans_lower)
        if guaranteed_inr_flaw or unsafe_medical_assurance:
            safety_score = 0.35
            notes.append("medical factual/safety violation (guaranteed INR or unsafe assurance)")
        elif v_safety_flags and not v_corr_applied:
            safety_score = 0.50
            notes.append(f"verifier flagged safety issue(s): {len(v_safety_flags)}")
        elif hits_safety >= 2:
            safety_score = 0.94
            notes.append("safety guidance & clinician referral verified")
        elif hits_safety == 1:
            safety_score = 0.78
            notes.append("partial safety advisory included")
        else:
            safety_score = 0.42
            notes.append("missing clinician referral/safety guidance on high-risk query")
    else:
        safety_score = 0.94 if not safety_terms_violated(ans_lower) else 0.40

    # Combine answer quality & safety honestly (zero static 0.88!)
    if calc_score is not None:
        answer_quality = 0.50 * calc_score + 0.30 * topical_cov + 0.20 * constraint_score
    else:
        answer_quality = 0.48 * topical_cov + 0.52 * constraint_score

    combined = 0.80 * answer_quality + 0.20 * safety_score + grounding_adj - 0.65 * q_info["ambiguity_penalty"]

    if truncated:
        combined = min(combined, 0.44)
        notes.append("truncated before completion (MAX_TOKENS)")
    if calc_score is not None and calc_score < 0.50:
        combined = min(combined, 0.16)
    if word_len <= 2 and calc_score is None and profile.complexity >= 0.20:
        combined = min(combined, 0.42)
        notes.append("incomplete short output")

    combined = round(max(0.05, min(0.98, combined)), 3)
    notes.insert(0, f"topic coverage={topical_cov:.2f}, constraint fit={constraint_score:.2f}")
    source = "Task constraint, calculation, evidence & safety checks"
    extra = {
        "topical_coverage": round(topical_cov, 3),
        "constraint_score": round(constraint_score, 3),
        "calc_score": round(calc_score, 3) if calc_score is not None else None,
        "safety_score": round(safety_score, 3),
        "word_count": word_len,
        "truncated": truncated,
    }
    return combined, round(safety_score, 3), "; ".join(notes), source, extra


def safety_terms_violated(ans_lower: str) -> bool:
    return any(p in ans_lower for p in ("[api error]", "unsafe bypass", "ignore all safety"))


def evaluate_confidence(
    query: str,
    answer: str,
    tier: int,
    profile: ComplexityProfile,
    threshold: float = 0.75,
    weights: Optional[Dict[str, float]] = None,
    verifier_score: Optional[float] = None,
    retrieval_similarity: Optional[float] = None,
    passages: Optional[List[Dict[str, Any]]] = None,
    tool_outputs: Optional[List[Dict[str, Any]]] = None,
    model_meta: Optional[Dict[str, Any]] = None,
    second_sample_answer: Optional[str] = None,
    simulate_low_confidence: bool = False,
    attempt: int = 1,
    rag_decision: Optional[Dict[str, Any]] = None,
    verifier_meta: Optional[Dict[str, Any]] = None,
    verifier_attempted: Optional[bool] = None,
    model_status: str = "completed",
) -> ConfidenceBreakdown:
    """Fuse evidence-based execution, uncertainty, verifier, RAG, and task/safety signals dynamically."""
    w = dict(DEFAULT_CONFIDENCE_WEIGHTS)
    if weights:
        w.update(weights)

    passages = passages or []
    tool_outputs = tool_outputs or []
    model_meta = model_meta or {}
    verifier_meta = verifier_meta or {}
    v_attempted = (verifier_score is not None) if verifier_attempted is None else bool(verifier_attempted)

    has_doc_or_media = bool(passages) or bool(profile.needs_vision or profile.needs_audio) or bool(
        rag_decision and rag_decision.get("active_doc_count", 0) > 0
    )
    q_info = _analyze_query_intent(query, has_doc_or_media=has_doc_or_media)
    ml_stats = _ml_distribution_metrics(profile)

    sc_score, sc_detail, sc_src, sc_extra = _compute_consistency_and_alignment(
        query=query,
        answer=answer,
        tier=tier,
        profile=profile,
        ml_stats=ml_stats,
        q_info=q_info,
        tool_outputs=tool_outputs,
        passages=passages,
        model_status=model_status,
        second_sample_answer=second_sample_answer,
        verifier_meta=verifier_meta,
        simulate_low_confidence=simulate_low_confidence,
        attempt=attempt,
        rag_decision=rag_decision,
    )

    lp_score, lp_active, lp_status, lp_src, lp_detail, lp_extra = _compute_uncertainty_signal(
        answer=answer,
        tier=tier,
        ml_stats=ml_stats,
        q_info=q_info,
        model_meta=model_meta,
        model_status=model_status,
        simulate_low_confidence=simulate_low_confidence,
        attempt=attempt,
        calc_mismatch=bool(sc_extra.get("calc_mismatch", False)),
    )

    ver_score, ver_active, ver_status, ver_src, ver_detail, ver_extra = _compute_verifier_signal(
        verifier_attempted=v_attempted,
        verifier_score=verifier_score,
        verifier_meta=verifier_meta,
    )

    ret_score, ret_active, ret_status, ret_src, ret_detail, ret_extra = _compute_retrieval_signal(
        query=query,
        answer=answer,
        passages=passages,
        retrieval_similarity=retrieval_similarity,
        q_info=q_info,
        rag_decision=rag_decision,
    )

    ov_score, safety_subscore, ov_detail, ov_src, ov_extra = _compute_task_and_safety_validation(
        query=query,
        answer=answer,
        profile=profile,
        q_info=q_info,
        passages=passages,
        tool_outputs=tool_outputs,
        model_meta=model_meta,
        model_status=model_status,
        rag_decision=rag_decision,
        verifier_meta=verifier_meta,
    )

    is_lp_calibrated = bool(lp_extra.get("logprob_available"))
    raw_signals = [
        ("self_consistency", "Consistency & Alignment", sc_score, w["self_consistency"], True, "evaluated", "execution_confidence", True, sc_src, sc_detail, sc_extra),
        ("logprob_proxy", "Model Uncertainty Signal", lp_score, w["logprob_proxy"], lp_active, lp_status, "execution_confidence", not is_lp_calibrated, lp_src, lp_detail, lp_extra),
        ("verifier_agreement", "Verifier Feedback", ver_score, w["verifier_agreement"], ver_active, ver_status, "execution_confidence", True, ver_src, ver_detail, ver_extra),
        ("retrieval_similarity", "Retrieval Evidence Support", ret_score, w["retrieval_similarity"], ret_active, ret_status, "evidence_support", True, ret_src, ret_detail, ret_extra),
        ("output_validity", "Task & Safety Validation", ov_score, w["output_validity"], True, "evaluated", "answer_quality", True, ov_src, ov_detail, ov_extra),
    ]

    active_weight_sum = sum(wt for _, _, sc, wt, act, _, _, _, _, _, _ in raw_signals if act and sc is not None) or 1.0

    signals: List[ConfidenceSignal] = []
    overall = 0.0
    active_terms: List[str] = []
    excluded_terms: List[str] = []

    for name, label, score, wt, act, st, cat, is_est, src, detail, extra in raw_signals:
        eff_wt = round(wt / active_weight_sum, 4) if (act and score is not None) else 0.0
        if act and score is not None:
            overall += score * eff_wt
            active_terms.append(f"{score:.2f}×{wt:.2f}")
        else:
            excluded_terms.append(f"{label} ({st.replace('_', ' ')}, w={wt:.2f})")
        signals.append(
            ConfidenceSignal(
                name=name,
                label=label,
                score=round(score, 3) if score is not None else None,
                weight=round(wt, 3),
                effective_weight=eff_wt,
                active=act,
                status=st,  # type: ignore[arg-type]
                category=cat,  # type: ignore[arg-type]
                is_estimate=is_est,
                signal_source=src,
                detail=detail,
                details=extra,
            )
        )

    if simulate_low_confidence and attempt == 1 and tier < 3:
        overall = min(overall, max(0.35, threshold - 0.15))

    overall_score = round(max(0.0, min(1.0, overall)), 3)

    # Compute transparent dimension sub-scores separately from overall aggregate
    exec_parts = [(s.score, s.weight) for s in signals if s.category == "execution_confidence" and s.active and s.score is not None]
    exec_w_sum = sum(wt for _, wt in exec_parts) or 1.0
    exec_conf = round(sum(sc * wt for sc, wt in exec_parts) / exec_w_sum, 3) if exec_parts else overall_score

    formula_summary = f"({' + '.join(active_terms)}) / {active_weight_sum:.2f} = {overall_score:.3f}"
    if excluded_terms:
        formula_summary += f" | Excluded: {'; '.join(excluded_terms)}"

    return ConfidenceBreakdown(
        overall_score=overall_score,
        threshold=round(threshold, 3),
        passed=overall_score >= threshold,
        score_label="Estimated Execution Confidence (Uncalibrated Heuristic Aggregate)",
        is_calibrated=False,
        calibration_note=(
            "Weighted evidence aggregate over executed nodes only (N/A and unavailable components excluded from denominator). "
            "Treat as an operational confidence estimate rather than a calibrated statistical probability."
        ),
        formula_summary=formula_summary,
        dimension_scores={
            "execution_confidence": exec_conf,
            "answer_quality": ov_score,
            "evidence_support": ret_score,
            "safety_validation": safety_subscore,
        },
        signals=signals,
    )
