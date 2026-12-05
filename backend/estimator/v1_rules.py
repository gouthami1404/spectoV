"""V1 rule and feature-based Complexity Estimator."""

from __future__ import annotations

import re
from typing import Any, Dict, List

from backend.schemas import ComplexityProfile

HIGH_RISK_KEYWORDS = {
    "medical", "drug", "medication", "dosage", "dosing", "dose", "warfarin", "ibuprofen",
    "naproxen", "metformin", "egfr", "insulin", "anaphylaxis", "epinephrine", "acetaminophen",
    "ssri", "maoi", "linezolid", "statin", "rhabdomyolysis", "ace inhibitor", "angioedema",
    "anticoagulant", "bleeding", "hemorrhage", "overdose", "antidote", "contraindicated",
    "triage", "chest pain", "myocardial", "cpr", "legal", "liability", "lawsuit", "malpractice",
    "gdpr", "hipaa", "sec rule", "10b-5", "insider trading", "fiduciary", "nda", "enforceable",
    "safety", "toxic", "toxicity", "fatal", "emergency", "serotonin syndrome", "lactic acidosis",
    "compliance", "regulatory", "breach",
}

RETRIEVAL_KEYWORDS = {
    "explain", "summarize", "how does", "why does", "difference between",
    "rag", "faiss", "cap theorem", "crispr", "photosynthesis", "mrna", "thermodynamics",
    "entropy", "ocean acidification", "michaelis", "doppler", "subduction", "entanglement",
    "tls", "oauth", "pkce", "http/3", "quic", "kubernetes", "hpa", "quantization",
    "speculative decoding", "flashattention", "b-tree", "roth ira", "traditional ira",
    "sharpe ratio", "cpi", "pce", "amortization", "dollar-cost", "capital gains",
    "warfarin", "metformin", "hba1c", "antibiotic", "gdpr", "fiduciary", "sec", "nda",
}

HARD_REASONING_KEYWORDS = {
    "compare", "contrast", "analyze", "analyse", "evaluate", "design", "derive",
    "tradeoff", "tradeoffs", "trade-off", "architecture", "strategy", "pareto",
    "interplay", "bottleneck", "mitigate", "mitigation", "implications", "framework",
    "versus", "vs",
}

MATH_KEYWORDS = {
    "calculate", "compute", "solve", "convert", "sqrt", "sin", "cos", "tan",
    "log", "percentage", "percent", "%", "compound", "squared", "square of",
}

UNIT_CONVERSION_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:km|m|cm|mm|miles?|mi|ft|feet|inch(?:es)?|kg|g|mg|lbs?|pounds?|oz|c|celsius|f|fahrenheit|k|kelvin|gb|mb|kb|tb|bytes?|bits?|hours?|hrs?|minutes?|mins?|seconds?|days?|mph|km/h)\s+(?:to|in|into)\s+",
    re.IGNORECASE,
)

MATH_EXPR_RE = re.compile(
    r"(?:\d+(?:\.\d+)?\s*(?:\*\*|//|[\+\-\*/%])\s*\d+|(?:sqrt|sin|cos|tan|log|abs|round)\s*\()",
    re.IGNORECASE,
)


def extract_features(
    query: str,
    has_image: bool = False,
    has_audio: bool = False,
) -> Dict[str, Any]:
    """Extract deterministic structural, keyword, and modality features from a query."""
    q = query.strip()
    q_lower = q.lower()
    words = re.findall(r"\b\w+\b", q_lower)
    word_count = len(words)
    char_count = len(q)

    risk_hits = sorted([kw for kw in HIGH_RISK_KEYWORDS if kw in q_lower])
    retrieval_hits = sorted([kw for kw in RETRIEVAL_KEYWORDS if kw in q_lower])
    hard_hits = sorted([kw for kw in HARD_REASONING_KEYWORDS if kw in q_lower])
    math_hits = sorted([kw for kw in MATH_KEYWORDS if kw in q_lower])

    has_math_expr = bool(MATH_EXPR_RE.search(q))
    has_unit_conv = bool(UNIT_CONVERSION_RE.search(q))
    question_marks = q.count("?")
    clauses = len([p for p in re.split(r"[;,\n]|\band\b|\bthen\b", q_lower) if p.strip()])
    multi_part = question_marks > 1 or clauses >= 3 or (len(hard_hits) >= 1 and word_count >= 14)

    return {
        "word_count": word_count,
        "char_count": char_count,
        "risk_hits": risk_hits,
        "retrieval_hits": retrieval_hits,
        "hard_hits": hard_hits,
        "math_hits": math_hits,
        "has_math_expr": has_math_expr,
        "has_unit_conv": has_unit_conv,
        "question_marks": question_marks,
        "clauses": clauses,
        "multi_part": multi_part,
        "has_image": has_image,
        "has_audio": has_audio,
    }


def estimate_v1(
    query: str,
    has_image: bool = False,
    has_audio: bool = False,
) -> ComplexityProfile:
    """Rule and feature-based Complexity Estimator (V1)."""
    feat = extract_features(query, has_image=has_image, has_audio=has_audio)
    reasons: List[str] = []

    needs_vision = has_image
    needs_audio = has_audio
    modality = "image" if has_image else ("audio" if has_audio else "text")
    if needs_vision:
        reasons.append("Attached image detected -> Vision preprocessing node required")
    if needs_audio:
        reasons.append("Attached audio detected -> Audio preprocessing node required")

    needs_tool = bool(feat["has_math_expr"] or feat["has_unit_conv"] or feat["math_hits"])
    if needs_tool:
        tool_triggers = []
        if feat["has_math_expr"]:
            tool_triggers.append("arithmetic/function expression")
        if feat["has_unit_conv"]:
            tool_triggers.append("unit conversion pattern")
        if feat["math_hits"]:
            tool_triggers.append(f"math keywords ({', '.join(feat['math_hits'][:3])})")
        reasons.append(f"Deterministic tool needed: {' + '.join(tool_triggers)}")

    # Risk score
    risk = 0.08
    if feat["risk_hits"]:
        risk = min(0.98, 0.62 + 0.12 * len(feat["risk_hits"]))
        reasons.append(
            f"High-risk domain keywords detected ({', '.join(feat['risk_hits'][:4])}) -> risk={risk:.2f}"
        )
    else:
        reasons.append(f"No regulated medical/legal/safety triggers detected -> baseline risk={risk:.2f}")

    # Complexity score
    complexity = 0.12
    wc = feat["word_count"]
    if wc <= 10:
        complexity += 0.04
        reasons.append(f"Short query length ({wc} words) favors lightweight fast tier")
    elif wc <= 20:
        complexity += 0.20
        reasons.append(f"Moderate query length ({wc} words)")
    else:
        complexity += min(0.35, 0.22 + (wc - 20) * 0.008)
        reasons.append(f"Long detailed prompt ({wc} words) requires deeper reasoning capacity")

    if feat["hard_hits"]:
        complexity += min(0.32, 0.18 + 0.07 * len(feat["hard_hits"]))
        reasons.append(f"Analytical/comparison cues ({', '.join(feat['hard_hits'][:3])}) increase complexity")

    if feat["multi_part"]:
        complexity += 0.16
        reasons.append(f"Multi-part reasoning structure ({feat['clauses']} clauses) detected")

    if feat["retrieval_hits"]:
        complexity += 0.14
        reasons.append(f"Domain knowledge cues ({', '.join(feat['retrieval_hits'][:3])}) suggest factual RAG")

    if needs_vision or needs_audio:
        complexity += 0.18

    if risk >= 0.70:
        complexity = max(complexity, 0.74)

    complexity = round(max(0.05, min(0.99, complexity)), 3)
    risk = round(max(0.05, min(0.99, risk)), 3)

    # Determine retrieval need
    needs_retrieval = bool(
        feat["retrieval_hits"]
        or risk >= 0.65
        or complexity >= 0.42
        or (feat["hard_hits"] and not (needs_tool and wc < 10))
    )
    # Pure simple math/trivia shouldn't trigger unnecessary RAG
    if needs_tool and wc <= 10 and not feat["retrieval_hits"] and risk < 0.5:
        needs_retrieval = False
        complexity = min(complexity, 0.28)

    if risk >= 0.70:
        tier_hint = "high-risk"
    elif complexity >= 0.65 or (feat["hard_hits"] and wc >= 12):
        tier_hint = "hard"
    elif needs_retrieval or complexity >= 0.35:
        tier_hint = "moderate"
    else:
        tier_hint = "easy"

    return ComplexityProfile(
        complexity=complexity,
        risk=risk,
        needs_retrieval=needs_retrieval,
        needs_tool=needs_tool,
        needs_vision=needs_vision,
        needs_audio=needs_audio,
        modality=modality,  # type: ignore[arg-type]
        tier_hint=tier_hint,  # type: ignore[arg-type]
        estimator_used="v1_rules",
        reasons=reasons,
        features=feat,
    )
