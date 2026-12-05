"""Central configuration, node pricing, budgets, and runtime settings for NeuroRoute."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = Path(__file__).resolve().parent
DATA_DIR = BACKEND_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Load .env from project root if present
load_dotenv(ROOT_DIR / ".env")
load_dotenv(BACKEND_DIR / ".env")


class NodePricing(BaseModel):
    """Cost per 1K tokens and default compute budget for a node tier."""

    input_per_1k_usd: float
    output_per_1k_usd: float
    fixed_call_usd: float = 0.0
    default_max_tokens: int = 512
    default_timeout_ms: int = 15000
    simulated_latency_range_ms: tuple[int, int] = (100, 200)


# Price per 1K tokens for every node (USD)
NODE_PRICING: Dict[str, NodePricing] = {
    "small": NodePricing(
        input_per_1k_usd=0.00010,
        output_per_1k_usd=0.00040,
        default_max_tokens=384,
        default_timeout_ms=8000,
        simulated_latency_range_ms=(105, 195),
    ),
    "medium": NodePricing(
        input_per_1k_usd=0.00030,
        output_per_1k_usd=0.00250,
        default_max_tokens=768,
        default_timeout_ms=15000,
        simulated_latency_range_ms=(410, 680),
    ),
    "large": NodePricing(
        input_per_1k_usd=0.00125,
        output_per_1k_usd=0.01000,
        default_max_tokens=1536,
        default_timeout_ms=30000,
        simulated_latency_range_ms=(1100, 1850),
    ),
    "verifier": NodePricing(
        input_per_1k_usd=0.00030,
        output_per_1k_usd=0.00250,
        default_max_tokens=420,
        default_timeout_ms=12000,
        simulated_latency_range_ms=(320, 560),
    ),
    "correction": NodePricing(
        input_per_1k_usd=0.00125,
        output_per_1k_usd=0.01000,
        default_max_tokens=1536,
        default_timeout_ms=25000,
        simulated_latency_range_ms=(480, 920),
    ),
    "retrieval": NodePricing(
        input_per_1k_usd=0.00002,
        output_per_1k_usd=0.0,
        fixed_call_usd=0.000005,
        default_max_tokens=0,
        default_timeout_ms=3000,
        simulated_latency_range_ms=(25, 65),
    ),
    "tool": NodePricing(
        input_per_1k_usd=0.0,
        output_per_1k_usd=0.0,
        fixed_call_usd=0.000002,
        default_max_tokens=0,
        default_timeout_ms=2000,
        simulated_latency_range_ms=(6, 22),
    ),
    "vision": NodePricing(
        input_per_1k_usd=0.00030,
        output_per_1k_usd=0.00120,
        default_max_tokens=384,
        default_timeout_ms=15000,
        simulated_latency_range_ms=(260, 480),
    ),
    "audio": NodePricing(
        input_per_1k_usd=0.00030,
        output_per_1k_usd=0.00120,
        default_max_tokens=384,
        default_timeout_ms=15000,
        simulated_latency_range_ms=(280, 520),
    ),
}


DEFAULT_CONFIDENCE_WEIGHTS: Dict[str, float] = {
    "self_consistency": 0.25,
    "logprob_proxy": 0.15,
    "verifier_agreement": 0.30,
    "retrieval_similarity": 0.15,
    "output_validity": 0.15,
}


class RuntimeSettings(BaseModel):
    """Mutable runtime settings controlled via Settings drawer or per-request config."""

    mode: Literal["auto", "mock", "real"] = Field(
        default_factory=lambda: os.getenv("NEUROROUTE_MODE", "auto").lower()  # type: ignore[arg-type]
    )
    provider: Literal["gemini", "groq"] = Field(
        default_factory=lambda: os.getenv("NEUROROUTE_PROVIDER", "gemini").lower()  # type: ignore[arg-type]
    )
    estimator_version: Literal["ml_ensemble"] = "ml_ensemble"
    confidence_threshold: float = 0.75
    doc_relevance_threshold: float = 0.25
    max_total_latency_ms: int = 20000
    max_total_cost_usd: float = 0.08
    max_escalation_rounds: int = 2
    confidence_weights: Dict[str, float] = Field(default_factory=lambda: dict(DEFAULT_CONFIDENCE_WEIGHTS))


def get_api_keys() -> Dict[str, bool]:
    """Return availability booleans for configured API keys without exposing secrets."""
    return {
        "gemini": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        "groq": bool(os.getenv("GROQ_API_KEY", "").strip()),
    }


def resolve_execution_mode(requested_mode: str = "auto", provider: str = "gemini") -> Literal["mock", "real"]:
    """Determine whether execution runs in real API mode or mock mode."""
    keys = get_api_keys()
    has_key = keys.get(provider, False) or keys.get("gemini", False) or keys.get("groq", False)
    if requested_mode == "mock":
        return "mock"
    if requested_mode == "real":
        if not has_key:
            raise RuntimeError(f"Real mode requested for '{provider}' but no API key is configured in .env.")
        return "real"
    return "real" if has_key else "mock"


def get_model_names() -> Dict[str, Dict[str, str]]:
    """Return configured model identifiers per provider and tier."""
    return {
        "gemini": {
            "small": os.getenv("GEMINI_SMALL_MODEL", "gemini-3.5-flash-lite"),
            "medium": os.getenv("GEMINI_MEDIUM_MODEL", "gemini-2.5-flash"),
            "large": os.getenv("GEMINI_LARGE_MODEL", "gemini-2.5-flash"),
            "verifier": os.getenv("GEMINI_VERIFIER_MODEL", "gemini-3.5-flash-lite"),
            "multimodal": os.getenv("GEMINI_MULTIMODAL_MODEL", "gemini-2.5-flash"),
        },
        "groq": {
            "small": os.getenv("GROQ_SMALL_MODEL", "llama-3.1-8b-instant"),
            "medium": os.getenv("GROQ_MEDIUM_MODEL", "llama-3.3-70b-versatile"),
            "large": os.getenv("GROQ_LARGE_MODEL", "llama-3.3-70b-versatile"),
            "verifier": os.getenv("GROQ_VERIFIER_MODEL", "llama-3.1-8b-instant"),
        },
    }


def get_model_display_name(model_id: str, tier: str | None = None) -> str:
    """Return a clean human-readable display name for an executed model ID."""
    known = {
        "gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite",
        "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite",
        "gemini-2.5-flash": "Gemini 2.5 Flash",
        "gemini-3.5-flash": "Gemini 3.5 Flash",
        "gemini-3.6-flash": "Gemini 3.6 Flash",
        "gemini-3.7-flash": "Gemini 3.7 Flash",
        "gemini-3.8-flash": "Gemini 3.8 Flash",
        "gemini-4-hydrogen": "Gemini 4 Hydrogen",
        "gemini-4-argon": "Gemini 4 Argon",
        "llama-3.1-8b-instant": "Llama 3.1 8B Instant",
        "llama-3.3-70b-versatile": "Llama 3.3 70B Versatile",
    }
    clean_id = model_id.replace("models/", "")
    base = known.get(clean_id)
    if not base:
        if clean_id.startswith("mock-"):
            return f"Simulated {clean_id.removeprefix('mock-').title()} Model"
        base = clean_id.replace("-", " ").title()
    if tier == "large" and "2.5-flash" in clean_id:
        return f"{base} (Deep Thinking)"
    if tier == "medium" and "2.5-flash" in clean_id:
        return f"{base} (Balanced)"
    return base


def compute_node_cost(node_type: str, tokens_in: int, tokens_out: int) -> float:
    """Compute USD cost for a node from token counts using NODE_PRICING."""
    pricing = NODE_PRICING.get(node_type)
    if not pricing:
        return 0.0
    cost = (
        (max(0, tokens_in) / 1000.0) * pricing.input_per_1k_usd
        + (max(0, tokens_out) / 1000.0) * pricing.output_per_1k_usd
        + pricing.fixed_call_usd
    )
    return round(cost, 8)


def get_pricing_table() -> Dict[str, Dict[str, Any]]:
    """Serialize NODE_PRICING for API responses and UI tooltips."""
    return {k: v.model_dump() for k, v in NODE_PRICING.items()}
