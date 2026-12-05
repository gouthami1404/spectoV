"""Common interface and execution context for all NeuroRoute computational nodes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional


@dataclass
class NodeContext:
    query: str
    mode: Literal["mock", "real"] = "mock"
    provider: Literal["gemini", "groq"] = "gemini"
    max_tokens: int = 512
    timeout_ms: int = 15000
    retrieved_passages: List[Dict[str, Any]] = field(default_factory=list)
    tool_outputs: List[Dict[str, Any]] = field(default_factory=list)
    media_summary: str = ""
    image_bytes: Optional[bytes] = None
    image_mime: Optional[str] = None
    audio_bytes: Optional[bytes] = None
    audio_mime: Optional[str] = None
    media_filename: Optional[str] = None
    candidate_answer: str = ""
    simulate_delay: bool = True
    attempt: int = 1
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class NodeResult:
    node_name: str
    node_type: str
    status: Literal["completed", "failed", "skipped"]
    latency_ms: float
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    output_text: str = ""
    output_snippet: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseNode(ABC):
    """Swappable node interface behind all model, retrieval, tool, and multimodal nodes."""

    name: str
    node_type: str

    @abstractmethod
    async def execute(self, ctx: NodeContext) -> NodeResult:
        """Execute this node on the shared NodeContext and return structured metrics."""
        raise NotImplementedError
