"""Small, Medium, Large, Verifier, Vision, and Audio node implementations."""

from __future__ import annotations

import asyncio
import io
import os
import time

from backend.config import compute_node_cost, get_api_keys, get_model_names
from backend.nodes.base import BaseNode, NodeContext, NodeResult
from backend.nodes.llm_providers import (
    call_correction_llm,
    call_llm_tier,
    call_verifier_llm,
    call_with_timeout_and_retries,
)


class _LLMModelNode(BaseNode):
    tier: str = "small"

    async def execute(self, ctx: NodeContext) -> NodeResult:
        res = await call_llm_tier(
            tier=self.tier,
            query=ctx.query,
            passages=ctx.retrieved_passages,
            tool_outputs=ctx.tool_outputs,
            mode=ctx.mode,
            provider=ctx.provider,
            max_tokens=ctx.max_tokens,
            media_summary=ctx.media_summary,
            image_bytes=ctx.image_bytes,
            image_mime=ctx.image_mime,
            audio_bytes=ctx.audio_bytes,
            audio_mime=ctx.audio_mime,
            simulate_delay=ctx.simulate_delay,
            rag_decision=ctx.extra.get("rag_decision"),
            risk_score=float(ctx.extra.get("risk_score", 0.0)),
        )
        err = res.get("error")
        ctx.candidate_answer = res["answer"]
        return NodeResult(
            node_name=self.name,
            node_type=self.node_type,
            status="failed" if err else "completed",
            latency_ms=res["latency_ms"],
            tokens_in=res["tokens_in"],
            tokens_out=res["tokens_out"],
            cost_usd=res["cost_usd"],
            output_text=res["answer"],
            output_snippet=res["answer"][:200],
            metadata={
                "model_name": res["model_name"],
                "configured_model_id": res.get("configured_model_id", res["model_name"]),
                "confirmed_api_model_id": res.get("confirmed_api_model_id"),
                "actual_model_version": res.get("actual_model_version"),
                "provider": res["provider"],
                "finish_reason": res.get("finish_reason", "STOP"),
                "logprob_available": res["logprob_available"],
                "logprob_score": res["logprob_score"],
                "avg_logprobs": res.get("avg_logprobs"),
                "injected_chunk_ids": res.get("injected_chunk_ids", []),
                "document_context_included": bool(res.get("document_context_included", False)),
                "retry_attempts": int(res.get("retry_attempts", 0)),
                "http_status": res.get("http_status"),
                "error_type": res.get("error_type"),
                "error": err,
            },
        )


class SmallModelNode(_LLMModelNode):
    name = "Small Model"
    node_type = "small"
    tier = "small"


class MediumModelNode(_LLMModelNode):
    name = "Medium Model"
    node_type = "medium"
    tier = "medium"


class LargeModelNode(_LLMModelNode):
    name = "Large Model"
    node_type = "large"
    tier = "large"


class VerifierModelNode(BaseNode):
    name = "Verifier Model"
    node_type = "verifier"

    async def execute(self, ctx: NodeContext) -> NodeResult:
        res = await call_verifier_llm(
            query=ctx.query,
            candidate_answer=ctx.candidate_answer,
            passages=ctx.retrieved_passages,
            tool_outputs=ctx.tool_outputs,
            mode=ctx.mode,
            provider=ctx.provider,
            simulate_delay=ctx.simulate_delay,
            rag_decision=ctx.extra.get("rag_decision"),
            risk_score=float(ctx.extra.get("risk_score", 0.0)),
        )
        err = res.get("error")
        return NodeResult(
            node_name=self.name,
            node_type=self.node_type,
            status="failed" if err else "completed",
            latency_ms=res["latency_ms"],
            tokens_in=res["tokens_in"],
            tokens_out=res["tokens_out"],
            cost_usd=res["cost_usd"],
            output_text=res["verdict"],
            output_snippet=res["verdict"][:200],
            metadata={
                "agreement_score": res["agreement_score"],
                "verdict_status": res.get("verdict_status", "PASS" if not res.get("corrections_required") else "NEEDS_CORRECTION"),
                "contradictions": res.get("contradictions", []),
                "factual_issues": res.get("factual_issues", []),
                "unsupported_claims": res.get("unsupported_claims", []),
                "missing_qualifications": res.get("missing_qualifications", []),
                "safety_flags": res.get("safety_flags", []),
                "grounding_status": res.get("grounding_status", "not_required"),
                "corrections_required": bool(res.get("corrections_required", False)),
                "correction_instructions": res.get("correction_instructions", ""),
                "model_name": res["model_name"],
                "configured_model_id": res.get("configured_model_id", res["model_name"]),
                "confirmed_api_model_id": res.get("confirmed_api_model_id"),
                "actual_model_version": res.get("actual_model_version"),
                "provider": res.get("provider", ctx.provider),
                "retry_attempts": int(res.get("retry_attempts", 0)),
                "http_status": res.get("http_status"),
                "error_type": res.get("error_type"),
                "error": err,
            },
        )


class CorrectionModelNode(BaseNode):
    name = "Answer Correction"
    node_type = "correction"

    async def execute(self, ctx: NodeContext) -> NodeResult:
        verifier_meta = ctx.extra.get("verifier_meta") or {}
        res = await call_correction_llm(
            query=ctx.query,
            candidate_answer=ctx.candidate_answer,
            verifier_meta=verifier_meta,
            passages=ctx.retrieved_passages,
            tool_outputs=ctx.tool_outputs,
            mode=ctx.mode,
            provider=ctx.provider,
            simulate_delay=ctx.simulate_delay,
            rag_decision=ctx.extra.get("rag_decision"),
        )
        err = res.get("error")
        if not err and res.get("answer"):
            ctx.candidate_answer = res["answer"]
        return NodeResult(
            node_name=self.name,
            node_type=self.node_type,
            status="failed" if err else "completed",
            latency_ms=res["latency_ms"],
            tokens_in=res["tokens_in"],
            tokens_out=res["tokens_out"],
            cost_usd=res["cost_usd"],
            output_text=res["answer"],
            output_snippet=res["answer"][:200],
            metadata={
                "model_name": res["model_name"],
                "configured_model_id": res.get("configured_model_id", res["model_name"]),
                "confirmed_api_model_id": res.get("confirmed_api_model_id"),
                "actual_model_version": res.get("actual_model_version"),
                "provider": res.get("provider", ctx.provider),
                "resolved_findings": res.get("resolved_findings", ""),
                "error": err,
            },
        )


class VisionPreprocessNode(BaseNode):
    name = "Vision Preprocessor"
    node_type = "vision"

    async def execute(self, ctx: NodeContext) -> NodeResult:
        t0 = time.perf_counter()
        dims = "unknown resolution"
        if ctx.image_bytes:
            try:
                from PIL import Image

                im = Image.open(io.BytesIO(ctx.image_bytes))
                dims = f"{im.width}x{im.height} {im.format or 'IMG'}"
            except Exception:
                dims = f"{len(ctx.image_bytes)} bytes"

        keys = get_api_keys()
        if ctx.mode == "real" and keys.get("gemini") and ctx.image_bytes:
            model_id = get_model_names()["gemini"]["multimodal"]
            try:
                from google import genai
                from google.genai import types

                client = genai.Client(
                    api_key=os.getenv("GEMINI_API_KEY"),
                    http_options=types.HttpOptions(timeout=15000),
                )
                resp = await call_with_timeout_and_retries(
                    lambda: client.models.generate_content(
                        model=model_id,
                        contents=[
                            (
                                "Carefully inspect this image/screenshot. "
                                "1) Transcribe all visible text, numbers, labels, and table entries accurately. "
                                "2) Explain any charts, diagrams, axes, or visual details concisely."
                            ),
                            types.Part.from_bytes(
                                data=ctx.image_bytes,
                                mime_type=ctx.image_mime or "image/png",
                            ),
                        ],
                    ),
                    provider="gemini",
                    model_id=model_id,
                    timeout_s=15.0,
                    max_retries=2,
                )
                summary = (resp.text or "").strip()
                # Also combine local RapidOCR text for exact character fidelity
                try:
                    from backend.nodes.document_processor import run_local_ocr_on_image_bytes

                    ocr_txt = run_local_ocr_on_image_bytes(ctx.image_bytes)
                    if ocr_txt:
                        summary = f"{summary}\n\n[OCR Text]\n{ocr_txt}"
                except Exception:
                    pass
                usage = getattr(resp, "usage_metadata", None)
                tok_in = int(getattr(usage, "prompt_token_count", 0) or 258)
                tok_out = int(getattr(usage, "candidates_token_count", 0) or 64)
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                ctx.media_summary = f"Image ({dims}): {summary}"
                raw_ver = getattr(resp, "model_version", None)
                confirmed_ver = str(raw_ver).strip() if raw_ver else None
                return NodeResult(
                    node_name=self.name,
                    node_type=self.node_type,
                    status="completed",
                    latency_ms=latency_ms,
                    tokens_in=tok_in,
                    tokens_out=tok_out,
                    cost_usd=compute_node_cost("vision", tok_in, tok_out),
                    output_text=ctx.media_summary,
                    output_snippet=ctx.media_summary[:180],
                    metadata={
                        "dimensions": dims,
                        "model_name": model_id,
                        "configured_model_id": model_id,
                        "confirmed_api_model_id": confirmed_ver,
                        "provider": "gemini",
                    },
                )
            except Exception as exc:
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                err_msg = f"[API Error] {exc}"
                return NodeResult(
                    node_name=self.name,
                    node_type=self.node_type,
                    status="failed",
                    latency_ms=latency_ms,
                    tokens_in=0,
                    tokens_out=0,
                    cost_usd=0.0,
                    output_text=err_msg,
                    output_snippet=err_msg[:180],
                    metadata={"dimensions": dims, "model_name": model_id, "error": str(exc)},
                )

        if ctx.simulate_delay:
            await asyncio.sleep(0.28)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        fname = ctx.media_filename or "uploaded_image"
        summary = f"Extracted visual features from {fname} ({dims}; mime={ctx.image_mime or 'image/png'})"
        ctx.media_summary = summary
        tok_in, tok_out = 258, 48
        return NodeResult(
            node_name=self.name,
            node_type=self.node_type,
            status="completed",
            latency_ms=latency_ms,
            tokens_in=tok_in,
            tokens_out=tok_out,
            cost_usd=compute_node_cost("vision", tok_in, tok_out),
            output_text=summary,
            output_snippet=summary[:180],
            metadata={"dimensions": dims, "mode": "mock"},
        )


class AudioPreprocessNode(BaseNode):
    name = "Audio Preprocessor"
    node_type = "audio"

    async def execute(self, ctx: NodeContext) -> NodeResult:
        t0 = time.perf_counter()
        size_kb = round(len(ctx.audio_bytes) / 1024.0, 1) if ctx.audio_bytes else 0.0
        keys = get_api_keys()

        if ctx.mode == "real" and keys.get("gemini") and ctx.audio_bytes:
            model_id = get_model_names()["gemini"]["multimodal"]
            try:
                from google import genai
                from google.genai import types

                client = genai.Client(
                    api_key=os.getenv("GEMINI_API_KEY"),
                    http_options=types.HttpOptions(timeout=15000),
                )
                resp = await call_with_timeout_and_retries(
                    lambda: client.models.generate_content(
                        model=model_id,
                        contents=[
                            "Transcribe and summarize the spoken content or key acoustic cues in this audio clip.",
                            types.Part.from_bytes(
                                data=ctx.audio_bytes,
                                mime_type=ctx.audio_mime or "audio/wav",
                            ),
                        ],
                    ),
                    provider="gemini",
                    model_id=model_id,
                    timeout_s=15.0,
                    max_retries=2,
                )
                summary = (resp.text or "").strip()
                usage = getattr(resp, "usage_metadata", None)
                tok_in = int(getattr(usage, "prompt_token_count", 0) or 320)
                tok_out = int(getattr(usage, "candidates_token_count", 0) or 72)
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                ctx.media_summary = f"Audio ({size_kb} KB): {summary}"
                raw_ver = getattr(resp, "model_version", None)
                confirmed_ver = str(raw_ver).strip() if raw_ver else None
                return NodeResult(
                    node_name=self.name,
                    node_type=self.node_type,
                    status="completed",
                    latency_ms=latency_ms,
                    tokens_in=tok_in,
                    tokens_out=tok_out,
                    cost_usd=compute_node_cost("audio", tok_in, tok_out),
                    output_text=ctx.media_summary,
                    output_snippet=ctx.media_summary[:180],
                    metadata={
                        "size_kb": size_kb,
                        "model_name": model_id,
                        "configured_model_id": model_id,
                        "confirmed_api_model_id": confirmed_ver,
                        "provider": "gemini",
                    },
                )
            except Exception as exc:
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                err_msg = f"[API Error] {exc}"
                return NodeResult(
                    node_name=self.name,
                    node_type=self.node_type,
                    status="failed",
                    latency_ms=latency_ms,
                    tokens_in=0,
                    tokens_out=0,
                    cost_usd=0.0,
                    output_text=err_msg,
                    output_snippet=err_msg[:180],
                    metadata={"size_kb": size_kb, "model_name": model_id, "error": str(exc)},
                )

        if ctx.simulate_delay:
            await asyncio.sleep(0.30)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        fname = ctx.media_filename or "uploaded_audio"
        summary = f"Transcribed audio stream {fname} ({size_kb} KB; mime={ctx.audio_mime or 'audio/wav'})"
        ctx.media_summary = summary
        tok_in, tok_out = 300, 56
        return NodeResult(
            node_name=self.name,
            node_type=self.node_type,
            status="completed",
            latency_ms=latency_ms,
            tokens_in=tok_in,
            tokens_out=tok_out,
            cost_usd=compute_node_cost("audio", tok_in, tok_out),
            output_text=summary,
            output_snippet=summary[:180],
            metadata={"size_kb": size_kb, "mode": "mock"},
        )
