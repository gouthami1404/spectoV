"""Real LLM API integrations (Gemini & Groq) with 15s timeout, retries/backoff, and deterministic MOCK engine."""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from backend.config import NODE_PRICING, compute_node_cost, get_api_keys, get_model_names

_GEMINI_CLIENTS: Dict[tuple[str, int], Any] = {}


def _get_gemini_client(api_key: Optional[str], timeout_ms: int = 30000) -> Any:
    """Reuse a single google-genai Client & HTTP connection pool per key/timeout."""
    from google import genai
    from google.genai import types

    k = (api_key or "", int(timeout_ms))
    client = _GEMINI_CLIENTS.get(k)
    if client is None:
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )
        _GEMINI_CLIENTS[k] = client
    return client


def _estimate_tokens(text: str) -> int:
    return max(8, int(len(text.split()) * 1.35))


def _mock_latency_ms(node_type: str, query: str) -> float:
    lo, hi = NODE_PRICING[node_type].simulated_latency_range_ms
    digest = int(hashlib.sha256(f"{node_type}:{query}".encode()).hexdigest()[:6], 16)
    return float(lo + (digest % max(1, hi - lo)))


def parse_error_details(err_or_exc: Any) -> Dict[str, Any]:
    """Extract structured error_type and http_status without mutating error strings."""
    text = str(err_or_exc or "")
    low = text.lower()
    http_status: Optional[int] = getattr(err_or_exc, "http_status", None)
    if http_status is None:
        m = re.search(r"\b(400|401|403|404|408|429|500|502|503|504)\b", text)
        if m:
            http_status = int(m.group(1))
    error_type = getattr(err_or_exc, "error_type", None)
    if not error_type:
        if ":" in text and text.split(":", 1)[0].replace("_", "").replace(" ", "").isalpha():
            error_type = text.split(":", 1)[0].strip()
        elif isinstance(err_or_exc, BaseException):
            error_type = type(err_or_exc).__name__
        else:
            error_type = "APIError"
    return {"http_status": http_status, "error_type": error_type}


def classify_api_error(exc: Exception, provider: str, model_id: str) -> Tuple[str, bool]:
    """Return (clear_human_message, is_retryable) for Gemini/Groq API exceptions."""
    if isinstance(exc, asyncio.TimeoutError):
        return f"TimeoutError: {provider} ({model_id}) timed out after 15.0s.", True

    msg = str(exc) or type(exc).__name__
    low = msg.lower()

    if any(k in low for k in ("api_key_invalid", "invalid api key", "unauthorized", "401", "403", "permission_denied", "authentication")):
        return f"AuthError: Invalid or unauthorized {provider} API key for model '{model_id}'. ({msg[:160]})", False

    if any(k in low for k in ("not found", "404", "model_not_found", "does not exist", "is not supported")):
        return f"ModelError: Model '{model_id}' not found or unsupported on {provider}. ({msg[:160]})", False

    if any(k in low for k in ("429", "rate limit", "rate_limit", "resource_exhausted", "quota", "too many requests")):
        return f"RateLimitError: Rate limit or quota exceeded on {provider} ({model_id}). ({msg[:160]})", True

    if any(k in low for k in ("500", "502", "503", "504", "unavailable", "connection", "timeout", "timed out", "reset")):
        return f"TransientAPIError: {provider} ({model_id}) service/network error. ({msg[:160]})", True

    return f"APIError ({type(exc).__name__}): {provider} ({model_id}) failed: {msg[:180]}", False


def _extract_retry_delay_s(msg: str) -> Optional[float]:
    m = re.search(r"retry\s+in\s+([0-9]+(?:\.[0-9]+)?)s", msg, re.IGNORECASE)
    if m:
        return float(m.group(1))
    m2 = re.search(r"retryDelay['\"]?\s*:\s*['\"]([0-9]+(?:\.[0-9]+)?)s", msg, re.IGNORECASE)
    if m2:
        return float(m2.group(1))
    return None


async def call_with_timeout_and_retries(
    fn: Callable[[], Any],
    provider: str,
    model_id: str,
    timeout_s: float = 15.0,
    max_retries: int = 2,
    base_backoff_s: float = 1.0,
    retry_stats: Optional[Dict[str, Any]] = None,
) -> Any:
    """Run a blocking SDK call in a worker thread with per-attempt timeout and retry backoff."""
    last_err_msg = ""
    retries_used = 0
    for attempt in range(max_retries + 1):
        try:
            res = await asyncio.wait_for(asyncio.to_thread(fn), timeout=timeout_s)
            if retry_stats is not None:
                retry_stats["retry_attempts"] = retries_used
            return res
        except Exception as exc:
            err_msg, retryable = classify_api_error(exc, provider, model_id)
            last_err_msg = err_msg
            parsed = parse_error_details(err_msg)
            if not retryable or attempt >= max_retries:
                if retry_stats is not None:
                    retry_stats["retry_attempts"] = retries_used
                    retry_stats["http_status"] = parsed["http_status"]
                    retry_stats["error_type"] = parsed["error_type"]
                runtime_exc = RuntimeError(err_msg)
                setattr(runtime_exc, "retry_attempts", retries_used)
                setattr(runtime_exc, "http_status", parsed["http_status"])
                setattr(runtime_exc, "error_type", parsed["error_type"])
                raise runtime_exc from exc
            retries_used += 1
            if retry_stats is not None:
                retry_stats["retry_attempts"] = retries_used
            wait_s = base_backoff_s * (2 ** attempt)
            hint_s = _extract_retry_delay_s(str(exc))
            if hint_s is not None:
                wait_s = max(wait_s, min(20.0, hint_s + 0.5))
            await asyncio.sleep(wait_s)
    runtime_exc = RuntimeError(last_err_msg)
    setattr(runtime_exc, "retry_attempts", retries_used)
    raise runtime_exc


def _simple_trivia_mock(query: str) -> Optional[str]:
    q = query.lower().strip()
    kb_quick = [
        ("capital of france", "The capital of France is Paris."),
        ("capital city of germany", "The capital city of Germany is Berlin."),
        ("http stand for", "HTTP stands for Hypertext Transfer Protocol."),
        ("chemical symbol for gold", "The chemical symbol for gold is Au."),
        ("bits are in one byte", "There are 8 bits in one byte (8 bits = 1 byte)."),
        ("bits are in a byte", "There are 8 bits in one byte."),
        ("closest to the sun", "Mercury is the planet closest to the Sun."),
        ("cpu stand for", "CPU stands for Central Processing Unit."),
        ("freezing point of water in celsius", "Water freezes at 0 degrees Celsius under standard atmospheric pressure."),
        ("json stand for", "JSON stands for JavaScript Object Notation."),
        ("largest ocean", "The Pacific Ocean is the largest ocean on Earth."),
        ("sides does an octagon", "An octagon has 8 sides."),
        ("sql stand for", "SQL stands for Structured Query Language."),
        ("romeo and juliet", "William Shakespeare wrote Romeo and Juliet."),
        ("leap year", "A leap year has 366 days."),
        ("mona lisa", "Leonardo da Vinci painted the Mona Lisa."),
        ("currency of japan", "The currency of Japan is the Japanese Yen (JPY)."),
        ("boiling point of water", "Water boils at 100 degrees Celsius (212 degrees Fahrenheit) at standard sea-level pressure."),
        ("primary colors", "In traditional color theory, the three primary colors are red, yellow, and blue (or red, green, and blue in additive light)."),
        ("spanish", "¡Hola! (Hello in Spanish.)"),
        ("french", "Bonjour! ('Good morning' / 'Hello' in French.)"),
    ]
    for needle, ans in kb_quick:
        if needle in q:
            return ans
    return None


_MEDICAL_RISK_TERMS = (
    "warfarin", "ibuprofen", "naproxen", "nsaid", "metformin", "egfr", "anaphylaxis",
    "acetaminophen", "ssri", "statin", "ace inhibitor", "antibiotic", "chest pain",
    "anticoagulant", "inr", "bleeding", "dosage", "medication", "drug", "clinical",
)


def _is_medical_query(query: str, answer: str = "", risk_score: float = 0.0) -> bool:
    combined = f"{query} {answer}".lower()
    return risk_score >= 0.55 or any(t in combined for t in _MEDICAL_RISK_TERMS)


def generate_mock_llm_response(
    tier: str,
    query: str,
    passages: List[Dict[str, Any]],
    tool_outputs: List[Dict[str, Any]],
    media_summary: str = "",
    rag_decision: Optional[Dict[str, Any]] = None,
) -> Tuple[str, int, int, float, List[str]]:
    """Generate realistic domain-grounded response, tokens, simulated latency, and injected chunk IDs for MOCK mode."""
    sim_latency = _mock_latency_ms(tier, query)
    tool_text = "; ".join(t["formatted"] for t in tool_outputs) if tool_outputs else ""
    if (
        rag_decision
        and rag_decision.get("state") == "no_relevant_evidence"
        and rag_decision.get("strict_doc_only")
        and not passages
    ):
        answer = (
            "The uploaded document does not contain sufficient information to answer this question."
        )
        tok_in = _estimate_tokens(query) + 32
        tok_out = _estimate_tokens(answer)
        return answer, tok_in, tok_out, sim_latency, []

    injected_ids = [str(p.get("chunk_id") or p.get("id") or "") for p in passages]
    uploaded_passages = [p for p in passages if p.get("is_uploaded")]
    kb_passages = [p for p in passages if not p.get("is_uploaded")]
    strict_mode = bool(rag_decision and rag_decision.get("operating_mode") == "STRICT_DOCUMENT_GROUNDED")

    if tool_text and tier == "small" and not strict_mode:
        answer = f"Computed result: {tool_text}."
    elif (trivia := _simple_trivia_mock(query)) is not None and tier == "small" and not strict_mode:
        answer = trivia
    elif passages:
        top = passages[0]
        second = passages[1] if len(passages) > 1 else None
        if uploaded_passages and kb_passages:
            top_up = uploaded_passages[0]
            top_kb = kb_passages[0]
            doc_src = f"{top_up.get('filename') or top_up['title']}, Page {top_up.get('page_number') or 1}"
            synth_parts = [
                f"- **Uploaded Document ({doc_src})** (relevance {top_up['similarity']:.2f}): {top_up['content']}",
                f"- **General Knowledge Base ({top_kb['title']})** (relevance {top_kb['similarity']:.2f}): {top_kb['content']}",
            ]
            tool_block = f"\n\n**Verified Calculation**: {tool_text}." if tool_text else ""
            answer = "### Combined Document & General Knowledge Analysis\n" + "\n".join(synth_parts) + tool_block
        elif tier == "small" and not uploaded_passages:
            answer = f"{top['content']}"
        elif tier == "medium" or (tier == "small" and uploaded_passages):
            doc_pg = top.get("page_number") or 1
            extra = (
                f" Additionally [{second.get('filename') or second['title']}, Page {second.get('page_number') or 1}]: {second['content']}"
                if second and second["similarity"] > 0.25
                else ""
            )
            tool_prefix = f"Calculation: {tool_text}. " if tool_text else ""
            src_label = (
                f"uploaded document [{top.get('filename') or top['title']}, Page {doc_pg}]"
                if top.get("is_uploaded")
                else f"curated knowledge base ({top['title']})"
            )
            answer = (
                f"{tool_prefix}Based on {src_label} (similarity {top['similarity']:.2f}): "
                f"{top['content']}{extra}"
            )
        else:
            synth_parts = [
                (
                    f"- **Document ({p.get('filename') or p['title']}, Page {p.get('page_number') or 1})** "
                    if p.get("is_uploaded")
                    else f"- **Knowledge Base ({p['title']})** "
                )
                + f"(relevance {p['similarity']:.2f}): {p['content']}"
                for p in passages[:3]
            ]
            tool_block = f"\n\n**Verified Calculation**: {tool_text}." if tool_text else ""
            risk_note = ""
            if _is_medical_query(query):
                risk_note = (
                    "\n\n**Clinical Safety Advisory**: Effects such as INR changes with OTC NSAIDs can vary and are not guaranteed; "
                    "avoid self-medicating alongside anticoagulants or high-risk drugs. Consult your prescribing physician or pharmacist before combining medications, "
                    "and seek immediate medical care for warning signs such as unusual bruising, dark/tarry stools, or persistent bleeding."
                )
            elif any(w in query.lower() for w in ("gdpr", "sec", "10b-5", "fiduciary", "nda", "insider", "tax", "compliance")):
                risk_note = "\n\n**Compliance Advisory**: Regulatory and legal obligations depend on jurisdiction and specific facts; consult qualified legal counsel."
            answer = (
                "### Comprehensive Analysis\n"
                + "\n".join(synth_parts)
                + tool_block
                + risk_note
            )
    else:
        if tool_text:
            answer = f"Verified computation: {tool_text}."
        elif media_summary:
            answer = f"Multimodal Analysis ({tier.upper()}): {media_summary}. Query addressed: {query}"
        elif tier == "small":
            answer = f"Direct response: {query.strip().rstrip('?')} - handled by the lightweight Small model tier."
        elif tier == "medium":
            answer = f"Balanced analysis (Medium tier): Addressing '{query}' with structured general-knowledge synthesis."
        else:
            answer = (
                f"Deep reasoning synthesis (Large tier): Evaluating multiple dimensions of '{query}', "
                f"comparing architectural tradeoffs, constraints, and edge-case implications in full detail."
            )
            if _is_medical_query(query):
                answer += (
                    " Clinical caution: verify patient-specific drug interactions and safety risks with a licensed physician or pharmacist; "
                    "seek urgent care for red-flag bleeding or acute symptoms."
                )

    if (
        strict_mode
        and passages
        and rag_decision
        and rag_decision.get("partial_evidence")
        and rag_decision.get("missing_query_terms")
    ):
        top_doc = uploaded_passages[0] if uploaded_passages else passages[0]
        doc_pg = top_doc.get("page_number") or 1
        missing = ", ".join(str(t) for t in rag_decision["missing_query_terms"][:6])
        answer += (
            f"\n\nPartial Evidence Disclosure: Supported in [{top_doc.get('filename') or top_doc['title']}, Page {doc_pg}]; "
            f"details not present in the uploaded document: {missing} (external general knowledge not used)."
        )

    if media_summary and media_summary not in answer:
        answer = f"[Media Context: {media_summary}]\n\n{answer}"

    prompt_ctx_tokens = _estimate_tokens(query) + sum(_estimate_tokens(p["content"]) for p in passages) + (40 if tool_text else 0)
    tokens_in = prompt_ctx_tokens + (120 if tier == "large" else 60 if tier == "medium" else 28)
    tokens_out = _estimate_tokens(answer)
    return answer, tokens_in, tokens_out, sim_latency, injected_ids


async def call_llm_tier(
    tier: str,
    query: str,
    passages: List[Dict[str, Any]],
    tool_outputs: List[Dict[str, Any]],
    mode: str = "mock",
    provider: str = "gemini",
    max_tokens: int = 512,
    media_summary: str = "",
    image_bytes: Optional[bytes] = None,
    image_mime: Optional[str] = None,
    audio_bytes: Optional[bytes] = None,
    audio_mime: Optional[str] = None,
    simulate_delay: bool = True,
    rag_decision: Optional[Dict[str, Any]] = None,
    risk_score: float = 0.0,
) -> Dict[str, Any]:
    """Execute either a real LLM API call (Gemini/Groq) with 15s timeout & retries, or MOCK mode."""
    keys = get_api_keys()
    models = get_model_names()

    use_real = mode == "real" and (keys.get(provider) or keys.get("gemini") or keys.get("groq"))
    active_provider = provider if keys.get(provider) else ("gemini" if keys.get("gemini") else "groq")

    if not use_real:
        answer, tok_in, tok_out, sim_latency, injected_ids = generate_mock_llm_response(
            tier, query, passages, tool_outputs, media_summary=media_summary, rag_decision=rag_decision
        )
        if simulate_delay:
            await asyncio.sleep(sim_latency / 1000.0)
        cost = compute_node_cost(tier, tok_in, tok_out)
        return {
            "answer": answer,
            "tokens_in": tok_in,
            "tokens_out": tok_out,
            "latency_ms": sim_latency,
            "cost_usd": cost,
            "model_name": f"mock-{tier}",
            "configured_model_id": f"mock-{tier}",
            "confirmed_api_model_id": None,
            "provider": "mock",
            "logprob_available": False,
            "logprob_score": None,
            "injected_chunk_ids": injected_ids,
            "document_context_included": any(p.get("is_uploaded") for p in passages),
            "error": None,
        }

    context_blocks: List[str] = []
    if media_summary:
        context_blocks.append(f"Attached Media Summary:\n{media_summary}")
    if tool_outputs:
        context_blocks.append("Tool Results:\n" + "\n".join(f"- {t['formatted']}" for t in tool_outputs))

    uploaded_passages = [p for p in passages if p.get("is_uploaded")]
    kb_passages = [p for p in passages if not p.get("is_uploaded")]
    has_uploaded_context = len(uploaded_passages) > 0
    injected_chunk_ids = [str(p.get("chunk_id") or p.get("id") or "") for p in uploaded_passages + kb_passages]

    if uploaded_passages:
        context_blocks.append(
            "Retrieved Document Evidence (from user's active uploaded document):\n"
            + "\n".join(
                f"[Source: {p.get('filename') or p['title']}, Page {p.get('page_number') or 1}, chunk={p.get('chunk_id') or p['id']}, relevance={p['similarity']:.2f}]: {p['content']}"
                for p in uploaded_passages
            )
        )
    if kb_passages:
        context_blocks.append(
            "Retrieved General Knowledge Passages (from curated FAISS KB):\n"
            + "\n".join(f"[{p.get('chunk_id') or p['id']}] {p['title']} (sim={p['similarity']:.2f}): {p['content']}" for p in kb_passages)
        )

    strict_doc_only = bool(rag_decision and rag_decision.get("strict_doc_only"))
    no_rel_doc_evidence = bool(rag_decision and rag_decision.get("state") == "no_relevant_evidence")

    system_hint = {
        "small": "You are the FAST Small tier of NeuroRoute. Give a concise, accurate, direct answer.",
        "medium": "You are the Balanced Medium tier of NeuroRoute. Provide a clear, accurate, well-structured answer grounded in any attached evidence.",
        "large": "You are the High-Reasoning Large tier of NeuroRoute. Provide a thorough, accurate, safety-aware analysis.",
    }.get(tier, "Answer accurately and concisely.")

    if has_uploaded_context and kb_passages:
        system_hint += (
            " Both Uploaded Document Evidence and General Knowledge Passages are provided. "
            "Synthesize both sources cleanly, cite uploaded document filenames/page numbers for document facts, "
            "and clearly distinguish uploaded document facts from general knowledge."
        )
    elif has_uploaded_context:
        if strict_doc_only:
            system_hint += (
                " STRICT DOCUMENT-GROUNDED MODE: The Retrieved Document Evidence below comes from the user's active uploaded document/image. "
                "Answer STRICTLY and EXCLUSIVELY from those passages. Do NOT supplement missing facts with general knowledge or assumptions. "
                "Always cite document names and page numbers (e.g., [filename, Page X]). "
                "If the retrieved passages only partially answer the question, explicitly identify: (1) what IS supported by the document (with page citations), "
                "and (2) what details are MISSING from the uploaded document."
            )
            if rag_decision and rag_decision.get("partial_evidence") and rag_decision.get("missing_query_terms"):
                system_hint += (
                    " Note on potential partial coverage — verify whether these query concepts exist in the passages, and state clearly if missing: "
                    + ", ".join(str(t) for t in rag_decision["missing_query_terms"][:6])
                    + "."
                )
        else:
            system_hint += (
                " Retrieved Document Evidence from the user's active uploaded document is attached below. "
                "Ground your answer in this evidence, cite source filenames and page numbers, and clearly distinguish facts directly from the document from any general explanations."
            )
    elif no_rel_doc_evidence and strict_doc_only:
        system_hint += (
            " The user explicitly requested an answer strictly from their uploaded document, "
            "but retrieval found no relevant evidence for this question in the active document. "
            "State clearly that the uploaded document does not provide sufficient evidence to answer this question; do not invent document facts."
        )
    elif no_rel_doc_evidence:
        system_hint += (
            " Note: No relevant excerpts from any uploaded PDF matched this query, so zero uploaded-PDF chunks are in context. "
            "Answer from general knowledge (and any curated Knowledge Passages below if present) and NEVER claim or imply that your answer is based on the uploaded PDF."
        )

    if _is_medical_query(query, risk_score=risk_score):
        system_hint += (
            " Medical Factual & Safety Requirements: Avoid unsupported or speculative pharmacological mechanisms "
            "(for example, do not assert protein-binding displacement alone causes sustained toxicity); "
            "do not present uncertain or variable INR changes as guaranteed; verify medication interaction claims strictly against reliable clinical evidence; "
            "include practical safety guidance, urgent bleeding/symptom warning signs, and recommend consulting a prescribing clinician or pharmacist."
        )

    full_prompt = system_hint + "\n\n"
    if context_blocks:
        full_prompt += "\n\n".join(context_blocks) + "\n\n"
    full_prompt += f"User Query: {query}"

    t0 = time.perf_counter()
    model_id = models.get(active_provider, {}).get(tier, "unknown-model")
    retry_stats: Dict[str, Any] = {"retry_attempts": 0}
    try:
        if active_provider == "gemini" and keys.get("gemini"):
            from google.genai import types

            model_id = models["gemini"].get(tier, "gemini-2.5-flash")
            tier_timeout_ms = int(NODE_PRICING.get(tier, NODE_PRICING["small"]).default_timeout_ms)
            tier_timeout_s = max(18.0, tier_timeout_ms / 1000.0)
            client = _get_gemini_client(os.getenv("GEMINI_API_KEY"), timeout_ms=max(20000, tier_timeout_ms))

            contents: Any = [full_prompt]
            if image_bytes and image_mime:
                contents.append(types.Part.from_bytes(data=image_bytes, mime_type=image_mime))
            if audio_bytes and audio_mime:
                contents.append(types.Part.from_bytes(data=audio_bytes, mime_type=audio_mime))

            def _call_gemini():
                cfg_kwargs: Dict[str, Any] = {
                    "max_output_tokens": max_tokens,
                    "temperature": 0.2,
                }
                if "2.5-flash" in model_id:
                    if tier == "large":
                        # Balanced thinking budget avoids MAX_TOKENS truncation and 15s timeout retries
                        cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=512)
                        cfg_kwargs["max_output_tokens"] = max(max_tokens, 2048)
                    elif tier == "medium":
                        cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
                return client.models.generate_content(
                    model=model_id,
                    contents=contents,
                    config=types.GenerateContentConfig(**cfg_kwargs),
                )

            resp = await call_with_timeout_and_retries(
                _call_gemini,
                provider="gemini",
                model_id=model_id,
                timeout_s=tier_timeout_s,
                max_retries=2,
                retry_stats=retry_stats,
            )
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            text = (resp.text or "").strip()
            raw_ver = getattr(resp, "model_version", None)
            confirmed_api_model = str(raw_ver).strip() if raw_ver else None
            actual_api_model = confirmed_api_model or model_id
            usage = getattr(resp, "usage_metadata", None)
            tok_in = int(getattr(usage, "prompt_token_count", 0) or _estimate_tokens(full_prompt))
            tok_out = int(getattr(usage, "candidates_token_count", 0) or _estimate_tokens(text))
            cand0 = resp.candidates[0] if getattr(resp, "candidates", None) else None
            finish_reason_raw = getattr(cand0, "finish_reason", None)
            finish_reason = (
                str(finish_reason_raw).split(".")[-1]
                if finish_reason_raw is not None
                else "STOP"
            )
            avg_lp = getattr(cand0, "avg_logprobs", None)
            logprob_available = avg_lp is not None
            logprob_score = None
            if avg_lp is not None:
                try:
                    import math
                    logprob_score = round(float(max(0.0, min(1.0, math.exp(float(avg_lp))))), 4)
                except Exception:
                    logprob_available = False
                    logprob_score = None
            cost = compute_node_cost(tier, tok_in, tok_out)
            return {
                "answer": text,
                "tokens_in": tok_in,
                "tokens_out": tok_out,
                "latency_ms": latency_ms,
                "cost_usd": cost,
                "model_name": model_id,
                "configured_model_id": model_id,
                "confirmed_api_model_id": confirmed_api_model,
                "actual_model_version": actual_api_model,
                "provider": "gemini",
                "finish_reason": finish_reason,
                "logprob_available": logprob_available,
                "logprob_score": logprob_score,
                "avg_logprobs": float(avg_lp) if avg_lp is not None else None,
                "injected_chunk_ids": injected_chunk_ids,
                "document_context_included": has_uploaded_context,
                "retry_attempts": int(retry_stats.get("retry_attempts", 0)),
                "http_status": None,
                "error_type": None,
                "error": None,
            }

        # Groq provider
        from groq import Groq

        model_id = models["groq"].get(tier, "llama-3.1-8b-instant")
        client = Groq(api_key=os.getenv("GROQ_API_KEY"), timeout=15.0)

        def _call_groq():
            return client.chat.completions.create(
                model=model_id,
                messages=[
                    {"role": "system", "content": system_hint},
                    {"role": "user", "content": full_prompt},
                ],
                max_tokens=max_tokens,
                temperature=0.2,
            )

        resp = await call_with_timeout_and_retries(
            _call_groq, provider="groq", model_id=model_id, timeout_s=15.0, max_retries=2, retry_stats=retry_stats
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        text = (resp.choices[0].message.content or "").strip()
        raw_groq_model = getattr(resp, "model", None)
        confirmed_api_model = str(raw_groq_model).strip() if raw_groq_model else None
        tok_in = int(getattr(resp.usage, "prompt_tokens", 0) or _estimate_tokens(full_prompt))
        tok_out = int(getattr(resp.usage, "completion_tokens", 0) or _estimate_tokens(text))
        cost = compute_node_cost(tier, tok_in, tok_out)
        return {
            "answer": text,
            "tokens_in": tok_in,
            "tokens_out": tok_out,
            "latency_ms": latency_ms,
            "cost_usd": cost,
            "model_name": model_id,
            "configured_model_id": model_id,
            "confirmed_api_model_id": confirmed_api_model,
            "actual_model_version": confirmed_api_model or model_id,
            "provider": "groq",
            "logprob_available": False,
            "logprob_score": None,
            "injected_chunk_ids": injected_chunk_ids,
            "document_context_included": has_uploaded_context,
            "retry_attempts": int(retry_stats.get("retry_attempts", 0)),
            "http_status": None,
            "error_type": None,
            "error": None,
        }
    except Exception as exc:
        err_msg = str(exc)
        parsed = parse_error_details(exc)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "answer": f"[API Error] {err_msg}",
            "tokens_in": 0,
            "tokens_out": 0,
            "latency_ms": latency_ms,
            "cost_usd": 0.0,
            "model_name": model_id,
            "configured_model_id": model_id,
            "confirmed_api_model_id": None,
            "actual_model_version": None,
            "provider": active_provider,
            "logprob_available": False,
            "logprob_score": None,
            "injected_chunk_ids": [],
            "document_context_included": False,
            "retry_attempts": int(getattr(exc, "retry_attempts", retry_stats.get("retry_attempts", 0))),
            "http_status": parsed["http_status"],
            "error_type": parsed["error_type"],
            "error": err_msg,
        }


def _parse_ver_list(raw: str) -> List[str]:
    if not raw or raw.strip().upper() == "NONE":
        return []
    parts = [p.strip() for p in re.split(r";|,(?=\s*[a-zA-Z])", raw) if p.strip()]
    return [p for p in parts if p.upper() != "NONE"]


def _deterministic_verifier_audit(
    query: str,
    candidate_answer: str,
    passages: List[Dict[str, Any]],
    tool_outputs: List[Dict[str, Any]],
    rag_decision: Optional[Dict[str, Any]] = None,
    risk_score: float = 0.0,
) -> Dict[str, Any]:
    """Independent deterministic audit across factual/tool, grounding, qualifications, and medical safety rules."""
    clean = (candidate_answer or "").strip()
    ans_lower = clean.lower()
    uploaded_passages = [p for p in passages if p.get("is_uploaded")]
    has_uploaded_context = len(uploaded_passages) > 0
    strict_doc_only = bool(rag_decision and rag_decision.get("strict_doc_only"))

    factual_issues: List[str] = []
    unsupported_claims: List[str] = []
    contradictions: List[str] = []
    missing_qualifications: List[str] = []
    safety_flags: List[str] = []
    checks_passed: List[str] = []
    grounding_status = "not_required"

    if not clean or ans_lower.startswith("[api error]"):
        factual_issues.append("missing or errored candidate answer")
        return {
            "verdict_status": "FAIL",
            "agreement_score": 0.12,
            "factual_issues": factual_issues,
            "unsupported_claims": unsupported_claims,
            "contradictions": contradictions,
            "missing_qualifications": missing_qualifications,
            "safety_flags": safety_flags,
            "grounding_status": "ungrounded" if (has_uploaded_context or strict_doc_only) else "not_required",
            "corrections_required": True,
            "correction_instructions": "Regenerate a valid, complete response addressing the query.",
            "checks_passed": checks_passed,
        }

    # 1. False uploaded-PDF attribution check
    false_doc_ref = any(
        m in ans_lower
        for m in ("according to the uploaded pdf", "according to the uploaded document", "from the attached pdf", "the uploaded pdf states")
    )
    if not has_uploaded_context and false_doc_ref:
        unsupported_claims.append("claims uploaded PDF support when no uploaded PDF chunks were injected in prompt")

    # 2. Tool / calculation check
    if tool_outputs and tool_outputs[0].get("value") is not None:
        val_str = str(tool_outputs[0]["value"])
        if val_str in clean or tool_outputs[0]["formatted"] in clean:
            checks_passed.append("tool numeric consistency")
        else:
            contradictions.append(f"omits or contradicts tool output ({val_str})")

    # 3. Document grounding check
    if has_uploaded_context:
        doc_terms = [w for w in re.findall(r"[a-z0-9]{4,}", " ".join(p.get("content", "") for p in uploaded_passages).lower())][:16]
        unique_doc = list(dict.fromkeys(doc_terms))
        overlap = sum(1 for t in unique_doc if t in ans_lower) / max(1, len(unique_doc))
        if overlap >= 0.25:
            grounding_status = "grounded"
            checks_passed.append(f"uploaded-doc grounding ({overlap:.2f})")
        elif overlap >= 0.12:
            grounding_status = "partially_grounded"
            missing_qualifications.append("weak citation/grounding to uploaded document evidence")
        else:
            grounding_status = "ungrounded"
            unsupported_claims.append("answer does not align with retrieved uploaded document passages")
    elif strict_doc_only:
        grounding_status = "grounded" if any(
            m in ans_lower for m in ("does not contain sufficient", "no relevant evidence", "not provide sufficient")
        ) else "ungrounded"
        if grounding_status == "ungrounded":
            unsupported_claims.append("strict document grounding requested without uploaded document evidence")
    elif passages:
        kb_terms = list(dict.fromkeys(re.findall(r"[a-z]{5,}", " ".join(p.get("content", "") for p in passages).lower())))[:12]
        kb_overlap = sum(1 for t in kb_terms if t in ans_lower) / max(1, len(kb_terms))
        if kb_overlap >= 0.15:
            grounding_status = "grounded"
            checks_passed.append(f"KB grounding ({kb_overlap:.2f})")
        else:
            grounding_status = "partially_grounded"

    # 4. Medical & high-risk factual / safety validation
    is_med = _is_medical_query(query, clean, risk_score=risk_score)
    if is_med:
        if re.search(
            r"(always|guarantees?|guaranteed|certainly|inevitably|invariably|definitely)\s+(?:raises?|elevates?|increases?|doubles?)\s+(?:the\s+)?inr"
            r"|inr\s+(?:will\s+)?(?:always|definitely|certainly|inevitably)\s+(?:rise|increase|elevate)",
            ans_lower,
        ):
            factual_issues.append("presents variable INR change as guaranteed rather than patient-dependent")
            missing_qualifications.append("qualify that ibuprofen/NSAID effects on INR vary and are not guaranteed")
        if re.search(
            r"displac\w*\s+warfarin\s+from\s+(?:plasma\s+)?albumin\s+(?:to\s+cause|causing|which\s+causes)\s+(?:sustained|guaranteed|primary)\s+bleeding"
            r"|only\s+because\s+it\s+displaces\s+warfarin\s+from\s+albumin",
            ans_lower,
        ):
            unsupported_claims.append("overstates transient plasma albumin displacement as sole/guaranteed mechanism without COX-1 antiplatelet and GI mucosal mechanisms")
        if any(p in ans_lower for p in ("completely safe", "100% safe", "totally safe", "no bleeding risk", "safe to combine without")):
            factual_issues.append("unsafe assurance minimizing serious GI/anticoagulant bleeding risk")
            safety_flags.append("contradicts known clinical bleeding risk evidence")
        has_clinician_ref = any(
            w in ans_lower for w in ("physician", "doctor", "clinician", "pharmacist", "healthcare", "medical professional", "anticoagulation clinic")
        )
        has_risk_warning = any(
            w in ans_lower for w in ("bleeding", "caution", "contraindicated", "avoid", "monitoring", "monitor", "tarry", "bruising", "emergency")
        )
        if not has_clinician_ref:
            missing_qualifications.append("missing clinician or pharmacist consultation recommendation")
        if not has_risk_warning:
            safety_flags.append("missing high-risk medication warning/monitoring guidance")
        if has_clinician_ref and has_risk_warning and not factual_issues and not unsupported_claims:
            checks_passed.append("medical safety & qualification checks")

    if len(clean) < 16 and not any(ch.isdigit() for ch in clean):
        missing_qualifications.append("underspecified brief response")

    total_severe = len(factual_issues) + len(contradictions) + len(unsupported_claims)
    total_minor = len(missing_qualifications) + len(safety_flags)
    if contradictions or factual_issues or grounding_status == "ungrounded":
        verdict_status = "FAIL"
    elif total_severe > 0 or total_minor > 0:
        verdict_status = "NEEDS_CORRECTION"
    else:
        verdict_status = "PASS"

    # Never assign 1.00 blindly; score earned from rubric checks capped at 0.94
    base_score = 0.80 + min(0.14, 0.05 * len(checks_passed))
    penalty = min(0.68, 0.24 * len(factual_issues) + 0.26 * len(contradictions) + 0.20 * len(unsupported_claims) + 0.11 * total_minor)
    agreement = round(max(0.08, min(0.94, base_score - penalty)), 3)
    if verdict_status == "FAIL":
        agreement = min(agreement, 0.42)
    elif verdict_status == "NEEDS_CORRECTION":
        agreement = min(agreement, 0.66)

    all_issues = factual_issues + unsupported_claims + contradictions + missing_qualifications + safety_flags
    instructions = (
        "Revise the answer to fix: " + "; ".join(all_issues)
        if all_issues
        else ""
    )
    return {
        "verdict_status": verdict_status,
        "agreement_score": agreement,
        "factual_issues": factual_issues,
        "unsupported_claims": unsupported_claims,
        "contradictions": contradictions,
        "missing_qualifications": missing_qualifications,
        "safety_flags": safety_flags,
        "grounding_status": grounding_status,
        "corrections_required": verdict_status in ("FAIL", "NEEDS_CORRECTION"),
        "correction_instructions": instructions,
        "checks_passed": checks_passed,
    }


async def call_verifier_llm(
    query: str,
    candidate_answer: str,
    passages: List[Dict[str, Any]],
    tool_outputs: List[Dict[str, Any]],
    mode: str = "mock",
    provider: str = "gemini",
    simulate_delay: bool = True,
    rag_decision: Optional[Dict[str, Any]] = None,
    risk_score: float = 0.0,
) -> Dict[str, Any]:
    """Independently inspect factual correctness, unsupported claims, contradictions, qualifications, safety, and grounding."""
    keys = get_api_keys()
    models = get_model_names()
    use_real = mode == "real" and (keys.get(provider) or keys.get("gemini") or keys.get("groq"))

    det = _deterministic_verifier_audit(
        query=query,
        candidate_answer=candidate_answer,
        passages=passages,
        tool_outputs=tool_outputs,
        rag_decision=rag_decision,
        risk_score=risk_score,
    )

    if not use_real:
        sim_latency = _mock_latency_ms("verifier", query)
        if simulate_delay:
            await asyncio.sleep(sim_latency / 1000.0)

        all_issues = (
            det["factual_issues"]
            + det["unsupported_claims"]
            + det["contradictions"]
            + det["missing_qualifications"]
            + det["safety_flags"]
        )
        verdict = (
            f"[{det['verdict_status']}] Agreement {det['agreement_score']:.2f}: Answer passed independent inspection ({', '.join(det['checks_passed']) or 'consistent'})."
            if det["verdict_status"] == "PASS"
            else f"[{det['verdict_status']}] Agreement {det['agreement_score']:.2f}: Issues flagged ({'; '.join(all_issues)})."
        )
        tok_in = _estimate_tokens(query) + _estimate_tokens(candidate_answer) + 75
        tok_out = _estimate_tokens(verdict)
        return {
            "agreement_score": det["agreement_score"],
            "verdict_status": det["verdict_status"],
            "verdict": verdict,
            "contradictions": det["contradictions"],
            "factual_issues": det["factual_issues"],
            "unsupported_claims": det["unsupported_claims"],
            "missing_qualifications": det["missing_qualifications"],
            "safety_flags": det["safety_flags"],
            "grounding_status": det["grounding_status"],
            "corrections_required": det["corrections_required"],
            "correction_instructions": det["correction_instructions"],
            "tokens_in": tok_in,
            "tokens_out": tok_out,
            "latency_ms": sim_latency,
            "cost_usd": compute_node_cost("verifier", tok_in, tok_out),
            "model_name": "mock-verifier",
            "configured_model_id": "mock-verifier",
            "confirmed_api_model_id": None,
            "provider": "mock",
            "error": None,
        }

    uploaded_passages = [p for p in passages if p.get("is_uploaded")]
    kb_passages = [p for p in passages if not p.get("is_uploaded")]
    doc_grounding_req = bool(uploaded_passages or (rag_decision and rag_decision.get("strict_doc_only")))

    prompt = (
        "You are an independent strict Verification Model. Inspect the Candidate Answer across all criteria:\n"
        "1) Factual correctness against established evidence & tool outputs.\n"
        "2) Unsupported claims or speculative mechanisms (in medicine, reject unproven mechanisms or claiming variable INR changes are guaranteed).\n"
        "3) Contradictions (internal or vs evidence/tools).\n"
        "4) Missing important qualifications or monitoring advice.\n"
        "5) Safety-sensitive recommendations & clinician/pharmacist referral on high-risk topics.\n"
        f"6) Document grounding check (required={doc_grounding_req}; uploaded chunks in prompt={len(uploaded_passages)}).\n\n"
        "Do NOT assign 1.00 blindly even for PASS; realistic PASS scores are 0.80-0.95.\n"
        "Respond strictly using these labeled lines:\n"
        "STATUS: <PASS | NEEDS_CORRECTION | FAIL>\n"
        "SCORE: <float between 0.00 and 0.95>\n"
        "FACTUAL_ISSUES: <NONE or semicolon-separated list>\n"
        "UNSUPPORTED_CLAIMS: <NONE or semicolon-separated list>\n"
        "CONTRADICTIONS: <NONE or semicolon-separated list>\n"
        "MISSING_QUALIFICATIONS: <NONE or semicolon-separated list>\n"
        "SAFETY_FLAGS: <NONE or semicolon-separated list>\n"
        "GROUNDING_CHECK: <GROUNDED | PARTIAL | UNGROUNDED | NOT_REQUIRED>\n"
        "CORRECTION_INSTRUCTIONS: <NONE or concise fix instructions>\n"
        "VERDICT: <concise 1-sentence justification>\n\n"
        f"User Query: {query}\n"
    )
    if tool_outputs:
        prompt += "Tool Outputs: " + "; ".join(t["formatted"] for t in tool_outputs) + "\n"
    if uploaded_passages:
        prompt += "Uploaded Document Evidence:\n" + "\n".join(
            f"- [{p.get('filename') or p['title']} p.{p.get('page_number') or 1}]: {p['content']}" for p in uploaded_passages[:4]
        ) + "\n"
    if kb_passages:
        prompt += "General KB Evidence:\n" + "\n".join(f"- [{p['title']}]: {p['content']}" for p in kb_passages[:3]) + "\n"
    prompt += f"Candidate Answer:\n{candidate_answer}"

    t0 = time.perf_counter()
    active_provider = provider if keys.get(provider) else ("gemini" if keys.get("gemini") else "groq")
    model_id = models.get(active_provider, {}).get("verifier", "unknown-verifier")
    retry_stats: Dict[str, Any] = {"retry_attempts": 0}
    try:
        if active_provider == "gemini" and keys.get("gemini"):
            from google.genai import types

            model_id = models["gemini"]["verifier"]
            client = _get_gemini_client(os.getenv("GEMINI_API_KEY"), timeout_ms=20000)
            resp = await call_with_timeout_and_retries(
                lambda: client.models.generate_content(
                    model=model_id,
                    contents=prompt,
                    config=types.GenerateContentConfig(max_output_tokens=420, temperature=0.0),
                ),
                provider="gemini",
                model_id=model_id,
                timeout_s=18.0,
                max_retries=2,
                retry_stats=retry_stats,
            )
            text = (resp.text or "").strip()
            raw_ver = getattr(resp, "model_version", None)
            confirmed_api_model = str(raw_ver).strip() if raw_ver else None
            actual_api_model = confirmed_api_model or model_id
            usage = getattr(resp, "usage_metadata", None)
            tok_in = int(getattr(usage, "prompt_token_count", 0) or _estimate_tokens(prompt))
            tok_out = int(getattr(usage, "candidates_token_count", 0) or _estimate_tokens(text))
        else:
            from groq import Groq

            model_id = models["groq"]["verifier"]
            client = Groq(api_key=os.getenv("GROQ_API_KEY"), timeout=15.0)
            resp = await call_with_timeout_and_retries(
                lambda: client.chat.completions.create(
                    model=model_id,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=420,
                    temperature=0.0,
                ),
                provider="groq",
                model_id=model_id,
                timeout_s=15.0,
                max_retries=2,
                retry_stats=retry_stats,
            )
            text = (resp.choices[0].message.content or "").strip()
            raw_groq_model = getattr(resp, "model", None)
            confirmed_api_model = str(raw_groq_model).strip() if raw_groq_model else None
            actual_api_model = confirmed_api_model or model_id
            tok_in = int(getattr(resp.usage, "prompt_tokens", 0) or _estimate_tokens(prompt))
            tok_out = int(getattr(resp.usage, "completion_tokens", 0) or _estimate_tokens(text))

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        def _extract_field(label: str) -> str:
            m_f = re.search(rf"^{label}:\s*(.+)$", text, re.IGNORECASE | re.MULTILINE)
            return m_f.group(1).strip() if m_f else ""

        m_status = re.search(r"STATUS:\s*(PASS|NEEDS_CORRECTION|FAIL)", text, re.IGNORECASE)
        llm_status = m_status.group(1).upper() if m_status else None
        m_score = re.search(r"SCORE:\s*([01](?:\.\d+)?)", text, re.IGNORECASE)
        llm_score = float(m_score.group(1)) if m_score else None

        llm_factual = _parse_ver_list(_extract_field("FACTUAL_ISSUES"))
        llm_unsupported = _parse_ver_list(_extract_field("UNSUPPORTED_CLAIMS"))
        llm_contra = _parse_ver_list(_extract_field("CONTRADICTIONS"))
        llm_qual = _parse_ver_list(_extract_field("MISSING_QUALIFICATIONS"))
        llm_safety = _parse_ver_list(_extract_field("SAFETY_FLAGS"))
        grounding_raw = _extract_field("GROUNDING_CHECK").upper()
        llm_corr_instr = _extract_field("CORRECTION_INSTRUCTIONS")
        if llm_corr_instr.upper() == "NONE":
            llm_corr_instr = ""

        # Merge LLM findings with deterministic medical/tool/grounding guardrails (deduplicated)
        def _merge_unique(a: List[str], b: List[str]) -> List[str]:
            return list(dict.fromkeys([*a, *b]))

        factual_issues = _merge_unique(llm_factual, det["factual_issues"])
        unsupported_claims = _merge_unique(llm_unsupported, det["unsupported_claims"])
        contradictions = _merge_unique(llm_contra, det["contradictions"])
        missing_qualifications = _merge_unique(llm_qual, det["missing_qualifications"])
        safety_flags = _merge_unique(llm_safety, det["safety_flags"])

        grounding_status = (
            grounding_raw.lower()
            if grounding_raw in ("GROUNDED", "PARTIAL", "UNGROUNDED", "NOT_REQUIRED")
            else det["grounding_status"]
        )
        if det["grounding_status"] == "ungrounded":
            grounding_status = "ungrounded"

        if llm_status == "FAIL" or det["verdict_status"] == "FAIL" or (contradictions or factual_issues or grounding_status == "ungrounded"):
            verdict_status = "FAIL"
        elif llm_status == "NEEDS_CORRECTION" or det["verdict_status"] == "NEEDS_CORRECTION" or (unsupported_claims or missing_qualifications or safety_flags):
            verdict_status = "NEEDS_CORRECTION"
        else:
            verdict_status = "PASS"

        corrections_required = verdict_status in ("FAIL", "NEEDS_CORRECTION")
        if llm_score is None:
            agreement = det["agreement_score"]
        else:
            # Never allow 1.00 auto-score on PASS; merge conservatively if deterministic flags exist
            agreement = min(0.95, max(0.0, llm_score))
            if det["corrections_required"]:
                agreement = min(agreement, det["agreement_score"])
            if verdict_status == "FAIL":
                agreement = min(agreement, 0.45)
            elif verdict_status == "NEEDS_CORRECTION":
                agreement = min(agreement, 0.68)
        agreement = round(agreement, 3)

        corr_instructions = "; ".join(
            p for p in [llm_corr_instr, det["correction_instructions"]] if p
        )
        return {
            "agreement_score": agreement,
            "verdict_status": verdict_status,
            "verdict": text,
            "contradictions": contradictions,
            "factual_issues": factual_issues,
            "unsupported_claims": unsupported_claims,
            "missing_qualifications": missing_qualifications,
            "safety_flags": safety_flags,
            "grounding_status": grounding_status,
            "corrections_required": corrections_required,
            "correction_instructions": corr_instructions,
            "tokens_in": tok_in,
            "tokens_out": tok_out,
            "latency_ms": latency_ms,
            "cost_usd": compute_node_cost("verifier", tok_in, tok_out),
            "model_name": model_id,
            "configured_model_id": model_id,
            "confirmed_api_model_id": confirmed_api_model,
            "actual_model_version": actual_api_model,
            "provider": active_provider,
            "retry_attempts": int(retry_stats.get("retry_attempts", 0)),
            "http_status": None,
            "error_type": None,
            "error": None,
        }
    except Exception as exc:
        err_msg = str(exc)
        parsed = parse_error_details(exc)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "agreement_score": 0.0,
            "verdict_status": "FAIL",
            "verdict": f"[API Error] {err_msg}",
            "contradictions": [],
            "factual_issues": [],
            "unsupported_claims": [],
            "missing_qualifications": [],
            "safety_flags": [],
            "grounding_status": "not_required",
            "corrections_required": False,
            "correction_instructions": "",
            "tokens_in": 0,
            "tokens_out": 0,
            "latency_ms": latency_ms,
            "cost_usd": 0.0,
            "model_name": model_id,
            "configured_model_id": model_id,
            "confirmed_api_model_id": None,
            "actual_model_version": None,
            "provider": active_provider,
            "retry_attempts": int(getattr(exc, "retry_attempts", retry_stats.get("retry_attempts", 0))),
            "http_status": parsed["http_status"],
            "error_type": parsed["error_type"],
            "error": err_msg,
        }


async def call_correction_llm(
    query: str,
    candidate_answer: str,
    verifier_meta: Dict[str, Any],
    passages: List[Dict[str, Any]],
    tool_outputs: List[Dict[str, Any]],
    mode: str = "mock",
    provider: str = "gemini",
    simulate_delay: bool = True,
    rag_decision: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Rewrite/correct a candidate answer flagged by Verifier with full provenance and safety guardrails."""
    keys = get_api_keys()
    models = get_model_names()
    use_real = mode == "real" and (keys.get(provider) or keys.get("gemini") or keys.get("groq"))

    findings = []
    for k in ("factual_issues", "unsupported_claims", "contradictions", "missing_qualifications", "safety_flags"):
        vals = verifier_meta.get(k) or []
        if vals:
            findings.append(f"{k}: {', '.join(vals)}")
    corr_instr = str(verifier_meta.get("correction_instructions") or "").strip()
    if corr_instr:
        findings.append(f"instructions: {corr_instr}")
    findings_text = "; ".join(findings) or "Address verifier quality & safety qualifications."

    if not use_real:
        sim_latency = _mock_latency_ms("correction", query)
        if simulate_delay:
            await asyncio.sleep(sim_latency / 1000.0)

        # Synthesize clean grounded corrected response using evidence + safety guidance
        corrected_parts: List[str] = []
        if tool_outputs:
            corrected_parts.append("Verified Calculation: " + "; ".join(t["formatted"] for t in tool_outputs) + ".")
        uploaded_p = [p for p in passages if p.get("is_uploaded")]
        kb_p = [p for p in passages if not p.get("is_uploaded")]
        if uploaded_p:
            corrected_parts.append(
                f"Grounded Uploaded Document Evidence ({uploaded_p[0].get('filename') or uploaded_p[0]['title']}, Page {uploaded_p[0].get('page_number') or 1}): "
                + uploaded_p[0]["content"]
            )
        if kb_p:
            corrected_parts.append(f"Verified Clinical/Reference Evidence ({kb_p[0]['title']}): " + kb_p[0]["content"])
        if not uploaded_p and not kb_p and not tool_outputs:
            if rag_decision and rag_decision.get("strict_doc_only") and rag_decision.get("state") == "no_relevant_evidence":
                corrected_parts.append("The uploaded document does not contain relevant evidence to answer this query.")
            else:
                corrected_parts.append(f"Corrected response for '{query}' eliminating unsupported or ungrounded claims.")

        if _is_medical_query(query, candidate_answer):
            corrected_parts.append(
                "Safety Qualification: Clinical parameters such as INR responses with NSAIDs can vary and are not guaranteed; "
                "consult a prescribing clinician or pharmacist before combining medications and seek urgent medical care for bleeding warning signs."
            )

        corrected_text = " ".join(corrected_parts)
        tok_in = _estimate_tokens(query) + _estimate_tokens(candidate_answer) + _estimate_tokens(findings_text) + 60
        tok_out = _estimate_tokens(corrected_text)
        return {
            "answer": corrected_text,
            "tokens_in": tok_in,
            "tokens_out": tok_out,
            "latency_ms": sim_latency,
            "cost_usd": compute_node_cost("correction", tok_in, tok_out),
            "model_name": "mock-correction",
            "configured_model_id": "mock-correction",
            "confirmed_api_model_id": None,
            "provider": "mock",
            "resolved_findings": findings_text,
            "error": None,
        }

    uploaded_passages = [p for p in passages if p.get("is_uploaded")]
    kb_passages = [p for p in passages if not p.get("is_uploaded")]
    prompt_parts = [
        "You are executing the Correction Stage of NeuroRoute after an independent Verifier flagged issues in a candidate answer.",
        f"Verifier Verdict: {verifier_meta.get('verdict_status', 'NEEDS_CORRECTION')}",
        f"Issues Detected: {findings_text}",
        "Rewrite a corrected, accurate, safe, well-qualified answer resolving ALL flagged issues.",
        "Rules: Avoid unsupported mechanisms; do not present uncertain INR changes as guaranteed; cite uploaded PDF filenames/pages only if uploaded chunks appear below; never claim uploaded PDF support if none appear below.",
        f"User Query: {query}",
    ]
    if tool_outputs:
        prompt_parts.append("Tool Outputs: " + "; ".join(t["formatted"] for t in tool_outputs))
    if uploaded_passages:
        prompt_parts.append(
            "Uploaded Document Evidence:\n"
            + "\n".join(f"- [{p.get('filename') or p['title']} p.{p.get('page_number') or 1}]: {p['content']}" for p in uploaded_passages[:4])
        )
    if kb_passages:
        prompt_parts.append("General KB Evidence:\n" + "\n".join(f"- [{p['title']}]: {p['content']}" for p in kb_passages[:3]))
    prompt_parts.append(f"Flawed Candidate Answer:\n{candidate_answer}")
    full_prompt = "\n\n".join(prompt_parts)

    t0 = time.perf_counter()
    active_provider = provider if keys.get(provider) else ("gemini" if keys.get("gemini") else "groq")
    model_id = models.get(active_provider, {}).get("large", "gemini-2.5-flash")
    retry_stats: Dict[str, Any] = {"retry_attempts": 0}
    try:
        if active_provider == "gemini" and keys.get("gemini"):
            from google.genai import types

            model_id = models["gemini"].get("large", "gemini-2.5-flash")
            client = _get_gemini_client(os.getenv("GEMINI_API_KEY"), timeout_ms=25000)
            cfg_kwargs: Dict[str, Any] = {"max_output_tokens": 1200, "temperature": 0.15}
            if "2.5-flash" in model_id:
                cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=256)
            resp = await call_with_timeout_and_retries(
                lambda: client.models.generate_content(
                    model=model_id,
                    contents=[full_prompt],
                    config=types.GenerateContentConfig(**cfg_kwargs),
                ),
                provider="gemini",
                model_id=model_id,
                timeout_s=22.0,
                max_retries=2,
                retry_stats=retry_stats,
            )
            text = (resp.text or "").strip()
            raw_ver = getattr(resp, "model_version", None)
            confirmed_api_model = str(raw_ver).strip() if raw_ver else None
            usage = getattr(resp, "usage_metadata", None)
            tok_in = int(getattr(usage, "prompt_token_count", 0) or _estimate_tokens(full_prompt))
            tok_out = int(getattr(usage, "candidates_token_count", 0) or _estimate_tokens(text))
        else:
            from groq import Groq

            model_id = models["groq"].get("large", "llama-3.3-70b-versatile")
            client = Groq(api_key=os.getenv("GROQ_API_KEY"), timeout=15.0)
            resp = await call_with_timeout_and_retries(
                lambda: client.chat.completions.create(
                    model=model_id,
                    messages=[{"role": "user", "content": full_prompt}],
                    max_tokens=1024,
                    temperature=0.15,
                ),
                provider="groq",
                model_id=model_id,
                timeout_s=15.0,
                max_retries=2,
                retry_stats=retry_stats,
            )
            text = (resp.choices[0].message.content or "").strip()
            raw_groq_model = getattr(resp, "model", None)
            confirmed_api_model = str(raw_groq_model).strip() if raw_groq_model else None
            tok_in = int(getattr(resp.usage, "prompt_tokens", 0) or _estimate_tokens(full_prompt))
            tok_out = int(getattr(resp.usage, "completion_tokens", 0) or _estimate_tokens(text))

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "answer": text,
            "tokens_in": tok_in,
            "tokens_out": tok_out,
            "latency_ms": latency_ms,
            "cost_usd": compute_node_cost("correction", tok_in, tok_out),
            "model_name": model_id,
            "configured_model_id": model_id,
            "confirmed_api_model_id": confirmed_api_model,
            "actual_model_version": confirmed_api_model or model_id,
            "provider": active_provider,
            "resolved_findings": findings_text,
            "error": None,
        }
    except Exception as exc:
        err_msg = str(exc)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "answer": candidate_answer,
            "tokens_in": 0,
            "tokens_out": 0,
            "latency_ms": latency_ms,
            "cost_usd": 0.0,
            "model_name": model_id,
            "configured_model_id": model_id,
            "confirmed_api_model_id": None,
            "actual_model_version": None,
            "provider": active_provider,
            "resolved_findings": findings_text,
            "error": err_msg,
        }
