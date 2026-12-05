"""FastAPI entrypoint for NeuroRoute: Self-Optimizing AI Inference Architecture."""

from __future__ import annotations

import asyncio
import base64
import json
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from backend.benchmark.runner import run_benchmark_suite
from backend.decomposition.engine import (
    cancel_decomposition,
    get_decomposition_status,
    run_decomposition_execution,
)
from backend.decomposition.planner import create_decomposition_plan
from backend.decomposition.schemas import (
    DecomposeExecuteRequest,
    DecomposePlanRequest,
    DecompositionExecutionRecord,
    DecompositionPlan,
)
from backend.decomposition.storage import (
    get_decomposition_run,
    init_decomposition_db,
    list_decomposition_runs,
)
from backend.config import (
    RuntimeSettings,
    get_api_keys,
    get_model_names,
    get_pricing_table,
    resolve_execution_mode,
)
from backend.data.seed_data import seed_all
from backend.embeddings import get_embedder
from backend.estimator.ml_estimator import get_ml_estimator
from backend.executor.runner import run_baseline, run_neuroroute
from backend.nodes.document_processor import process_and_index_upload
from backend.nodes.rag_controller import get_rag_controller
from backend.nodes.retrieval import get_vector_store
from backend.schemas import (
    BaselineRequest,
    BaselineResponse,
    BenchmarkRequest,
    FeedbackRequest,
    RouteRequest,
    RouteResponse,
    UploadedDocumentInfo,
)
from backend.storage.db import (
    delete_session_documents,
    delete_uploaded_document,
    get_tier_telemetry_stats,
    init_db,
    list_benchmarks,
    list_runs,
    list_uploaded_documents,
    save_feedback,
)

RUNTIME_SETTINGS = RuntimeSettings()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    seed_all(force=False)
    init_db()
    init_decomposition_db()
    store = get_vector_store()
    store.ensure_loaded()
    get_rag_controller(store)._ensure_prototypes()
    get_ml_estimator().ensure_trained()
    yield


app = FastAPI(
    title="NeuroRoute: Self-Optimizing AI Inference Architecture",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> Dict[str, Any]:
    keys = get_api_keys()
    try:
        active_mode = resolve_execution_mode(RUNTIME_SETTINGS.mode, RUNTIME_SETTINGS.provider)
    except RuntimeError:
        active_mode = "mock"
    est = get_ml_estimator()
    est.ensure_trained()
    return {
        "status": "ok",
        "active_mode": active_mode,
        "api_keys_available": keys,
        "models": get_model_names(),
        "pricing": get_pricing_table(),
        "settings": RUNTIME_SETTINGS.model_dump(),
        "embedding_backend": get_embedder().backend_name,
        "ml_eval_metrics": est.eval_metrics,
        "tier_telemetry": get_tier_telemetry_stats(),
    }


@app.get("/api/settings")
def get_settings() -> Dict[str, Any]:
    try:
        active_mode = resolve_execution_mode(RUNTIME_SETTINGS.mode, RUNTIME_SETTINGS.provider)
    except RuntimeError:
        active_mode = "mock"
    return {
        "settings": RUNTIME_SETTINGS.model_dump(),
        "active_mode": active_mode,
        "api_keys_available": get_api_keys(),
    }


@app.post("/api/settings")
def update_settings(payload: RuntimeSettings) -> Dict[str, Any]:
    global RUNTIME_SETTINGS
    RUNTIME_SETTINGS = payload
    try:
        active_mode = resolve_execution_mode(RUNTIME_SETTINGS.mode, RUNTIME_SETTINGS.provider)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "settings": RUNTIME_SETTINGS.model_dump(),
        "active_mode": active_mode,
    }


@app.post("/api/route", response_model=RouteResponse)
async def route_query(req: RouteRequest) -> RouteResponse:
    return await run_neuroroute(req, RUNTIME_SETTINGS, persist=True, simulate_delay=True)


@app.post("/api/upload", response_model=UploadedDocumentInfo)
async def upload_document(
    file: UploadFile = File(...),
    session_id: str = Form("default"),
    mode: Optional[str] = Form(None),
) -> UploadedDocumentInfo:
    """Upload, validate, extract/OCR/transcribe, chunk, and index a PDF, image/screenshot, or audio file."""
    raw = await file.read()
    eff_mode = mode or RUNTIME_SETTINGS.mode
    try:
        record = await process_and_index_upload(
            raw=raw,
            filename=file.filename or "upload",
            content_type=file.content_type,
            session_id=session_id,
            mode=eff_mode,
        )
        return UploadedDocumentInfo(**record)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.get("/api/uploads")
def get_uploads(session_id: Optional[str] = None) -> Dict[str, Any]:
    docs = list_uploaded_documents(session_id=session_id)
    return {"count": len(docs), "documents": docs}


@app.delete("/api/uploads/{doc_id}")
def remove_upload(doc_id: str) -> Dict[str, Any]:
    get_vector_store().remove_document_chunks(doc_id)
    deleted = delete_uploaded_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    return {"status": "deleted", "doc_id": doc_id}


@app.delete("/api/uploads/session/{session_id}")
def clear_session_uploads(session_id: str) -> Dict[str, Any]:
    get_vector_store().clear_session_chunks(session_id)
    deleted_ids = delete_session_documents(session_id)
    return {"status": "cleared", "session_id": session_id, "deleted_doc_ids": deleted_ids}


@app.post("/api/route/upload", response_model=RouteResponse)
async def route_query_multipart(
    query: str = Form(...),
    session_id: str = Form("default"),
    mode: Optional[str] = Form(None),
    confidence_threshold: Optional[float] = Form(None),
    file: Optional[UploadFile] = File(None),
) -> RouteResponse:
    img_b64 = None
    img_mime = None
    aud_b64 = None
    aud_mime = None
    filename = None

    if file is not None:
        raw = await file.read()
        eff_mode = mode or RUNTIME_SETTINGS.mode
        try:
            doc_rec = await process_and_index_upload(
                raw=raw,
                filename=file.filename or "upload",
                content_type=file.content_type,
                session_id=session_id,
                mode=eff_mode,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        filename = doc_rec["filename"]
        b64_str = base64.b64encode(raw).decode("ascii")
        if doc_rec["file_type"] == "image":
            img_b64 = b64_str
            img_mime = doc_rec["mime_type"]
        elif doc_rec["file_type"] == "audio":
            aud_b64 = b64_str
            aud_mime = doc_rec["mime_type"]

    req = RouteRequest(
        query=query,
        session_id=session_id,
        active_doc_id=doc_rec["doc_id"] if file is not None else None,
        use_document_rag=True if file is not None else None,
        mode=mode,  # type: ignore[arg-type]
        confidence_threshold=confidence_threshold,
        image_base64=img_b64,
        image_mime=img_mime,
        audio_base64=aud_b64,
        audio_mime=aud_mime,
        media_filename=filename,
    )
    return await run_neuroroute(req, RUNTIME_SETTINGS, persist=True, simulate_delay=True)


@app.post("/api/route/stream")
async def route_query_stream(req: RouteRequest) -> StreamingResponse:
    """Stream real-time node-by-node execution progress over Server-Sent Events (SSE)."""
    queue: asyncio.Queue[Optional[str]] = asyncio.Queue()

    async def on_event(ev_type: str, payload: Dict[str, Any]) -> None:
        frame = f"event: {ev_type}\ndata: {json.dumps(payload)}\n\n"
        await queue.put(frame)

    async def _worker() -> None:
        try:
            await run_neuroroute(req, RUNTIME_SETTINGS, event_cb=on_event, persist=True, simulate_delay=True)
        except Exception as exc:
            err_frame = (
                f"event: error\ndata: {json.dumps({'execution_id': req.client_execution_id, 'message': str(exc)})}\n\n"
            )
            await queue.put(err_frame)
        finally:
            await queue.put(None)

    asyncio.create_task(_worker())

    async def _event_generator():
        while True:
            item = await queue.get()
            if item is None:
                break
            yield item

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/baseline", response_model=BaselineResponse)
async def baseline_query(req: BaselineRequest) -> BaselineResponse:
    return await run_baseline(req, RUNTIME_SETTINGS, simulate_delay=True)


@app.post("/api/benchmark")
async def benchmark(req: BenchmarkRequest = BenchmarkRequest()) -> Dict[str, Any]:
    try:
        return await run_benchmark_suite(req, RUNTIME_SETTINGS)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Benchmark failed: {exc}") from exc


@app.post("/api/benchmark/stream")
async def benchmark_stream(req: BenchmarkRequest = BenchmarkRequest()) -> StreamingResponse:
    """Stream real-time benchmark progress and per-query results over SSE."""
    queue: asyncio.Queue[Optional[str]] = asyncio.Queue()

    async def on_progress(ev_type: str, payload: Dict[str, Any]) -> None:
        await queue.put(f"event: {ev_type}\ndata: {json.dumps(payload)}\n\n")

    async def _worker() -> None:
        try:
            await run_benchmark_suite(req, RUNTIME_SETTINGS, progress_cb=on_progress, persist=True)
        except Exception as exc:
            err_frame = f"event: error\ndata: {json.dumps({'message': str(exc)})}\n\n"
            await queue.put(err_frame)
        finally:
            await queue.put(None)

    asyncio.create_task(_worker())

    async def _event_generator():
        while True:
            item = await queue.get()
            if item is None:
                break
            yield item

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/benchmarks")
def get_benchmarks(limit: int = 20) -> Dict[str, Any]:
    items = list_benchmarks(limit=limit)
    return {"count": len(items), "benchmarks": items}


@app.get("/api/history")
def history(limit: int = 100) -> Dict[str, Any]:
    runs = list_runs(limit=limit)
    return {
        "count": len(runs),
        "runs": runs,
        "tier_telemetry": get_tier_telemetry_stats(),
    }


@app.post("/api/feedback")
def submit_feedback(payload: FeedbackRequest) -> Dict[str, Any]:
    ok = save_feedback(payload.run_id, payload.rating, payload.note)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Run '{payload.run_id}' not found.")
    return {"status": "saved", "run_id": payload.run_id, "rating": payload.rating}


@app.post("/api/retrain")
def retrain_estimator() -> Dict[str, Any]:
    """
    Controlled retraining pipeline: ONLY incorporates validated execution outcomes
    (successful API runs with verified/passing confidence or explicit user feedback).
    Avoids feedback loops on failed or unverified outputs.
    """
    est = get_ml_estimator()
    est.ensure_trained()
    before_metrics = dict(est.eval_metrics)
    before_test_acc = float(before_metrics.get("held_out_test_accuracy", 0.0))

    runs = list_runs(limit=500)
    validated_samples: List[Dict[str, Any]] = []
    promoted_examples: List[Dict[str, Any]] = []
    rejected_unverified = 0

    for r in runs:
        # Guard: never train on failed API calls or unverified poor-quality outputs
        if not r.get("success", True):
            rejected_unverified += 1
            continue

        conf = float(r.get("confidence", {}).get("overall_score", 0.0))
        esc_count = int(r.get("escalation_count", 0))
        rating = r.get("feedback_rating")
        final_tier = int(r.get("final_tier", 1))
        profile = r.get("profile", {})

        is_validated = (conf >= 0.75) or (rating == 1)
        if not is_validated:
            rejected_unverified += 1
            continue

        if rating == -1:
            # User flagged output insufficient -> promote target label upward
            target_label = "high-risk" if profile.get("risk", 0.0) >= 0.55 else "hard"
        elif esc_count > 0:
            # Escalation succeeded -> query genuinely required higher tier
            target_label = "high-risk" if profile.get("risk", 0.0) >= 0.60 else ("hard" if final_tier >= 3 else "moderate")
        else:
            target_label = {1: "easy", 2: "moderate", 3: "high-risk" if profile.get("risk", 0.0) >= 0.60 else "hard"}[final_tier]

        comp_map = {"easy": 0.14, "moderate": 0.46, "hard": 0.79, "high-risk": 0.90}
        validated_samples.append(
            {
                "id": f"val-{r['run_id']}",
                "query": r["query"],
                "label": target_label,
                "complexity_target": comp_map[target_label],
                "needs_retrieval": bool(profile.get("needs_retrieval", final_tier >= 2)),
                "needs_tool": bool(profile.get("needs_tool", False)),
                "high_risk": target_label == "high-risk",
            }
        )
        if esc_count > 0 or rating is not None:
            promoted_examples.append(
                {
                    "query": r["query"][:90],
                    "previous_hint": profile.get("tier_hint", "easy"),
                    "validated_label": target_label,
                    "escalations": esc_count,
                    "feedback_rating": rating,
                }
            )

    after_metrics = est.train_and_save(extra_samples=validated_samples if validated_samples else None)
    return {
        "status": "retrained",
        "before_test_accuracy_pct": round(before_test_acc * 100.0, 2),
        "after_test_accuracy_pct": round(float(after_metrics["held_out_test_accuracy"]) * 100.0, 2),
        "before_macro_f1": before_metrics.get("held_out_test_macro_f1", 0.0),
        "after_macro_f1": after_metrics["held_out_test_macro_f1"],
        "total_samples": after_metrics["total_samples"],
        "validated_runs_incorporated": len(validated_samples),
        "rejected_unverified_runs": rejected_unverified,
        "promoted_examples": promoted_examples[:10],
        "eval_metrics": after_metrics,
        "embedding_backend": est.embedding_backend,
    }


@app.post("/api/decompose/plan", response_model=DecompositionPlan)
async def decompose_plan(req: DecomposePlanRequest) -> DecompositionPlan:
    """Analyze a query and generate a validated, model-routed decomposition plan without executing."""
    try:
        return await create_decomposition_plan(
            query=req.query,
            settings=RUNTIME_SETTINGS,
            session_id=req.session_id,
            mode_override=req.mode,
            provider_override=req.provider,
            max_tasks=req.max_tasks,
            max_depth=req.max_depth,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/decompose/execute", response_model=DecompositionExecutionRecord)
async def decompose_execute(req: DecomposeExecuteRequest) -> DecompositionExecutionRecord:
    """Execute a multi-route query decomposition DAG and return the aggregated record."""
    return await run_decomposition_execution(req, RUNTIME_SETTINGS, persist=True)


@app.post("/api/decompose/stream")
async def decompose_stream(req: DecomposeExecuteRequest) -> StreamingResponse:
    """Stream real-time Query Decomposition & Multi-Route execution events over SSE."""
    queue: asyncio.Queue[Optional[str]] = asyncio.Queue()

    async def on_event(ev_type: str, payload: Dict[str, Any]) -> None:
        await queue.put(f"event: {ev_type}\ndata: {json.dumps(payload)}\n\n")

    async def _worker() -> None:
        try:
            await run_decomposition_execution(req, RUNTIME_SETTINGS, event_cb=on_event, persist=True)
        except Exception as exc:
            err_frame = f"event: error\ndata: {json.dumps({'execution_id': req.client_execution_id, 'message': str(exc)})}\n\n"
            await queue.put(err_frame)
        finally:
            await queue.put(None)

    asyncio.create_task(_worker())

    async def _event_generator():
        while True:
            item = await queue.get()
            if item is None:
                break
            yield item

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/decompose/status/{execution_id}", response_model=DecompositionExecutionRecord)
def decompose_status(execution_id: str) -> DecompositionExecutionRecord:
    rec = get_decomposition_status(execution_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Decomposition execution '{execution_id}' not found.")
    return rec


@app.get("/api/decompose/result/{execution_id}", response_model=DecompositionExecutionRecord)
def decompose_result(execution_id: str) -> DecompositionExecutionRecord:
    rec = get_decomposition_status(execution_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Decomposition result '{execution_id}' not found.")
    return rec


@app.get("/api/decompose/history")
def decompose_history(limit: int = 50) -> Dict[str, Any]:
    items = list_decomposition_runs(limit=limit)
    return {"count": len(items), "runs": items}


@app.get("/api/decompose/history/{execution_id}", response_model=DecompositionExecutionRecord)
def decompose_history_item(execution_id: str) -> DecompositionExecutionRecord:
    data = get_decomposition_run(execution_id)
    if data is None:
        raise HTTPException(status_code=404, detail=f"Decomposition history item '{execution_id}' not found.")
    return DecompositionExecutionRecord(**data)


@app.post("/api/decompose/cancel/{execution_id}")
def decompose_cancel(execution_id: str) -> Dict[str, Any]:
    cancelled = cancel_decomposition(execution_id)
    return {"execution_id": execution_id, "cancelled": cancelled}
