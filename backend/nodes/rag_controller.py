"""Central RAG Activation Controller governing conditional PDF/Document RAG vs general-knowledge routing."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from backend.nodes.retrieval import LocalVectorStore
from backend.storage.db import list_uploaded_documents

logger = logging.getLogger("neuroroute.rag")

_OVERVIEW_PROTOTYPES = [
    "summarize the uploaded pdf document and list key findings",
    "what are the main findings and recommendations in this document",
    "extract important figures and statistics from the uploaded file",
    "explain the information shown in the uploaded screenshot image",
    "what audio clip or recording was uploaded",
]

_STRICT_DOC_PROTOTYPES = [
    "answer strictly using only the uploaded document",
    "only use information from the attached pdf file",
]

_STOPWORDS = {
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "does", "did", "with", "from", "into", "about", "this", "that", "these",
    "those", "there", "their", "them", "they", "have", "has", "had", "will",
    "would", "could", "should", "been", "being", "were", "only", "using",
    "explain", "tell", "give", "find", "show", "document", "file", "pdf",
}


def passage_to_chunk_record(p: Dict[str, Any], included_in_prompt: Optional[bool] = None) -> Dict[str, Any]:
    """Convert an internal vector hit dict into a canonical RetrievedChunkRecord dict."""
    is_up = bool(p.get("is_uploaded", False))
    inc = bool(p.get("included_in_prompt", False)) if included_in_prompt is None else bool(included_in_prompt)
    return {
        "source_type": p.get("source_type") or ("uploaded_document" if is_up else "knowledge_base"),
        "doc_id": p.get("doc_id") if is_up else None,
        "chunk_id": str(p.get("chunk_id") or p.get("id") or ""),
        "page_number": p.get("page_number") if is_up else None,
        "similarity_score": round(float(p.get("similarity_score", p.get("similarity", 0.0))), 4),
        "retrieved_text": str(p.get("retrieved_text") or p.get("content") or ""),
        "included_in_prompt": inc,
        "title": str(p.get("title") or ""),
        "filename": p.get("filename") if is_up else None,
        "session_id": p.get("session_id") if is_up else None,
    }


@dataclass
class RAGDecision:
    state: str  # no_document_uploaded | processing_incomplete | document_indexed | document_selected | no_relevant_evidence | document_retrieval_completed
    activate_rag: bool
    rag_mode: str  # "none" | "uploaded_doc" | "kb" | "hybrid"
    reason: str
    operating_mode: str = "GENERAL_ML_ROUTING"  # GENERAL_ML_ROUTING | STRICT_DOCUMENT_GROUNDED | EXTERNAL_FALLBACK
    rag_status: str = "INACTIVE"  # INACTIVE | RELEVANT_EVIDENCE_FOUND | NO_RELEVANT_EVIDENCE | PROCESSING_INCOMPLETE | KB_ACTIVE
    evidence_sufficient: bool = False
    partial_evidence: bool = False
    missing_query_terms: List[str] = field(default_factory=list)
    document_grounded_answer_available: bool = False
    doc_relevance_threshold: float = 0.25
    timing_breakdown: Dict[str, float] = field(default_factory=dict)
    session_id: Optional[str] = None
    uploaded_doc_rag_active: bool = False
    kb_rag_active: bool = False
    relevant_doc_chunks_found: bool = False
    relevant_kb_chunks_found: bool = False
    active_doc_count: int = 0
    active_doc_ids: List[str] = field(default_factory=list)
    active_filenames: List[str] = field(default_factory=list)
    retrieved_doc_ids: List[str] = field(default_factory=list)
    retrieved_chunk_count: int = 0
    prompt_included_count: int = 0
    uploaded_chunk_count: int = 0
    kb_chunk_count: int = 0
    source_pages: List[str] = field(default_factory=list)
    relevance_scores: List[float] = field(default_factory=list)
    max_relevance: float = 0.0
    is_overview_query: bool = False
    strict_doc_only: bool = False
    document_context_included: bool = False
    candidate_passages: List[Dict[str, Any]] = field(default_factory=list)
    chunks: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        chunk_records = self.chunks or [passage_to_chunk_record(p) for p in self.candidate_passages]
        total_cnt = len(chunk_records) if chunk_records else self.retrieved_chunk_count
        up_cnt = sum(1 for c in chunk_records if c.get("source_type") == "uploaded_document") if chunk_records else self.uploaded_chunk_count
        kb_cnt = sum(1 for c in chunk_records if c.get("source_type") == "knowledge_base") if chunk_records else self.kb_chunk_count
        prompt_cnt = sum(1 for c in chunk_records if c.get("included_in_prompt")) if chunk_records else self.prompt_included_count
        return {
            "operating_mode": self.operating_mode,
            "rag_status": self.rag_status,
            "state": self.state,
            "activate_rag": self.activate_rag,
            "rag_mode": self.rag_mode,
            "reason": self.reason,
            "evidence_sufficient": self.evidence_sufficient,
            "partial_evidence": self.partial_evidence,
            "missing_query_terms": self.missing_query_terms,
            "document_grounded_answer_available": self.document_grounded_answer_available,
            "doc_relevance_threshold": self.doc_relevance_threshold,
            "timing_breakdown": self.timing_breakdown,
            "session_id": self.session_id,
            "uploaded_doc_rag_active": self.uploaded_doc_rag_active,
            "kb_rag_active": self.kb_rag_active,
            "relevant_doc_chunks_found": self.relevant_doc_chunks_found,
            "relevant_kb_chunks_found": self.relevant_kb_chunks_found,
            "active_doc_count": self.active_doc_count,
            "active_doc_ids": self.active_doc_ids,
            "active_filenames": self.active_filenames,
            "retrieved_doc_ids": self.retrieved_doc_ids,
            "retrieved_chunk_count": total_cnt,
            "total_retrieved_count": total_cnt,
            "prompt_included_count": prompt_cnt,
            "uploaded_chunk_count": up_cnt,
            "kb_chunk_count": kb_cnt,
            "source_pages": self.source_pages,
            "relevance_scores": self.relevance_scores,
            "max_relevance": self.max_relevance,
            "is_overview_query": self.is_overview_query,
            "strict_doc_only": self.strict_doc_only,
            "document_context_included": self.document_context_included,
            "chunks": chunk_records,
        }


def _meaningful_terms(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]{4,}", text.lower()) if t not in _STOPWORDS}


class RAGActivationController:
    """
    Decides whether Document RAG or KB RAG should execute for a query.
    Enforces strict session + document ownership and semantic relevance gating.
    """

    def __init__(self, store: LocalVectorStore) -> None:
        self.store = store
        self._overview_vecs: Optional[np.ndarray] = None
        self._strict_vecs: Optional[np.ndarray] = None
        self._proto_backend: Optional[str] = None

    def _ensure_prototypes(self) -> None:
        backend = self.store.embedder.backend_name
        if self._overview_vecs is not None and self._proto_backend == backend:
            return
        self._overview_vecs = self.store.embedder.encode(_OVERVIEW_PROTOTYPES)
        self._strict_vecs = self.store.embedder.encode(_STRICT_DOC_PROTOTYPES)
        self._proto_backend = backend

    def _prototype_sims(self, query: str) -> tuple[float, float]:
        self._ensure_prototypes()
        assert self._overview_vecs is not None and self._strict_vecs is not None
        qv = self.store.embedder.encode([query], corpus_hint=self.store._corpus_texts or [query])[0]
        if qv.shape[0] != self._overview_vecs.shape[1]:
            return 0.0, 0.0
        ov_sim = float(np.max(self._overview_vecs @ qv))
        st_sim = float(np.max(self._strict_vecs @ qv))
        return ov_sim, st_sim

    def assess(
        self,
        query: str,
        session_id: Optional[str],
        active_doc_id: Optional[str] = None,
        use_document_rag: Optional[bool] = None,
        ml_needs_retrieval: bool = False,
        top_k: int = 4,
        doc_relevance_threshold: Optional[float] = None,
    ) -> RAGDecision:
        import time as _time

        self.store.ensure_loaded()
        q_low = query.lower()
        eff_thresh = float(doc_relevance_threshold) if doc_relevance_threshold is not None else 0.25
        eff_thresh = max(0.05, min(0.95, eff_thresh))

        # MODE A: No document uploaded / document context cleared -> ordinary ML + optional KB routing
        if use_document_rag is False or active_doc_id == "" or not session_id:
            reason = (
                "MODE A (General ML Routing): Document context cleared by user."
                if (use_document_rag is False or active_doc_id == "")
                else "MODE A (General ML Routing): No active session document uploaded."
            )
            return self._assess_kb_or_none(
                query=query,
                base_state="no_document_uploaded",
                reason=reason,
                session_id=session_id,
                ml_needs_retrieval=ml_needs_retrieval,
                strict_doc_only=False,
                top_k=top_k,
                doc_relevance_threshold=eff_thresh,
            )

        session_docs = list_uploaded_documents(session_id=session_id)
        if active_doc_id:
            target_docs = [d for d in session_docs if d["doc_id"] == active_doc_id]
            if not target_docs:
                return self._assess_kb_or_none(
                    query=query,
                    base_state="no_document_uploaded",
                    reason=f"Selected document '{active_doc_id}' does not belong to active session or was removed.",
                    session_id=session_id,
                    ml_needs_retrieval=ml_needs_retrieval,
                    strict_doc_only=False,
                    top_k=top_k,
                    doc_relevance_threshold=eff_thresh,
                )
        else:
            target_docs = session_docs

        if not target_docs:
            return self._assess_kb_or_none(
                query=query,
                base_state="no_document_uploaded",
                reason="MODE A (General ML Routing): No uploaded document in active session.",
                session_id=session_id,
                ml_needs_retrieval=ml_needs_retrieval,
                strict_doc_only=False,
                top_k=top_k,
                doc_relevance_threshold=eff_thresh,
            )

        # MODE B: Active uploaded document -> STRICT DOCUMENT-GROUNDED MODE has priority over general routing!
        t_emb0 = _time.perf_counter()
        ov_sim, strict_sim = self._prototype_sims(query)
        emb_ms = round((_time.perf_counter() - t_emb0) * 1000.0, 2)

        indexed_docs = [
            d
            for d in target_docs
            if d.get("status", "indexed") in ("indexed", "processed") and int(d.get("chunk_count", 0)) > 0
        ]
        if not indexed_docs:
            return RAGDecision(
                operating_mode="STRICT_DOCUMENT_GROUNDED",
                rag_status="PROCESSING_INCOMPLETE",
                state="processing_incomplete",
                activate_rag=True,
                rag_mode="uploaded_doc",
                reason="Uploaded document(s) have incomplete extraction/indexing or zero chunks; strict mode blocks answering until indexed.",
                evidence_sufficient=False,
                document_grounded_answer_available=False,
                doc_relevance_threshold=eff_thresh,
                timing_breakdown={"embedding_ms": emb_ms, "retrieval_ms": 0.0, "validation_ms": 0.1},
                session_id=session_id,
                uploaded_doc_rag_active=True,
                kb_rag_active=False,
                active_doc_count=len(target_docs),
                active_doc_ids=[str(d["doc_id"]) for d in target_docs],
                active_filenames=[str(d["filename"]) for d in target_docs],
                strict_doc_only=True,
                document_context_included=False,
            )

        active_ids = [str(d["doc_id"]) for d in indexed_docs]
        active_names = [str(d["filename"]) for d in indexed_docs]
        is_dense = "sentence-transformers" in (self.store.embedder.backend_name or "").lower()
        # Trigger overview sampling ONLY on genuine summary/overview/full-extraction intents,
        # never simply because the prompt mentions "uploaded document" as a constraint.
        explicit_overview_intent = any(
            p in q_low
            for p in (
                "summarize", "summary", "overview", "main findings",
                "key findings", "what is in this", "what does the document say",
                "what does this document say", "extract all", "extract the text",
                "explain the information shown", "explain the diagram",
                "explain the chart", "what audio file", "what audio clip",
            )
        )
        is_overview = explicit_overview_intent and (ov_sim >= (0.35 if is_dense else 0.30) or "summarize" in q_low or "summary" in q_low or "audio" in q_low)

        # Strictly metadata-filtered FAISS search ONLY over active (session_id, active_doc_ids)
        t_ret0 = _time.perf_counter()
        hits = self.store.search_uploaded_documents(
            query=query,
            session_id=session_id,
            doc_ids=active_ids,
            top_k=top_k,
            include_overview=is_overview,
        )
        ret_ms = round((_time.perf_counter() - t_ret0) * 1000.0, 2)
        emb_ms = round(emb_ms + float(getattr(self.store.embedder, "last_encode_ms", 0.0)), 2)

        t_val0 = _time.perf_counter()
        max_sim = max((float(h["similarity"]) for h in hits), default=0.0)
        q_terms = _meaningful_terms(query)
        fn_stems = {fn.rsplit(".", 1)[0].lower() for fn in active_names}
        # Strip filename tokens when evaluating whether the query's semantic concepts exist in the chunks
        non_meta_terms = {t for t in q_terms if not any(t in st for st in fn_stems)}
        check_terms = non_meta_terms or q_terms
        combined_hit_text = " ".join(h["content"].lower() for h in hits)
        overlap = (sum(1 for t in check_terms if (t in combined_hit_text or (len(t) >= 5 and t[:5] in combined_hit_text))) / len(check_terms)) if check_terms else 0.0
        filename_mentioned = any(
            fn.rsplit(".", 1)[0].lower() in q_low and len(fn.rsplit(".", 1)[0]) >= 3
            for fn in active_names
        )

        # Hard Evidence Validation Gate
        if is_dense:
            relevant = (
                (max_sim >= eff_thresh and (len(check_terms) == 0 or overlap > 0.0 or max_sim >= max(0.42, eff_thresh + 0.14)))
                or (max_sim >= 0.18 and overlap >= 0.34)
                or is_overview
                or (filename_mentioned and (max_sim >= 0.20 or overlap > 0.0))
            )
            keep_floor = max(0.14, eff_thresh * 0.55)
        else:
            sparse_thresh = max(0.38, eff_thresh)
            relevant = (
                (max_sim >= sparse_thresh and (len(check_terms) == 0 or overlap > 0.0 or max_sim >= 0.55))
                or (max_sim >= 0.16 and overlap >= 0.20)
                or (overlap >= 0.34)
                or is_overview
                or filename_mentioned
            )
            keep_floor = 0.10

        val_ms = round((_time.perf_counter() - t_val0) * 1000.0, 2)
        timing_bd = {"embedding_ms": emb_ms, "retrieval_ms": ret_ms, "validation_ms": val_ms}

        if hits and relevant:
            kept = hits if is_overview else [h for h in hits if h["similarity"] >= keep_floor] or hits[:2]
            kept_text = " ".join(h["content"].lower() for h in kept)
            missing_terms = [
                t for t in sorted(check_terms)
                if t not in kept_text and not (len(t) >= 5 and t[:5] in kept_text)
            ]
            partial_ev = bool(missing_terms and len(check_terms) >= 3 and overlap < 0.65 and not is_overview)

            ret_doc_ids = sorted({str(h.get("doc_id")) for h in kept if h.get("doc_id")})
            pages = [
                f"{h.get('filename') or h.get('title')} p.{h.get('page_number')}"
                for h in kept
                if h.get("page_number")
            ]
            scores = [round(float(h["similarity"]), 3) for h in kept]
            chunk_recs = [passage_to_chunk_record(h, included_in_prompt=False) for h in kept]
            reason_msg = (
                f"MODE B Strict Document-Grounded: {', '.join(active_names[:3])} matched {len(kept)} chunk(s) "
                f"(max_sim={max_sim:.2f} >= thresh={eff_thresh:.2f}, overlap={overlap:.2f}"
                + (f"; partial coverage, missing terms={','.join(missing_terms[:3])}" if partial_ev else "")
                + "). Answering strictly from retrieved document passages."
            )
            return RAGDecision(
                operating_mode="STRICT_DOCUMENT_GROUNDED",
                rag_status="RELEVANT_EVIDENCE_FOUND",
                state="document_retrieval_completed",
                activate_rag=True,
                rag_mode="uploaded_doc",
                reason=reason_msg,
                evidence_sufficient=True,
                partial_evidence=partial_ev,
                missing_query_terms=missing_terms,
                document_grounded_answer_available=True,
                doc_relevance_threshold=eff_thresh,
                timing_breakdown=timing_bd,
                session_id=session_id,
                uploaded_doc_rag_active=True,
                kb_rag_active=False,
                relevant_doc_chunks_found=True,
                relevant_kb_chunks_found=False,
                active_doc_count=len(indexed_docs),
                active_doc_ids=active_ids,
                active_filenames=active_names,
                retrieved_doc_ids=ret_doc_ids,
                retrieved_chunk_count=len(kept),
                uploaded_chunk_count=len(kept),
                kb_chunk_count=0,
                source_pages=pages,
                relevance_scores=scores,
                max_relevance=round(max_sim, 3),
                is_overview_query=is_overview,
                strict_doc_only=True,
                document_context_included=True,
                candidate_passages=kept,
                chunks=chunk_recs,
            )

        # CASE B: Active document has NO_RELEVANT_EVIDENCE -> Hard Evidence Gate stops before LLM call!
        no_ev_reason = (
            f"NO_RELEVANT_EVIDENCE: Active document(s) ({', '.join(active_names[:3])}) did not meet relevance gate "
            f"(max_sim={max_sim:.2f} < thresh={eff_thresh:.2f}, term_overlap={overlap:.2f}). "
            f"Document-grounded answer unavailable; general LLM generation blocked pending escalation."
        )
        return RAGDecision(
            operating_mode="STRICT_DOCUMENT_GROUNDED",
            rag_status="NO_RELEVANT_EVIDENCE",
            state="no_relevant_evidence",
            activate_rag=True,
            rag_mode="uploaded_doc",
            reason=no_ev_reason,
            evidence_sufficient=False,
            partial_evidence=False,
            missing_query_terms=sorted(check_terms),
            document_grounded_answer_available=False,
            doc_relevance_threshold=eff_thresh,
            timing_breakdown=timing_bd,
            session_id=session_id,
            uploaded_doc_rag_active=True,
            kb_rag_active=False,
            relevant_doc_chunks_found=False,
            relevant_kb_chunks_found=False,
            active_doc_count=len(indexed_docs),
            active_doc_ids=active_ids,
            active_filenames=active_names,
            retrieved_doc_ids=[],
            retrieved_chunk_count=0,
            uploaded_chunk_count=0,
            kb_chunk_count=0,
            source_pages=[],
            relevance_scores=[],
            max_relevance=round(max_sim, 3),
            strict_doc_only=True,
            document_context_included=False,
            candidate_passages=[],
            chunks=[],
        )

    def _assess_kb_or_none(
        self,
        query: str,
        base_state: str,
        reason: str,
        session_id: Optional[str],
        ml_needs_retrieval: bool,
        strict_doc_only: bool,
        top_k: int,
        doc_relevance_threshold: float = 0.25,
    ) -> RAGDecision:
        if ml_needs_retrieval and not strict_doc_only:
            kb_hits = self.store.search_kb(query, top_k=min(3, top_k))
            is_dense = "sentence-transformers" in (self.store.embedder.backend_name or "").lower()
            kb_max = max((float(h["similarity"]) for h in kb_hits), default=0.0)
            kb_thresh = 0.28 if is_dense else 0.10
            if kb_hits and kb_max >= kb_thresh:
                kb_floor = 0.20 if is_dense else 0.08
                kb_kept = [h for h in kb_hits if float(h["similarity"]) >= kb_floor] or kb_hits[:2]
                kb_scores = [round(float(h["similarity"]), 3) for h in kb_kept]
                kb_chunks = [passage_to_chunk_record(h, included_in_prompt=False) for h in kb_kept]
                return RAGDecision(
                    operating_mode="GENERAL_ML_ROUTING",
                    rag_status="KB_ACTIVE",
                    state=base_state,
                    activate_rag=True,
                    rag_mode="kb",
                    reason=(
                        f"{reason} General KB RAG activated by ML classifier: "
                        f"{len(kb_kept)} chunk(s) retrieved (max_sim={kb_max:.2f})."
                    ),
                    evidence_sufficient=True,
                    document_grounded_answer_available=False,
                    doc_relevance_threshold=doc_relevance_threshold,
                    session_id=session_id,
                    uploaded_doc_rag_active=False,
                    kb_rag_active=True,
                    relevant_doc_chunks_found=False,
                    relevant_kb_chunks_found=True,
                    active_doc_count=0,
                    retrieved_doc_ids=[],
                    retrieved_chunk_count=len(kb_kept),
                    uploaded_chunk_count=0,
                    kb_chunk_count=len(kb_kept),
                    source_pages=[],
                    relevance_scores=kb_scores,
                    max_relevance=round(kb_max, 3),
                    strict_doc_only=strict_doc_only,
                    document_context_included=False,
                    candidate_passages=kb_kept,
                    chunks=kb_chunks,
                )
        return RAGDecision(
            operating_mode="GENERAL_ML_ROUTING",
            rag_status="INACTIVE",
            state=base_state,
            activate_rag=False,
            rag_mode="none",
            reason=reason,
            evidence_sufficient=False,
            document_grounded_answer_available=False,
            doc_relevance_threshold=doc_relevance_threshold,
            session_id=session_id,
            uploaded_doc_rag_active=False,
            kb_rag_active=False,
            relevant_doc_chunks_found=False,
            relevant_kb_chunks_found=False,
            active_doc_count=0,
            retrieved_chunk_count=0,
            uploaded_chunk_count=0,
            kb_chunk_count=0,
            strict_doc_only=strict_doc_only,
            document_context_included=False,
            candidate_passages=[],
            chunks=[],
        )


_RAG_CONTROLLERS: Dict[int, RAGActivationController] = {}


def get_rag_controller(store: LocalVectorStore) -> RAGActivationController:
    key = id(store)
    ctrl = _RAG_CONTROLLERS.get(key)
    if ctrl is None:
        ctrl = RAGActivationController(store)
        _RAG_CONTROLLERS[key] = ctrl
    return ctrl
