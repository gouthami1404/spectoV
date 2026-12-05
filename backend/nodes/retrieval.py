"""Unified local RAG retrieval node backed by FAISS + sentence-transformers with strict session/document isolation."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import faiss
import numpy as np

from backend.config import DATA_DIR, compute_node_cost
from backend.data.seed_data import seed_all
from backend.embeddings import get_embedder
from backend.nodes.base import BaseNode, NodeContext, NodeResult
from backend.storage.db import list_uploaded_chunks


class LocalVectorStore:
    """Unified FAISS IndexFlatIP store over base knowledge base + isolated session-uploaded document chunks."""

    def __init__(self, kb_path: Optional[Path] = None) -> None:
        self.kb_path = kb_path or (DATA_DIR / "knowledge_base.json")
        self.docs: List[Dict[str, Any]] = []
        self.index: Optional[faiss.IndexFlatIP] = None
        self._vectors: Optional[np.ndarray] = None
        self.embedder = get_embedder()
        self._corpus_texts: List[str] = []

    def _build_index(self, rows: List[Dict[str, Any]]) -> None:
        self.docs = rows
        self._corpus_texts = [f"{d.get('title', '')}. {d['content']}".strip() for d in self.docs]
        if not self._corpus_texts:
            self.index = None
            self._vectors = None
            return
        vectors = np.ascontiguousarray(
            self.embedder.encode(self._corpus_texts, corpus_hint=self._corpus_texts),
            dtype=np.float32,
        )
        dim = vectors.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(vectors)
        self._vectors = vectors

    def ensure_loaded(self) -> None:
        if self.index is not None and self.docs and self._vectors is not None:
            return
        if not self.kb_path.exists():
            seed_all(force=False)
        base_docs = json.loads(self.kb_path.read_text(encoding="utf-8"))
        for d in base_docs:
            d.setdefault("is_uploaded", False)
            d.setdefault("session_id", None)
            d.setdefault("doc_id", None)
            d.setdefault("page_number", None)
            d.setdefault("filename", None)
            d.setdefault("status", "indexed")

        uploaded_rows = list_uploaded_chunks()
        uploaded_docs = [
            {
                "id": ch["chunk_id"],
                "doc_id": ch["doc_id"],
                "session_id": ch["session_id"],
                "domain": f"uploaded:{ch['file_type']}",
                "title": f"{ch['filename']} (Page {ch['page_number']})",
                "filename": ch["filename"],
                "file_type": ch["file_type"],
                "page_number": ch["page_number"],
                "chunk_index": ch["chunk_index"],
                "content": ch["content"],
                "status": ch.get("status", "indexed"),
                "created_at": ch.get("created_at"),
                "is_uploaded": True,
            }
            for ch in uploaded_rows
        ]
        self._build_index(base_docs + uploaded_docs)

    def add_uploaded_chunks(self, chunk_docs: List[Dict[str, Any]]) -> None:
        """Embed and append new uploaded document chunks (deduplicating any existing doc_id first)."""
        self.ensure_loaded()
        if not chunk_docs:
            return
        incoming_doc_ids = {d.get("doc_id") for d in chunk_docs if d.get("doc_id")}
        if incoming_doc_ids and any(d.get("doc_id") in incoming_doc_ids for d in self.docs):
            remaining = [d for d in self.docs if d.get("doc_id") not in incoming_doc_ids]
            self._build_index(remaining + chunk_docs)
            return

        texts = [f"{d.get('title', '')}. {d['content']}".strip() for d in chunk_docs]
        vectors = np.ascontiguousarray(
            self.embedder.encode(texts, corpus_hint=self._corpus_texts or texts),
            dtype=np.float32,
        )
        if self.index is None or self._vectors is None or self._vectors.shape[1] != vectors.shape[1]:
            self._build_index(list(self.docs) + chunk_docs)
            return

        self.index.add(vectors)
        self._vectors = np.vstack([self._vectors, vectors])
        self.docs.extend(chunk_docs)
        self._corpus_texts.extend(texts)

    def remove_document_chunks(self, doc_id: str) -> None:
        """Rebuild FAISS index excluding chunks belonging to a deleted document."""
        self.ensure_loaded()
        remaining = [d for d in self.docs if d.get("doc_id") != doc_id]
        if len(remaining) != len(self.docs):
            self._build_index(remaining)

    def clear_session_chunks(self, session_id: str) -> None:
        """Remove all chunks associated with a session from the FAISS index."""
        self.ensure_loaded()
        remaining = [
            d for d in self.docs if not (d.get("is_uploaded") and d.get("session_id") == session_id)
        ]
        if len(remaining) != len(self.docs):
            self._build_index(remaining)

    def _to_hit(self, doc: Dict[str, Any], sim: float) -> Dict[str, Any]:
        is_up = bool(doc.get("is_uploaded", False))
        sim_val = round(float(max(0.0, min(1.0, sim))), 4)
        return {
            "id": doc["id"],
            "chunk_id": doc["id"],
            "source_type": "uploaded_document" if is_up else "knowledge_base",
            "doc_id": doc.get("doc_id") if is_up else None,
            "session_id": doc.get("session_id") if is_up else None,
            "domain": doc["domain"],
            "title": doc["title"],
            "filename": doc.get("filename") if is_up else None,
            "file_type": doc.get("file_type"),
            "page_number": doc.get("page_number") if is_up else None,
            "chunk_index": doc.get("chunk_index"),
            "content": doc["content"],
            "retrieved_text": doc["content"],
            "similarity": sim_val,
            "similarity_score": sim_val,
            "included_in_prompt": False,
            "is_uploaded": is_up,
        }

    def search_uploaded_documents(
        self,
        query: str,
        session_id: str,
        doc_ids: Optional[List[str]] = None,
        top_k: int = 4,
        include_overview: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Strictly metadata-filtered semantic search over ONLY active session/document vectors.
        Filters document & session ownership BEFORE scoring—never runs unfiltered global top-k first.
        """
        if not session_id:
            return []
        self.ensure_loaded()
        if self._vectors is None or not self.docs:
            return []

        allowed_ids = set(doc_ids) if doc_ids is not None else None
        candidate_indices = [
            idx
            for idx, d in enumerate(self.docs)
            if d.get("is_uploaded")
            and d.get("session_id") == session_id
            and d.get("status", "indexed") == "indexed"
            and (allowed_ids is None or d.get("doc_id") in allowed_ids)
        ]
        if not candidate_indices:
            return []

        q_vec = self.embedder.encode([query], corpus_hint=self._corpus_texts)[0].astype(np.float32)
        sub_vecs = self._vectors[candidate_indices]
        raw_scores = sub_vecs @ q_vec

        ranked = sorted(
            zip(candidate_indices, raw_scores.tolist()),
            key=lambda pair: pair[1],
            reverse=True,
        )
        hits = [self._to_hit(self.docs[idx], sc) for idx, sc in ranked[:top_k]]

        # For explicit document overview/summary requests, append evenly sampled pages with measured cosine scores
        if include_overview and len(candidate_indices) > len(hits) and len(hits) < top_k:
            seen_ids = {h["id"] for h in hits}
            step = len(candidate_indices) / top_k
            for k in range(top_k):
                c_idx = candidate_indices[int(k * step)]
                doc = self.docs[c_idx]
                if doc["id"] not in seen_ids:
                    hits.append(self._to_hit(doc, float(raw_scores[int(k * step)])))
                    seen_ids.add(doc["id"])
                    if len(hits) >= top_k:
                        break
        return hits

    def search_kb(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Search ONLY curated knowledge_base.json records (never uploaded PDFs/files)."""
        self.ensure_loaded()
        if self._vectors is None or not self.docs:
            return []
        kb_indices = [idx for idx, d in enumerate(self.docs) if not d.get("is_uploaded")]
        if not kb_indices:
            return []

        q_vec = self.embedder.encode([query], corpus_hint=self._corpus_texts)[0].astype(np.float32)
        sub_vecs = self._vectors[kb_indices]
        raw_scores = sub_vecs @ q_vec
        ranked = sorted(
            zip(kb_indices, raw_scores.tolist()),
            key=lambda pair: pair[1],
            reverse=True,
        )
        return [self._to_hit(self.docs[idx], sc) for idx, sc in ranked[:top_k]]

    def search(
        self,
        query: str,
        top_k: int = 3,
        session_id: Optional[str] = None,
        doc_ids: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Isolated search helper: searches filtered session docs if present, else base KB."""
        if session_id:
            doc_hits = self.search_uploaded_documents(query, session_id=session_id, doc_ids=doc_ids, top_k=top_k)
            if doc_hits:
                return doc_hits
        return self.search_kb(query, top_k=top_k)


_VECTOR_STORE: Optional[LocalVectorStore] = None


def get_vector_store() -> LocalVectorStore:
    global _VECTOR_STORE
    if _VECTOR_STORE is None:
        _VECTOR_STORE = LocalVectorStore()
    return _VECTOR_STORE


class RetrievalNode(BaseNode):
    """Conditional FAISS + sentence-transformers RAG node with strict metadata isolation."""

    name = "RAG Retrieval (FAISS)"
    node_type = "retrieval"

    def __init__(self, top_k: int = 4) -> None:
        self.top_k = top_k
        self.store = get_vector_store()

    async def execute(self, ctx: NodeContext) -> NodeResult:
        t0 = time.perf_counter()
        if ctx.simulate_delay and ctx.mode == "mock":
            await asyncio.sleep(0.032)

        session_id = ctx.extra.get("session_id")
        rag_mode = ctx.extra.get("rag_mode", "kb")
        active_doc_ids = ctx.extra.get("active_doc_ids") or []
        pre_passages = ctx.extra.get("pre_retrieved_passages")

        if rag_mode == "uploaded_doc":
            if pre_passages is not None:
                passages = list(pre_passages)
            else:
                passages = self.store.search_uploaded_documents(
                    ctx.query,
                    session_id=str(session_id or ""),
                    doc_ids=active_doc_ids or None,
                    top_k=self.top_k,
                    include_overview=bool(ctx.extra.get("is_overview_query", False)),
                )
        elif rag_mode == "hybrid":
            if pre_passages is not None:
                passages = list(pre_passages)
            else:
                up_hits = self.store.search_uploaded_documents(
                    ctx.query,
                    session_id=str(session_id or ""),
                    doc_ids=active_doc_ids or None,
                    top_k=max(2, self.top_k // 2),
                    include_overview=bool(ctx.extra.get("is_overview_query", False)),
                )
                kb_hits = self.store.search_kb(ctx.query, top_k=2)
                passages = up_hits + kb_hits
        elif rag_mode == "kb":
            passages = list(pre_passages) if pre_passages is not None else self.store.search_kb(ctx.query, top_k=self.top_k)
        else:
            passages = []

        # Normalize canonical chunk fields on every retrieved passage
        normalized_passages: List[Dict[str, Any]] = []
        for p in passages:
            pc = dict(p)
            is_up = bool(pc.get("is_uploaded", False))
            pc.setdefault("source_type", "uploaded_document" if is_up else "knowledge_base")
            pc.setdefault("chunk_id", pc.get("id", ""))
            pc.setdefault("similarity_score", pc.get("similarity", 0.0))
            pc.setdefault("retrieved_text", pc.get("content", ""))
            pc.setdefault("included_in_prompt", False)
            if not is_up:
                pc["doc_id"] = None
                pc["page_number"] = None
            normalized_passages.append(pc)
        passages = normalized_passages
        ctx.retrieved_passages = passages

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        tokens_in = max(4, len(ctx.query.split()) * 2)
        cost = compute_node_cost("retrieval", tokens_in, 0)

        top_score = passages[0]["similarity"] if passages else 0.0
        retrieved_doc_ids = sorted({str(p.get("doc_id")) for p in passages if p.get("is_uploaded") and p.get("doc_id")})
        source_pages = [
            f"{p.get('filename') or p.get('title')} p.{p.get('page_number')}"
            for p in passages
            if p.get("is_uploaded") and p.get("page_number")
        ]
        rel_scores = [round(float(p["similarity"]), 3) for p in passages]
        uploaded_cnt = sum(1 for p in passages if p.get("is_uploaded"))
        kb_cnt = len(passages) - uploaded_cnt

        snippet = (
            f"Top {len(passages)} chunk(s) (uploaded={uploaded_cnt}, kb={kb_cnt}, max sim {top_score:.2f}): "
            + "; ".join(f"{p['title']} ({p['similarity']:.2f})" for p in passages[:3])
            if passages
            else "No relevant passages retrieved."
        )
        node_label = (
            "Hybrid Doc + KB RAG (FAISS)"
            if rag_mode == "hybrid"
            else ("PDF / Doc RAG (FAISS)" if rag_mode == "uploaded_doc" else self.name)
        )
        return NodeResult(
            node_name=node_label,
            node_type=self.node_type,
            status="completed",
            latency_ms=elapsed_ms,
            tokens_in=tokens_in,
            tokens_out=0,
            cost_usd=cost,
            output_text=snippet,
            output_snippet=snippet[:200],
            metadata={
                "rag_mode": rag_mode,
                "top_similarity": top_score,
                "passages": passages,
                "active_doc_ids": active_doc_ids,
                "retrieved_doc_ids": retrieved_doc_ids,
                "retrieved_chunk_count": len(passages),
                "uploaded_chunk_count": uploaded_cnt,
                "kb_chunk_count": kb_cnt,
                "source_types": sorted({str(p["source_type"]) for p in passages}),
                "source_pages": source_pages,
                "relevance_scores": rel_scores,
                "embedding_backend": self.store.embedder.backend_name,
                "session_id": session_id,
            },
        )
