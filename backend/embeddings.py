"""Local embedding provider using sentence-transformers with deterministic offline fallback."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import OrderedDict
from typing import List, Optional
import numpy as np

logger = logging.getLogger(__name__)


class LocalEmbedder:
    """Produces L2-normalized float32 embeddings for RAG and V2 complexity classification."""

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name or os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        self._st_model = None
        self._tfidf = None
        self._backend = "uninitialized"
        self._dim = 384
        self._query_cache: "OrderedDict[tuple[str, str], np.ndarray]" = OrderedDict()
        self._cache_lock = threading.Lock()
        self.last_encode_ms: float = 0.0

    def _init_sentence_transformer(self) -> bool:
        if self._st_model is not None:
            return True
        try:
            from sentence_transformers import SentenceTransformer

            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            self._st_model = SentenceTransformer(self.model_name, local_files_only=True)
            self._dim = int(self._st_model.get_embedding_dimension() or 384)
            self._backend = f"sentence-transformers:{self.model_name}"
            return True
        except Exception as exc:
            logger.warning("SentenceTransformer unavailable (%s); using local TF-IDF fallback.", exc)
            return False

    def fit_fallback(self, corpus: List[str]) -> None:
        """Fit TF-IDF fallback vectorizer on domain corpus when ST model isn't cached offline."""
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._tfidf = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=384,
            sublinear_tf=True,
            lowercase=True,
        )
        self._tfidf.fit(corpus)
        self._dim = len(self._tfidf.get_feature_names_out())
        if self._backend == "uninitialized":
            self._backend = "sklearn-tfidf-fallback"

    @property
    def backend_name(self) -> str:
        if self._backend == "uninitialized":
            if self._init_sentence_transformer():
                return self._backend
        return self._backend

    def encode(self, texts: List[str], corpus_hint: Optional[List[str]] = None) -> np.ndarray:
        """Return L2-normalized float32 embeddings of shape (len(texts), dim)."""
        t0 = time.perf_counter()
        use_cache = len(texts) == 1
        cache_key = (self.backend_name, texts[0]) if use_cache else None
        if use_cache and cache_key is not None and (self._st_model is not None or self._tfidf is not None):
            with self._cache_lock:
                cached = self._query_cache.get(cache_key)
                if cached is not None:
                    self._query_cache.move_to_end(cache_key)
                    self.last_encode_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                    return cached.copy()

        if self._st_model is not None or self._init_sentence_transformer():
            vecs = np.asarray(
                self._st_model.encode(texts, normalize_embeddings=True, show_progress_bar=False),
                dtype=np.float32,
            )
        else:
            if self._tfidf is None:
                seed_corpus = corpus_hint if corpus_hint else texts
                self.fit_fallback(seed_corpus)

            mat = self._tfidf.transform(texts).toarray().astype(np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            vecs = mat / norms

        if use_cache:
            key_after = (self.backend_name, texts[0])
            with self._cache_lock:
                self._query_cache[key_after] = vecs
                self._query_cache.move_to_end(key_after)
                if len(self._query_cache) > 256:
                    self._query_cache.popitem(last=False)

        self.last_encode_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return vecs


_GLOBAL_EMBEDDER: Optional[LocalEmbedder] = None


def get_embedder() -> LocalEmbedder:
    global _GLOBAL_EMBEDDER
    if _GLOBAL_EMBEDDER is None:
        _GLOBAL_EMBEDDER = LocalEmbedder()
    return _GLOBAL_EMBEDDER
