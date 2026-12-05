"""Genuine ML-driven Complexity & Capability Estimator (sentence-transformers + stacked scikit-learn models)."""

from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, log_loss, mean_absolute_error, r2_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

from backend.config import DATA_DIR
from backend.data.seed_data import seed_all
from backend.embeddings import get_embedder
from backend.schemas import ComplexityProfile, FeatureInfluence

MODEL_PATH = DATA_DIR / "ml_router_models.joblib"
DATASET_PATH = DATA_DIR / "ml_dataset.json"
CLASSES = ["easy", "moderate", "hard", "high-risk"]

LINGUISTIC_FEATURE_NAMES = [
    "math_operator_count_norm",
    "paren_nesting_depth_norm",
    "paren_pair_count_norm",
    "operand_count_norm",
    "math_func_density",
    "subtask_clause_density",
    "interrogative_density",
    "alpha_lexical_diversity",
    "avg_alpha_word_length",
    "digit_ratio",
    "operator_symbol_ratio",
    "uppercase_acronym_ratio",
    "log_char_length",
    "centroid_sim_easy",
    "centroid_sim_moderate",
    "centroid_sim_hard",
    "centroid_sim_high_risk",
]


def _paren_depth_and_pairs(text: str) -> Tuple[int, int]:
    depth = 0
    max_depth = 0
    pairs = 0
    for ch in text:
        if ch == "(":
            depth += 1
            max_depth = max(max_depth, depth)
        elif ch == ")" and depth > 0:
            depth -= 1
            pairs += 1
    return max_depth, pairs


def extract_linguistic_features(
    query: str,
    class_centroids: Optional[Dict[str, np.ndarray]] = None,
    query_embedding: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Extract domain-agnostic mathematical, structural, syntactic, and semantic-centroid features.
    Does NOT use query length as primary complexity and contains NO hardcoded keyword routing rules.
    """
    q = query.strip()
    n_chars = max(1, len(q))

    # Mathematical structural features (independent of whitespace or digit count)
    op_matches = re.findall(r"\*\*|//|[+\-*/^%=]", q)
    op_count = len(op_matches)
    math_operator_count_norm = min(1.0, math.log1p(op_count) / 2.5)

    max_depth, paren_pairs = _paren_depth_and_pairs(q)
    paren_nesting_depth_norm = min(1.0, max_depth / 4.0)
    paren_pair_count_norm = min(1.0, paren_pairs / 4.0)

    operands = re.findall(r"\b\d+(?:\.\d+)?\b", q)
    operand_count_norm = min(1.0, math.log1p(len(operands)) / 2.5)

    math_funcs = re.findall(r"\b(?:sqrt|sin|cos|tan|log|log10|exp|abs|round|average|mean|median|sum|variance|std)\b", q.lower())
    math_func_density = min(1.0, len(math_funcs) / 3.0)

    # Syntactic & multi-step reasoning structure (alphabetic words vs numeric lists)
    alpha_words = re.findall(r"\b[a-zA-Z]{2,}\b", q)
    n_alpha = max(1, len(alpha_words))
    alpha_lexical_diversity = (len(set(w.lower() for w in alpha_words)) / n_alpha) if alpha_words else 0.5
    avg_alpha_word_length = min(1.0, (sum(len(w) for w in alpha_words) / n_alpha) / 10.0) if alpha_words else 0.0

    # Clause / dependent-subtask boundaries (ignore comma-separated numeric lists like "10, 20, 30")
    q_non_num_commas = re.sub(r"\d\s*,\s*\d", " ", q.lower())
    clause_seps = len(re.findall(r"[,;:\n]|\b(?:and|or|versus|vs|while|whereas|because|then|using|with)\b", q_non_num_commas))
    # Pure arithmetic queries with no alphabetic actions shouldn't inflate reasoning clause count
    if not alpha_words:
        clause_seps = 0
    subtask_clause_density = min(1.0, clause_seps / 5.0)

    interrogative_density = min(1.0, q.count("?") / 3.0)
    digit_ratio = sum(1 for c in q if c.isdigit()) / n_chars
    operator_symbol_ratio = sum(1 for c in q if c in "+-*/=^%()<>") / n_chars
    upper_ratio = sum(1 for c in q if c.isupper()) / n_chars
    log_char_len = min(1.0, math.log1p(n_chars) / 6.0)

    centroid_sims = [0.0, 0.0, 0.0, 0.0]
    if class_centroids is not None and query_embedding is not None:
        for i, cls in enumerate(CLASSES):
            c = class_centroids.get(cls)
            if c is not None:
                centroid_sims[i] = float(np.dot(query_embedding, c))

    return np.array(
        [
            math_operator_count_norm,
            paren_nesting_depth_norm,
            paren_pair_count_norm,
            operand_count_norm,
            math_func_density,
            subtask_clause_density,
            interrogative_density,
            alpha_lexical_diversity,
            avg_alpha_word_length,
            digit_ratio,
            operator_symbol_ratio,
            upper_ratio,
            log_char_len,
            centroid_sims[0],
            centroid_sims[1],
            centroid_sims[2],
            centroid_sims[3],
        ],
        dtype=np.float32,
    )


def _compute_class_centroids(embs: np.ndarray, labels: List[str]) -> Dict[str, np.ndarray]:
    centroids: Dict[str, np.ndarray] = {}
    for cls in CLASSES:
        idx = [i for i, lbl in enumerate(labels) if lbl == cls]
        if idx:
            mean_vec = np.mean(embs[idx], axis=0)
            norm = float(np.linalg.norm(mean_vec))
            centroids[cls] = (mean_vec / norm) if norm > 0 else mean_vec
    return centroids


class MLComplexityEstimator:
    """
    Trained multi-head scikit-learn estimator over sentence-transformer embeddings
    and structural/mathematical/syntactic features.
    """

    def __init__(self) -> None:
        self.scaler: Optional[StandardScaler] = None
        self.tier_clf: Optional[LogisticRegression] = None
        self.emb_ridge: Optional[Ridge] = None
        self.complexity_gbr: Optional[GradientBoostingRegressor] = None
        self.retrieval_clf: Optional[LogisticRegression] = None
        self.tool_clf: Optional[LogisticRegression] = None
        self.risk_clf: Optional[LogisticRegression] = None
        self.class_centroids: Dict[str, np.ndarray] = {}
        self.eval_metrics: Dict[str, Any] = {}
        self.embedding_backend: str = ""
        self.emb_dim: int = 0

    def ensure_trained(self) -> None:
        if self.tier_clf is not None and self.complexity_gbr is not None and self.scaler is not None:
            return
        embedder = get_embedder()
        probe = embedder.encode(["dimension probe"])
        cur_dim = int(probe.shape[1])

        if MODEL_PATH.exists():
            try:
                bundle = joblib.load(MODEL_PATH)
                if (
                    bundle.get("emb_dim") == cur_dim
                    and bundle.get("embedding_backend") == embedder.backend_name
                    and bundle.get("feature_count") == len(LINGUISTIC_FEATURE_NAMES)
                    and "complexity_gbr" in bundle
                ):
                    self.scaler = bundle["scaler"]
                    self.tier_clf = bundle["tier_clf"]
                    self.emb_ridge = bundle["emb_ridge"]
                    self.complexity_gbr = bundle["complexity_gbr"]
                    self.retrieval_clf = bundle["retrieval_clf"]
                    self.tool_clf = bundle["tool_clf"]
                    self.risk_clf = bundle["risk_clf"]
                    self.class_centroids = bundle["class_centroids"]
                    self.eval_metrics = bundle.get("eval_metrics", {})
                    self.embedding_backend = str(bundle.get("embedding_backend", ""))
                    self.emb_dim = cur_dim
                    return
            except Exception:
                pass
        self.train_and_save()

    def _featurize(self, queries: List[str], centroids: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        embedder = get_embedder()
        embs = embedder.encode(queries, corpus_hint=queries)
        ling = np.vstack([extract_linguistic_features(q, centroids, embs[i]) for i, q in enumerate(queries)])
        return np.hstack([embs, ling]), embs

    def train_and_save(self, extra_samples: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """Train all ML heads with strict 70/15/15 train/val/test split (zero leakage)."""
        if not DATASET_PATH.exists():
            seed_all(force=False)
        rows = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
        if extra_samples:
            rows = rows + extra_samples

        # Deduplicate normalized query strings so no identical/duplicate sample can span train/val/test
        deduped_rows: List[Dict[str, Any]] = []
        seen_q: set[str] = set()
        for r in rows:
            norm_q = re.sub(r"\s+", " ", r["query"].strip().lower())
            if norm_q not in seen_q:
                seen_q.add(norm_q)
                deduped_rows.append(r)
        rows = deduped_rows

        queries = [r["query"] for r in rows]
        y_tier = np.array([r["label"] for r in rows])
        y_comp = np.array([float(r["complexity_target"]) for r in rows], dtype=np.float32)
        y_ret = np.array([1 if r["needs_retrieval"] else 0 for r in rows], dtype=np.int32)
        y_tool = np.array([1 if r["needs_tool"] else 0 for r in rows], dtype=np.int32)
        y_risk = np.array([1 if r["high_risk"] else 0 for r in rows], dtype=np.int32)

        idx_all = np.arange(len(rows))
        idx_train, idx_temp = train_test_split(idx_all, test_size=0.30, stratify=y_tier, random_state=42)
        idx_val, idx_test = train_test_split(idx_temp, test_size=0.50, stratify=y_tier[idx_temp], random_state=42)

        embedder = get_embedder()
        embs_all = embedder.encode(queries, corpus_hint=queries)
        # Compute centroids strictly from TRAIN split only
        centroids = _compute_class_centroids(embs_all[idx_train], y_tier[idx_train].tolist())

        ling_all = np.vstack([extract_linguistic_features(q, centroids, embs_all[i]) for i, q in enumerate(queries)])
        X_all = np.hstack([embs_all, ling_all])

        X_train, X_val, X_test = X_all[idx_train], X_all[idx_val], X_all[idx_test]
        embs_train, embs_val, embs_test = embs_all[idx_train], embs_all[idx_val], embs_all[idx_test]
        ling_train, ling_val, ling_test = ling_all[idx_train], ling_all[idx_val], ling_all[idx_test]

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_val_s = scaler.transform(X_val)
        X_test_s = scaler.transform(X_test)

        # 1. Tune tier classifier regularization & probability calibration on validation split
        best_c = 1.0
        best_val_acc = -1.0
        for c_cand in (0.5, 1.0, 2.0, 4.0):
            cand_clf = LogisticRegression(max_iter=1500, C=c_cand)
            cand_clf.fit(X_train_s, y_tier[idx_train])
            v_acc = float(accuracy_score(y_tier[idx_val], cand_clf.predict(X_val_s)))
            if v_acc > best_val_acc:
                best_val_acc = v_acc
                best_c = c_cand

        base_logreg = LogisticRegression(max_iter=1500, C=best_c)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_acc = float(np.mean(cross_val_score(base_logreg, X_train_s, y_tier[idx_train], cv=cv, scoring="accuracy")))
        oof_tier_probs = cross_val_predict(base_logreg, X_train_s, y_tier[idx_train], cv=cv, method="predict_proba")
        base_logreg.fit(X_train_s, y_tier[idx_train])

        raw_val_probs = base_logreg.predict_proba(X_val_s)
        raw_val_ll = float(log_loss(y_tier[idx_val], raw_val_probs, labels=base_logreg.classes_))
        raw_val_acc = float(accuracy_score(y_tier[idx_val], base_logreg.predict(X_val_s)))

        cal_clf = CalibratedClassifierCV(LogisticRegression(max_iter=1500, C=best_c), method="sigmoid", cv=cv)
        cal_clf.fit(X_train_s, y_tier[idx_train])
        cal_val_probs = cal_clf.predict_proba(X_val_s)
        cal_val_ll = float(log_loss(y_tier[idx_val], cal_val_probs, labels=cal_clf.classes_))
        cal_val_acc = float(accuracy_score(y_tier[idx_val], cal_clf.predict(X_val_s)))

        use_calibrated = (cal_val_ll <= raw_val_ll + 0.02) and (cal_val_acc >= raw_val_acc - 0.02)
        tier_clf = cal_clf if use_calibrated else base_logreg
        cal_mode = "sigmoid" if use_calibrated else "none"
        best_val_acc = cal_val_acc if use_calibrated else raw_val_acc

        # 2. Stacked non-linear complexity regressor:
        # Stage 1: Ridge on semantic embeddings (out-of-fold on train to prevent leakage)
        emb_ridge = Ridge(alpha=15.0)
        oof_sem_comp = cross_val_predict(emb_ridge, embs_train, y_comp[idx_train], cv=5).reshape(-1, 1)
        emb_ridge.fit(embs_train, y_comp[idx_train])

        val_sem_comp = emb_ridge.predict(embs_val).reshape(-1, 1)
        test_sem_comp = emb_ridge.predict(embs_test).reshape(-1, 1)
        val_tier_probs = tier_clf.predict_proba(X_val_s)
        test_tier_probs = tier_clf.predict_proba(X_test_s)

        # Stage 2: GradientBoostingRegressor on [semantic_complexity, tier_probs, structural_features]
        Z_train = np.hstack([oof_sem_comp, oof_tier_probs, ling_train])
        Z_val = np.hstack([val_sem_comp, val_tier_probs, ling_val])
        Z_test = np.hstack([test_sem_comp, test_tier_probs, ling_test])

        best_gbr = None
        best_val_mae = 999.0
        for depth in (2, 3, 4):
            cand_gbr = GradientBoostingRegressor(
                n_estimators=160,
                max_depth=depth,
                learning_rate=0.05,
                subsample=0.85,
                random_state=42,
            )
            cand_gbr.fit(Z_train, y_comp[idx_train])
            v_pred = np.clip(cand_gbr.predict(Z_val), 0.0, 1.0)
            v_mae = float(mean_absolute_error(y_comp[idx_val], v_pred))
            if v_mae < best_val_mae:
                best_val_mae = v_mae
                best_gbr = cand_gbr
        assert best_gbr is not None
        complexity_gbr = best_gbr

        # 3. Capability & Risk classifiers
        retrieval_clf = LogisticRegression(max_iter=1000, C=1.5, class_weight="balanced")
        retrieval_clf.fit(X_train_s, y_ret[idx_train])

        tool_clf = LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced")
        tool_clf.fit(X_train_s, y_tool[idx_train])

        risk_clf = LogisticRegression(max_iter=1000, C=0.25)
        risk_clf.fit(X_train_s, y_risk[idx_train])

        # Strictly evaluate on held-out TEST split
        test_tier_pred = tier_clf.predict(X_test_s)
        test_tier_probs_eval = tier_clf.predict_proba(X_test_s)
        test_comp_pred = np.clip(complexity_gbr.predict(Z_test), 0.0, 1.0)
        test_ret_pred = retrieval_clf.predict(X_test_s)
        test_tool_pred = tool_clf.predict(X_test_s)
        test_risk_pred = risk_clf.predict(X_test_s)

        eval_metrics = {
            "train_samples": int(len(idx_train)),
            "val_samples": int(len(idx_val)),
            "test_samples": int(len(idx_test)),
            "total_samples": int(len(rows)),
            "selected_C": best_c,
            "tier_calibrated": 1 if use_calibrated else 0,
            "train_cv_accuracy": round(cv_acc, 4),
            "val_accuracy": round(best_val_acc, 4),
            "val_complexity_mae": round(best_val_mae, 4),
            "held_out_test_accuracy": round(float(accuracy_score(y_tier[idx_test], test_tier_pred)), 4),
            "held_out_test_macro_f1": round(float(f1_score(y_tier[idx_test], test_tier_pred, average="macro")), 4),
            "held_out_log_loss": round(float(log_loss(y_tier[idx_test], test_tier_probs_eval, labels=tier_clf.classes_)), 4),
            "held_out_complexity_r2": round(float(r2_score(y_comp[idx_test], test_comp_pred)), 4),
            "held_out_complexity_mae": round(float(mean_absolute_error(y_comp[idx_test], test_comp_pred)), 4),
            "held_out_retrieval_f1": round(float(f1_score(y_ret[idx_test], test_ret_pred)), 4),
            "held_out_tool_f1": round(float(f1_score(y_tool[idx_test], test_tool_pred)), 4),
            "held_out_risk_f1": round(float(f1_score(y_risk[idx_test], test_risk_pred)), 4),
        }

        self.scaler = scaler
        self.tier_clf = tier_clf
        self.emb_ridge = emb_ridge
        self.complexity_gbr = complexity_gbr
        self.retrieval_clf = retrieval_clf
        self.tool_clf = tool_clf
        self.risk_clf = risk_clf
        self.class_centroids = centroids
        self.eval_metrics = eval_metrics
        self.embedding_backend = embedder.backend_name
        self.emb_dim = int(embs_all.shape[1])

        joblib.dump(
            {
                "scaler": scaler,
                "tier_clf": tier_clf,
                "emb_ridge": emb_ridge,
                "complexity_gbr": complexity_gbr,
                "retrieval_clf": retrieval_clf,
                "tool_clf": tool_clf,
                "risk_clf": risk_clf,
                "class_centroids": centroids,
                "eval_metrics": eval_metrics,
                "embedding_backend": self.embedding_backend,
                "emb_dim": self.emb_dim,
                "feature_count": len(LINGUISTIC_FEATURE_NAMES),
            },
            MODEL_PATH,
        )
        return eval_metrics

    def _explain_features(
        self,
        X_scaled: np.ndarray,
        pred_class: str,
        ling_vals: np.ndarray,
    ) -> List[FeatureInfluence]:
        assert self.tier_clf is not None
        cls_idx = list(self.tier_clf.classes_).index(pred_class)
        if hasattr(self.tier_clf, "coef_"):
            coef = self.tier_clf.coef_[cls_idx]
        else:
            # Extract averaged linear fold coefficients from CalibratedClassifierCV
            coefs = [cc.estimator.coef_[cls_idx] for cc in self.tier_clf.calibrated_classifiers_]
            coef = np.mean(coefs, axis=0)
        contribs = coef * X_scaled[0]

        emb_contrib = float(np.sum(contribs[: self.emb_dim]))
        influences: List[FeatureInfluence] = [
            FeatureInfluence(
                feature="semantic_embedding_projection",
                contribution=round(emb_contrib, 3),
                description=f"{self.emb_dim}-dim {self.embedding_backend} semantic subspace alignment for '{pred_class}'",
            )
        ]

        ling_contribs = contribs[self.emb_dim :]
        ranked_ling = sorted(
            zip(LINGUISTIC_FEATURE_NAMES, ling_contribs, ling_vals),
            key=lambda item: abs(float(item[1])),
            reverse=True,
        )
        for fname, c_val, raw_val in ranked_ling[:5]:
            influences.append(
                FeatureInfluence(
                    feature=fname,
                    contribution=round(float(c_val), 3),
                    description=f"{fname}={float(raw_val):.3f} (linear log-odds contribution {float(c_val):+.3f})",
                )
            )
        return influences

    def predict(
        self,
        query: str,
        has_image: bool = False,
        has_audio: bool = False,
    ) -> ComplexityProfile:
        self.ensure_trained()
        assert (
            self.scaler is not None
            and self.tier_clf is not None
            and self.emb_ridge is not None
            and self.complexity_gbr is not None
            and self.retrieval_clf is not None
            and self.tool_clf is not None
            and self.risk_clf is not None
        )

        X, embs = self._featurize([query], self.class_centroids)
        X_scaled = self.scaler.transform(X)
        ling_vals = X[0, self.emb_dim :]

        probs = self.tier_clf.predict_proba(X_scaled)[0]
        class_probs = {str(c): round(float(p), 4) for c, p in zip(self.tier_clf.classes_, probs)}
        pred_idx = int(np.argmax(probs))
        pred_tier = str(self.tier_clf.classes_[pred_idx])
        ml_conf = float(probs[pred_idx])

        sem_comp = self.emb_ridge.predict(embs).reshape(1, -1)
        Z = np.hstack([sem_comp, probs.reshape(1, -1), ling_vals.reshape(1, -1)])
        complexity = round(float(np.clip(self.complexity_gbr.predict(Z)[0], 0.04, 0.99)), 3)

        ret_prob = round(float(self.retrieval_clf.predict_proba(X_scaled)[0][1]), 4)
        tool_prob = round(float(self.tool_clf.predict_proba(X_scaled)[0][1]), 4)
        risk_clf_prob = float(self.risk_clf.predict_proba(X_scaled)[0][1])
        risk = round(float(np.clip(0.25 * risk_clf_prob + 0.75 * class_probs.get("high-risk", 0.0), 0.02, 0.99)), 3)

        needs_retrieval = ret_prob >= 0.50
        needs_tool = tool_prob >= 0.50

        modality = "image" if has_image else ("audio" if has_audio else "text")
        if has_image or has_audio:
            complexity = round(min(0.99, max(complexity, 0.45)), 3)

        influences = self._explain_features(X_scaled, pred_tier, ling_vals)

        reasons = [
            f"Trained Stacked ML Ensemble ({self.embedding_backend} + LogisticRegression + GBR) predicted '{pred_tier}' ({ml_conf*100:.1f}% ML confidence).",
            f"Predicted complexity={complexity:.3f}, learned risk={risk:.2f}, P(retrieval)={ret_prob:.2f}, P(tool)={tool_prob:.2f}.",
            f"Top learned drivers: {influences[0].feature} ({influences[0].contribution:+.2f}), {influences[1].feature} ({influences[1].contribution:+.2f}).",
        ]
        if has_image:
            reasons.append("Attached image payload detected -> Vision preprocessing node required.")
        if has_audio:
            reasons.append("Attached audio payload detected -> Audio preprocessing node required.")

        return ComplexityProfile(
            complexity=complexity,
            risk=risk,
            ml_confidence=round(ml_conf, 3),
            retrieval_prob=ret_prob,
            tool_prob=tool_prob,
            needs_retrieval=needs_retrieval,
            needs_tool=needs_tool,
            needs_vision=has_image,
            needs_audio=has_audio,
            modality=modality,  # type: ignore[arg-type]
            tier_hint=pred_tier,  # type: ignore[arg-type]
            estimator_used="ml_ensemble",
            reasons=reasons,
            feature_influences=influences,
            features={
                "class_probabilities": class_probs,
                "eval_metrics": self.eval_metrics,
                "linguistic_features": {
                    name: round(float(val), 4) for name, val in zip(LINGUISTIC_FEATURE_NAMES, ling_vals)
                },
            },
        )


_ML_ESTIMATOR: Optional[MLComplexityEstimator] = None


def get_ml_estimator() -> MLComplexityEstimator:
    global _ML_ESTIMATOR
    if _ML_ESTIMATOR is None:
        _ML_ESTIMATOR = MLComplexityEstimator()
    return _ML_ESTIMATOR
