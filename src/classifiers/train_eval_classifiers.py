"""Phase 7 (§7) — Step 2: Train & Evaluate Supervised Verb Classifiers with
Leak-Free 10-Fold Stratified Cross-Validation.

Benchmarks:
  A. Primary Gold D&D 177 (All 5 Periods, 3-class: A / A-B / B) — 11 Feature Sets x 7 Classifiers
  B. Corpus Dependence (D&D 177 on Mikra-only vs Modern-only vs All-Periods)
  C. Binary Cluster Task (D&D 177 A/(B) vs B — Doron & Dubnov §8.2 boundary)
  D. Expanded Modern Hebrew Lexicon (Phase 6 N=1,008 4-class: Non_Locative / A / A-B / B)

Outputs:
  Tables (results/tables/):
    - phase7_benchmarkA_dd177_all_10fold.csv
    - phase7_benchmarkB_corpus_comparison.csv
    - phase7_benchmarkC_dd177_binary_cluster.csv
    - phase7_benchmarkD_expanded_modern_4class.csv
    - phase7_per_class_metrics.csv
    - phase7_top_predictive_features.csv
  Figures (results/figures/):
    - fig7_1_feature_classifier_heatmap.png
    - fig7_2_corpus_and_task_comparison.png
    - fig7_3_top_predictive_features.png
"""

from __future__ import annotations

import pickle
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

FEAT_DIR = Path("data/curated/phase7_features")
TABLES_DIR = Path("results/tables")
FIG_DIR = Path("results/figures")

FEATURE_SETS = [
    "Lexical",
    "Morphological",
    "Syntactic",
    "Word2Vec",
    "DictaBERT",
    "Lex+Morph",
    "Lex+Synt",
    "Morph+Synt",
    "All_Linguistic",
    "All_Ling+W2V",
    "All_Ling+DictaBERT",
]


class LeakFreeVerbFeatureBuilder(BaseEstimator, TransformerMixin):
    """Fits DictVectorizer / TF-IDF / SVD / StandardScaler strictly inside each CV fold."""

    def __init__(
        self,
        bundle: dict,
        feature_set: str,
        use_svd_for_sparse: bool = False,
        svd_dim: int = 40,
    ) -> None:
        self.bundle = bundle
        self.feature_set = feature_set
        self.use_svd_for_sparse = use_svd_for_sparse
        self.svd_dim = svd_dim

    def _active_blocks(self) -> set[str]:
        fs = self.feature_set
        blocks = set()
        if fs in ("Lexical", "Lex+Morph", "Lex+Synt", "All_Linguistic", "All_Ling+W2V", "All_Ling+DictaBERT"):
            blocks.add("lex")
        if fs in ("Morphological", "Lex+Morph", "Morph+Synt", "All_Linguistic", "All_Ling+W2V", "All_Ling+DictaBERT"):
            blocks.add("morph")
        if fs in ("Syntactic", "Lex+Synt", "Morph+Synt", "All_Linguistic", "All_Ling+W2V", "All_Ling+DictaBERT"):
            blocks.add("synt")
        if fs in ("Word2Vec", "All_Ling+W2V"):
            blocks.add("w2v")
        if fs in ("DictaBERT", "All_Ling+DictaBERT"):
            blocks.add("dicta")
        return blocks

    def fit(self, X_idx, y=None):
        idxs = np.asarray(X_idx).ravel().astype(int)
        blocks = self._active_blocks()
        self.blocks_ = blocks

        if "lex" in blocks:
            dicts = [self.bundle["lex_dicts"][i] for i in idxs]
            self.lex_dv_ = DictVectorizer(sparse=True)
            M = self.lex_dv_.fit_transform(dicts)
            # Keep features appearing in >= 2 training verbs to cut noise
            df_cnt = np.asarray((M > 0).sum(axis=0)).ravel()
            self.lex_mask_ = df_cnt >= 2
            if not np.any(self.lex_mask_):
                self.lex_mask_ = np.ones(M.shape[1], dtype=bool)
            M = M[:, self.lex_mask_]
            self.lex_tfidf_ = TfidfTransformer(sublinear_tf=True)
            M_tf = self.lex_tfidf_.fit_transform(M)
            if self.use_svd_for_sparse and M_tf.shape[1] > self.svd_dim + 2:
                k = min(self.svd_dim, M_tf.shape[0] - 2, M_tf.shape[1] - 1)
                self.lex_svd_ = TruncatedSVD(n_components=max(2, k), random_state=42)
                self.lex_svd_.fit(M_tf)
            else:
                self.lex_svd_ = None

        if "synt" in blocks:
            dicts = [self.bundle["synt_path_dicts"][i] for i in idxs]
            self.synt_dv_ = DictVectorizer(sparse=True)
            M = self.synt_dv_.fit_transform(dicts)
            df_cnt = np.asarray((M > 0).sum(axis=0)).ravel()
            self.synt_mask_ = df_cnt >= 2
            if not np.any(self.synt_mask_):
                self.synt_mask_ = np.ones(M.shape[1], dtype=bool)
            M = M[:, self.synt_mask_]
            self.synt_tfidf_ = TfidfTransformer(sublinear_tf=True)
            M_tf = self.synt_tfidf_.fit_transform(M)
            if self.use_svd_for_sparse and M_tf.shape[1] > self.svd_dim + 2:
                k = min(self.svd_dim, M_tf.shape[0] - 2, M_tf.shape[1] - 1)
                self.synt_svd_ = TruncatedSVD(n_components=max(2, k), random_state=42)
                self.synt_svd_.fit(M_tf)
            else:
                self.synt_svd_ = None

            self.synt_sc_scaler_ = StandardScaler()
            self.synt_sc_scaler_.fit(self.bundle["X_synt_scalar"][idxs])

        if "morph" in blocks:
            self.morph_scaler_ = StandardScaler()
            self.morph_scaler_.fit(self.bundle["X_morph"][idxs])

        if "w2v" in blocks:
            self.w2v_scaler_ = StandardScaler()
            self.w2v_scaler_.fit(self.bundle["X_w2v"][idxs])

        if "dicta" in blocks:
            self.dicta_scaler_ = StandardScaler()
            self.dicta_scaler_.fit(self.bundle["X_dicta"][idxs])

        return self

    def transform(self, X_idx):
        idxs = np.asarray(X_idx).ravel().astype(int)
        parts = []
        blocks = self.blocks_

        if "lex" in blocks:
            M = self.lex_dv_.transform([self.bundle["lex_dicts"][i] for i in idxs])[:, self.lex_mask_]
            M_tf = self.lex_tfidf_.transform(M)
            if self.lex_svd_ is not None:
                parts.append(self.lex_svd_.transform(M_tf))
            else:
                parts.append(M_tf.toarray() if self.use_svd_for_sparse else M_tf)

        if "synt" in blocks:
            M = self.synt_dv_.transform([self.bundle["synt_path_dicts"][i] for i in idxs])[:, self.synt_mask_]
            M_tf = self.synt_tfidf_.transform(M)
            if self.synt_svd_ is not None:
                parts.append(self.synt_svd_.transform(M_tf))
            else:
                parts.append(M_tf.toarray() if self.use_svd_for_sparse else M_tf)
            parts.append(self.synt_sc_scaler_.transform(self.bundle["X_synt_scalar"][idxs]) * 0.5)

        if "morph" in blocks:
            parts.append(self.morph_scaler_.transform(self.bundle["X_morph"][idxs]) * 0.5)

        if "w2v" in blocks:
            parts.append(self.w2v_scaler_.transform(self.bundle["X_w2v"][idxs]) * 0.35)

        if "dicta" in blocks:
            parts.append(self.dicta_scaler_.transform(self.bundle["X_dicta"][idxs]) * 0.25)

        if self.use_svd_for_sparse:
            return np.hstack([p.toarray() if sparse.issparse(p) else np.asarray(p) for p in parts]).astype(np.float32)

        sparse_parts = [p if sparse.issparse(p) else sparse.csr_matrix(p) for p in parts]
        return sparse.hstack(sparse_parts, format="csr")


def get_classifiers() -> list[tuple[str, object, bool]]:
    """Return list of (name, estimator, needs_dense_svd)."""
    return [
        ("Dummy_Majority", DummyClassifier(strategy="most_frequent"), True),
        ("LogReg", LogisticRegression(C=0.5, max_iter=1500, class_weight="balanced", random_state=42), False),
        ("LinearSVM", LinearSVC(C=0.25, class_weight="balanced", max_iter=3000, random_state=42), False),
        ("RBF_SVM", SVC(C=1.5, kernel="rbf", class_weight="balanced", random_state=42), False),
        ("RandomForest", RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1), True),
        ("HistGradBoost", HistGradientBoostingClassifier(max_depth=4, max_iter=120, learning_rate=0.06, l2_regularization=2.0, random_state=42), True),
        ("MLP", MLPClassifier(hidden_layer_sizes=(64,), alpha=1.0, max_iter=500, early_stopping=False, random_state=42), True),
    ]


def evaluate_suite(
    bundle: dict,
    y: np.ndarray,
    feature_sets: list[str],
    clf_specs: list[tuple[str, object, bool]],
    n_splits: int = 10,
    suite_label: str = "",
) -> tuple[pd.DataFrame, dict[tuple[str, str], np.ndarray]]:
    y = np.asarray(list(y), dtype=object)
    X_idx = np.arange(len(y)).reshape(-1, 1)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    labels_sorted = sorted(np.unique(y).tolist())

    rows = []
    preds_store: dict[tuple[str, str], np.ndarray] = {}

    for fs in feature_sets:
        for clf_name, clf_proto, needs_dense in clf_specs:
            # Avoid running Dummy across every single feature set redundantly
            if clf_name == "Dummy_Majority" and fs != feature_sets[0]:
                continue
            from sklearn.base import clone
            pipe = Pipeline([
                ("feat", LeakFreeVerbFeatureBuilder(bundle, fs, use_svd_for_sparse=needs_dense, svd_dim=35)),
                ("clf", clone(clf_proto)),
            ])
            y_pred = cross_val_predict(pipe, X_idx, y, cv=skf)
            preds_store[(fs, clf_name)] = y_pred

            acc = accuracy_score(y, y_pred)
            mac_p = precision_score(y, y_pred, average="macro", zero_division=0)
            mac_r = recall_score(y, y_pred, average="macro", zero_division=0)
            mac_f1 = f1_score(y, y_pred, average="macro", zero_division=0)
            wt_p = precision_score(y, y_pred, average="weighted", zero_division=0)
            wt_r = recall_score(y, y_pred, average="weighted", zero_division=0)
            wt_f1 = f1_score(y, y_pred, average="weighted", zero_division=0)

            rows.append({
                "suite": suite_label,
                "dataset": bundle["name"],
                "n_verbs": len(y),
                "feature_set": fs,
                "classifier": clf_name,
                "accuracy": round(100.0 * acc, 2),
                "macro_precision": round(100.0 * mac_p, 2),
                "macro_recall": round(100.0 * mac_r, 2),
                "macro_f1": round(100.0 * mac_f1, 2),
                "weighted_precision": round(100.0 * wt_p, 2),
                "weighted_recall": round(100.0 * wt_r, 2),
                "weighted_f1": round(100.0 * wt_f1, 2),
            })

    return pd.DataFrame(rows), preds_store


def extract_top_features(bundle: dict, y: np.ndarray) -> pd.DataFrame:
    """Fit RandomForest + L2 LogisticRegression on Morph + Syntactic (named features)
    to inspect which linguistic features best discriminate A / A-B / B verbs."""
    # Assemble named Morph + Syntactic scalar + top syntactic paths
    dv = DictVectorizer(sparse=False)
    M_paths = dv.fit_transform(bundle["synt_path_dicts"])
    df_cnt = (M_paths > 0).sum(axis=0)
    keep = df_cnt >= 5
    M_paths = M_paths[:, keep]
    path_names = [f"synt:{n}" for n, k in zip(dv.get_feature_names_out(), keep) if k]

    tfidf = TfidfTransformer(sublinear_tf=True)
    M_paths_tf = tfidf.fit_transform(M_paths).toarray()

    X_all = np.hstack([
        StandardScaler().fit_transform(bundle["X_morph"]),
        StandardScaler().fit_transform(bundle["X_synt_scalar"]),
        StandardScaler().fit_transform(M_paths_tf),
    ])
    names = (
        [f"morph:{n}" for n in bundle["morph_names"]]
        + [f"synt_sc:{n}" for n in bundle["synt_scalar_names"]]
        + path_names
    )

    rf = RandomForestClassifier(n_estimators=500, max_depth=8, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1)
    rf.fit(X_all, y)

    lr = LogisticRegression(C=0.3, max_iter=1500, class_weight="balanced", random_state=42)
    lr.fit(X_all, y)
    classes = list(lr.classes_)

    rows = []
    for idx, fname in enumerate(names):
        row = {
            "feature": fname,
            "rf_importance": round(float(rf.feature_importances_[idx]), 5),
        }
        for c_i, cls in enumerate(classes):
            row[f"lr_coef_{cls}"] = round(float(lr.coef_[c_i, idx]), 4)
        # Identify which class this feature most strongly predicts positively
        best_c_i = int(np.argmax(lr.coef_[:, idx]))
        row["top_class"] = classes[best_c_i]
        rows.append(row)

    feat_df = pd.DataFrame(rows).sort_values("rf_importance", ascending=False)
    return feat_df


def setup_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.02)
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False


def plot_fig7_1(res_a: pd.DataFrame) -> None:
    sub = res_a[res_a["classifier"] != "Dummy_Majority"]
    clf_order = ["LogReg", "LinearSVM", "RBF_SVM", "RandomForest", "HistGradBoost", "MLP"]

    piv_f1 = sub.pivot(index="feature_set", columns="classifier", values="macro_f1").reindex(index=FEATURE_SETS, columns=clf_order)
    piv_acc = sub.pivot(index="feature_set", columns="classifier", values="accuracy").reindex(index=FEATURE_SETS, columns=clf_order)

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.4))
    sns.heatmap(piv_f1, annot=True, fmt=".1f", cmap="YlGnBu", vmin=25, vmax=75, cbar_kws={"label": "Macro-F1 (%)"}, ax=axes[0])
    axes[0].set_title("A. 10-Fold Stratified CV: Macro-F1 (%)")
    axes[0].set_xlabel("Classifier")
    axes[0].set_ylabel("Feature Representation")

    sns.heatmap(piv_acc, annot=True, fmt=".1f", cmap="YlOrRd", vmin=35, vmax=80, cbar_kws={"label": "Accuracy (%)"}, ax=axes[1])
    axes[1].set_title("B. 10-Fold Stratified CV: Accuracy (%)")
    axes[1].set_xlabel("Classifier")
    axes[1].set_ylabel("")
    axes[1].set_yticklabels([])

    dummy_row = res_a[res_a["classifier"] == "Dummy_Majority"].iloc[0]
    fig.suptitle(
        f"Phase 7 (§7): Gold D&D-177 Verb Classification (3-Class: A / A-B / B, N={int(dummy_row['n_verbs'])})\n"
        f"[Majority Baseline: Accuracy = {dummy_row['accuracy']:.1f}%, Macro-F1 = {dummy_row['macro_f1']:.1f}%]",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_1_feature_classifier_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig7_2(res_b: pd.DataFrame, per_cls_df: pd.DataFrame, res_d: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))

    # Panel A: Corpus Dependence (best Macro-F1 across classifiers per feature set for All vs Mikra vs Modern)
    fs_short = ["Lexical", "Morphological", "Syntactic", "Word2Vec", "DictaBERT", "Morph+Synt", "All_Linguistic"]
    best_b = res_b[res_b["classifier"] != "Dummy_Majority"].groupby(["dataset", "feature_set"])["macro_f1"].max().reset_index()
    ds_map = [
        ("dd177_all_periods", "All 5 Periods", "#2563EB"),
        ("dd177_mikra_only", "Mikra Only", "#8B4513"),
        ("dd177_modern_only", "Modern Only", "#059669"),
    ]
    x = np.arange(len(fs_short))
    w = 0.26
    for i, (ds_key, lbl, col) in enumerate(ds_map):
        vals = [
            float(best_b[(best_b["dataset"] == ds_key) & (best_b["feature_set"] == fs)]["macro_f1"].iloc[0])
            if len(best_b[(best_b["dataset"] == ds_key) & (best_b["feature_set"] == fs)]) else 0.0
            for fs in fs_short
        ]
        axes[0].bar(x + (i - 1) * w, vals, width=w, color=col, alpha=0.88, label=lbl)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f.replace("Morphological", "Morph").replace("All_Linguistic", "All_Ling") for f in fs_short], rotation=28, ha="right")
    axes[0].set_ylabel("Best 10-Fold Macro-F1 (%)")
    axes[0].set_title("A. Corpus Dependence (D&D-177 3-Class)")
    axes[0].legend(frameon=True, fontsize=8.5)

    # Panel B: Per-Class F1 (A vs A/B vs B) across key feature sets (Benchmark A)
    pc_sub = per_cls_df[per_cls_df["feature_set"].isin(["Lexical", "Morphological", "Syntactic", "Word2Vec", "DictaBERT", "Morph+Synt", "All_Linguistic"])]
    cls_order = ["A", "A/B", "B"]
    cls_cols = {"A": "#2563EB", "A/B": "#7C3AED", "B": "#DC2626"}
    x2 = np.arange(len(fs_short))
    for i, c in enumerate(cls_order):
        vals = [
            float(pc_sub[(pc_sub["feature_set"] == fs) & (pc_sub["verb_class"] == c)]["f1"].iloc[0])
            if len(pc_sub[(pc_sub["feature_set"] == fs) & (pc_sub["verb_class"] == c)]) else 0.0
            for fs in fs_short
        ]
        axes[1].bar(x2 + (i - 1) * w, vals, width=w, color=cls_cols[c], alpha=0.88, label=f"Class {c}")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([f.replace("Morphological", "Morph").replace("All_Linguistic", "All_Ling") for f in fs_short], rotation=28, ha="right")
    axes[1].set_ylabel("Class F1 (%) [Best Classifier]")
    axes[1].set_title("B. Performance by Verb Class (A vs. A/B vs. B)")
    axes[1].legend(frameon=True, fontsize=8.5)

    # Panel C: Expanded Modern Hebrew 4-Class Benchmark (N=1,008)
    best_d = res_d[res_d["classifier"] != "Dummy_Majority"].groupby("feature_set")[["accuracy", "macro_f1", "weighted_f1"]].max().reindex(FEATURE_SETS)
    y3 = np.arange(len(FEATURE_SETS))
    axes[2].barh(y3 - 0.18, best_d["macro_f1"], height=0.35, color="#059669", alpha=0.9, label="Macro-F1 (%)")
    axes[2].barh(y3 + 0.18, best_d["accuracy"], height=0.35, color="#6366F1", alpha=0.82, label="Accuracy (%)")
    axes[2].set_yticks(y3)
    axes[2].set_yticklabels(FEATURE_SETS, fontsize=8.5)
    axes[2].invert_yaxis()
    axes[2].set_xlabel("10-Fold CV Score (%)")
    axes[2].set_title("C. Expanded Modern Lexicon (4-Class, N=1,008)")
    axes[2].legend(frameon=True, fontsize=8.5, loc="lower right")

    fig.suptitle("Phase 7 Analysis: Corpus Dependence, Verb-Class Difficulty & Expanded Lexicon Scaling", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_2_corpus_and_task_comparison.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig7_3(feat_df: pd.DataFrame) -> None:
    top20 = feat_df.head(20).iloc[::-1].copy()
    cls_cols = {"A": "#2563EB", "A/B": "#7C3AED", "B": "#DC2626"}
    colors = [cls_cols.get(c, "#6B7280") for c in top20["top_class"]]

    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    ax.barh(range(len(top20)), top20["rf_importance"], color=colors, alpha=0.88, edgecolor="#1F2937", linewidth=0.5)
    ax.set_yticks(range(len(top20)))
    ax.set_yticklabels([f"{r.feature}  [→ {r.top_class}]" for r in top20.itertuples()], fontsize=9)
    ax.set_xlabel("Random Forest Feature Importance (Gini)")
    ax.set_title("Top 20 Linguistic Features Discriminating D&D-177 Verb Classes (Morphological + Syntactic)\nColor = Class with Highest Positive Logistic Coefficient", fontsize=11.5, fontweight="bold")

    # Legend patches
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=cls_cols[c], label=f"Predicts Class {c}") for c in ("A", "A/B", "B")]
    ax.legend(handles=handles, frameon=True, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_3_top_predictive_features.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    setup_plot_style()

    clf_specs = get_classifiers()

    def load_bundle(name: str) -> dict:
        with (FEAT_DIR / f"{name}.pkl").open("rb") as f:
            return pickle.load(f)

    b_all = load_bundle("dd177_all_periods")
    b_mik = load_bundle("dd177_mikra_only")
    b_mod = load_bundle("dd177_modern_only")
    b_exp = load_bundle("expanded_modern_all")

    # =========================================================================
    # BENCHMARK A: Primary Gold D&D-177 (All 5 Periods, 3-class A / A-B / B)
    # =========================================================================
    print("=== BENCHMARK A: Gold D&D-177 (All 5 Periods, 3-class, 10-fold CV) ===")
    y_all = np.asarray(b_all["meta"]["label_3class"].tolist(), dtype=object)
    res_a, preds_a = evaluate_suite(b_all, y_all, FEATURE_SETS, clf_specs, n_splits=10, suite_label="DD177_3Class_All")
    res_a.to_csv(TABLES_DIR / "phase7_benchmarkA_dd177_all_10fold.csv", index=False, encoding="utf-8-sig")

    # Best classifier per feature set
    best_a = res_a[res_a["classifier"] != "Dummy_Majority"].sort_values("macro_f1", ascending=False).groupby("feature_set", as_index=False).first()
    best_a = best_a.set_index("feature_set").reindex(FEATURE_SETS).reset_index()
    print(best_a[["feature_set", "classifier", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]].to_string(index=False))

    # Per-class metrics for the best classifier of each feature set
    per_cls_rows = []
    for r in best_a.itertuples():
        yp = preds_a[(r.feature_set, r.classifier)]
        p_c, r_c, f1_c, s_c = precision_recall_fscore_support(y_all, yp, labels=["A", "A/B", "B"], zero_division=0)
        for cls, pv, rv, fv, sv in zip(["A", "A/B", "B"], p_c, r_c, f1_c, s_c):
            per_cls_rows.append({
                "feature_set": r.feature_set,
                "best_classifier": r.classifier,
                "verb_class": cls,
                "support": int(sv),
                "precision": round(100.0 * pv, 2),
                "recall": round(100.0 * rv, 2),
                "f1": round(100.0 * fv, 2),
            })
    per_cls_df = pd.DataFrame(per_cls_rows)
    per_cls_df.to_csv(TABLES_DIR / "phase7_per_class_metrics.csv", index=False, encoding="utf-8-sig")

    # Print overall champion + confusion matrix
    champ = res_a[res_a["classifier"] != "Dummy_Majority"].sort_values(["macro_f1", "accuracy"], ascending=False).iloc[0]
    yp_champ = preds_a[(champ["feature_set"], champ["classifier"])]
    cm_champ = pd.DataFrame(
        confusion_matrix(y_all, yp_champ, labels=["A", "A/B", "B"]),
        index=["Gold_A", "Gold_A/B", "Gold_B"],
        columns=["Pred_A", "Pred_A/B", "Pred_B"],
    )
    print(f"\nCHAMPION (Benchmark A): {champ['feature_set']} + {champ['classifier']} -> Acc={champ['accuracy']}%, Macro-F1={champ['macro_f1']}%, Weighted-F1={champ['weighted_f1']}%")
    print(cm_champ.to_string())

    # =========================================================================
    # BENCHMARK B: Corpus Dependence (Mikra-only vs Modern-only vs All-Periods)
    # =========================================================================
    print("\n=== BENCHMARK B: Corpus Dependence (Mikra-only vs Modern-only vs All) ===")
    fs_core = ["Lexical", "Morphological", "Syntactic", "Word2Vec", "DictaBERT", "Morph+Synt", "All_Linguistic"]
    res_mik, _ = evaluate_suite(b_mik, b_mik["meta"]["label_3class"].values, fs_core, clf_specs, n_splits=10, suite_label="DD177_MikraOnly")
    res_mod, _ = evaluate_suite(b_mod, b_mod["meta"]["label_3class"].values, fs_core, clf_specs, n_splits=10, suite_label="DD177_ModernOnly")
    res_b = pd.concat([res_a[res_a["feature_set"].isin(fs_core)], res_mik, res_mod], ignore_index=True)
    res_b.to_csv(TABLES_DIR / "phase7_benchmarkB_corpus_comparison.csv", index=False, encoding="utf-8-sig")
    piv_b = res_b[res_b["classifier"] != "Dummy_Majority"].groupby(["dataset", "feature_set"])["macro_f1"].max().unstack(0)[["dd177_all_periods", "dd177_mikra_only", "dd177_modern_only"]].reindex(fs_core)
    print(piv_b.round(2).to_string())

    # =========================================================================
    # BENCHMARK C: Binary Cluster (A/(B) vs B — Doron & Dubnov §8.2 Boundary)
    # =========================================================================
    print("\n=== BENCHMARK C: Binary Cluster A/(B) vs B (D&D §8.2 Boundary, 10-fold CV) ===")
    y_bin = b_all["meta"]["label_cluster"].values
    res_c, _ = evaluate_suite(b_all, y_bin, FEATURE_SETS, clf_specs, n_splits=10, suite_label="DD177_Binary_AB_vs_B")
    res_c.to_csv(TABLES_DIR / "phase7_benchmarkC_dd177_binary_cluster.csv", index=False, encoding="utf-8-sig")
    best_c = res_c[res_c["classifier"] != "Dummy_Majority"].sort_values("macro_f1", ascending=False).groupby("feature_set", as_index=False).first()
    best_c = best_c.set_index("feature_set").reindex(FEATURE_SETS).reset_index()
    print(best_c[["feature_set", "classifier", "accuracy", "macro_f1", "weighted_f1"]].to_string(index=False))

    # =========================================================================
    # BENCHMARK D: Expanded Modern Hebrew Lexicon (Phase 6, N=1,008, 4-Class)
    # =========================================================================
    print("\n=== BENCHMARK D: Expanded Modern Lexicon (4-Class, N=1,008, 10-fold CV) ===")
    y_exp = b_exp["meta"]["label_4class"].values
    # Use 5-class-safe fast classifiers + full 10-fold CV
    res_d, _ = evaluate_suite(b_exp, y_exp, FEATURE_SETS, clf_specs, n_splits=10, suite_label="Expanded_Modern_4Class")
    res_d.to_csv(TABLES_DIR / "phase7_benchmarkD_expanded_modern_4class.csv", index=False, encoding="utf-8-sig")
    best_d = res_d[res_d["classifier"] != "Dummy_Majority"].sort_values("macro_f1", ascending=False).groupby("feature_set", as_index=False).first()
    best_d = best_d.set_index("feature_set").reindex(FEATURE_SETS).reset_index()
    print(best_d[["feature_set", "classifier", "accuracy", "macro_f1", "weighted_f1"]].to_string(index=False))

    # =========================================================================
    # FEATURE IMPORTANCE (Morph + Syntactic on D&D-177)
    # =========================================================================
    feat_df = extract_top_features(b_all, y_all)
    feat_df.to_csv(TABLES_DIR / "phase7_top_predictive_features.csv", index=False, encoding="utf-8-sig")
    print("\n=== TOP 15 PREDICTIVE LINGUISTIC FEATURES (D&D-177 3-Class) ===")
    print(feat_df.head(15).to_string(index=False))

    # Figures
    plot_fig7_1(res_a)
    plot_fig7_2(res_b, per_cls_df, res_d)
    plot_fig7_3(feat_df)
    print(f"\nGenerated 3 Phase 7 figures in {FIG_DIR} and 6 CSV tables in {TABLES_DIR}.")


if __name__ == "__main__":
    main()
