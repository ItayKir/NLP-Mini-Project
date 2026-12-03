"""Phase 8 (§8) — Task 4: Contextualized DictaBERT Verb Embeddings vs. Static Embeddings & ML.

Extracts contextualized last-layer hidden states from our local offline
`models/dictabert-tiny-joint` BERT encoder at the exact verb token position across
real corpus sentences (up to 40 sentences per verb from `phase5_dd_occurrences.parquet`),
averages them into a 312-d contextual verb embedding, and evaluates them using the
EXACT same leak-free 10-fold Stratified CV protocol from Phase 7:
  - Contextual DictaBERT alone
  - Contextual DictaBERT + Syntactic
  - Contextual DictaBERT + All_Linguistic
on BOTH Benchmark A (3-class A / A-B / B) and Benchmark C (Binary A/(B) vs B)!

Outputs:
  - data/curated/phase7_features/dd177_contextual_dictabert.npy
  - results/tables/phase8_task4_contextual_dictabert_cv.csv
"""

from __future__ import annotations

import pickle
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, ".")
from src.classifiers.train_eval_classifiers import (
    LeakFreeVerbFeatureBuilder,
    get_classifiers,
)

warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

MODEL_DIR = Path("models/dictabert-tiny-joint")
OCC_PATH = Path("data/curated/phase5_dd_occurrences.parquet")
FEAT_DIR = Path("data/curated/phase7_features")
TABLES_DIR = Path("results/tables")

MAX_SENTS_PER_VERB = 40
BATCH_SIZE = 32


def extract_contextual_embeddings(bundle: dict) -> np.ndarray:
    """Compute 312-d mean contextualized DictaBERT verb embeddings for each verb in bundle."""
    cache_path = FEAT_DIR / "dd177_contextual_dictabert.npy"
    if cache_path.exists():
        arr = np.load(cache_path)
        if arr.shape[0] == len(bundle["keys"]):
            print(f"Loaded cached contextual embeddings: {arr.shape}")
            return arr

    occ = pd.read_parquet(
        OCC_PATH,
        columns=["dd_id", "verb_surface", "frame_completeness", "text"],
    )
    # Prioritize ditransitive sentences first so embeddings capture argument structure!
    occ["prio"] = occ["frame_completeness"].map(
        {"ditransitive": 0, "double_obj": 0, "partial_obj": 1, "partial_obl": 1, "none": 2}
    ).fillna(3)
    occ = occ.sort_values("prio")

    keys_int = [int(k) for k in bundle["keys"]]
    key_to_row = {k: i for i, k in enumerate(keys_int)}

    # Collect up to MAX_SENTS_PER_VERB (text, verb_surface, row_idx) samples per verb
    samples: list[tuple[str, str, int]] = []
    per_verb_cnt: dict[int, int] = defaultdict(int)
    for r in occ.itertuples(index=False):
        dd_i = int(r.dd_id)
        if dd_i not in key_to_row:
            continue
        if per_verb_cnt[dd_i] >= MAX_SENTS_PER_VERB:
            continue
        txt = str(r.text).strip()
        if not txt:
            continue
        per_verb_cnt[dd_i] += 1
        samples.append((txt, str(r.verb_surface), key_to_row[dd_i]))

    print(f"Extracting contextual DictaBERT embeddings from {len(samples):,} verb occurrences across {len(keys_int)} verbs...")
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True, local_files_only=True)
    full_mdl = AutoModel.from_pretrained(str(MODEL_DIR), trust_remote_code=True, local_files_only=True)
    bert = full_mdl.bert
    bert.eval()
    hidden_dim = int(full_mdl.config.hidden_size)

    # Sort samples by text length for fast CPU batching
    samples.sort(key=lambda x: len(x[0]))

    sum_vecs = np.zeros((len(keys_int), hidden_dim), dtype=np.float64)
    counts = np.zeros(len(keys_int), dtype=np.int32)

    t0 = time.perf_counter()
    with torch.inference_mode():
        for start in tqdm(range(0, len(samples), BATCH_SIZE), desc="DictaBERT-ctx"):
            batch = samples[start : start + BATCH_SIZE]
            texts = [b[0] for b in batch]
            enc = tok(
                texts,
                padding=True,
                truncation=True,
                max_length=256,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            offsets = enc.pop("offset_mapping").tolist()
            out = bert(**enc).last_hidden_state.cpu().numpy()  # [B, L, 312]

            for bi, (txt, v_surf, row_i) in enumerate(batch):
                # Locate verb surface substring in text and pool its WordPiece hidden states
                char_start = txt.find(v_surf)
                if char_start >= 0:
                    char_end = char_start + len(v_surf)
                    wp_idxs = [
                        ti for ti, (s, e) in enumerate(offsets[bi])
                        if e > s and s < char_end and e > char_start
                    ]
                else:
                    wp_idxs = []

                if wp_idxs:
                    vec = out[bi, wp_idxs, :].mean(axis=0)
                else:
                    # Fallback: mean-pool non-special tokens (excluding [CLS] & [SEP]/pad)
                    valid_idxs = [ti for ti, (s, e) in enumerate(offsets[bi]) if e > s]
                    vec = out[bi, valid_idxs, :].mean(axis=0) if valid_idxs else out[bi, 0, :]

                sum_vecs[row_i] += vec
                counts[row_i] += 1

    # Fallback to static DictaBERT embedding for any verb with 0 pooled samples
    ctx_vecs = np.zeros((len(keys_int), hidden_dim), dtype=np.float32)
    for i in range(len(keys_int)):
        if counts[i] > 0:
            ctx_vecs[i] = (sum_vecs[i] / counts[i]).astype(np.float32)
        else:
            ctx_vecs[i] = bundle["X_dicta"][i]

    np.save(cache_path, ctx_vecs)
    dt = time.perf_counter() - t0
    print(f"Extracted {ctx_vecs.shape} contextual embeddings in {dt:.1f}s (mean {counts.mean():.1f} sents/verb) -> {cache_path}")
    return ctx_vecs


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    with (FEAT_DIR / "dd177_all_periods.pkl").open("rb") as f:
        bundle = pickle.load(f)

    X_ctx = extract_contextual_embeddings(bundle)

    # Create a shadow bundle where X_dicta is replaced by contextualized DictaBERT embeddings
    bundle_ctx = dict(bundle)
    bundle_ctx["X_dicta"] = X_ctx

    clf_specs = [c for c in get_classifiers() if c[0] != "Dummy_Majority"]
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    tasks = [
        ("3Class_A_AB_B", np.asarray(bundle["meta"]["label_3class"].tolist(), dtype=object)),
        ("Binary_AB_vs_B", np.asarray(bundle["meta"]["label_cluster"].tolist(), dtype=object)),
    ]
    eval_modes = [
        ("Static_Word2Vec", bundle, "Word2Vec"),
        ("Static_DictaBERT", bundle, "DictaBERT"),
        ("Contextual_DictaBERT", bundle_ctx, "DictaBERT"),
        ("All_Ling+Static_DictaBERT", bundle, "All_Ling+DictaBERT"),
        ("All_Ling+Ctx_DictaBERT", bundle_ctx, "All_Ling+DictaBERT"),
        ("Syntactic_Only", bundle, "Syntactic"),
    ]

    rows = []
    for task_name, y in tasks:
        X_idx = np.arange(len(y)).reshape(-1, 1)
        for rep_name, b_use, fs_key in eval_modes:
            for clf_name, clf_proto, needs_dense in clf_specs:
                pipe = Pipeline([
                    ("feat", LeakFreeVerbFeatureBuilder(b_use, fs_key, use_svd_for_sparse=needs_dense, svd_dim=35)),
                    ("clf", clone(clf_proto)),
                ])
                yp = cross_val_predict(pipe, X_idx, y, cv=skf)
                rows.append({
                    "task": task_name,
                    "representation": rep_name,
                    "classifier": clf_name,
                    "accuracy": round(100.0 * accuracy_score(y, yp), 2),
                    "macro_precision": round(100.0 * precision_score(y, yp, average="macro", zero_division=0), 2),
                    "macro_recall": round(100.0 * recall_score(y, yp, average="macro", zero_division=0), 2),
                    "macro_f1": round(100.0 * f1_score(y, yp, average="macro", zero_division=0), 2),
                    "weighted_f1": round(100.0 * f1_score(y, yp, average="weighted", zero_division=0), 2),
                })

    res_df = pd.DataFrame(rows)
    res_df.to_csv(TABLES_DIR / "phase8_task4_contextual_dictabert_cv.csv", index=False, encoding="utf-8-sig")

    print("\n=== PHASE 8 TASK 4: CONTEXTUAL VS STATIC EMBEDDINGS (10-FOLD CV BEST PER REP) ===")
    for task_name, _ in tasks:
        print(f"\n--- {task_name} ---")
        sub = res_df[res_df["task"] == task_name].sort_values("macro_f1", ascending=False).groupby("representation", as_index=False).first()
        sub = sub.sort_values("macro_f1", ascending=False)
        print(sub[["representation", "classifier", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]].to_string(index=False))


if __name__ == "__main__":
    main()
