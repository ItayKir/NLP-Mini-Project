"""Phase 7 (§7) — Step 1: Feature Engineering & Embedding Extraction.

Builds verb-level feature representations across our parsed corpora for:
  - Dataset 1 (Gold D&D 177): All 5 periods combined, Mikra-only, and Modern-only
    (enabling direct corpus-dependence analysis!).
  - Dataset 2 (Phase 6 Expanded Modern Hebrew): All 1,008 eligible Modern verbs
    (4-class: Non_Locative_Other / A / A-B / B) and its 263-verb locative subset.

Feature families built per verb (strictly zero label leakage):
  1. Lexical: context lemmas (window ±3) + syntactic child lemmas (saved as token bags for in-fold TF-IDF)
  2. Morphological: verb's own morph profile (binyan, passive rate, tense, person, gender, number,
     suffix/prefix rates) + adjacent/child neighbors' morph profile (POS, definiteness, suffixes, prefixes)
  3. Syntactic: dependency tree paths rooted at the verb (subcat frames, dep_func+POS, obl+preposition
     paths, 2-hop paths, incoming dep_func, valency, subtree depth, VS order rate)
  4. Word2Vec (100-d Skip-Gram trained on all 2.4M lemmatized corpus tokens via gensim)
  5. DictaBERT (312-d pretrained Hebrew word embeddings from local models/dictabert-tiny-joint)

Outputs saved to `data/curated/phase7_features/`.
"""

from __future__ import annotations

import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from gensim.models import Word2Vec
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, ".")
from src.locative.expand_scope import infer_binyan_from_lemma
from src.locative.extract_frames import get_obl_preposition, is_definite_arg
from src.locative.verb_matcher import DoronDubnovMatcher

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PARSED_DIR = Path("data/parsed")
MODEL_DIR = Path("models/dictabert-tiny-joint")
W2V_PATH = Path("models/hebrew_lemma_w2v.model")
FEAT_DIR = Path("data/curated/phase7_features")

ALL_SHARDS = [
    "mikra__tanakh",
    "hazal__mishnah",
    "hazal__tosefta",
    "hazal__midrash_tannaitic",
    "hazal__midrash_aggadah",
    "medieval__rambam",
    "medieval__musar",
    "medieval__thought",
    "haskala__haskala",
    "modern__news",
    "modern__literary_original",
    "modern__literary_translated",
    "modern__kneset",
    "modern__medical",
    "modern__blogs",
    "modern__tapuz",
]
MIKRA_SHARDS = ["mikra__tanakh"]
MODERN_SHARDS = [s for s in ALL_SHARDS if s.startswith("modern__")]


def train_or_load_word2vec(shards: list[str], vector_size: int = 100) -> Word2Vec:
    """Train a 100-d Skip-Gram Word2Vec model on all lemmatized sentences (or load cached)."""
    if W2V_PATH.exists():
        print(f"Loading cached Word2Vec from {W2V_PATH}...")
        return Word2Vec.load(str(W2V_PATH))

    print("Training 100-d Skip-Gram Word2Vec on all 108,204 lemmatized sentences (2.4M tokens)...")
    sentences: list[list[str]] = []
    for shard in shards:
        t_df = pd.read_parquet(
            PARSED_DIR / f"{shard}__tokens.parquet",
            columns=["sent_id", "token", "lex", "pos"],
        )
        t_df = t_df[t_df["pos"] != "PUNCT"]
        sid_arr = t_df["sent_id"].values
        eff_lex = t_df["lex"].where(t_df["lex"] != "[BLANK]", t_df["token"]).tolist()
        change_pts = np.flatnonzero(sid_arr[1:] != sid_arr[:-1]) + 1
        starts = np.concatenate(([0], change_pts))
        ends = np.concatenate((change_pts, [len(t_df)]))
        for st, en in zip(starts, ends):
            if en - st >= 2:
                sentences.append(eff_lex[st:en])

    w2v = Word2Vec(
        sentences=sentences,
        vector_size=vector_size,
        window=5,
        min_count=3,
        sg=1,          # Skip-Gram works best for rarer verbs
        negative=10,
        epochs=8,
        workers=4,
        seed=42,
    )
    W2V_PATH.parent.mkdir(parents=True, exist_ok=True)
    w2v.save(str(W2V_PATH))
    print(f"Trained Word2Vec: vocab={len(w2v.wv):,}, dim={vector_size} -> saved to {W2V_PATH}")
    return w2v


def load_dictabert_embedding_lookup():
    """Load DictaBERT's pretrained 312-d word embedding matrix + tokenizer locally."""
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True, local_files_only=True)
    mdl = AutoModel.from_pretrained(str(MODEL_DIR), trust_remote_code=True, local_files_only=True)
    emb_weight = mdl.bert.embeddings.word_embeddings.weight.detach().cpu().numpy()
    return tok, emb_weight


def get_dictabert_vec(lemmas: list[str], tok, emb_weight: np.ndarray) -> np.ndarray:
    """Average DictaBERT subword embeddings across candidate lemma spellings."""
    vecs = []
    for lem in lemmas:
        if not lem:
            continue
        ids = tok.encode(lem, add_special_tokens=False)
        if ids:
            vecs.append(emb_weight[ids].mean(axis=0))
    if not vecs:
        return np.zeros(emb_weight.shape[1], dtype=np.float32)
    return np.mean(vecs, axis=0).astype(np.float32)


def get_w2v_vec(lemmas: list[str], w2v: Word2Vec) -> tuple[np.ndarray, bool]:
    """Lookup/average Word2Vec embeddings across candidate lemma forms; returns (vec, in_vocab)."""
    vecs = [w2v.wv[lem] for lem in lemmas if lem in w2v.wv]
    if not vecs:
        return np.zeros(w2v.vector_size, dtype=np.float32), False
    return np.mean(vecs, axis=0).astype(np.float32), True


def subtree_depth_from(root: int, children_map: dict[int, list[int]]) -> int:
    max_d = 1
    stack = [(root, 1)]
    seen = set()
    while stack:
        n, d = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        if d > max_d:
            max_d = d
        for ch in children_map.get(n, ()):
            if ch not in seen:
                stack.append((ch, d + 1))
    return max_d


def extract_verb_features_over_shards(
    shards: list[str],
    mode: str,
    matcher: DoronDubnovMatcher | None = None,
    target_lemmas: set[str] | None = None,
) -> dict[str, dict]:
    """Accumulate raw Lexical, Morphological, and Syntactic feature counts per verb key.

    mode == 'dd': keys are str(dd_id) matched via DoronDubnovMatcher.
    mode == 'lemma': keys are verb_lemma strings in target_lemmas.
    """
    acc: dict[str, dict] = defaultdict(lambda: {
        "n_occ": 0,
        "lex_tokens": Counter(),
        "synt_paths": Counter(),
        # Verb own morph
        "v_tense": Counter(),
        "v_person": Counter(),
        "v_gender": Counter(),
        "v_number": Counter(),
        "v_pref": Counter(),
        "v_suffix": 0,
        "v_passive": 0,
        "v_binyan_obs": Counter(),
        # Neighbor morph (window ±2 + direct children)
        "nb_pos": Counter(),
        "nb_pref": Counter(),
        "nb_def": 0,
        "nb_poss_suff": 0,
        "nb_count": 0,
        "child_pos": Counter(),
        "child_def_obj": 0,
        "child_indef_obj": 0,
        "child_def_obl": 0,
        "child_indef_obl": 0,
        # Structural syntax scalars
        "sum_valency": 0,
        "sum_subdepth": 0,
        "n_sv": 0,
        "n_vs": 0,
        "n_has_obj": 0,
        "n_has_obl": 0,
        "n_has_ditrans": 0,
        "n_double_obj": 0,
        "n_has_clitic_obj": 0,
        "v_inc_deprel": Counter(),
    })

    for shard in shards:
        t_df = pd.read_parquet(
            PARSED_DIR / f"{shard}__tokens.parquet",
            columns=[
                "sent_id", "tok_idx", "token", "lex", "pos", "dep_head_idx",
                "dep_func", "seg", "prefixes", "has_suffix", "gender",
                "number", "person", "tense", "ner",
            ],
        )
        sid_arr = t_df["sent_id"].values
        change_pts = np.flatnonzero(sid_arr[1:] != sid_arr[:-1]) + 1
        starts = np.concatenate(([0], change_pts))
        ends = np.concatenate((change_pts, [len(t_df)]))

        c_tok_idx = t_df["tok_idx"].tolist()
        c_token = t_df["token"].tolist()
        c_lex = t_df["lex"].tolist()
        c_pos = t_df["pos"].astype(str).tolist()
        c_head = t_df["dep_head_idx"].tolist()
        c_dep = t_df["dep_func"].astype(str).tolist()
        c_seg = t_df["seg"].tolist()
        c_pref = t_df["prefixes"].astype(str).tolist()
        c_suff = t_df["has_suffix"].tolist()
        c_gen = t_df["gender"].astype(str).tolist()
        c_num = t_df["number"].astype(str).tolist()
        c_per = t_df["person"].astype(str).tolist()
        c_tense = t_df["tense"].astype(str).tolist()
        c_ner = t_df["ner"].astype(str).tolist()

        for st, en in zip(starts, ends):
            hits: list[tuple[int, str, bool]] = []
            for k in range(st, en):
                if c_pos[k] != "VERB":
                    continue
                if mode == "dd" and matcher is not None:
                    ent, _ = matcher.match(c_lex[k], c_token[k], c_seg[k], c_pos[k])
                    if ent is not None:
                        hits.append((k - st, str(ent.dd_id), ent.is_passive_form))
                elif mode == "lemma" and target_lemmas is not None:
                    lx = c_lex[k]
                    if lx in target_lemmas:
                        hits.append((k - st, lx, False))
            if not hits:
                continue

            sent_len = en - st
            sent_tokens = [
                {
                    "tok_idx": c_tok_idx[k],
                    "token": c_token[k],
                    "lex": c_lex[k],
                    "pos": c_pos[k],
                    "dep_head_idx": c_head[k],
                    "dep_func": c_dep[k],
                    "seg": c_seg[k],
                    "prefixes": c_pref[k],
                    "has_suffix": c_suff[k],
                    "gender": c_gen[k],
                    "number": c_num[k],
                    "person": c_per[k],
                    "tense": c_tense[k],
                    "ner": c_ner[k],
                }
                for k in range(st, en)
            ]
            children_map: dict[int, list[int]] = defaultdict(list)
            for i_loc, tok in enumerate(sent_tokens):
                h = tok["dep_head_idx"]
                if 0 <= h < sent_len:
                    children_map[h].append(i_loc)

            for v_idx, key, is_pass in hits:
                vt = sent_tokens[v_idx]
                rec = acc[key]
                rec["n_occ"] += 1

                # --- 1. Own morphological features ---
                if vt["tense"]:
                    rec["v_tense"][vt["tense"]] += 1
                if vt["person"]:
                    rec["v_person"][vt["person"]] += 1
                if vt["gender"]:
                    rec["v_gender"][vt["gender"]] += 1
                if vt["number"]:
                    rec["v_number"][vt["number"]] += 1
                if vt["prefixes"]:
                    for p in vt["prefixes"].split("|"):
                        rec["v_pref"][p] += 1
                if vt["has_suffix"]:
                    rec["v_suffix"] += 1
                    rec["n_has_clitic_obj"] += 1
                if is_pass:
                    rec["v_passive"] += 1
                if vt["lex"] and vt["lex"] != "[BLANK]":
                    rec["v_binyan_obs"][infer_binyan_from_lemma(vt["lex"], 1.0 if vt["tense"] == "Pres" else 0.0)] += 1

                # --- 2. Lexical context window (±3) & neighbor morphology (±2) ---
                for offset in (-3, -2, -1, 1, 2, 3):
                    ni = v_idx + offset
                    if 0 <= ni < sent_len:
                        nt = sent_tokens[ni]
                        if nt["pos"] == "PUNCT":
                            continue
                        nlex = nt["lex"] if (nt["lex"] and nt["lex"] != "[BLANK]") else nt["token"]
                        rec["lex_tokens"][f"win:{nlex}"] += 1
                        if abs(offset) <= 2:
                            rec["nb_count"] += 1
                            rec["nb_pos"][nt["pos"]] += 1
                            if "DET" in nt["prefixes"]:
                                rec["nb_def"] += 1
                            if nt["has_suffix"]:
                                rec["nb_poss_suff"] += 1
                            if nt["prefixes"]:
                                for p in nt["prefixes"].split("|"):
                                    rec["nb_pref"][p] += 1

                # --- 3. Syntactic dependency tree paths rooted at verb ---
                rec["v_inc_deprel"][vt["dep_func"]] += 1
                rec["synt_paths"][f"inc:{vt['dep_func']}"] += 1

                kids = children_map.get(v_idx, [])
                rec["sum_valency"] += len(kids)
                rec["sum_subdepth"] += subtree_depth_from(v_idx, children_map)

                core_frame = []
                n_obj_here = 0
                n_obl_here = 0

                for c in kids:
                    ct = sent_tokens[c]
                    cdep = ct["dep_func"]
                    cpos = ct["pos"]
                    if cpos == "PUNCT":
                        continue
                    clex = ct["lex"] if (ct["lex"] and ct["lex"] != "[BLANK]") else ct["token"]
                    rec["child_pos"][cpos] += 1
                    rec["lex_tokens"][f"{cdep}:{clex}"] += 1
                    rec["synt_paths"][f"ch:{cdep}|{cpos}"] += 1

                    # Word order SV vs VS
                    if cdep in ("nsubj", "nsubj:pass"):
                        if c < v_idx:
                            rec["n_sv"] += 1
                        else:
                            rec["n_vs"] += 1
                        core_frame.append("nsubj")

                    elif cdep == "obj":
                        n_obj_here += 1
                        core_frame.append("obj")
                        is_d = is_definite_arg(c, sent_tokens, children_map)
                        if is_d:
                            rec["child_def_obj"] += 1
                            rec["synt_paths"]["obj:DEF"] += 1
                        else:
                            rec["child_indef_obj"] += 1
                            rec["synt_paths"]["obj:INDEF"] += 1
                        if ct["ner"] != "O":
                            rec["synt_paths"][f"obj_ner:{ct['ner'][2:] if '-' in ct['ner'] else ct['ner']}"] += 1

                    elif cdep in ("obl", "iobj"):
                        n_obl_here += 1
                        prep, _ = get_obl_preposition(c, sent_tokens, children_map)
                        if prep:
                            core_frame.append(f"obl({prep})")
                            rec["synt_paths"][f"obl_p:{prep}"] += 1
                            is_d = is_definite_arg(c, sent_tokens, children_map)
                            if is_d:
                                rec["child_def_obl"] += 1
                                rec["synt_paths"][f"obl_p:{prep}|DEF"] += 1
                            else:
                                rec["child_indef_obl"] += 1
                                rec["synt_paths"][f"obl_p:{prep}|INDEF"] += 1
                        else:
                            core_frame.append("obl")
                        if ct["ner"] != "O":
                            rec["synt_paths"][f"obl_ner:{ct['ner'][2:] if '-' in ct['ner'] else ct['ner']}"] += 1

                    elif cdep in ("xcomp", "ccomp", "advcl", "mark", "advmod"):
                        core_frame.append(cdep)

                    # 2-hop downward dependency paths (VERB -> child_dep -> grandchild_dep)
                    for gc in children_map.get(c, ()):
                        gct = sent_tokens[gc]
                        if gct["pos"] != "PUNCT":
                            rec["synt_paths"][f"2hop:{cdep}->{gct['dep_func']}"] += 1

                if n_obj_here > 0:
                    rec["n_has_obj"] += 1
                if n_obj_here >= 2:
                    rec["n_double_obj"] += 1
                if n_obl_here > 0:
                    rec["n_has_obl"] += 1
                if n_obj_here > 0 and n_obl_here > 0:
                    rec["n_has_ditrans"] += 1

                # Subcategorization frame signature (sorted unique core dependents)
                if core_frame:
                    sig = "+".join(sorted(set(core_frame))[:5])
                    rec["synt_paths"][f"frame:{sig}"] += 1

    return dict(acc)


def build_morph_matrix(keys: list[str], acc: dict[str, dict], template_map: dict[str, str] | None = None) -> tuple[np.ndarray, list[str]]:
    """Build dense normalized morphological feature matrix (verb + neighbor morphology)."""
    tenses = ["Past", "Pres", "Fut", "Imp"]
    persons = ["1", "2", "3"]
    genders = ["Masc", "Fem"]
    numbers = ["Sing", "Plur"]
    v_prefs = ["CCONJ", "SCONJ", "DET", "ADP"]
    nb_poses = ["NOUN", "VERB", "PROPN", "PRON", "ADP", "ADJ", "ADV", "NUM", "SCONJ"]
    binyans = ["Pa'al", "Pi'el", "Hif'il", "Nif'al", "Pu'al", "Huf'al", "Hitpa'el", "Pi'el(quad)"]

    feat_names = (
        [f"v_tense_{t}" for t in tenses]
        + [f"v_pers_{p}" for p in persons]
        + [f"v_gen_{g}" for g in genders]
        + [f"v_num_{n}" for n in numbers]
        + [f"v_pref_{p}" for p in v_prefs]
        + ["v_obj_suffix_rate", "v_passive_rate"]
        + [f"v_binyan_{b}" for b in binyans]
        + [f"nb_pos_{p}" for p in nb_poses]
        + ["nb_def_rate", "nb_poss_suff_rate", "nb_pref_ADP", "nb_pref_DET", "nb_pref_CCONJ", "nb_pref_SCONJ"]
        + ["obj_def_ratio", "obl_def_ratio"]
    )
    if template_map is not None:
        feat_names += ["dd_tmpl_Causative", "dd_tmpl_Intensive", "dd_tmpl_Simple"]

    rows = []
    for k in keys:
        r = acc[k]
        n = max(r["n_occ"], 1)
        nb_n = max(r["nb_count"], 1)
        tot_bin = max(sum(r["v_binyan_obs"].values()), 1)
        tot_obj = max(r["child_def_obj"] + r["child_indef_obj"], 1)
        tot_obl = max(r["child_def_obl"] + r["child_indef_obl"], 1)

        vec = (
            [r["v_tense"][t] / n for t in tenses]
            + [r["v_person"][p] / n for p in persons]
            + [r["v_gender"][g] / n for g in genders]
            + [r["v_number"][num] / n for num in numbers]
            + [r["v_pref"][p] / n for p in v_prefs]
            + [r["v_suffix"] / n, r["v_passive"] / n]
            + [r["v_binyan_obs"][b] / tot_bin for b in binyans]
            + [r["nb_pos"][p] / nb_n for p in nb_poses]
            + [
                r["nb_def"] / nb_n,
                r["nb_poss_suff"] / nb_n,
                r["nb_pref"]["ADP"] / nb_n,
                r["nb_pref"]["DET"] / nb_n,
                r["nb_pref"]["CCONJ"] / nb_n,
                r["nb_pref"]["SCONJ"] / nb_n,
            ]
            + [r["child_def_obj"] / tot_obj, r["child_def_obl"] / tot_obl]
        )
        if template_map is not None:
            tm = template_map.get(k, "")
            vec += [float(tm == "Causative"), float(tm == "Intensive"), float(tm == "Simple")]
        rows.append(vec)

    return np.asarray(rows, dtype=np.float32), feat_names


def build_synt_scalar_matrix(keys: list[str], acc: dict[str, dict]) -> tuple[np.ndarray, list[str]]:
    """Build dense scalar syntactic summary features (complementing TF-IDF dependency paths)."""
    inc_deps = ["root", "conj", "advcl", "acl:relcl", "ccomp", "xcomp"]
    feat_names = [
        "mean_valency", "mean_subdepth", "sv_rate", "has_obj_rate", "has_obl_rate",
        "has_ditrans_rate", "double_obj_rate", "clitic_obj_rate", "log_n_occ",
    ] + [f"inc_{d}" for d in inc_deps]

    rows = []
    for k in keys:
        r = acc[k]
        n = max(r["n_occ"], 1)
        sv_tot = max(r["n_sv"] + r["n_vs"], 1)
        vec = [
            r["sum_valency"] / n,
            r["sum_subdepth"] / n,
            r["n_sv"] / sv_tot,
            r["n_has_obj"] / n,
            r["n_has_obl"] / n,
            r["n_has_ditrans"] / n,
            r["n_double_obj"] / n,
            r["n_has_clitic_obj"] / n,
            float(np.log1p(n)),
        ] + [r["v_inc_deprel"][d] / n for d in inc_deps]
        rows.append(vec)
    return np.asarray(rows, dtype=np.float32), feat_names


def package_dataset(
    name: str,
    keys: list[str],
    meta_df: pd.DataFrame,
    acc: dict[str, dict],
    w2v: Word2Vec,
    dicta_tok,
    dicta_emb: np.ndarray,
    lemma_cands_map: dict[str, list[str]],
    template_map: dict[str, str] | None = None,
) -> None:
    X_morph, morph_names = build_morph_matrix(keys, acc, template_map=template_map)
    X_synt_scalar, synt_scalar_names = build_synt_scalar_matrix(keys, acc)

    # Space-joined token/path documents (weighted by log-count or raw count, capped per token for TF-IDF)
    # Using DictVectorizer / count dicts is even cleaner and exact!
    lex_dicts = [dict(acc[k]["lex_tokens"]) for k in keys]
    synt_path_dicts = [dict(acc[k]["synt_paths"]) for k in keys]

    w2v_vecs = []
    w2v_oov = 0
    dicta_vecs = []
    for k in keys:
        cands = lemma_cands_map[k]
        v_w, ok = get_w2v_vec(cands, w2v)
        if not ok:
            w2v_oov += 1
        w2v_vecs.append(v_w)
        dicta_vecs.append(get_dictabert_vec(cands, dicta_tok, dicta_emb))

    X_w2v = np.vstack(w2v_vecs)
    X_dicta = np.vstack(dicta_vecs)

    bundle = {
        "name": name,
        "keys": keys,
        "meta": meta_df.reset_index(drop=True),
        "lex_dicts": lex_dicts,
        "synt_path_dicts": synt_path_dicts,
        "X_morph": X_morph,
        "morph_names": morph_names,
        "X_synt_scalar": X_synt_scalar,
        "synt_scalar_names": synt_scalar_names,
        "X_w2v": X_w2v,
        "X_dicta": X_dicta,
        "w2v_oov_count": w2v_oov,
        "w2v_oov_pct": round(100.0 * w2v_oov / max(len(keys), 1), 2),
    }
    out_pkl = FEAT_DIR / f"{name}.pkl"
    with out_pkl.open("wb") as f:
        pickle.dump(bundle, f)
    print(
        f"  [SAVED] {name:<24s}: N={len(keys):>4d} | morph={X_morph.shape[1]:>2d} | "
        f"synt_sc={X_synt_scalar.shape[1]:>2d} | w2v={X_w2v.shape[1]} (OOV={w2v_oov}/{len(keys)}) | "
        f"dicta={X_dicta.shape[1]}"
    )


def main() -> None:
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    w2v = train_or_load_word2vec(ALL_SHARDS, vector_size=100)
    dicta_tok, dicta_emb = load_dictabert_embedding_lookup()
    matcher = DoronDubnovMatcher()

    dd_df = pd.read_csv("data/curated/doron_dubnov_177_verbs.csv")
    dd_meta_by_id = {str(int(r.id)): r for r in dd_df.itertuples(index=False)}
    dd_tmpl_map = {str(int(r.id)): str(r.template) for r in dd_df.itertuples(index=False)}
    dd_cands_map = {
        str(int(r.id)): list(dict.fromkeys([str(r.lemma_bh_unvoc)] + str(r.mh_lemmas).split("|")))
        for r in dd_df.itertuples(index=False)
    }

    # --- Dataset 1A: Doron & Dubnov 177 using ALL 5 periods combined ---
    print("\nBuilding Dataset 1 (Doron & Dubnov Gold 177) across 3 corpus scopes...")
    for scope_name, shards, min_occ in [
        ("dd177_all_periods", ALL_SHARDS, 3),
        ("dd177_mikra_only", MIKRA_SHARDS, 2),
        ("dd177_modern_only", MODERN_SHARDS, 2),
    ]:
        acc = extract_verb_features_over_shards(shards, mode="dd", matcher=matcher)
        keys = sorted([k for k, v in acc.items() if v["n_occ"] >= min_occ], key=int)
        meta_rows = []
        for k in keys:
            r = dd_meta_by_id[k]
            meta_rows.append({
                "verb_key": k,
                "lemma": r.lemma_bh_unvoc,
                "gloss": r.gloss,
                "label_3class": r.paper_class,
                "label_cluster": r.cluster_ab_vs_b,
                "label_alt_bin": "Alternating" if r.paper_class == "A/B" else "NonAlternating",
                "template": r.template,
                "direction": r.direction,
                "n_occ": acc[k]["n_occ"],
            })
        package_dataset(
            scope_name, keys, pd.DataFrame(meta_rows), acc, w2v, dicta_tok, dicta_emb,
            lemma_cands_map=dd_cands_map, template_map=dd_tmpl_map,
        )

    # --- Dataset 2: Phase 6 Expanded Modern Hebrew Verbs (1,008 verbs) ---
    print("\nBuilding Dataset 2 (Phase 6 Expanded Modern Hebrew Verbs)...")
    exp_df = pd.read_csv("data/curated/phase6_expanded_verbs_modern.csv")
    target_lemmas = set(exp_df["verb_lemma"].tolist())
    acc_mod = extract_verb_features_over_shards(MODERN_SHARDS, mode="lemma", target_lemmas=target_lemmas)
    exp_sub = exp_df[exp_df["verb_lemma"].isin(acc_mod.keys())].copy()
    keys_mod = exp_sub["verb_lemma"].tolist()
    meta_mod = pd.DataFrame({
        "verb_key": keys_mod,
        "lemma": keys_mod,
        "label_4class": exp_sub["category"].tolist(),
        "label_loc_vs_non": ["Locative" if c != "Non_Locative_Other" else "Non_Locative" for c in exp_sub["category"]],
        "binyan": exp_sub["binyan_est"].tolist(),
        "n_occ": [acc_mod[k]["n_occ"] for k in keys_mod],
    })
    mod_cands_map = {k: [k] for k in keys_mod}
    package_dataset(
        "expanded_modern_all", keys_mod, meta_mod, acc_mod, w2v, dicta_tok, dicta_emb,
        lemma_cands_map=mod_cands_map, template_map=None,
    )

    print("\nPhase 7 feature engineering complete!")


if __name__ == "__main__":
    main()
