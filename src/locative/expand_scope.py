"""Phase 6 (§6): Expand the locative-alternation methodology to ALL verbs in
Modern Hebrew (primary target) and Biblical Hebrew (Tanakh, for comparison).

Tasks:
  1. Extract argument frames for EVERY valid verb lemma across all 7 Modern
     Hebrew shards (30,000 sents) and Mikra (23,204 verses) using the exact
     verb-agnostic Phase 5 syntactic + distributional pipeline.
  2. Classify all eligible verbs into Doron & Dubnov's categories:
     `Frame_A`, `Alternating_AB`, `Frame_B`, and `Non_Locative_Other`.
  3. Discover verbs OUTSIDE Doron & Dubnov's 177-verb list that appear in both
     Frame A and Frame B, test their Preposition Identity (ב- / מן), infer
     their morphological binyan, and export concrete Frame A & Frame B examples.
  4. Check emergence of Doron & Dubnov §8.1 predicted MH manner-of-motion
     innovations (שפשף, ניגב, קרצף, צחצח, הבריש, טאטא, etc.).

Outputs:
  - data/curated/phase6_expanded_verbs_modern.csv
  - data/curated/phase6_expanded_verbs_mikra.csv
  - results/tables/phase6_summary_comparison.csv
  - results/tables/phase6_new_alternating_modern_top50.csv
  - results/tables/phase6_new_alternating_examples.csv
  - results/tables/phase6_dd81_mh_innovations_check.csv
  - results/figures/fig6_1_scope_expansion_overview.png
  - results/figures/fig6_2_new_alternating_verbs_profile.png
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, ".")
from src.locative.extract_frames import (
    LOCATIVE_PREPS,
    TEMPORAL_LEMMAS,
    classify_occurrence_frame,
    get_obl_preposition,
    is_definite_arg,
)
from src.locative.verb_matcher import DoronDubnovMatcher

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PARSED_DIR = Path("data/parsed")
CURATED_DIR = Path("data/curated")
TABLES_DIR = Path("results/tables")
FIG_DIR = Path("results/figures")

MODERN_SHARDS = [
    "modern__news",
    "modern__literary_original",
    "modern__literary_translated",
    "modern__kneset",
    "modern__medical",
    "modern__blogs",
    "modern__tapuz",
]
MIKRA_SHARDS = ["mikra__tanakh"]

# Doron & Dubnov §8.1 (p. 29) & fn. 38 predicted Modern Hebrew innovations
DD81_MH_INNOVATIONS = [
    # Manner-of-motion / forceful surface contact alternating verbs (§8.1)
    "שטף", "שפשף", "ניער", "ניגב", "קרצף", "צחצח", "הבריש", "טאטא",
    "מירק", "גירף", "זיקק", "עיסה", "ריסס",
    # Manner-of-motion locative verbs (§8.1)
    "סחף", "גרר", "משך", "גלגל", "דחף",
]

# Non-content / auxiliary / copular lemmas to mark clearly
AUX_COP_LEMMAS = {"היה", "יכול", "צריך", "חייב", "עשוי", "אמור", "עלול", "נהיה", "הפך"}


# Specific Hif'il lemmas whose root starts with ת/ו/נ (avoid confusing with Hitpa'el/Huf'al)
HIFIL_EXCEPTIONS = {
    "התחיל", "התיר", "התיז", "התאים", "התווה", "התעקש",
    "הוריד", "הושיב", "הוציא", "הוביל", "הוסיף", "הוכיח", "הודיע",
    "הועיל", "הופיע", "הותיר", "הושט", "הורה", "הודה", "הונאה",
}
PIEL_PE_NUN = {
    "ניסה", "ניהל", "ניצח", "ניצל", "ניקה", "ניגב", "ניער", "ניסח",
    "נימק", "ניבא", "ניגש", "נידב", "ניטרל", "ניכס", "ניפץ", "ניקד",
    "ניקז", "נישל", "ניתח", "ניתק", "ניגן", "ניחש", "נייד", "ניילן",
}


def infer_binyan_from_lemma(lemma: str, pres_share: float = 0.0) -> str:
    """Accurate heuristic morphological binyan inference from a Modern Hebrew lemma."""
    if not lemma or lemma == "[BLANK]":
        return "Unknown"
    if lemma in HIFIL_EXCEPTIONS:
        return "Hif'il"
    if lemma in PIEL_PE_NUN or (lemma.startswith("ני") and len(lemma) == 4 and lemma[-1] != "ן"):
        return "Pi'el"
    if lemma.startswith(("הת", "היט", "היס", "היצ", "היש", "הזד", "הסת", "השת", "הצט")):
        return "Hitpa'el"
    if lemma.startswith("הו") and len(lemma) >= 4:
        if len(lemma) >= 5 and lemma[-2] == "י":
            return "Hif'il"
        return "Huf'al"
    if lemma.startswith("ה") and len(lemma) >= 4 and (
        (len(lemma) >= 5 and lemma[-2] == "י")
        or lemma.endswith(("ה", "א", "ח", "ע"))
    ):
        return "Hif'il"
    if lemma.startswith("נ") and len(lemma) >= 4:
        return "Nif'al"
    # 4-letter lemma with ו in position 1: overwhelmingly Pa'al active participle (עומד, רואה, אומר, סובל)
    # when DictaBERT lemmatizes present-tense forms, vs Pu'al past (מולא, כוסה, שולב)
    if len(lemma) == 4 and lemma[1] == "ו" and not lemma.startswith("מ"):
        if pres_share >= 0.50:
            return "Pa'al"
        return "Pu'al"
    if len(lemma) >= 4 and lemma[1] == "י" and not lemma.startswith("מ"):
        return "Pi'el"
    if len(lemma) >= 4 and lemma[0] == "מ":
        return "Pi'el/Participle"
    if len(lemma) == 4 and lemma[1] not in ("י", "ו") and not lemma.startswith(("ה", "נ")):
        return "Pi'el(quad)"
    if len(lemma) <= 3:
        return "Pa'al"
    return "Other"


def is_true_passive_lemma(lemma: str) -> bool:
    """Only strictly passive binyanim (Pu'al past / Huf'al) promote nsubj -> obj."""
    if not lemma or lemma in HIFIL_EXCEPTIONS:
        return False
    if lemma.startswith("הו") and len(lemma) >= 4 and not (len(lemma) >= 5 and lemma[-2] == "י"):
        return True
    return False


def load_loc_priors() -> dict[str, float]:
    df = pd.read_csv(CURATED_DIR / "phase5_noun_loc_priors.csv")
    return dict(zip(df["lemma"], df["loc_prior"]))


def scan_all_verbs_in_shards(
    shards: list[str],
    loc_priors: dict[str, float],
    dd_known_lemmas: set[str],
) -> tuple[pd.DataFrame, dict[str, dict[str, list[dict]]]]:
    """Scan EVERY valid VERB token across `shards` and aggregate per lemma."""
    # Accumulators keyed by verb lemma
    total_cnt: Counter[str] = Counter()
    pres_cnt: Counter[str] = Counter()
    ditrans_cnt: Counter[str] = Counter()
    double_obj_cnt: Counter[str] = Counter()
    di_fa_cnt: Counter[str] = Counter()
    di_fb_cnt: Counter[str] = Counter()
    all_fa_cnt: Counter[str] = Counter()
    all_fb_cnt: Counter[str] = Counter()
    ambig_cnt: Counter[str] = Counter()
    preps_a: dict[str, Counter[str]] = defaultdict(Counter)
    preps_b: dict[str, Counter[str]] = defaultdict(Counter)
    all_preps: dict[str, Counter[str]] = defaultdict(Counter)
    obj_lemmas_a: dict[str, Counter[str]] = defaultdict(Counter)
    obj_lemmas_b: dict[str, Counter[str]] = defaultdict(Counter)
    obl_lemmas_a: dict[str, Counter[str]] = defaultdict(Counter)
    obl_lemmas_b: dict[str, Counter[str]] = defaultdict(Counter)
    examples: dict[str, dict[str, list[dict]]] = defaultdict(lambda: {"Frame_A": [], "Frame_B": []})

    PRIORITY_PREPS = {"ב": 0, "מן": 0, "על": 1, "מעל": 1, "אל": 1, "בתוך": 1, "מתוך": 1, "לתוך": 1, "תחת": 2, "בין": 2, "מאת": 2, "מעם": 2}

    for shard in shards:
        s_df = pd.read_parquet(PARSED_DIR / f"{shard}__sents.parquet", columns=["sent_id", "subcorpus", "text"])
        t_df = pd.read_parquet(
            PARSED_DIR / f"{shard}__tokens.parquet",
            columns=["sent_id", "tok_idx", "token", "lex", "pos", "dep_head_idx", "dep_func", "seg", "prefixes", "has_suffix", "tense", "ner"],
        )
        sent_meta = dict(zip(s_df["sent_id"], zip(s_df["subcorpus"], s_df["text"])))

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
        c_tense = t_df["tense"].astype(str).tolist()
        c_ner = t_df["ner"].astype(str).tolist()

        for st, en in zip(starts, ends):
            verb_positions = [
                k - st for k in range(st, en)
                if c_pos[k] == "VERB" and c_lex[k] and c_lex[k] != "[BLANK]"
            ]
            if not verb_positions:
                continue

            sid = str(sid_arr[st])
            subcorpus, text = sent_meta[sid]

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
                    "tense": c_tense[k],
                    "ner": c_ner[k],
                }
                for k in range(st, en)
            ]
            children_map: dict[int, list[int]] = defaultdict(list)
            for i_local, tok in enumerate(sent_tokens):
                h = tok["dep_head_idx"]
                if 0 <= h < len(sent_tokens):
                    children_map[h].append(i_local)

            for v_idx in verb_positions:
                vt = sent_tokens[v_idx]
                vlem = vt["lex"]
                total_cnt[vlem] += 1
                if vt["tense"] == "Pres":
                    pres_cnt[vlem] += 1

                kids = children_map.get(v_idx, [])
                # Only strictly passive Huf'al promotes nsubj->obj; avoids counting intransitive
                # Nif'al/Hitpa'el/Pa'al-benoni verbs (עומד, סובל, נמצא, השתתף) as ditransitive!
                is_pass = is_true_passive_lemma(vlem)

                # Direct object extraction
                obj_kids = [c for c in kids if sent_tokens[c]["dep_func"] == "obj"]
                has_double_obj = False
                obj_info: dict | None = None

                if len(obj_kids) >= 2:
                    defs = [is_definite_arg(c, sent_tokens, children_map) for c in obj_kids]
                    if any(defs) and not all(defs):
                        has_double_obj = True
                    primary_c = next((c for c, d in zip(obj_kids, defs) if d), obj_kids[0])
                    ot = sent_tokens[primary_c]
                    obj_info = {
                        "token": ot["token"],
                        "lex": ot["lex"] if ot["lex"] != "[BLANK]" else ot["token"],
                        "pos": ot["pos"],
                        "ner": ot["ner"],
                        "is_def": is_definite_arg(primary_c, sent_tokens, children_map),
                        "has_poss": ot["has_suffix"],
                        "is_clitic": False,
                    }
                elif len(obj_kids) == 1:
                    oc = obj_kids[0]
                    ot = sent_tokens[oc]
                    obj_info = {
                        "token": ot["token"],
                        "lex": ot["lex"] if ot["lex"] != "[BLANK]" else ot["token"],
                        "pos": ot["pos"],
                        "ner": ot["ner"],
                        "is_def": is_definite_arg(oc, sent_tokens, children_map),
                        "has_poss": ot["has_suffix"],
                        "is_clitic": False,
                    }
                elif vt["has_suffix"]:
                    obj_info = {
                        "token": "<CLITIC>",
                        "lex": "<CLITIC>",
                        "pos": "PRON",
                        "ner": "O",
                        "is_def": True,
                        "has_poss": False,
                        "is_clitic": True,
                    }
                elif is_pass:
                    subj_kids = [c for c in kids if sent_tokens[c]["dep_func"] in ("nsubj", "nsubj:pass")]
                    if subj_kids:
                        sc = subj_kids[0]
                        st_tok = sent_tokens[sc]
                        obj_info = {
                            "token": st_tok["token"],
                            "lex": st_tok["lex"] if st_tok["lex"] != "[BLANK]" else st_tok["token"],
                            "pos": st_tok["pos"],
                            "ner": st_tok["ner"],
                            "is_def": is_definite_arg(sc, sent_tokens, children_map),
                            "has_poss": st_tok["has_suffix"],
                            "is_clitic": False,
                        }

                # Locative oblique extraction
                obl_cands = []
                for c in kids:
                    ct = sent_tokens[c]
                    if ct["dep_func"] not in ("obl", "iobj"):
                        continue
                    c_lex_eff = ct["lex"] if ct["lex"] != "[BLANK]" else ct["token"]
                    if ct["ner"].endswith("TIMEX") or c_lex_eff in TEMPORAL_LEMMAS:
                        continue
                    prep, is_fused = get_obl_preposition(c, sent_tokens, children_map)
                    if not prep or prep not in LOCATIVE_PREPS:
                        continue
                    obl_cands.append({
                        "token": ct["token"],
                        "lex": c_lex_eff,
                        "pos": ct["pos"],
                        "ner": ct["ner"],
                        "prep": prep,
                        "is_def": is_definite_arg(c, sent_tokens, children_map) or is_fused,
                        "has_poss": ct["has_suffix"],
                        "is_clitic": is_fused,
                    })

                obl_info = None
                if obl_cands:
                    obl_cands.sort(key=lambda d: PRIORITY_PREPS.get(d["prep"], 5))
                    obl_info = obl_cands[0]
                    all_preps[vlem][obl_info["prep"]] += 1

                is_di = (obj_info is not None and obl_info is not None)
                if is_di:
                    ditrans_cnt[vlem] += 1
                if has_double_obj:
                    double_obj_cnt[vlem] += 1

                pred_frame, conf, reason = classify_occurrence_frame(
                    obj_info=obj_info,
                    obl_info=obl_info,
                    has_double_obj=has_double_obj,
                    is_passive=is_pass,
                    loc_priors=loc_priors,
                )

                if pred_frame == "Frame_A":
                    all_fa_cnt[vlem] += 1
                    if is_di or has_double_obj:
                        di_fa_cnt[vlem] += 1
                    if obl_info:
                        preps_a[vlem][obl_info["prep"]] += 1
                        obl_lemmas_a[vlem][obl_info["lex"]] += 1
                    if obj_info:
                        obj_lemmas_a[vlem][obj_info["lex"]] += 1
                    if is_di and len(examples[vlem]["Frame_A"]) < 5:
                        examples[vlem]["Frame_A"].append({
                            "sent_id": sid, "subcorpus": subcorpus,
                            "verb_surface": vt["token"], "obj": obj_info["lex"],
                            "prep": obl_info["prep"], "obl": obl_info["lex"],
                            "conf": conf, "text": text,
                        })
                elif pred_frame == "Frame_B":
                    all_fb_cnt[vlem] += 1
                    if is_di or has_double_obj:
                        di_fb_cnt[vlem] += 1
                    if obl_info:
                        preps_b[vlem][obl_info["prep"]] += 1
                        obl_lemmas_b[vlem][obl_info["lex"]] += 1
                    if obj_info:
                        obj_lemmas_b[vlem][obj_info["lex"]] += 1
                    if is_di and len(examples[vlem]["Frame_B"]) < 5:
                        examples[vlem]["Frame_B"].append({
                            "sent_id": sid, "subcorpus": subcorpus,
                            "verb_surface": vt["token"], "obj": obj_info["lex"],
                            "prep": obl_info["prep"], "obl": obl_info["lex"],
                            "conf": conf, "text": text,
                        })
                else:
                    ambig_cnt[vlem] += 1

    # Assemble per-verb summary table
    rows = []
    for vlem, tot in total_cnt.most_common():
        n_di = ditrans_cnt[vlem]
        n_di_cls = di_fa_cnt[vlem] + di_fb_cnt[vlem]
        n_all_cls = all_fa_cnt[vlem] + all_fb_cnt[vlem]

        # Require genuine ditransitive (obj + locative obl) evidence to be classified into
        # A / A/B / B rather than Non_Locative_Other (prevents intransitive verbs with locative
        # adjuncts like עמד בבית or ישב בחדר from masquerading as ditransitive locative verbs!)
        use_di = n_di_cls >= 3
        n_a = di_fa_cnt[vlem] if use_di else all_fa_cnt[vlem]
        n_b = di_fb_cnt[vlem] if use_di else all_fb_cnt[vlem]
        tot_cls = n_a + n_b
        p_b = n_b / tot_cls if tot_cls > 0 else np.nan
        di_rate = n_di / max(tot, 1)

        if vlem in AUX_COP_LEMMAS or n_di < 3 or (tot >= 40 and di_rate < 0.05 and n_di < 6):
            category = "Non_Locative_Other"
        else:
            min_side = 2 if tot_cls >= 6 else 1
            if n_a >= min_side and n_b >= min_side and 0.20 <= p_b <= 0.72:
                category = "A/B"
            elif p_b < 0.20 or (n_b < min_side and n_a >= n_b):
                category = "A"
            else:
                category = "B"

        pa = preps_a[vlem]
        pb = preps_b[vlem]
        top_pa = pa.most_common(1)[0][0] if pa else ""
        top_pb = pb.most_common(1)[0][0] if pb else ""
        has_both_pp = bool(pa and pb)
        shared_b = ("ב" in pa) and ("ב" in pb)
        shared_min = ("מן" in pa) and ("מן" in pb)
        shared_sym = shared_b or shared_min
        shared_any = bool(set(pa.keys()) & set(pb.keys()))
        top_identical = has_both_pp and (top_pa == top_pb)

        rows.append({
            "verb_lemma": vlem,
            "binyan_est": infer_binyan_from_lemma(vlem, pres_share=pres_cnt[vlem] / max(tot, 1)),
            "in_dd_177": vlem in dd_known_lemmas,
            "in_dd81_innov": vlem in DD81_MH_INNOVATIONS,
            "n_total": tot,
            "n_ditrans": n_di,
            "ditrans_rate": round(di_rate, 3),
            "n_di_frame_a": di_fa_cnt[vlem],
            "n_di_frame_b": di_fb_cnt[vlem],
            "n_all_frame_a": all_fa_cnt[vlem],
            "n_all_frame_b": all_fb_cnt[vlem],
            "p_frame_b": round(p_b, 3) if not np.isnan(p_b) else np.nan,
            "category": category,
            "top_prep_a": top_pa,
            "top_prep_b": top_pb,
            "preps_a_top3": ";".join(f"{k}:{v}" for k, v in pa.most_common(3)),
            "preps_b_top3": ";".join(f"{k}:{v}" for k, v in pb.most_common(3)),
            "has_both_pp": has_both_pp,
            "top_prep_identical": top_identical,
            "shared_b": shared_b,
            "shared_min": shared_min,
            "shared_sym_prep": shared_sym,
            "shared_any_prep": shared_any,
            "top_obj_a": ",".join(k for k, _ in obj_lemmas_a[vlem].most_common(3)),
            "top_obl_a": ",".join(k for k, _ in obl_lemmas_a[vlem].most_common(3)),
            "top_obj_b": ",".join(k for k, _ in obj_lemmas_b[vlem].most_common(3)),
            "top_obl_b": ",".join(k for k, _ in obl_lemmas_b[vlem].most_common(3)),
        })

    return pd.DataFrame(rows), examples


def setup_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False


def plot_fig6_1(mod_elig: pd.DataFrame, mik_elig: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))

    # Panel A: Category distribution of all eligible verbs (freq >= 10)
    cats = ["Non_Locative_Other", "A", "A/B", "B"]
    cat_labels = ["Non-Locative", "Frame A", "Alternating A/B", "Frame B"]
    mod_pcts = [100.0 * (mod_elig["category"] == c).mean() for c in cats]
    mik_pcts = [100.0 * (mik_elig["category"] == c).mean() for c in cats]
    x = np.arange(len(cats))
    w = 0.36
    axes[0].bar(x - w / 2, mik_pcts, width=w, color="#8B4513", alpha=0.88, label=f"Mikra (N={len(mik_elig)})")
    axes[0].bar(x + w / 2, mod_pcts, width=w, color="#059669", alpha=0.88, label=f"Modern (N={len(mod_elig)})")
    for i, (v1, v2) in enumerate(zip(mik_pcts, mod_pcts)):
        axes[0].text(i - w / 2, v1 + 1.0, f"{v1:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        axes[0].text(i + w / 2, v2 + 1.0, f"{v2:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cat_labels, rotation=18)
    axes[0].set_ylim(0, max(max(mod_pcts), max(mik_pcts)) * 1.18)
    axes[0].set_ylabel("% of Verbs (freq ≥ 10)")
    axes[0].set_title("A. Full-Corpus Verb Classification")
    axes[0].legend(frameon=True, fontsize=8.5)

    # Panel B: Preposition Identity of Newly Discovered A/B vs DD-177 A/B (Modern)
    mod_ab = mod_elig[(mod_elig["category"] == "A/B") & mod_elig["has_both_pp"]]
    new_ab = mod_ab[~mod_ab["in_dd_177"]]
    dd_ab = mod_ab[mod_ab["in_dd_177"]]
    metrics = ["shared_sym_prep", "shared_b", "shared_min", "top_prep_identical"]
    m_labels = ["Shared b-/min", "Shared b-", "Shared min", "Exact Top P=="]
    x2 = np.arange(len(metrics))
    v_dd = [100.0 * dd_ab[m].mean() if len(dd_ab) else 0 for m in metrics]
    v_new = [100.0 * new_ab[m].mean() if len(new_ab) else 0 for m in metrics]
    axes[1].bar(x2 - w / 2, v_dd, width=w, color="#2563EB", alpha=0.88, label=f"D&D-177 A/B (n={len(dd_ab)})")
    axes[1].bar(x2 + w / 2, v_new, width=w, color="#7C3AED", alpha=0.88, label=f"New Non-DD A/B (n={len(new_ab)})")
    for i, (a, b) in enumerate(zip(v_dd, v_new)):
        axes[1].text(i - w / 2, a + 1.5, f"{a:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
        axes[1].text(i + w / 2, b + 1.5, f"{b:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(m_labels, rotation=18)
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("% of Alternating Verbs")
    axes[1].set_title("B. Preposition Identity: D&D vs. Newly Discovered A/B")
    axes[1].legend(frameon=True, fontsize=8.5)

    # Panel C: Binyan distribution of Newly Discovered A/B vs Frame A vs Frame B in Modern
    new_loc = mod_elig[(~mod_elig["in_dd_177"]) & (mod_elig["category"].isin(["A", "A/B", "B"]))]
    binyans = ["Pa'al", "Pi'el", "Hif'il", "Nif'al", "Hitpa'el"]
    cat_sub = ["A", "A/B", "B"]
    b_colors = {"A": "#2563EB", "A/B": "#7C3AED", "B": "#DC2626"}
    x3 = np.arange(len(binyans))
    w3 = 0.25
    for idx_c, c in enumerate(cat_sub):
        sub_c = new_loc[new_loc["category"] == c]
        vals = [100.0 * (sub_c["binyan_est"].str.startswith(b)).mean() if len(sub_c) else 0 for b in binyans]
        axes[2].bar(x3 + (idx_c - 1) * w3, vals, width=w3, color=b_colors[c], alpha=0.88, label=f"New {c} (n={len(sub_c)})")
    axes[2].set_xticks(x3)
    axes[2].set_xticklabels(binyans, rotation=18)
    axes[2].set_ylabel("% of Non-DD Verbs in Class")
    axes[2].set_title("C. Binyan Profile of Non-DD Modern Verbs")
    axes[2].legend(frameon=True, fontsize=8.5)

    fig.suptitle("Phase 6 (§6): Full-Corpus Verb Classification & Newly Discovered Alternating Verbs", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_1_scope_expansion_overview.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig6_2(top_new: pd.DataFrame) -> None:
    """Horizontal stacked Frame A / Frame B count bar chart for top 25 high-density
    newly discovered alternating verbs (ditrans_rate >= 0.15)."""
    hd = top_new[top_new["ditrans_rate"] >= 0.15].sort_values("n_ditrans", ascending=False)
    sub = (hd if len(hd) >= 15 else top_new).head(25).iloc[::-1].copy()
    # Keep clean ASCII binyan + Hebrew lemma (matplotlib 3.11 renders Hebrew directly)
    labels = [
        f"{r.verb_lemma}  [{r.binyan_est}, {int(round(100*r.ditrans_rate))}% di] {'*' if r.shared_sym_prep else ''}"
        for r in sub.itertuples()
    ]
    y = np.arange(len(sub))
    fig, ax = plt.subplots(figsize=(11.5, 8.4))
    ax.barh(y, sub["n_di_frame_a"], color="#2563EB", alpha=0.88, label="Ditransitive Frame A")
    ax.barh(y, sub["n_di_frame_b"], left=sub["n_di_frame_a"], color="#DC2626", alpha=0.85, label="Ditransitive Frame B")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Ditransitive Locative Occurrences (Frame A + Frame B)")
    ax.set_title(
        "Top 25 High-Density Newly Discovered Alternating Verbs in Modern Hebrew (Outside D&D 177)\n"
        "(ditransitive rate ≥ 15%;  * = Symmetric b- / min Preposition Identity)",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(frameon=True, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_2_new_alternating_verbs_profile.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    CURATED_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    setup_plot_style()

    loc_priors = load_loc_priors()
    matcher = DoronDubnovMatcher()
    dd_known_lemmas = set(matcher.lex_to_entry.keys())

    print("Scanning ALL verbs in Modern Hebrew (7 shards, 30,000 sents)...")
    mod_df, mod_examples = scan_all_verbs_in_shards(MODERN_SHARDS, loc_priors, dd_known_lemmas)
    print("Scanning ALL verbs in Mikra (Tanakh, 23,204 verses)...")
    mik_df, mik_examples = scan_all_verbs_in_shards(MIKRA_SHARDS, loc_priors, dd_known_lemmas)

    mod_elig = mod_df[mod_df["n_total"] >= 10].copy()
    mik_elig = mik_df[mik_df["n_total"] >= 10].copy()

    mod_elig.to_csv(CURATED_DIR / "phase6_expanded_verbs_modern.csv", index=False, encoding="utf-8-sig")
    mik_elig.to_csv(CURATED_DIR / "phase6_expanded_verbs_mikra.csv", index=False, encoding="utf-8-sig")

    # Summary comparison table
    summary_rows = []
    for name, full_df, elig_df in [("Modern", mod_df, mod_elig), ("Mikra", mik_df, mik_elig)]:
        ab_all = elig_df[(elig_df["category"] == "A/B")]
        ab_new = ab_all[~ab_all["in_dd_177"]]
        ab_new_pp = ab_new[ab_new["has_both_pp"]]
        summary_rows.append({
            "corpus": name,
            "total_unique_verbs": len(full_df),
            "eligible_verbs_freq10": len(elig_df),
            "n_non_locative": int((elig_df["category"] == "Non_Locative_Other").sum()),
            "n_frame_A": int((elig_df["category"] == "A").sum()),
            "n_alternating_AB": len(ab_all),
            "n_frame_B": int((elig_df["category"] == "B").sum()),
            "n_new_non_dd_AB": len(ab_new),
            "new_AB_shared_sym_pct": round(100.0 * ab_new_pp["shared_sym_prep"].mean(), 1) if len(ab_new_pp) else 0.0,
            "new_AB_shared_b_pct": round(100.0 * ab_new_pp["shared_b"].mean(), 1) if len(ab_new_pp) else 0.0,
            "new_AB_shared_min_pct": round(100.0 * ab_new_pp["shared_min"].mean(), 1) if len(ab_new_pp) else 0.0,
            "new_AB_top_prep_identical_pct": round(100.0 * ab_new_pp["top_prep_identical"].mean(), 1) if len(ab_new_pp) else 0.0,
        })
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(TABLES_DIR / "phase6_summary_comparison.csv", index=False, encoding="utf-8-sig")

    # Top 50 newly discovered alternating verbs in Modern Hebrew (strong ditransitive evidence!)
    new_ab_mod = mod_elig[
        (~mod_elig["in_dd_177"])
        & (mod_elig["category"] == "A/B")
        & (mod_elig["n_di_frame_a"] >= 2)
        & (mod_elig["n_di_frame_b"] >= 2)
    ].sort_values(["shared_sym_prep", "n_ditrans"], ascending=[False, False])
    top50_new = new_ab_mod.head(50)
    top50_new.to_csv(TABLES_DIR / "phase6_new_alternating_modern_top50.csv", index=False, encoding="utf-8-sig")

    # Save real Frame A & Frame B sentence examples for top 30 newly discovered alternating verbs
    ex_rows = []
    for r in top50_new.head(30).itertuples():
        vlem = r.verb_lemma
        for frame_lbl in ("Frame_A", "Frame_B"):
            for ex in mod_examples[vlem][frame_lbl][:2]:
                ex_rows.append({
                    "verb_lemma": vlem,
                    "binyan_est": r.binyan_est,
                    "shared_sym_prep": r.shared_sym_prep,
                    "frame": frame_lbl,
                    "subcorpus": ex["subcorpus"],
                    "obj": ex["obj"],
                    "prep": ex["prep"],
                    "obl": ex["obl"],
                    "text": ex["text"],
                })
    pd.DataFrame(ex_rows).to_csv(TABLES_DIR / "phase6_new_alternating_examples.csv", index=False, encoding="utf-8-sig")

    # Check Doron & Dubnov §8.1 predicted Modern Hebrew innovations across ALL Modern tokens (even freq < 10!)
    innov_df = mod_df[mod_df["verb_lemma"].isin(DD81_MH_INNOVATIONS)].sort_values("n_total", ascending=False)
    innov_df.to_csv(TABLES_DIR / "phase6_dd81_mh_innovations_check.csv", index=False, encoding="utf-8-sig")

    # Print executive summary
    print("\n================ PHASE 6: FULL-CORPUS SCOPE EXPANSION SUMMARY ================")
    print(sum_df.to_string(index=False))

    print("\n================ TOP 30 NEWLY DISCOVERED ALTERNATING VERBS (MODERN, OUTSIDE D&D 177) ================")
    show_cols = [
        "verb_lemma", "binyan_est", "n_total", "n_ditrans",
        "n_di_frame_a", "n_di_frame_b", "p_frame_b",
        "top_prep_a", "top_prep_b", "shared_sym_prep",
    ]
    print(top50_new[show_cols].head(30).to_string(index=False))

    print("\n================ CHECK OF D&D §8.1 PREDICTED MH INNOVATIONS ================")
    print(innov_df[["verb_lemma", "binyan_est", "n_total", "n_ditrans", "n_all_frame_a", "n_all_frame_b", "category", "top_prep_a", "top_prep_b"]].to_string(index=False))

    plot_fig6_1(mod_elig, mik_elig)
    plot_fig6_2(new_ab_mod)
    print(f"\nGenerated 2 Phase 6 figures in {FIG_DIR} and CSV tables in {CURATED_DIR} & {TABLES_DIR}.")


if __name__ == "__main__":
    main()
