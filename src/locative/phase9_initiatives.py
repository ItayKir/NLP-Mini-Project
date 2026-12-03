"""Phase 9 (§11) — Personal Initiative / Research Extensions.

Executes three tightly connected empirical studies directly on our 2.4M-token
parsed corpus (`data/parsed/*__tokens.parquet`) and Phase 5/6 curated datasets:

  - Initiative A (Testing Talmy's Verb-Framed -> Satellite-Framed Shift):
      Quantifies co-occurrence of Manner-of-Motion verbs (intransitive & caused)
      vs. Path-of-Motion control verbs with directional path satellites (both
      all directional PPs/adverbs and complex path satellites like לתוך, מתוך,
      לעבר, לכיוון, החוצה, פנימה, מתחת, מעל, דרך) across all 5 historical
      periods AND all 7 Modern Hebrew sub-corpora (including an explicit
      `literary_translated` vs. `literary_original` European-contact test).
  - Initiative B (Modern Hebrew Register & Genre Stratification):
      Compares locative verb density, ditransitive rate, Frame A/B ratio,
      Preposition Identity, and satellite-framed manner constructions across
      all 7 Modern sub-corpora along a Formal -> Literary -> Informal Web axis.
  - Initiative C (Diachronic Frame & Preposition Trajectories of 15 Iconic Verbs):
      Tracks 15 well-attested Doron & Dubnov verbs (5 A, 6 A/B, 4 B) across all
      5 historical periods (Mikra -> Hazal -> Medieval -> Haskala -> Modern).

Outputs:
  Tables (`results/tables/`):
    - phase9_talmy_by_period.csv
    - phase9_talmy_by_modern_genre.csv
    - phase9_talmy_stat_tests.csv
    - phase9_talmy_examples.csv
    - phase9_modern_genre_stratification.csv
    - phase9_diachronic_verb_trajectories.csv
  Figures (`results/figures/`):
    - fig9_1_talmy_typological_shift.png
    - fig9_2_modern_genre_stratification.png
    - fig9_3_diachronic_verb_trajectories.png
"""

from __future__ import annotations

import math
import sys
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PARSED_DIR = Path("data/parsed")
TABLES_DIR = Path("results/tables")
FIG_DIR = Path("results/figures")
OCC_PATH = Path("data/curated/phase5_dd_occurrences.parquet")

PERIOD_ORDER = ["Mikra", "Hazal", "Medieval", "Haskala", "Modern"]
MODERN_GENRE_ORDER = [
    "kneset",
    "medical",
    "news",
    "literary_original",
    "literary_translated",
    "blogs",
    "tapuz",
]
MODERN_GENRE_LABELS = {
    "kneset": "Knesset\n(Formal)",
    "medical": "Medical\n(Formal)",
    "news": "News\n(Formal)",
    "literary_original": "Lit. Orig.\n(Literary)",
    "literary_translated": "Lit. Trans.\n(Literary)",
    "blogs": "Blogs\n(Informal)",
    "tapuz": "Tapuz\n(Informal)",
}

# =============================================================================
# Initiative A: Curated Talmy Verb Lexicons & Directional Satellites
# =============================================================================

# Intransitive Manner-of-Motion verbs (classic Talmy 1985/2000 & D&D §7-8.1)
MANNER_INTRANS = {
    "רץ", "רוץ", "זחל", "קפץ", "שחה", "עף", "עוף", "צעד", "דהר", "רקד",
    "החליק", "טייל", "רכב", "גלש", "דילג", "טיפס", "זינק", "זנק", "שייט",
    "שט", "שוט", "טס", "טוס", "נסע", "נהג", "צנח", "צלל", "דידה", "פסע",
    "התגלגל", "התגנב", "פרח", "דילג", "התפרץ", "הזדחל", "רחש", "נהר",
}

# Caused-Motion Manner verbs (D&D §8.1: pull/drag/roll/push/throw/pour/spray)
MANNER_CAUSED = {
    "גרר", "גלגל", "דחף", "משך", "סחב", "זרק", "השליך", "העיף", "הטיח",
    "בעט", "שפך", "יצק", "התיז", "ריסס", "הזליף", "טיפטף", "טפטף", "ניער",
    "הדף", "שיגר", "ירה", "טלטל", "סחף", "שטף", "הסיע",
}

# Path-of-Motion Control verbs (inherently lexicalize Path in Verb-Framed BH)
PATH_CONTROL = {
    "עלה", "ירד", "בא", "בוא", "יצא", "נכנס", "עבר", "חזר", "שב", "שוב",
    "הגיע", "הלך", "הכניס", "הוציא", "העלה", "הוריד", "הביא", "העביר",
    "ברח", "נס", "נוס", "פנה", "סר", "סור", "קרב", "התקרב", "התרחק",
}

# Complex / explicit directional path prepositions (Token-level, case/obl)
COMPLEX_DIR_PREPS = {
    "לתוך", "מתוך", "לעבר", "לכיוון", "מחוץ", "מתחת", "מעל", "דרך",
    "מבעד", "לאורך", "מסביב", "מול", "כלפי", "לעומת", "לעבר", "לצד",
}

# Directional adverbs / path satellites (Token-level, advmod/obl)
DIR_ADVERBS = {
    "החוצה", "פנימה", "קדימה", "אחורה", "למעלה", "למטה", "הלאה",
    "הביתה", "שמה", "הנה", "ימינה", "שמאלה", "מטה", "מעלה", "חוץ",
    "פנים", "צפונה", "דרומה", "מזרחה", "מערבה", "ארצה", "שמימה",
}

# Basic directional preposition (must have pos=='ADP' and dep_func=='case' to
# exclude Biblical negative jussive 'אַל' [ADV/advmod] and divine 'אֵל' [PROPN])
BASIC_DIR_PREP_EL = "אל"


def two_prop_ztest(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    """Two-sided two-proportion z-test returning (z_stat, p_value)."""
    if n1 == 0 or n2 == 0:
        return 0.0, 1.0
    p1 = k1 / n1
    p2 = k2 / n2
    p_pool = (k1 + k2) / (n1 + n2)
    se = math.sqrt(max(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2), 1e-12))
    z = (p2 - p1) / se
    # Normal two-sided p-value via erfc
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return float(z), float(p)


def cochran_armitage_trend(ks: list[int], ns: list[int]) -> tuple[float, float]:
    """Cochran-Armitage linear trend z-test across ordered groups 0..K-1."""
    scores = np.arange(len(ks), dtype=float)
    ks_a = np.asarray(ks, dtype=float)
    ns_a = np.asarray(ns, dtype=float)
    N = ns_a.sum()
    K = ks_a.sum()
    if N == 0 or K == 0 or K == N:
        return 0.0, 1.0
    p = K / N
    t_bar = np.sum(scores * ns_a) / N
    num = np.sum(ks_a * (scores - t_bar))
    den = math.sqrt(p * (1.0 - p) * np.sum(ns_a * (scores - t_bar) ** 2))
    if den <= 1e-12:
        return 0.0, 1.0
    z = num / den
    pval = math.erfc(abs(z) / math.sqrt(2.0))
    return float(z), float(pval)


def analyze_talmy_shift() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Initiative A: Scan all 16 parsed shards for Manner vs Path + Directional Satellites."""
    print("\n=== INITIATIVE A: Testing Talmy's Verb-Framed -> Satellite-Framed Shift ===")
    t0 = time.perf_counter()

    shard_files = sorted(PARSED_DIR.glob("*__tokens.parquet"))
    records = []
    example_rows = []

    for tok_path in shard_files:
        shard_name = tok_path.name.replace("__tokens.parquet", "")
        period_raw, subcorpus = shard_name.split("__", 1)
        period = period_raw.capitalize()
        sent_path = PARSED_DIR / f"{shard_name}__sents.parquet"

        toks = pd.read_parquet(
            tok_path,
            columns=["sent_id", "tok_idx", "token", "lex", "pos", "dep_head_idx", "dep_func", "prefixes"],
        )
        sents_df = pd.read_parquet(sent_path, columns=["sent_id", "text"])
        sent_text_map = dict(zip(sents_df["sent_id"], sents_df["text"]))

        n_tokens_total = len(toks)
        verbs = toks[toks["pos"] == "VERB"]
        n_verbs_total = len(verbs)

        # Build fast per-sentence child lookup for directional satellites:
        # 1. Complex directional prepositions attached as `case` to an `obl`/`nmod` whose head is verb_idx
        #    OR directly attached as `obl` (e.g., `לכיוון` has pos=NOUN, dep_func=obl)
        # 2. Directional adverbs attached as `advmod` or `obl` directly to verb_idx
        # 3. Basic directional `אל` (`pos=='ADP'` & `dep_func=='case'`) attached to an `obl` child of verb_idx

        # Step 1: find all (sent_id, tok_idx) that have a `case` child matching complex prep or `אל`
        case_toks = toks[toks["dep_func"].isin(["case", "fixed"])]
        complex_case = case_toks[
            (case_toks["token"].isin(COMPLEX_DIR_PREPS))
            & ((case_toks["token"] != "דרך") | (case_toks["pos"] == "ADP"))
        ][["sent_id", "dep_head_idx", "token"]].rename(columns={"dep_head_idx": "obl_idx", "token": "sat_tok"})

        el_case = case_toks[
            (case_toks["token"] == BASIC_DIR_PREP_EL) & (case_toks["pos"] == "ADP")
        ][["sent_id", "dep_head_idx", "token"]].rename(columns={"dep_head_idx": "obl_idx", "token": "sat_tok"})

        # Map each obl token back to its head verb
        obl_toks = toks[toks["dep_func"].isin(["obl", "advmod", "xcomp", "ccomp"])][
            ["sent_id", "tok_idx", "dep_head_idx", "token", "pos", "dep_func"]
        ]

        # Complex PP attached to verb via obl
        c_pp = obl_toks.merge(
            complex_case, left_on=["sent_id", "tok_idx"], right_on=["sent_id", "obl_idx"], how="inner"
        )[["sent_id", "dep_head_idx", "sat_tok"]].rename(columns={"dep_head_idx": "verb_idx"})
        c_pp["sat_kind"] = "complex_prep"

        # Basic `אל` PP attached to verb via obl
        el_pp = obl_toks.merge(
            el_case, left_on=["sent_id", "tok_idx"], right_on=["sent_id", "obl_idx"], how="inner"
        )[["sent_id", "dep_head_idx", "sat_tok"]].rename(columns={"dep_head_idx": "verb_idx"})
        el_pp["sat_kind"] = "basic_el"

        # Direct directional adverbs / direct complex-prep obls (like לכיוון, החוצה, פנימה)
        d_adv = obl_toks[
            obl_toks["token"].isin(DIR_ADVERBS)
            | (obl_toks["token"].isin({"לכיוון", "לתוך", "מתוך", "לעבר", "מחוץ", "מתחת"}))
        ][["sent_id", "dep_head_idx", "token"]].rename(columns={"dep_head_idx": "verb_idx", "token": "sat_tok"})
        d_adv["sat_kind"] = "dir_adv_or_complex"

        all_sats = pd.concat([c_pp, el_pp, d_adv], ignore_index=True)

        # Aggregate satellites per (sent_id, verb_idx)
        if len(all_sats):
            sat_any = set(zip(all_sats["sent_id"], all_sats["verb_idx"]))
            sat_complex = set(
                zip(
                    all_sats[all_sats["sat_kind"] != "basic_el"]["sent_id"],
                    all_sats[all_sats["sat_kind"] != "basic_el"]["verb_idx"],
                )
            )
            sat_tok_map = (
                all_sats.groupby(["sent_id", "verb_idx"])["sat_tok"]
                .apply(lambda s: "|".join(sorted(set(s))))
                .to_dict()
            )
        else:
            sat_any, sat_complex, sat_tok_map = set(), set(), {}

        # Classify every verb token in shard into 3 target families
        for v_group, v_set in [
            ("Manner_Intrans", MANNER_INTRANS),
            ("Manner_Caused", MANNER_CAUSED),
            ("Path_Control", PATH_CONTROL),
        ]:
            v_sub = verbs[verbs["lex"].isin(v_set)]
            n_v = len(v_sub)
            n_any = 0
            n_cpx = 0
            collected_ex = 0
            for r in v_sub.itertuples(index=False):
                key = (r.sent_id, r.tok_idx)
                has_a = key in sat_any
                has_c = key in sat_complex
                if has_a:
                    n_any += 1
                if has_c:
                    n_cpx += 1
                if has_c and v_group.startswith("Manner") and collected_ex < 6:
                    txt = sent_text_map.get(r.sent_id, "")
                    if 20 <= len(txt) <= 180:
                        example_rows.append({
                            "period": period,
                            "subcorpus": subcorpus,
                            "verb_group": v_group,
                            "verb_lex": r.lex,
                            "verb_surface": r.token,
                            "satellite": sat_tok_map.get(key, ""),
                            "text": txt,
                        })
                        collected_ex += 1

            records.append({
                "period": period,
                "subcorpus": subcorpus,
                "shard": shard_name,
                "n_tokens_total": n_tokens_total,
                "n_verbs_total": n_verbs_total,
                "verb_group": v_group,
                "n_group_verbs": n_v,
                "n_with_any_dir_sat": n_any,
                "n_with_complex_sat": n_cpx,
            })

    raw_df = pd.DataFrame(records)

    # Aggregate helper (also add combined Manner_All = Manner_Intrans + Manner_Caused)
    def agg_talmy(df_in: pd.DataFrame, group_col: str, order: list[str]) -> pd.DataFrame:
        # Base verb counts per group_col
        base = df_in.drop_duplicates(subset=["shard"]).groupby(group_col, as_index=False)[
            ["n_tokens_total", "n_verbs_total"]
        ].sum()

        # Combined Manner_All rows
        manner_all = (
            df_in[df_in["verb_group"].isin(["Manner_Intrans", "Manner_Caused"])]
            .groupby([group_col, "shard"], as_index=False)[["n_group_verbs", "n_with_any_dir_sat", "n_with_complex_sat"]]
            .sum()
        )
        manner_all["verb_group"] = "Manner_All"
        comb = pd.concat(
            [df_in[[group_col, "shard", "verb_group", "n_group_verbs", "n_with_any_dir_sat", "n_with_complex_sat"]], manner_all],
            ignore_index=True,
        )
        g = comb.groupby([group_col, "verb_group"], as_index=False)[
            ["n_group_verbs", "n_with_any_dir_sat", "n_with_complex_sat"]
        ].sum()
        g = g.merge(base, on=group_col, how="left")
        g["any_dir_rate_pct"] = 100.0 * g["n_with_any_dir_sat"] / g["n_group_verbs"].replace(0, np.nan)
        g["complex_sat_rate_pct"] = 100.0 * g["n_with_complex_sat"] / g["n_group_verbs"].replace(0, np.nan)
        g["complex_per_10k_verbs"] = 10000.0 * g["n_with_complex_sat"] / g["n_verbs_total"].replace(0, np.nan)
        g["any_per_10k_verbs"] = 10000.0 * g["n_with_any_dir_sat"] / g["n_verbs_total"].replace(0, np.nan)
        g[group_col] = pd.Categorical(g[group_col], categories=order, ordered=True)
        g = g.sort_values([group_col, "verb_group"]).reset_index(drop=True)
        return g

    by_period = agg_talmy(raw_df, "period", PERIOD_ORDER)
    by_modern = agg_talmy(raw_df[raw_df["period"] == "Modern"], "subcorpus", MODERN_GENRE_ORDER)

    # Statistical significance tests
    stat_rows = []
    for vg in ["Manner_All", "Manner_Intrans", "Manner_Caused", "Path_Control"]:
        sub_p = by_period[by_period["verb_group"] == vg].set_index("period").loc[PERIOD_ORDER]
        # Trend test on complex_sat_rate across 5 periods
        z_tr, p_tr = cochran_armitage_trend(sub_p["n_with_complex_sat"].tolist(), sub_p["n_group_verbs"].tolist())
        z_tr_any, p_tr_any = cochran_armitage_trend(sub_p["n_with_any_dir_sat"].tolist(), sub_p["n_group_verbs"].tolist())
        # Direct Mikra -> Modern z-test
        z_mm_c, p_mm_c = two_prop_ztest(
            int(sub_p.loc["Mikra", "n_with_complex_sat"]),
            int(sub_p.loc["Mikra", "n_group_verbs"]),
            int(sub_p.loc["Modern", "n_with_complex_sat"]),
            int(sub_p.loc["Modern", "n_group_verbs"]),
        )
        z_mm_a, p_mm_a = two_prop_ztest(
            int(sub_p.loc["Mikra", "n_with_any_dir_sat"]),
            int(sub_p.loc["Mikra", "n_group_verbs"]),
            int(sub_p.loc["Modern", "n_with_any_dir_sat"]),
            int(sub_p.loc["Modern", "n_group_verbs"]),
        )
        # Modern Literary Translated vs Original z-test
        sub_m = by_modern[by_modern["verb_group"] == vg].set_index("subcorpus")
        z_tr_lit, p_tr_lit = two_prop_ztest(
            int(sub_m.loc["literary_original", "n_with_complex_sat"]),
            int(sub_m.loc["literary_original", "n_group_verbs"]),
            int(sub_m.loc["literary_translated", "n_with_complex_sat"]),
            int(sub_m.loc["literary_translated", "n_group_verbs"]),
        )
        z_tr_lit_a, p_tr_lit_a = two_prop_ztest(
            int(sub_m.loc["literary_original", "n_with_any_dir_sat"]),
            int(sub_m.loc["literary_original", "n_group_verbs"]),
            int(sub_m.loc["literary_translated", "n_with_any_dir_sat"]),
            int(sub_m.loc["literary_translated", "n_group_verbs"]),
        )
        stat_rows.append({
            "verb_group": vg,
            "mikra_complex_pct": round(float(sub_p.loc["Mikra", "complex_sat_rate_pct"]), 2),
            "modern_complex_pct": round(float(sub_p.loc["Modern", "complex_sat_rate_pct"]), 2),
            "trend_complex_z": round(z_tr, 3),
            "trend_complex_p": p_tr,
            "mikra_vs_modern_complex_z": round(z_mm_c, 3),
            "mikra_vs_modern_complex_p": p_mm_c,
            "mikra_any_pct": round(float(sub_p.loc["Mikra", "any_dir_rate_pct"]), 2),
            "modern_any_pct": round(float(sub_p.loc["Modern", "any_dir_rate_pct"]), 2),
            "trend_any_z": round(z_tr_any, 3),
            "trend_any_p": p_tr_any,
            "mikra_vs_modern_any_z": round(z_mm_a, 3),
            "mikra_vs_modern_any_p": p_mm_a,
            "lit_orig_complex_pct": round(float(sub_m.loc["literary_original", "complex_sat_rate_pct"]), 2),
            "lit_trans_complex_pct": round(float(sub_m.loc["literary_translated", "complex_sat_rate_pct"]), 2),
            "lit_trans_vs_orig_complex_z": round(z_tr_lit, 3),
            "lit_trans_vs_orig_complex_p": p_tr_lit,
            "lit_orig_any_pct": round(float(sub_m.loc["literary_original", "any_dir_rate_pct"]), 2),
            "lit_trans_any_pct": round(float(sub_m.loc["literary_translated", "any_dir_rate_pct"]), 2),
            "lit_trans_vs_orig_any_z": round(z_tr_lit_a, 3),
            "lit_trans_vs_orig_any_p": p_tr_lit_a,
        })

    stats_df = pd.DataFrame(stat_rows)
    ex_df = pd.DataFrame(example_rows)

    by_period.to_csv(TABLES_DIR / "phase9_talmy_by_period.csv", index=False, encoding="utf-8-sig")
    by_modern.to_csv(TABLES_DIR / "phase9_talmy_by_modern_genre.csv", index=False, encoding="utf-8-sig")
    stats_df.to_csv(TABLES_DIR / "phase9_talmy_stat_tests.csv", index=False, encoding="utf-8-sig")
    ex_df.to_csv(TABLES_DIR / "phase9_talmy_examples.csv", index=False, encoding="utf-8-sig")

    print(f"Initiative A done in {time.perf_counter() - t0:.1f}s")
    print("\nTalmy Shift Summary (Manner_All vs Path_Control by Period):")
    print(
        by_period[by_period["verb_group"].isin(["Manner_All", "Manner_Intrans", "Manner_Caused", "Path_Control"])][
            ["period", "verb_group", "n_group_verbs", "any_dir_rate_pct", "complex_sat_rate_pct", "complex_per_10k_verbs"]
        ].to_string(index=False)
    )
    print("\nTalmy Statistical Tests:")
    print(
        stats_df[
            [
                "verb_group",
                "mikra_complex_pct",
                "modern_complex_pct",
                "trend_complex_z",
                "trend_complex_p",
                "lit_orig_complex_pct",
                "lit_trans_complex_pct",
                "lit_trans_vs_orig_complex_p",
            ]
        ].to_string(index=False)
    )
    return by_period, by_modern, stats_df, ex_df


def analyze_modern_genre_stratification(talmy_modern: pd.DataFrame) -> pd.DataFrame:
    """Initiative B: 7-genre Modern Hebrew stratification across Formal -> Literary -> Informal Web."""
    print("\n=== INITIATIVE B: Modern Hebrew Register & Genre Stratification ===")
    occ = pd.read_parquet(OCC_PATH)
    occ_m = occ[occ["period"] == "Modern"].copy()

    # Compute directly from phase5_dd_occurrences.parquet (no extra CSV needed)

    # Token totals per Modern subcorpus from talmy_modern
    tok_totals = (
        talmy_modern[talmy_modern["verb_group"] == "Manner_All"]
        .set_index("subcorpus")[["n_tokens_total", "n_verbs_total", "any_dir_rate_pct", "complex_sat_rate_pct", "complex_per_10k_verbs"]]
    )

    register_map = {
        "kneset": "Formal",
        "medical": "Formal",
        "news": "Formal",
        "literary_original": "Literary",
        "literary_translated": "Literary",
        "blogs": "Informal_Web",
        "tapuz": "Informal_Web",
    }

    rows = []
    for g in MODERN_GENRE_ORDER:
        sub = occ_m[occ_m["subcorpus"] == g]
        n_dd = len(sub)
        di = sub[sub["frame_completeness"] == "ditransitive"]
        n_di = len(di)
        di_ab = di[di["pred_frame"].isin(["Frame_A", "Frame_B"])]
        n_fa = int((di_ab["pred_frame"] == "Frame_A").sum())
        n_fb = int((di_ab["pred_frame"] == "Frame_B").sum())
        fa_share = 100.0 * n_fa / max(n_fa + n_fb, 1)

        # Direct preposition identity among alternating verbs in this genre
        alt_preps_ok = 0
        alt_verbs_tested = 0
        for v_id, grp in di_ab.groupby("dd_id"):
            p_a = set(grp[grp["pred_frame"] == "Frame_A"]["obl_prep"].dropna())
            p_b = set(grp[grp["pred_frame"] == "Frame_B"]["obl_prep"].dropna())
            p_a.discard("")
            p_b.discard("")
            if p_a and p_b:
                alt_verbs_tested += 1
                if p_a & p_b:
                    alt_preps_ok += 1
        prep_id_pct = 100.0 * alt_preps_ok / max(alt_verbs_tested, 1)

        # Dominant preposition in ditransitives
        b_share = 100.0 * (di["obl_prep"] == "ב").mean() if n_di else 0.0
        min_share = 100.0 * (di["obl_prep"] == "מן").mean() if n_di else 0.0

        t_info = tok_totals.loc[g]
        rows.append({
            "subcorpus": g,
            "register": register_map[g],
            "n_tokens": int(t_info["n_tokens_total"]),
            "n_verbs": int(t_info["n_verbs_total"]),
            "n_dd_occ": n_dd,
            "dd_per_10k_tok": round(10000.0 * n_dd / t_info["n_tokens_total"], 2),
            "n_ditrans": n_di,
            "ditrans_rate_pct": round(100.0 * n_di / max(n_dd, 1), 2),
            "n_frame_a": n_fa,
            "n_frame_b": n_fb,
            "frame_a_share_pct": round(fa_share, 2),
            "n_alt_verbs_in_genre": alt_verbs_tested,
            "prep_identity_pct": round(prep_id_pct, 2),
            "ditrans_prep_b_pct": round(b_share, 2),
            "ditrans_prep_min_pct": round(min_share, 2),
            "manner_any_dir_pct": round(float(t_info["any_dir_rate_pct"]), 2),
            "manner_complex_sat_pct": round(float(t_info["complex_sat_rate_pct"]), 2),
            "manner_complex_per_10k_verbs": round(float(t_info["complex_per_10k_verbs"]), 2),
        })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(TABLES_DIR / "phase9_modern_genre_stratification.csv", index=False, encoding="utf-8-sig")
    print(
        df_out[
            [
                "subcorpus",
                "register",
                "dd_per_10k_tok",
                "ditrans_rate_pct",
                "frame_a_share_pct",
                "prep_identity_pct",
                "manner_complex_sat_pct",
                "manner_any_dir_pct",
            ]
        ].to_string(index=False)
    )
    return df_out


def analyze_diachronic_verb_trajectories() -> pd.DataFrame:
    """Initiative C: 5-period Frame A/B & Preposition trajectories of 15 iconic D&D verbs."""
    print("\n=== INITIATIVE C: Diachronic Frame Trajectories of 15 Iconic Verbs ===")
    occ = pd.read_parquet(OCC_PATH)

    # 15 iconic verbs with solid attestation across all 5 periods (5 A, 6 A/B, 4 B)
    ICONIC_VERBS = [
        # Gold A (Non-alternating Locatum-object)
        ("נתן", "give/put", "A"),
        ("הביא", "bring", "A"),
        ("שלח", "send", "A"),
        ("שפך", "pour", "A"),
        ("זרק", "throw", "A"),
        # Gold A/B (Alternating)
        ("מלא", "fill", "A/B"),
        ("שם", "put", "A/B"),
        ("הסיר", "remove", "A/B"),
        ("מנע", "withhold", "A/B"),
        ("פנה", "clear", "A/B"),
        ("נקה", "clean/acquit", "A/B"),
        # Gold B (Non-alternating Location-object)
        ("כסה", "cover", "B"),
        ("טמא", "defile", "B"),
        ("סבב", "surround", "B"),
        ("קדש", "sanctify", "B"),
    ]

    rows = []
    for lemma, gloss, gold_cls in ICONIC_VERBS:
        sub_v = occ[occ["dd_lemma"] == lemma]
        # Disambiguate polysemous `שלח` (appears in both A and A/B in D&D? keep matching gold_cls if distinct)
        if len(sub_v["dd_paper_class"].unique()) > 1 and (sub_v["dd_paper_class"] == gold_cls).any():
            sub_v = sub_v[sub_v["dd_paper_class"] == gold_cls]

        for p in PERIOD_ORDER:
            sp = sub_v[sub_v["period"] == p]
            n_tot = len(sp)
            di = sp[sp["frame_completeness"] == "ditransitive"]
            n_di = len(di)
            di_ab = di[di["pred_frame"].isin(["Frame_A", "Frame_B"])]
            n_fa = int((di_ab["pred_frame"] == "Frame_A").sum())
            n_fb = int((di_ab["pred_frame"] == "Frame_B").sum())
            fa_pct = (100.0 * n_fa / (n_fa + n_fb)) if (n_fa + n_fb) >= 3 else np.nan
            top_prep = ""
            if n_di > 0:
                vc = di["obl_prep"].replace("", np.nan).dropna().value_counts()
                if len(vc):
                    top_prep = f"{vc.index[0]} ({100*vc.iloc[0]/n_di:.0f}%)"
            rows.append({
                "dd_lemma": lemma,
                "gloss": gloss,
                "gold_class": gold_cls,
                "period": p,
                "n_total": n_tot,
                "n_ditrans": n_di,
                "n_frame_a": n_fa,
                "n_frame_b": n_fb,
                "frame_a_share_pct": round(fa_pct, 1) if not np.isnan(fa_pct) else np.nan,
                "top_prep": top_prep,
            })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(TABLES_DIR / "phase9_diachronic_verb_trajectories.csv", index=False, encoding="utf-8-sig")

    piv = df_out.pivot(index=["gold_class", "dd_lemma", "gloss"], columns="period", values="frame_a_share_pct")[PERIOD_ORDER]
    piv["Delta_Mod_Mik"] = piv["Modern"] - piv["Mikra"]
    print("\nFrame A Share (%) Across 5 Periods (min 3 Frame A/B ditransitives per cell):")
    print(piv.to_string())
    return df_out


def plot_phase9_figures(
    talmy_period: pd.DataFrame,
    talmy_modern: pd.DataFrame,
    genre_df: pd.DataFrame,
    traj_df: pd.DataFrame,
) -> None:
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.02)
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    # =========================================================================
    # FIGURE 9.1: Talmy's Verb-Framed -> Satellite-Framed Shift (3 panels)
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.3))

    # Panel A: Complex Directional Satellite Attachment Rate (%) across 5 Periods
    styles = {
        "Manner_Intrans": ("#DC2626", "o", "-", "Manner-of-Motion (Intrans.)"),
        "Manner_Caused": ("#F59E0B", "s", "-", "Manner-of-Motion (Caused)"),
        "Manner_All": ("#7C2D12", "D", "--", "All Manner Verbs (Combined)"),
        "Path_Control": ("#2563EB", "^", ":", "Path Verbs (Control)"),
    }
    x_p = np.arange(len(PERIOD_ORDER))
    for vg, (col, mk, ls, lbl) in styles.items():
        sub = talmy_period[talmy_period["verb_group"] == vg].set_index("period").loc[PERIOD_ORDER]
        y = sub["complex_sat_rate_pct"].values
        axes[0].plot(x_p, y, color=col, marker=mk, linestyle=ls, linewidth=2.3, markersize=6.5, label=lbl)
        for xi, yi in zip(x_p, y):
            if vg in ("Manner_All", "Path_Control"):
                offset = 0.45 if (vg == "Manner_All" and xi != 3) else (-0.85 if vg == "Path_Control" else -0.85)
                axes[0].text(xi, yi + offset, f"{yi:.1f}%", ha="center", va="bottom", fontsize=7.8, color=col, fontweight="bold")
    axes[0].set_ylim(0.5, 12.2)
    axes[0].set_xticks(x_p)
    axes[0].set_xticklabels(PERIOD_ORDER, fontsize=9)
    axes[0].set_ylabel("% of Group Verbs with Complex Path Satellite")
    axes[0].set_title("A. Complex Directional Satellites Across 3,000 Years")
    axes[0].legend(frameon=True, fontsize=8, loc="upper left")

    # Panel B: Ratio of Manner-Complex-Sat / Path-Complex-Sat & Density per 10k Verbs
    m_all = talmy_period[talmy_period["verb_group"] == "Manner_All"].set_index("period").loc[PERIOD_ORDER]
    p_ctl = talmy_period[talmy_period["verb_group"] == "Path_Control"].set_index("period").loc[PERIOD_ORDER]
    ratio = m_all["complex_sat_rate_pct"].values / np.maximum(p_ctl["complex_sat_rate_pct"].values, 0.01)
    dens = m_all["complex_per_10k_verbs"].values

    bars = axes[1].bar(x_p, dens, width=0.52, color="#B91C1C", alpha=0.82, label="Manner+ComplexSat / 10k Verbs")
    axes[1].set_ylim(0, 6.2)
    for xi, d_v in zip(x_p, dens):
        axes[1].text(xi, d_v + 0.18, f"{d_v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#7F1D1D")
    ax1_r = axes[1].twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.set_ylim(0.6, 3.7)
    ax1_r.plot(x_p, ratio, color="#0F766E", marker="o", linewidth=2.4, markersize=6.5, label="Manner / Path Satellite Ratio")
    for xi, r_v in zip(x_p, ratio):
        ax1_r.text(xi, r_v + 0.04, f"{r_v:.2f}×", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#0F766E")
    axes[1].set_xticks(x_p)
    axes[1].set_xticklabels(PERIOD_ORDER, fontsize=9)
    axes[1].set_ylabel("Manner + Complex Satellite (per 10k Verbs)", color="#7F1D1D")
    ax1_r.set_ylabel("Manner / Path Rate Ratio", color="#0F766E")
    axes[1].set_title("B. Satellite-Framed Density & Relative Convergence")
    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, frameon=True, fontsize=7.8, loc="upper left")

    # Panel C: Modern Hebrew 7 Genres (Highlighting Translated vs Original Literature!)
    m_gen = talmy_modern[talmy_modern["verb_group"] == "Manner_All"].set_index("subcorpus").loc[MODERN_GENRE_ORDER]
    x_g = np.arange(len(MODERN_GENRE_ORDER))
    g_colors = ["#64748B", "#64748B", "#64748B", "#2563EB", "#DC2626", "#059669", "#059669"]
    vals_c = m_gen["complex_sat_rate_pct"].values
    vals_a = m_gen["any_dir_rate_pct"].values
    w = 0.38
    axes[2].bar(x_g - w / 2, vals_c, width=w, color=g_colors, alpha=0.92, label="Complex Sat. (%)")
    axes[2].bar(x_g + w / 2, vals_a, width=w, color=g_colors, alpha=0.38, hatch="//", edgecolor="black", linewidth=0.5, label="Any Dir. Sat. (incl. אל) (%)")
    for xi, vc, va in zip(x_g, vals_c, vals_a):
        axes[2].text(xi - w / 2, vc + 0.3, f"{vc:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        axes[2].text(xi + w / 2, va + 0.3, f"{va:.1f}", ha="center", va="bottom", fontsize=7.2)
    axes[2].set_xticks(x_g)
    axes[2].set_xticklabels([MODERN_GENRE_LABELS[g] for g in MODERN_GENRE_ORDER], fontsize=7.8)
    axes[2].set_ylabel("% of Manner-of-Motion Verbs")
    axes[2].set_title("C. Modern Genres: Translated vs. Original Literature")
    axes[2].legend(frameon=True, fontsize=8, loc="upper left")

    fig.suptitle(
        "Initiative A: Testing Talmy's Verb-Framed → Satellite-Framed Shift Across 3,000 Years of Hebrew",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig9_1_talmy_typological_shift.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 9.2: Modern Hebrew Register & Genre Stratification (2 panels)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4))
    g_ord = genre_df.set_index("subcorpus").loc[MODERN_GENRE_ORDER]
    x_g = np.arange(len(MODERN_GENRE_ORDER))

    # Panel A: Preposition Identity (%) & Frame A Share (%) across the Formal -> Informal axis
    axes[0].plot(x_g, g_ord["prep_identity_pct"].values, color="#059669", marker="o", linewidth=2.4, markersize=7, label="Preposition Identity (%)")
    axes[0].plot(x_g, g_ord["frame_a_share_pct"].values, color="#2563EB", marker="s", linewidth=2.4, markersize=7, label="Frame A Share (%)")
    axes[0].plot(x_g, g_ord["ditrans_rate_pct"].values, color="#7C3AED", marker="^", linestyle="--", linewidth=2.0, markersize=6.5, label="Ditransitive Rate (%)")
    for xi in x_g:
        pi_v = g_ord["prep_identity_pct"].iloc[xi]
        fa_v = g_ord["frame_a_share_pct"].iloc[xi]
        pi_off = 3.0 if pi_v >= fa_v else -6.5
        fa_off = -6.5 if pi_v >= fa_v else 3.2
        axes[0].text(xi, pi_v + pi_off, f"{pi_v:.0f}%", ha="center", fontsize=8, color="#059669", fontweight="bold")
        axes[0].text(xi, fa_v + fa_off, f"{fa_v:.0f}%", ha="center", fontsize=8, color="#2563EB", fontweight="bold")
    axes[0].axvspan(-0.4, 2.4, color="#E2E8F0", alpha=0.35, label="Formal Register")
    axes[0].axvspan(2.6, 4.4, color="#DBEAFE", alpha=0.35, label="Literary Register")
    axes[0].axvspan(4.6, 6.4, color="#DCFCE7", alpha=0.35, label="Informal Web")
    axes[0].set_xticks(x_g)
    axes[0].set_xticklabels([MODERN_GENRE_LABELS[g] for g in MODERN_GENRE_ORDER], fontsize=8.2)
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_title("A. Locative Alternation Metrics Across Modern Registers")
    axes[0].legend(frameon=True, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)

    # Panel B: Scatter of D&D Locative Density vs. Manner+ComplexSat Rate (colored by Register)
    reg_pal = {"Formal": "#475569", "Literary": "#2563EB", "Informal_Web": "#059669"}
    for r in genre_df.itertuples(index=False):
        c = "#DC2626" if r.subcorpus == "literary_translated" else reg_pal[r.register]
        mk = "D" if r.subcorpus == "literary_translated" else "o"
        axes[1].scatter(
            r.dd_per_10k_tok,
            r.manner_complex_sat_pct,
            s=180,
            color=c,
            marker=mk,
            edgecolor="black",
            linewidth=0.8,
            zorder=4,
        )
        axes[1].annotate(
            r.subcorpus.replace("_", "\n"),
            (r.dd_per_10k_tok, r.manner_complex_sat_pct),
            xytext=(7, 5),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color=c,
        )
    axes[1].set_xlabel("Classical D&D Locative Verb Density (per 10k Tokens)")
    axes[1].set_ylabel("Manner + Complex Directional Satellite Rate (%)")
    axes[1].set_title("B. Classical Locative Density vs. Satellite-Framed Innovation")

    fig.suptitle(
        "Initiative B: Sociolinguistic & Genre Stratification of Locative Syntax in Modern Hebrew",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig9_2_modern_genre_stratification.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 9.3: Diachronic Frame Trajectories of 15 Iconic Verbs (2 panels)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel A: Heatmap of Frame A Share (%) across 5 Periods
    piv = traj_df.pivot(index=["gold_class", "dd_lemma", "gloss"], columns="period", values="frame_a_share_pct")[PERIOD_ORDER]
    # Order by Gold Class: A, A/B, B
    cls_rank = {"A": 0, "A/B": 1, "B": 2}
    piv = piv.loc[sorted(piv.index, key=lambda idx: (cls_rank[idx[0]], idx[1]))]
    ylabels = [f"[{c}] {lem} ({gl})" for c, lem, gl in piv.index]

    sns.heatmap(
        piv.values,
        ax=axes[0],
        cmap="RdBu",
        vmin=0,
        vmax=100,
        annot=True,
        fmt=".0f",
        linewidths=0.6,
        linecolor="white",
        xticklabels=PERIOD_ORDER,
        yticklabels=ylabels,
        cbar_kws={"label": "Frame A Share (%) [Blue=Frame A, Red=Frame B]"},
        mask=np.isnan(piv.values),
    )
    axes[0].set_facecolor("#F1F5F9")
    axes[0].axhline(5, color="black", linewidth=2.0)
    axes[0].axhline(11, color="black", linewidth=2.0)
    axes[0].set_title("A. Frame A Share (%) Across 5 Periods (15 Iconic D&D Verbs)")
    axes[0].set_xlabel("Historical Period")
    axes[0].tick_params(axis="y", labelsize=8.8)

    # Panel B: Spotlight Diachronic Trajectories for 6 Key Verbs
    spotlights = [
        ("נתן", "נתן (A: give/put)", "#1D4ED8", "o", "-"),
        ("שלח", "שלח (A: send)", "#60A5FA", "s", "--"),
        ("מלא", "מלא (A/B: fill)", "#7C3AED", "D", "-"),
        ("הסיר", "הסיר (A/B: remove)", "#059669", "^", "-"),
        ("שם", "שם (A/B: put)", "#F59E0B", "v", "--"),
        ("כסה", "כסה (B: cover)", "#DC2626", "P", "-"),
    ]
    for lem, lbl, col, mk, ls in spotlights:
        sv = traj_df[traj_df["dd_lemma"] == lem].set_index("period").loc[PERIOD_ORDER]
        y = sv["frame_a_share_pct"].values
        axes[1].plot(x_p, y, color=col, marker=mk, linestyle=ls, linewidth=2.3, markersize=7, label=lbl)
    axes[1].axhline(50, color="#94A3B8", linestyle=":", linewidth=1.2)
    axes[1].set_xticks(x_p)
    axes[1].set_xticklabels(PERIOD_ORDER, fontsize=9)
    axes[1].set_ylim(-5, 105)
    axes[1].set_ylabel("Frame A Share (%)")
    axes[1].set_xlabel("Historical Period")
    axes[1].set_title("B. Diachronic Frame Trajectories of 6 Spotlight Verbs")
    axes[1].legend(frameon=True, fontsize=8.3, loc="lower left")

    fig.suptitle(
        "Initiative C: 3,000-Year Frame A / Frame B Trajectories of Iconic Hebrew Locative Verbs",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig9_3_diachronic_verb_trajectories.png", bbox_inches="tight")
    plt.close(fig)
    print(
        f"Saved Phase 9 figures -> fig9_1, fig9_2, fig9_3 in {FIG_DIR}"
    )


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    talmy_period, talmy_modern, stats_df, ex_df = analyze_talmy_shift()
    genre_df = analyze_modern_genre_stratification(talmy_modern)
    traj_df = analyze_diachronic_verb_trajectories()
    plot_phase9_figures(talmy_period, talmy_modern, genre_df, traj_df)
    print("\nAll Phase 9 Personal Initiative analyses complete!")


if __name__ == "__main__":
    main()
