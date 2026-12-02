"""Phase 4 (§4): Comprehensive Corpus Statistical Analysis across all 5 historical
periods and 16 sub-corpora (including all 6 Modern Hebrew genres).

Computes and exports:
  - results/tables/phase4_overview_by_period.csv
  - results/tables/phase4_overview_by_subcorpus.csv
  - results/tables/phase4_top_words_and_lemmas.csv
  - results/tables/phase4_lexical_overlap_jaccard.csv
  - results/tables/phase4_pos_distribution.csv
  - results/tables/phase4_morph_features.csv
  - results/tables/phase4_deprel_distribution.csv
  - results/tables/phase4_preposition_distribution.csv
  - results/tables/phase4_zipf_data.csv
"""

from __future__ import annotations

import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PARSED_DIR = Path("data/parsed")
TABLES_DIR = Path("results/tables")

PERIOD_ORDER = ["Mikra", "Hazal", "Medieval", "Haskala", "Modern"]
SHARD_ORDER = [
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

HEB_RE = re.compile(r"[\u05D0-\u05EA]")
SUBORD_DEPRELS = {"advcl", "ccomp", "xcomp", "acl", "acl:relcl", "csubj", "csubj:pass"}
TRACKED_PREPS = ["ב", "ל", "מ/מן", "כ", "את", "של", "על", "אל", "עם", "בין", "עד", "תחת", "אחרי"]
PREFIX_LETTERS = ["ו", "ה", "ב", "ל", "מ", "כ", "ש"]


def compute_sttr(items: list[str], chunk_size: int = 1000) -> float:
    """Standardized Type-Token Ratio averaged over non-overlapping fixed chunks."""
    n_chunks = len(items) // chunk_size
    if n_chunks == 0:
        return len(set(items)) / max(len(items), 1)
    ratios = [
        len(set(items[i * chunk_size : (i + 1) * chunk_size])) / chunk_size
        for i in range(n_chunks)
    ]
    return float(np.mean(ratios))


def compute_sv_vs_counts(tok_df: pd.DataFrame) -> tuple[int, int]:
    """Count subject-before-verb (SV) vs verb-before-subject (VS) for nsubj->VERB."""
    # Map (sent_id, tok_idx) -> pos using fast numpy/pandas alignment within sentences
    # Since tokens are contiguous per sent_id with tok_idx 0..k-1, we can map via sentence offset!
    sub = tok_df[["sent_id", "tok_idx", "pos", "dep_head_idx", "dep_func"]]
    # Build lookup of verb positions: (sent_id, tok_idx) where pos == 'VERB'
    verbs = sub[sub["pos"] == "VERB"][["sent_id", "tok_idx"]].copy()
    verbs["head_is_verb"] = True
    verbs = verbs.rename(columns={"tok_idx": "dep_head_idx"})

    ns = sub[sub["dep_func"].isin(["nsubj", "nsubj:pass"])][
        ["sent_id", "tok_idx", "dep_head_idx"]
    ]
    merged = ns.merge(verbs, on=["sent_id", "dep_head_idx"], how="inner")
    sv = int((merged["tok_idx"] < merged["dep_head_idx"]).sum())
    vs = int((merged["tok_idx"] > merged["dep_head_idx"]).sum())
    return sv, vs


def extract_preposition_counts(tok_df: pd.DataFrame) -> Counter[str]:
    """Count both standalone prepositions (ADP/case) and cliticized ADP prefixes."""
    counts: Counter[str] = Counter()

    # 1. Standalone prepositions (pos == ADP or dep_func starts with 'case')
    adp_mask = (tok_df["pos"] == "ADP") | (tok_df["dep_func"].astype(str).str.startswith("case"))
    for lex, surface in zip(tok_df.loc[adp_mask, "lex"], tok_df.loc[adp_mask, "token"]):
        val = lex if (lex and lex != "[BLANK]") else surface
        if val in ("מן", "מ", "ממנו", "ממנה", "מהם", "מהן", "ממך", "ממני", "מאיתנו", "מכם"):
            counts["מ/מן"] += 1
        elif val in ("ב", "בו", "בה", "בם", "בהם", "בהן", "בך", "בי", "בנו", "בכם"):
            counts["ב"] += 1
        elif val in ("ל", "לו", "לה", "להם", "להן", "לך", "לי", "לנו", "לכם", "למו"):
            counts["ל"] += 1
        elif val in ("כ", "כמו", "כמוהו", "כמוה", "כמוהם", "כמוני", "כמוך"):
            counts["כ"] += 1
        elif val in ("את", "אותו", "אותה", "אותם", "אותן", "אותי", "אותך", "אותנו", "אתכם"):
            counts["את"] += 1
        elif val in ("של", "שלו", "שלה", "שלהם", "שלהן", "שלי", "שלך", "שלנו", "שלכם"):
            counts["של"] += 1
        elif val in ("על", "עליו", "עליה", "עליהם", "עלי", "עליך", "עלינו", "עליכם"):
            counts["על"] += 1
        elif val in ("אל", "אליו", "אליה", "אליהם", "אלי", "אליך", "אלינו", "אליכם"):
            counts["אל"] += 1
        elif val in ("עם", "עמו", "עמה", "עמם", "עמהם", "עמי", "עמך", "עמנו"):
            counts["עם"] += 1
        elif val in ("בין", "ביני", "בינך", "בינו", "בינה", "ביניהם", "בינינו"):
            counts["בין"] += 1
        elif val == "עד":
            counts["עד"] += 1
        elif val in ("תחת", "תחתיו", "תחתיה", "תחתיהם"):
            counts["תחת"] += 1
        elif val in ("אחרי", "אחריו", "אחריה", "אחריהם", "אחר"):
            counts["אחרי"] += 1

    # 2. Cliticized ADP prefixes on non-ADP tokens (e.g., seg='ב|מים', prefixes='DET|ADP')
    clitic_mask = (~adp_mask) & tok_df["prefixes"].astype(str).str.contains("ADP", regex=False)
    for seg_str in tok_df.loc[clitic_mask, "seg"]:
        if "|" in seg_str:
            pref_part = seg_str.split("|", 1)[0]
            # Extract actual preposition letter(s) in the prefix segment
            if "ב" in pref_part:
                counts["ב"] += 1
            if "ל" in pref_part:
                counts["ל"] += 1
            if "מ" in pref_part:
                counts["מ/מן"] += 1
            if "כ" in pref_part:
                counts["כ"] += 1
        else:
            # Fused pronominal prepositions tagged PRON with pref=['ADP'] (e.g. 'בו', 'ממנו', 'לו')
            if seg_str.startswith("ב"):
                counts["ב"] += 1
            elif seg_str.startswith("מ"):
                counts["מ/מן"] += 1
            elif seg_str.startswith("ל"):
                counts["ל"] += 1
            elif seg_str.startswith("כ"):
                counts["כ"] += 1

    return counts


def extract_prefix_letter_counts(tok_df: pd.DataFrame) -> Counter[str]:
    counts: Counter[str] = Counter()
    has_pref = tok_df["seg"].str.contains("|", regex=False)
    for seg_str in tok_df.loc[has_pref, "seg"]:
        pref_part = seg_str.split("|", 1)[0]
        for ch in pref_part:
            if ch in PREFIX_LETTERS:
                counts[ch] += 1
    return counts


def analyze_shard(shard: str) -> dict:
    s_df = pd.read_parquet(PARSED_DIR / f"{shard}__sents.parquet")
    t_df = pd.read_parquet(PARSED_DIR / f"{shard}__tokens.parquet")

    period = str(s_df["period"].iloc[0])
    subcorpus = str(s_df["subcorpus"].iloc[0])

    # Non-punctuation tokens (actual words)
    non_punct = t_df[t_df["pos"] != "PUNCT"]
    words_list = non_punct["token"].tolist()
    lemmas_valid = [
        lx for lx in non_punct["lex"].tolist() if lx and lx != "[BLANK]"
    ]

    # Unique surface words per sentence (non-punct)
    uniq_words_per_sent = (
        non_punct.groupby("sent_id", sort=False)["token"].nunique().reindex(s_df["sent_id"], fill_value=0)
    )
    n_words_series = s_df["n_words"].astype(float)
    depth_series = s_df["tree_depth"].astype(float)
    mdd_series = s_df["mean_dep_dist"].astype(float)
    norm_depth_log = depth_series / np.log2(n_words_series.clip(lower=1) + 1.0)
    norm_depth_lin = depth_series / n_words_series.clip(lower=1)
    uniq_ratio_sent = uniq_words_per_sent.values / n_words_series.clip(lower=1).values

    # Word order SV vs VS
    sv_cnt, vs_cnt = compute_sv_vs_counts(t_df)

    # Counts for aggregation to period level
    pos_counts = Counter(t_df["pos"].astype(str))
    deprel_counts = Counter(t_df["dep_func"].astype(str))
    gender_counts = Counter(t_df["gender"].astype(str))
    number_counts = Counter(t_df["number"].astype(str))
    person_counts = Counter(t_df["person"].astype(str))
    tense_counts = Counter(t_df["tense"].astype(str))
    prefix_pos_counts = Counter(
        p for ps in t_df["prefixes"].astype(str) if ps for p in ps.split("|")
    )
    prefix_letter_counts = extract_prefix_letter_counts(t_df)
    prep_counts = extract_preposition_counts(t_df)

    # Suffix breakdown by POS
    suff_df = t_df[t_df["has_suffix"]]
    suff_noun = int((suff_df["pos"] == "NOUN").sum())
    suff_verb = int((suff_df["pos"] == "VERB").sum())
    suff_adp = int((suff_df["pos"] == "ADP").sum())
    suff_total = int(len(suff_df))

    n_tokens = len(t_df)
    n_words_tot = len(non_punct)
    n_blank = int((t_df["lex"] == "[BLANK]").sum())
    n_conj = int(deprel_counts.get("conj", 0))
    n_subord = int(sum(deprel_counts.get(d, 0) for d in SUBORD_DEPRELS))
    n_smixut = int(deprel_counts.get("compound:smixut", 0))
    n_case_acc = int(deprel_counts.get("case:acc", 0))
    n_verbs = int(pos_counts.get("VERB", 0))
    n_nouns = int(pos_counts.get("NOUN", 0))
    n_pass_subj = int(deprel_counts.get("nsubj:pass", 0))
    n_nsubj = int(deprel_counts.get("nsubj", 0))

    word_counter = Counter(words_list)
    lemma_counter = Counter(lemmas_valid)

    overview = {
        "period": period,
        "subcorpus": subcorpus,
        "shard": shard,
        "n_sents": len(s_df),
        "n_tokens": n_tokens,
        "n_words": n_words_tot,
        "vocab_words": len(word_counter),
        "vocab_lemmas": len(lemma_counter),
        "sttr_words_1k": round(compute_sttr(words_list, 1000), 4),
        "sttr_lemmas_1k": round(compute_sttr(lemmas_valid, 1000), 4),
        "sent_len_mean": round(float(n_words_series.mean()), 2),
        "sent_len_median": round(float(n_words_series.median()), 2),
        "sent_len_std": round(float(n_words_series.std()), 2),
        "sent_len_iqr": round(float(n_words_series.quantile(0.75) - n_words_series.quantile(0.25)), 2),
        "sent_len_p95": round(float(n_words_series.quantile(0.95)), 2),
        "uniq_words_per_sent_mean": round(float(uniq_words_per_sent.mean()), 2),
        "uniq_lemmas_per_sent_mean": round(float(s_df["n_unique_lemmas"].mean()), 2),
        "uniq_word_ratio_sent": round(float(np.mean(uniq_ratio_sent)), 4),
        "tree_depth_mean": round(float(depth_series.mean()), 3),
        "tree_depth_median": round(float(depth_series.median()), 2),
        "tree_depth_std": round(float(depth_series.std()), 3),
        "tree_depth_p95": round(float(depth_series.quantile(0.95)), 2),
        "tree_depth_norm_log": round(float(norm_depth_log.mean()), 4),
        "tree_depth_norm_lin": round(float(norm_depth_lin.mean()), 4),
        "mdd_mean": round(float(mdd_series.mean()), 3),
        "blank_lex_pct": round(100.0 * n_blank / max(n_tokens, 1), 3),
        "noun_to_verb_ratio": round(n_nouns / max(n_verbs, 1), 3),
        "sv_count": sv_cnt,
        "vs_count": vs_cnt,
        "sv_pct": round(100.0 * sv_cnt / max(sv_cnt + vs_cnt, 1), 2),
        "conj_per_10k_words": round(10000.0 * n_conj / max(n_words_tot, 1), 1),
        "subord_per_10k_words": round(10000.0 * n_subord / max(n_words_tot, 1), 1),
        "hypotaxis_to_parataxis": round(n_subord / max(n_conj, 1), 3),
        "smixut_per_10k_words": round(10000.0 * n_smixut / max(n_words_tot, 1), 1),
        "shel_per_10k_words": round(10000.0 * prep_counts.get("של", 0) / max(n_words_tot, 1), 1),
        "noun_suffix_pct_of_nouns": round(100.0 * suff_noun / max(n_nouns, 1), 2),
        "verb_suffix_pct_of_verbs": round(100.0 * suff_verb / max(n_verbs, 1), 2),
        "case_acc_per_10k_words": round(10000.0 * n_case_acc / max(n_words_tot, 1), 1),
        "pass_subj_pct_of_subj": round(100.0 * n_pass_subj / max(n_nsubj + n_pass_subj, 1), 2),
    }

    return {
        "overview": overview,
        "s_df_metrics": pd.DataFrame({
            "period": period,
            "n_words": n_words_series.values,
            "uniq_words": uniq_words_per_sent.values,
            "uniq_lemmas": s_df["n_unique_lemmas"].values,
            "tree_depth": depth_series.values,
            "mdd": mdd_series.values,
            "norm_depth_log": norm_depth_log.values,
            "norm_depth_lin": norm_depth_lin.values,
            "uniq_ratio": uniq_ratio_sent,
        }),
        "word_counter": word_counter,
        "lemma_counter": lemma_counter,
        "words_list": words_list,
        "lemmas_valid": lemmas_valid,
        "pos_counts": pos_counts,
        "deprel_counts": deprel_counts,
        "gender_counts": gender_counts,
        "number_counts": number_counts,
        "person_counts": person_counts,
        "tense_counts": tense_counts,
        "prefix_pos_counts": prefix_pos_counts,
        "prefix_letter_counts": prefix_letter_counts,
        "prep_counts": prep_counts,
        "suff_counts": {
            "total": suff_total,
            "noun": suff_noun,
            "verb": suff_verb,
            "adp": suff_adp,
        },
        "n_tokens": n_tokens,
        "n_words": n_words_tot,
        "n_blank": n_blank,
        "sv_cnt": sv_cnt,
        "vs_cnt": vs_cnt,
    }


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    shard_results: list[dict] = []

    for shard in SHARD_ORDER:
        print(f"Analyzing {shard}...")
        shard_results.append(analyze_shard(shard))

    # 1. Subcorpus overview CSV
    sub_df = pd.DataFrame([r["overview"] for r in shard_results])
    sub_df.to_csv(TABLES_DIR / "phase4_overview_by_subcorpus.csv", index=False, encoding="utf-8-sig")

    # 2. Aggregate to 5 periods
    period_overviews: list[dict] = []
    period_word_counters: dict[str, Counter[str]] = {}
    period_lemma_counters: dict[str, Counter[str]] = {}
    pos_rows: list[dict] = []
    deprel_rows: list[dict] = []
    morph_rows: list[dict] = []
    prep_rows: list[dict] = []
    zipf_rows: list[dict] = []

    def append_dist_rows(
        level: str,
        name: str,
        n_tokens: int,
        n_words: int,
        pos_c: Counter[str],
        deprel_c: Counter[str],
        g_c: Counter[str],
        num_c: Counter[str],
        per_c: Counter[str],
        tense_c: Counter[str],
        pref_pos_c: Counter[str],
        pref_let_c: Counter[str],
        suff_c: dict[str, int],
        prep_c: Counter[str],
    ) -> None:
        # POS distribution (% of non-punct words + PUNCT % of all tokens)
        pos_row = {"level": level, "group": name, "n_tokens": n_tokens, "n_words": n_words}
        for p in ["NOUN", "VERB", "ADP", "ADJ", "PROPN", "PRON", "ADV", "CCONJ", "SCONJ", "NUM", "AUX", "DET", "INTJ", "PART", "PUNCT"]:
            denom = n_tokens if p == "PUNCT" else max(n_words, 1)
            pos_row[p] = round(100.0 * pos_c.get(p, 0) / denom, 2)
        pos_row["NOUN_to_VERB"] = round(pos_c.get("NOUN", 0) / max(pos_c.get("VERB", 0), 1), 3)
        pos_rows.append(pos_row)

        # Deprel distribution (% of all tokens)
        dep_row = {"level": level, "group": name, "n_tokens": n_tokens}
        top_deps = [
            "root", "nsubj", "nsubj:pass", "obj", "iobj", "obl", "case", "case:acc", "case:gen",
            "compound:smixut", "conj", "cc", "amod", "advmod", "nmod", "nmod:poss",
            "advcl", "acl", "acl:relcl", "ccomp", "xcomp", "mark", "det", "cop", "aux", "nummod", "appos", "punct",
        ]
        for d in top_deps:
            dep_row[d] = round(100.0 * deprel_c.get(d, 0) / max(n_tokens, 1), 2)
        deprel_rows.append(dep_row)

        # Morph features
        g_tot = sum(v for k, v in g_c.items() if k)
        num_tot = sum(v for k, v in num_c.items() if k)
        per_tot = sum(v for k, v in per_c.items() if k)
        t_tot = sum(v for k, v in tense_c.items() if k)
        m_row = {
            "level": level,
            "group": name,
            "gender_masc_pct": round(100.0 * g_c.get("Masc", 0) / max(g_tot, 1), 2),
            "gender_fem_pct": round(100.0 * g_c.get("Fem", 0) / max(g_tot, 1), 2),
            "num_sing_pct": round(100.0 * num_c.get("Sing", 0) / max(num_tot, 1), 2),
            "num_plur_pct": round(100.0 * num_c.get("Plur", 0) / max(num_tot, 1), 2),
            "num_dual_pct": round(100.0 * num_c.get("Dual", 0) / max(num_tot, 1), 2),
            "person_1_pct": round(100.0 * per_c.get("1", 0) / max(per_tot, 1), 2),
            "person_2_pct": round(100.0 * per_c.get("2", 0) / max(per_tot, 1), 2),
            "person_3_pct": round(100.0 * per_c.get("3", 0) / max(per_tot, 1), 2),
            "tense_past_pct": round(100.0 * tense_c.get("Past", 0) / max(t_tot, 1), 2),
            "tense_pres_pct": round(100.0 * tense_c.get("Pres", 0) / max(t_tot, 1), 2),
            "tense_fut_pct": round(100.0 * tense_c.get("Fut", 0) / max(t_tot, 1), 2),
            "tense_imp_pct": round(100.0 * tense_c.get("Imp", 0) / max(t_tot, 1), 2),
            "suffix_all_per_10k": round(10000.0 * suff_c["total"] / max(n_words, 1), 1),
            "suffix_noun_pct": round(100.0 * suff_c["noun"] / max(pos_c.get("NOUN", 0), 1), 2),
            "suffix_verb_pct": round(100.0 * suff_c["verb"] / max(pos_c.get("VERB", 0), 1), 2),
            "suffix_adp_pct": round(100.0 * suff_c["adp"] / max(pos_c.get("ADP", 0), 1), 2),
        }
        for ptag in ["ADP", "DET", "CCONJ", "SCONJ"]:
            m_row[f"pref_pos_{ptag}_per_10k"] = round(10000.0 * pref_pos_c.get(ptag, 0) / max(n_words, 1), 1)
        for ch in PREFIX_LETTERS:
            m_row[f"pref_char_{ch}_per_10k"] = round(10000.0 * pref_let_c.get(ch, 0) / max(n_words, 1), 1)
        morph_rows.append(m_row)

        # Prepositions per 10k words
        p_row = {"level": level, "group": name, "n_words": n_words}
        for pr in TRACKED_PREPS:
            p_row[pr] = round(10000.0 * prep_c.get(pr, 0) / max(n_words, 1), 1)
        prep_rows.append(p_row)

    # Record subcorpus distributions
    for r in shard_results:
        ov = r["overview"]
        append_dist_rows(
            "subcorpus",
            ov["shard"],
            r["n_tokens"],
            r["n_words"],
            r["pos_counts"],
            r["deprel_counts"],
            r["gender_counts"],
            r["number_counts"],
            r["person_counts"],
            r["tense_counts"],
            r["prefix_pos_counts"],
            r["prefix_letter_counts"],
            r["suff_counts"],
            r["prep_counts"],
        )

    # Aggregate each period
    for period in PERIOD_ORDER:
        grp = [r for r in shard_results if r["overview"]["period"] == period]
        s_metrics = pd.concat([r["s_df_metrics"] for r in grp], ignore_index=True)

        w_counter: Counter[str] = Counter()
        l_counter: Counter[str] = Counter()
        pos_c: Counter[str] = Counter()
        dep_c: Counter[str] = Counter()
        g_c: Counter[str] = Counter()
        num_c: Counter[str] = Counter()
        per_c: Counter[str] = Counter()
        t_c: Counter[str] = Counter()
        pref_pos_c: Counter[str] = Counter()
        pref_let_c: Counter[str] = Counter()
        prep_c: Counter[str] = Counter()
        suff_c = {"total": 0, "noun": 0, "verb": 0, "adp": 0}
        words_concat: list[str] = []
        lemmas_concat: list[str] = []
        n_tokens = n_words = n_blank = sv_cnt = vs_cnt = 0

        for r in grp:
            w_counter.update(r["word_counter"])
            l_counter.update(r["lemma_counter"])
            pos_c.update(r["pos_counts"])
            dep_c.update(r["deprel_counts"])
            g_c.update(r["gender_counts"])
            num_c.update(r["number_counts"])
            per_c.update(r["person_counts"])
            t_c.update(r["tense_counts"])
            pref_pos_c.update(r["prefix_pos_counts"])
            pref_let_c.update(r["prefix_letter_counts"])
            prep_c.update(r["prep_counts"])
            for k in suff_c:
                suff_c[k] += r["suff_counts"][k]
            words_concat.extend(r["words_list"])
            lemmas_concat.extend(r["lemmas_valid"])
            n_tokens += r["n_tokens"]
            n_words += r["n_words"]
            n_blank += r["n_blank"]
            sv_cnt += r["sv_cnt"]
            vs_cnt += r["vs_cnt"]

        period_word_counters[period] = w_counter
        period_lemma_counters[period] = l_counter

        n_conj = dep_c.get("conj", 0)
        n_subord = sum(dep_c.get(d, 0) for d in SUBORD_DEPRELS)
        n_smixut = dep_c.get("compound:smixut", 0)
        n_case_acc = dep_c.get("case:acc", 0)
        n_verbs = pos_c.get("VERB", 0)
        n_nouns = pos_c.get("NOUN", 0)
        n_pass_subj = dep_c.get("nsubj:pass", 0)
        n_nsubj = dep_c.get("nsubj", 0)

        nw = s_metrics["n_words"]
        td = s_metrics["tree_depth"]
        period_overviews.append({
            "period": period,
            "n_sents": len(s_metrics),
            "n_tokens": n_tokens,
            "n_words": n_words,
            "vocab_words": len(w_counter),
            "vocab_lemmas": len(l_counter),
            "sttr_words_1k": round(compute_sttr(words_concat, 1000), 4),
            "sttr_lemmas_1k": round(compute_sttr(lemmas_concat, 1000), 4),
            "sent_len_mean": round(float(nw.mean()), 2),
            "sent_len_median": round(float(nw.median()), 2),
            "sent_len_std": round(float(nw.std()), 2),
            "sent_len_iqr": round(float(nw.quantile(0.75) - nw.quantile(0.25)), 2),
            "sent_len_p95": round(float(nw.quantile(0.95)), 2),
            "uniq_words_per_sent_mean": round(float(s_metrics["uniq_words"].mean()), 2),
            "uniq_lemmas_per_sent_mean": round(float(s_metrics["uniq_lemmas"].mean()), 2),
            "uniq_word_ratio_sent": round(float(s_metrics["uniq_ratio"].mean()), 4),
            "tree_depth_mean": round(float(td.mean()), 3),
            "tree_depth_median": round(float(td.median()), 2),
            "tree_depth_std": round(float(td.std()), 3),
            "tree_depth_p95": round(float(td.quantile(0.95)), 2),
            "tree_depth_norm_log": round(float(s_metrics["norm_depth_log"].mean()), 4),
            "tree_depth_norm_lin": round(float(s_metrics["norm_depth_lin"].mean()), 4),
            "mdd_mean": round(float(s_metrics["mdd"].mean()), 3),
            "blank_lex_pct": round(100.0 * n_blank / max(n_tokens, 1), 3),
            "noun_to_verb_ratio": round(n_nouns / max(n_verbs, 1), 3),
            "sv_count": sv_cnt,
            "vs_count": vs_cnt,
            "sv_pct": round(100.0 * sv_cnt / max(sv_cnt + vs_cnt, 1), 2),
            "conj_per_10k_words": round(10000.0 * n_conj / max(n_words, 1), 1),
            "subord_per_10k_words": round(10000.0 * n_subord / max(n_words, 1), 1),
            "hypotaxis_to_parataxis": round(n_subord / max(n_conj, 1), 3),
            "smixut_per_10k_words": round(10000.0 * n_smixut / max(n_words, 1), 1),
            "shel_per_10k_words": round(10000.0 * prep_c.get("של", 0) / max(n_words, 1), 1),
            "noun_suffix_pct_of_nouns": round(100.0 * suff_c["noun"] / max(n_nouns, 1), 2),
            "verb_suffix_pct_of_verbs": round(100.0 * suff_c["verb"] / max(n_verbs, 1), 2),
            "case_acc_per_10k_words": round(10000.0 * n_case_acc / max(n_words, 1), 1),
            "pass_subj_pct_of_subj": round(100.0 * n_pass_subj / max(n_nsubj + n_pass_subj, 1), 2),
        })

        append_dist_rows(
            "period", period, n_tokens, n_words,
            pos_c, dep_c, g_c, num_c, per_c, t_c, pref_pos_c, pref_let_c, suff_c, prep_c,
        )

        # Zipf curve (sampled log-spaced ranks up to 10,000 for crisp plotting)
        most_comm = l_counter.most_common(10000)
        tot_l = sum(l_counter.values())
        sample_ranks = sorted(
            set(list(range(1, 51)) + [int(round(10 ** x)) for x in np.linspace(1.7, math.log10(max(len(most_comm), 100)), 120)])
        )
        for rk in sample_ranks:
            if 1 <= rk <= len(most_comm):
                lem, cnt = most_comm[rk - 1]
                zipf_rows.append({
                    "period": period,
                    "rank": rk,
                    "lemma": lem,
                    "count": cnt,
                    "rel_freq": cnt / max(tot_l, 1),
                })

    # Save period overview & distribution tables
    per_df = pd.DataFrame(period_overviews)
    per_df.to_csv(TABLES_DIR / "phase4_overview_by_period.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(pos_rows).to_csv(TABLES_DIR / "phase4_pos_distribution.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(deprel_rows).to_csv(TABLES_DIR / "phase4_deprel_distribution.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(morph_rows).to_csv(TABLES_DIR / "phase4_morph_features.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(prep_rows).to_csv(TABLES_DIR / "phase4_preposition_distribution.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(zipf_rows).to_csv(TABLES_DIR / "phase4_zipf_data.csv", index=False, encoding="utf-8-sig")

    # 3. Top 50 words and top 50 lemmas per period
    top_rows: list[dict] = []
    for period in PERIOD_ORDER:
        tot_w = sum(period_word_counters[period].values())
        tot_l = sum(period_lemma_counters[period].values())
        for rank, (w, cnt) in enumerate(period_word_counters[period].most_common(50), start=1):
            top_rows.append({
                "period": period, "kind": "word", "rank": rank, "item": w,
                "count": cnt, "per_10k": round(10000.0 * cnt / max(tot_w, 1), 2),
            })
        for rank, (l, cnt) in enumerate(period_lemma_counters[period].most_common(50), start=1):
            top_rows.append({
                "period": period, "kind": "lemma", "rank": rank, "item": l,
                "count": cnt, "per_10k": round(10000.0 * cnt / max(tot_l, 1), 2),
            })
    pd.DataFrame(top_rows).to_csv(TABLES_DIR / "phase4_top_words_and_lemmas.csv", index=False, encoding="utf-8-sig")

    # 4. Cross-period Jaccard lexical overlap (top 2,000 lemmas per period)
    top2k = {p: {l for l, _ in period_lemma_counters[p].most_common(2000)} for p in PERIOD_ORDER}
    jac_rows: list[dict] = []
    for p1 in PERIOD_ORDER:
        row = {"period": p1}
        for p2 in PERIOD_ORDER:
            inter = len(top2k[p1] & top2k[p2])
            union = len(top2k[p1] | top2k[p2])
            row[p2] = round(inter / max(union, 1), 4)
        jac_rows.append(row)
    pd.DataFrame(jac_rows).to_csv(TABLES_DIR / "phase4_lexical_overlap_jaccard.csv", index=False, encoding="utf-8-sig")

    # Print key executive summary to stdout
    print("\n=== PERIOD OVERVIEW ===")
    cols = [
        "period", "n_sents", "n_words", "vocab_lemmas", "sttr_lemmas_1k",
        "sent_len_mean", "uniq_lemmas_per_sent_mean", "tree_depth_mean",
        "tree_depth_norm_log", "mdd_mean", "sv_pct", "hypotaxis_to_parataxis",
        "noun_to_verb_ratio", "blank_lex_pct",
    ]
    print(per_df[cols].to_string(index=False))

    print("\n=== MODERN GENRES OVERVIEW ===")
    mod_sub = sub_df[sub_df["period"] == "Modern"]
    print(mod_sub[["subcorpus", "n_words", "sent_len_mean", "tree_depth_mean", "tree_depth_norm_log", "sv_pct", "noun_to_verb_ratio", "smixut_per_10k_words", "blank_lex_pct"]].to_string(index=False))

    print("\n=== JACCARD OVERLAP (TOP 2,000 LEMMAS) ===")
    print(pd.DataFrame(jac_rows).to_string(index=False))


if __name__ == "__main__":
    main()
