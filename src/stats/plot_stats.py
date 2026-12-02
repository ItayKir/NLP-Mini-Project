"""Phase 4 (§4): Generate publication-ready statistical plots in results/figures/.

Reads CSV outputs produced by src/stats/compute_stats.py and creates 7 crisp
300-DPI figures covering lexical, morphological, syntactic, tree-depth,
diachronic, and Modern-genre patterns.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

TABLES_DIR = Path("results/tables")
FIG_DIR = Path("results/figures")

PERIOD_ORDER = ["Mikra", "Hazal", "Medieval", "Haskala", "Modern"]
PALETTE = {
    "Mikra": "#8B4513",
    "Hazal": "#D97706",
    "Medieval": "#2563EB",
    "Haskala": "#7C3AED",
    "Modern": "#059669",
}
PERIOD_COLORS = [PALETTE[p] for p in PERIOD_ORDER]


def setup_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False


def fig1_length_and_depth(per_df: pd.DataFrame, sub_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Panel A: Sentence length (mean & median)
    x = np.arange(len(PERIOD_ORDER))
    w = 0.36
    axes[0].bar(x - w / 2, per_df["sent_len_mean"], width=w, color=PERIOD_COLORS, alpha=0.9, label="Mean")
    axes[0].bar(x + w / 2, per_df["sent_len_median"], width=w, color=PERIOD_COLORS, alpha=0.45, hatch="//", edgecolor="black", linewidth=0.5, label="Median")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(PERIOD_ORDER)
    axes[0].set_ylabel("Words per Sentence")
    axes[0].set_title("A. Sentence Length Across Periods")
    axes[0].legend(frameon=True)
    for i, v in enumerate(per_df["sent_len_mean"]):
        axes[0].text(i - w / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel B: Raw Tree Depth & MDD
    ax1 = axes[1]
    bars = ax1.bar(x, per_df["tree_depth_mean"], width=0.55, color=PERIOD_COLORS, alpha=0.88, label="Mean Tree Depth")
    ax1.set_xticks(x)
    ax1.set_xticklabels(PERIOD_ORDER)
    ax1.set_ylabel("Mean Dependency Tree Depth")
    ax1.set_title("B. Raw Syntactic Tree Depth & MDD")
    for b, v in zip(bars, per_df["tree_depth_mean"]):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(x, per_df["mdd_mean"], color="#111827", marker="o", linewidth=2, label="Mean Dep. Distance (MDD)")
    ax1_r.set_ylabel("Mean Dependency Distance (tokens)")
    ax1_r.set_ylim(0, max(per_df["mdd_mean"]) * 1.35)
    ax1_r.grid(False)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.5)

    # Panel C: Length-normalized tree depth across all 16 sub-corpora (scatter)
    for p in PERIOD_ORDER:
        grp = sub_df[sub_df["period"] == p]
        axes[2].scatter(
            grp["sent_len_mean"],
            grp["tree_depth_mean"],
            s=85,
            color=PALETTE[p],
            label=p,
            edgecolor="white",
            linewidth=0.8,
            zorder=4,
        )
        custom_offsets = {
            "tanakh": (-36, 6),
            "medical": (-38, -10),
            "mid_tannaitic": (5, -10),
            "lit_translated": (-58, 4),
            "tapuz": (5, -2),
            "kneset": (5, 3),
            "blogs": (5, -4),
            "mishnah": (-12, 6),
            "rambam": (-34, -10),
        }
        for _, r in grp.iterrows():
            lbl = r["subcorpus"].replace("literary_", "lit_").replace("midrash_", "mid_")
            dx, dy = custom_offsets.get(lbl, (5, 3))
            axes[2].annotate(
                lbl,
                (r["sent_len_mean"], r["tree_depth_mean"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.5,
                alpha=0.88,
            )
    axes[2].set_xlabel("Mean Sentence Length (words)")
    axes[2].set_ylabel("Mean Tree Depth")
    axes[2].set_title("C. Tree Depth vs. Length (All 16 Sub-Corpora)")
    axes[2].legend(fontsize=8, loc="lower right")

    fig.suptitle("Sentence Length & Syntactic Tree Depth Across Hebrew History", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_1_sent_length_and_tree_depth.png", bbox_inches="tight")
    plt.close(fig)


def fig2_zipf_and_overlap(zipf_df: pd.DataFrame, jac_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Panel A: Log-log Zipf curves
    for p in PERIOD_ORDER:
        sub = zipf_df[zipf_df["period"] == p]
        axes[0].loglog(sub["rank"], sub["rel_freq"], label=p, color=PALETTE[p], linewidth=2.0, alpha=0.9)
    # Reference slope -1
    r_ref = np.array([10, 5000])
    axes[0].loglog(r_ref, 0.08 / r_ref, linestyle="--", color="gray", alpha=0.6, label="Zipf slope = -1")
    axes[0].set_xlabel("Lemma Frequency Rank (log scale)")
    axes[0].set_ylabel("Relative Frequency (log scale)")
    axes[0].set_title("A. Lemma Zipfian Rank-Frequency Curves")
    axes[0].legend(frameon=True)

    # Panel B: Jaccard Overlap Heatmap
    mat = jac_df.set_index("period")[PERIOD_ORDER]
    sns.heatmap(
        mat,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        vmin=0.2,
        vmax=1.0,
        square=True,
        cbar_kws={"label": "Jaccard Similarity"},
        ax=axes[1],
    )
    axes[1].set_title("B. Top-2,000 Lemma Jaccard Overlap")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("")

    fig.suptitle("Lexical Distributions & Cross-Period Vocabulary Continuity", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_2_zipf_and_lexical_overlap.png", bbox_inches="tight")
    plt.close(fig)


def fig3_pos_and_morph(pos_df: pd.DataFrame, morph_df: pd.DataFrame) -> None:
    p_pos = pos_df[pos_df["level"] == "period"].set_index("group").loc[PERIOD_ORDER]
    p_m = morph_df[morph_df["level"] == "period"].set_index("group").loc[PERIOD_ORDER]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

    # Panel A: Key POS proportions
    pos_cols = ["NOUN", "VERB", "ADP", "ADJ", "PROPN", "PRON", "ADV", "SCONJ", "CCONJ"]
    x = np.arange(len(pos_cols))
    w = 0.16
    for i, p in enumerate(PERIOD_ORDER):
        axes[0].bar(x + (i - 2) * w, [p_pos.loc[p, c] for c in pos_cols], width=w, label=p, color=PALETTE[p], alpha=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(pos_cols, rotation=25)
    axes[0].set_ylabel("% of Non-Punctuation Words")
    axes[0].set_title("A. Part-of-Speech Distribution Across Periods")
    axes[0].legend(frameon=True, fontsize=8.5)

    # Panel B: Verbal Tense Distribution (stacked bar)
    tense_cols = ["tense_past_pct", "tense_pres_pct", "tense_fut_pct", "tense_imp_pct"]
    tense_labels = ["Past (qatal/wayyiqtol)", "Present (benoni)", "Future (yiqtol)", "Imperative"]
    tense_colors = ["#1D4ED8", "#10B981", "#F59E0B", "#EF4444"]
    bottom = np.zeros(len(PERIOD_ORDER))
    x2 = np.arange(len(PERIOD_ORDER))
    for col, lbl, c in zip(tense_cols, tense_labels, tense_colors):
        vals = p_m[col].values
        axes[1].bar(x2, vals, bottom=bottom, width=0.58, label=lbl, color=c, alpha=0.88)
        for j, v in enumerate(vals):
            if v >= 6.0:
                axes[1].text(j, bottom[j] + v / 2, f"{v:.0f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        bottom += vals
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(PERIOD_ORDER)
    axes[1].set_ylabel("% of Tense-Marked Verbs")
    axes[1].set_title("B. Verbal Tense/Aspect Distribution")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=True, fontsize=8.5)

    fig.suptitle("Morphological & Part-of-Speech Evolution Across Hebrew Strata", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_3_pos_and_morph_evolution.png", bbox_inches="tight")
    plt.close(fig)


def fig4_syntactic_diachrony(per_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    x = np.arange(len(PERIOD_ORDER))

    # A. Word order SV% vs VS%
    ax = axes[0, 0]
    ax.plot(x, per_df["sv_pct"], marker="o", linewidth=2.5, markersize=8, color="#2563EB", label="Subject-before-Verb (SV %)")
    ax.plot(x, 100 - per_df["sv_pct"], marker="s", linewidth=2.5, markersize=8, color="#DC2626", linestyle="--", label="Verb-before-Subject (VS %)")
    ax.axhline(50, color="gray", linestyle=":", alpha=0.6)
    for i, v in enumerate(per_df["sv_pct"]):
        ax.text(i, v + 2.5, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color="#2563EB")
    ax.set_xticks(x)
    ax.set_xticklabels(PERIOD_ORDER)
    ax.set_ylim(0, 100)
    ax.set_ylabel("% of Verbal Clauses with Explicit nsubj")
    ax.set_title("A. Word Order Shift: Biblical VSO → Modern SVO")
    ax.legend(frameon=True)

    # B. Synthetic vs Analytic possession & object marking
    ax = axes[0, 1]
    ax.plot(x, per_df["smixut_per_10k_words"], marker="o", linewidth=2.3, color="#92400E", label="Construct Chains (smixut / 10k)")
    ax.plot(x, per_df["shel_per_10k_words"], marker="^", linewidth=2.3, color="#059669", label="Analytic Genitive 'shel' / 10k")
    ax.plot(x, per_df["case_acc_per_10k_words"], marker="s", linewidth=2.3, color="#7C3AED", linestyle="--", label="Analytic Accusative 'et' / 10k")
    ax.set_xticks(x)
    ax.set_xticklabels(PERIOD_ORDER)
    ax.set_ylabel("Frequency per 10,000 Words")
    ax.set_title("B. Synthetic Construct vs. Analytic Prepositions")
    ax.legend(frameon=True, fontsize=8.5)

    # C. Parataxis vs Hypotaxis + Noun/Verb suffix rates
    ax = axes[1, 0]
    ax.plot(x, per_df["conj_per_10k_words"], marker="o", linewidth=2.3, color="#D97706", label="Coordination 'conj' (Parataxis) / 10k")
    ax.plot(x, per_df["subord_per_10k_words"], marker="D", linewidth=2.3, color="#2563EB", label="Subordinate Clauses (Hypotaxis) / 10k")
    ax.set_xticks(x)
    ax.set_xticklabels(PERIOD_ORDER)
    ax.set_ylabel("Frequency per 10,000 Words")
    ax.set_title("C. Clause Linkage: Parataxis vs. Hypotaxis")
    ax.legend(frameon=True, fontsize=8.5)

    # D. Synthetic Suffixes & DictaBERT [BLANK] Domain Shift
    ax = axes[1, 1]
    ax.bar(x - 0.2, per_df["noun_suffix_pct_of_nouns"], width=0.36, color="#6366F1", alpha=0.88, label="Possessive Suffix (% of NOUNs)")
    ax.bar(x + 0.2, per_df["blank_lex_pct"], width=0.36, color="#EF4444", alpha=0.85, label="DictaBERT [BLANK] Lemma %")
    for i, (ns, bl) in enumerate(zip(per_df["noun_suffix_pct_of_nouns"], per_df["blank_lex_pct"])):
        ax.text(i - 0.2, ns + 0.3, f"{ns:.1f}%", ha="center", fontsize=8, fontweight="bold")
        ax.text(i + 0.2, bl + 0.3, f"{bl:.1f}%", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(PERIOD_ORDER)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("D. Synthetic Noun Suffixes & Parser Domain Shift")
    ax.legend(frameon=True, fontsize=8.5)

    fig.suptitle("Four Diachronic Signatures of Hebrew Morphosyntactic Evolution", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_4_syntactic_diachrony.png", bbox_inches="tight")
    plt.close(fig)


def fig5_deprel_heatmap(dep_df: pd.DataFrame) -> None:
    p_dep = dep_df[dep_df["level"] == "period"].set_index("group").loc[PERIOD_ORDER]
    cols = [
        "nsubj", "obj", "obl", "case", "case:acc", "compound:smixut", "conj",
        "amod", "advmod", "nmod", "advcl", "acl:relcl", "ccomp", "xcomp", "mark", "cop", "aux",
    ]
    fig, ax = plt.subplots(figsize=(14, 4.8))
    sns.heatmap(
        p_dep[cols],
        annot=True,
        fmt=".1f",
        cmap="Blues",
        cbar_kws={"label": "% of All Tokens"},
        ax=ax,
    )
    ax.set_title("Dependency Relation Distribution (% of Tokens) Across Historical Periods", fontsize=13, fontweight="bold")
    ax.set_xlabel("Universal Dependency Relation")
    ax.set_ylabel("")
    plt.xticks(rotation=35, ha="right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_5_deprel_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def fig6_prepositions(prep_df: pd.DataFrame) -> None:
    p_prep = prep_df[prep_df["level"] == "period"].set_index("group").loc[PERIOD_ORDER]
    prep_map = [
        ("ב", "b- (locative/putting)"),
        ("ל", "l- (to/for)"),
        ("מ/מן", "min/mi- (removal)"),
        ("את", "et (acc.)"),
        ("של", "shel (gen.)"),
        ("על", "al (on/upon)"),
        ("אל", "el (toward)"),
        ("כ", "k- (as/like)"),
    ]
    fig, ax = plt.subplots(figsize=(13.5, 5.2))
    x = np.arange(len(prep_map))
    w = 0.16
    for i, p in enumerate(PERIOD_ORDER):
        vals = [p_prep.loc[p, k] for k, _ in prep_map]
        ax.bar(x + (i - 2) * w, vals, width=w, label=p, color=PALETTE[p], alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in prep_map], rotation=20, ha="right")
    ax.set_ylabel("Frequency per 10,000 Words (Standalone + Cliticized)")
    ax.set_title("Key Hebrew Prepositions Across Historical Periods (Motivating §5 Locative Study)", fontsize=13, fontweight="bold")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_6_prepositions_diachronic.png", bbox_inches="tight")
    plt.close(fig)


def fig7_modern_genres(sub_df: pd.DataFrame) -> None:
    mod = sub_df[sub_df["period"] == "Modern"].copy()
    mod["label"] = mod["subcorpus"].map({
        "news": "News",
        "literary_original": "Lit (Orig)",
        "literary_translated": "Lit (Trans)",
        "kneset": "Knesset",
        "medical": "Medical",
        "blogs": "Blogs",
        "tapuz": "Tapuz Forum",
    })
    order = ["News", "Lit (Orig)", "Lit (Trans)", "Knesset", "Medical", "Blogs", "Tapuz Forum"]
    mod = mod.set_index("label").loc[order].reset_index()

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8))
    colors = sns.color_palette("Set2", len(order))

    metrics = [
        ("sent_len_mean", "A. Mean Sentence Length (Words)", "Words / Sentence", "{:.1f}"),
        ("tree_depth_mean", "B. Mean Dependency Tree Depth", "Tree Depth", "{:.2f}"),
        ("noun_to_verb_ratio", "C. Nominal Density (Noun / Verb Ratio)", "NOUN / VERB Ratio", "{:.2f}"),
        ("blank_lex_pct", "D. DictaBERT [BLANK] Lemma Rate (%)", "[BLANK] Lemma %", "{:.2f}%"),
    ]
    for ax, (col, title, ylabel, fmt) in zip(axes.flat, metrics):
        bars = ax.bar(mod["label"], mod[col], color=colors, edgecolor="#374151", linewidth=0.6)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=22)
        for b, v in zip(bars, mod[col]):
            ax.text(b.get_x() + b.get_width() / 2, v * 1.015, fmt.format(v), ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    fig.suptitle("Register & Genre Stratification Within Modern Hebrew (7 Sub-Corpora)", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_7_modern_genres_profile.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    per_df = pd.read_csv(TABLES_DIR / "phase4_overview_by_period.csv")
    per_df = per_df.set_index("period").loc[PERIOD_ORDER].reset_index()
    sub_df = pd.read_csv(TABLES_DIR / "phase4_overview_by_subcorpus.csv")
    zipf_df = pd.read_csv(TABLES_DIR / "phase4_zipf_data.csv")
    jac_df = pd.read_csv(TABLES_DIR / "phase4_lexical_overlap_jaccard.csv")
    pos_df = pd.read_csv(TABLES_DIR / "phase4_pos_distribution.csv")
    morph_df = pd.read_csv(TABLES_DIR / "phase4_morph_features.csv")
    dep_df = pd.read_csv(TABLES_DIR / "phase4_deprel_distribution.csv")
    prep_df = pd.read_csv(TABLES_DIR / "phase4_preposition_distribution.csv")

    fig1_length_and_depth(per_df, sub_df)
    fig2_zipf_and_overlap(zipf_df, jac_df)
    fig3_pos_and_morph(pos_df, morph_df)
    fig4_syntactic_diachrony(per_df)
    fig5_deprel_heatmap(dep_df)
    fig6_prepositions(prep_df)
    fig7_modern_genres(sub_df)

    print(f"Generated 7 figures in {FIG_DIR}:")
    for f in sorted(FIG_DIR.glob("fig4_*.png")):
        print(f"  - {f.name} ({f.stat().st_size / 1e3:.1f} KB)")


if __name__ == "__main__":
    main()
