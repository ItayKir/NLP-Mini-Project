"""Phase 5 (§5): Quantitative Evaluation of Doron & Dubnov's (2017) Central Claims
across Stage 1 (Biblical Hebrew / Tanakh) and Stage 2 (Hazal, Medieval, Haskala, Modern).

Outputs:
  Tables (results/tables/):
    - phase5_stage1_mikra_verbs.csv
    - phase5_stage1_confusion_matrix.csv
    - phase5_stage2_diachronic_summary.csv
    - phase5_stage2_modern_genres.csv
    - phase5_preposition_identity_by_period.csv
    - phase5_section82_transitions.csv
    - phase5_iconic_verbs_diachronic.csv
    - phase5_gold_audit_sample.csv (150 ditransitive occurrences for error analysis & §8 LLM eval)
  Figures (results/figures/):
    - fig5_1_mikra_confusion_and_binyan.png
    - fig5_2_preposition_identity_diachronic.png
    - fig5_3_diachronic_class_transitions.png
    - fig5_4_iconic_verbs_heatmap.png
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

OCC_PATH = Path("data/curated/phase5_dd_occurrences.parquet")
LEX_PATH = Path("data/curated/doron_dubnov_177_verbs.csv")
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

ICONIC_VERBS = [
    ("מלא", "Intensive", "mille (fill)"),
    ("שם", "Simple", "sam (put)"),
    ("הסיר", "Causative", "hesir (remove)"),
    ("הריק", "Causative", "heriq/roqen (empty)"),
    ("כסה", "Intensive", "kissa (cover)"),
    ("צפה", "Intensive", "tsippa (coat)"),
    ("זרע", "Simple", "zara (sow)"),
    ("שטף", "Simple", "shataf (rinse/wash)"),
    ("פרק", "Simple", "paraq (unload/rescue)"),
    ("נקה", "Intensive", "niqqa (clean/acquit)"),
    ("פנה", "Intensive", "pinna (clear)"),
    ("רחץ", "Simple", "rahats (wash)"),
    ("מנע", "Simple", "mana (withhold)"),
    ("הפשיט", "Causative", "hifshit (strip)"),
    ("הלביש", "Causative", "hilbish (clothe)"),
    ("זרק", "Simple", "zaraq (throw)"),
    ("שלח", "Simple", "shalah (send)"),
    ("גרש", "Intensive", "geresh (drive out)"),
    ("הפיץ", "Causative", "hefits (scatter)"),
    ("נשל", "Intensive", "nishel (dislodge)"),
]


def setup_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False


def classify_verb_from_counts(n_a: int, n_b: int) -> str:
    """Classify a verb into 'A', 'A/B', or 'B' from its Frame A & Frame B occurrence counts.

    A verb with insufficient classified frames (n_a + n_b < 2) is labeled 'Insufficient'.
    """
    tot = n_a + n_b
    if tot < 2:
        if n_a == 1:
            return "A"
        if n_b == 1:
            return "B"
        return "Insufficient"
    p_b = n_b / tot
    # Require concrete evidence of both frames for alternation (A/B)
    min_side = 1 if tot < 6 else 2
    if n_a >= min_side and n_b >= min_side and 0.20 <= p_b <= 0.72:
        return "A/B"
    if p_b < 0.20 or (n_b < min_side and n_a >= n_b):
        return "A"
    return "B"


def aggregate_verbs_for_slice(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate occurrence-level frames into per-verb statistics & predictions."""
    rows: list[dict] = []
    for dd_id, grp in df.groupby("dd_id", sort=True):
        first = grp.iloc[0]
        di_cls = grp[grp["frame_completeness"].isin(["ditransitive", "double_obj"]) & grp["pred_frame"].isin(["Frame_A", "Frame_B"])]
        # Prefer high-precision complete ditransitive frames when >= 4 are attested;
        # fall back to all classified frames (incl. partial frames) for rarer verbs.
        cls_source = di_cls if len(di_cls) >= 4 else grp[grp["pred_frame"].isin(["Frame_A", "Frame_B"])]
        fa = cls_source[cls_source["pred_frame"] == "Frame_A"]
        fb = cls_source[cls_source["pred_frame"] == "Frame_B"]
        di = grp[grp["frame_completeness"] == "ditransitive"]

        n_a = len(fa)
        n_b = len(fb)
        tot_cls = n_a + n_b
        p_b = n_b / tot_cls if tot_cls > 0 else np.nan
        pred_class = classify_verb_from_counts(n_a, n_b)

        # Prepositions observed in Frame A and Frame B (across all classified occurrences with overt PP)
        fa_all = grp[grp["pred_frame"] == "Frame_A"]
        fb_all = grp[grp["pred_frame"] == "Frame_B"]
        preps_a = Counter(p for p in fa_all["obl_prep"] if p)
        preps_b = Counter(p for p in fb_all["obl_prep"] if p)
        top_prep_a = preps_a.most_common(1)[0][0] if preps_a else ""
        top_prep_b = preps_b.most_common(1)[0][0] if preps_b else ""

        # Strict Preposition Identity: same top preposition in Frame A and Frame B
        has_both_pp = bool(preps_a and preps_b)
        top_prep_identical = has_both_pp and (top_prep_a == top_prep_b)
        # Symmetric Preposition Identity (Doron & Dubnov): ב appears in BOTH frames OR מן appears in BOTH frames
        shared_b = ("ב" in preps_a) and ("ב" in preps_b)
        shared_min = ("מן" in preps_a) and ("מן" in preps_b)
        shared_sym_prep = shared_b or shared_min
        shared_any_prep = bool(set(preps_a.keys()) & set(preps_b.keys()))

        rows.append({
            "dd_id": int(dd_id),
            "dd_lemma": first["dd_lemma"],
            "dd_gloss": first["dd_gloss"],
            "dd_paper_class": first["dd_paper_class"],
            "dd_cluster": first["dd_cluster"],
            "dd_template": first["dd_template"],
            "dd_direction": first["dd_direction"],
            "n_total": len(grp),
            "n_ditrans": len(di),
            "n_frame_a": n_a,
            "n_frame_b": n_b,
            "n_ambig": int((grp["pred_frame"] == "Ambiguous").sum()),
            "p_frame_b": round(p_b, 3) if not np.isnan(p_b) else np.nan,
            "pred_class": pred_class,
            "pred_cluster": "B" if pred_class == "B" else ("A/(B)" if pred_class in ("A", "A/B") else "Insufficient"),
            "n_pp_a": sum(preps_a.values()),
            "n_pp_b": sum(preps_b.values()),
            "top_prep_a": top_prep_a,
            "top_prep_b": top_prep_b,
            "preps_a_top3": ";".join(f"{k}:{v}" for k, v in preps_a.most_common(3)),
            "preps_b_top3": ";".join(f"{k}:{v}" for k, v in preps_b.most_common(3)),
            "has_both_pp": has_both_pp,
            "top_prep_identical": top_prep_identical,
            "shared_b": shared_b,
            "shared_min": shared_min,
            "shared_sym_prep": shared_sym_prep,
            "shared_any_prep": shared_any_prep,
        })
    return pd.DataFrame(rows)


def compute_prep_identity_metrics(vdf: pd.DataFrame, occ_df: pd.DataFrame, group_name: str) -> dict:
    """Compute Preposition Identity rates across both auto-alternating and gold-A/B verbs."""
    both_pp = vdf[vdf["has_both_pp"]]
    auto_ab_pp = vdf[(vdf["pred_class"] == "A/B") & vdf["has_both_pp"]]
    gold_ab_pp = vdf[(vdf["dd_paper_class"] == "A/B") & vdf["has_both_pp"]]

    put_both = both_pp[both_pp["dd_direction"].isin(["putting", "both"])]
    rem_both = both_pp[both_pp["dd_direction"].isin(["removal", "both"])]

    # Occurrence-level preposition shares in Frame A vs Frame B for gold A/B verbs
    g_ab_occ = occ_df[(occ_df["dd_paper_class"] == "A/B") & (occ_df["obl_prep"] != "")]
    fa_put = g_ab_occ[(g_ab_occ["pred_frame"] == "Frame_A") & (g_ab_occ["dd_direction"].isin(["putting", "both"]))]
    fb_put = g_ab_occ[(g_ab_occ["pred_frame"] == "Frame_B") & (g_ab_occ["dd_direction"].isin(["putting", "both"]))]
    fa_rem = g_ab_occ[(g_ab_occ["pred_frame"] == "Frame_A") & (g_ab_occ["dd_direction"].isin(["removal", "both"]))]
    fb_rem = g_ab_occ[(g_ab_occ["pred_frame"] == "Frame_B") & (g_ab_occ["dd_direction"].isin(["removal", "both"]))]

    def pct(num: int, den: int) -> float:
        return round(100.0 * num / den, 1) if den > 0 else np.nan

    return {
        "group": group_name,
        "verbs_with_both_pp": len(both_pp),
        "all_top_prep_identical_pct": pct(int(both_pp["top_prep_identical"].sum()), len(both_pp)),
        "all_shared_sym_b_or_min_pct": pct(int(both_pp["shared_sym_prep"].sum()), len(both_pp)),
        "auto_ab_with_both_pp": len(auto_ab_pp),
        "auto_ab_top_prep_identical_pct": pct(int(auto_ab_pp["top_prep_identical"].sum()), len(auto_ab_pp)),
        "auto_ab_shared_sym_pct": pct(int(auto_ab_pp["shared_sym_prep"].sum()), len(auto_ab_pp)),
        "gold_ab_with_both_pp": len(gold_ab_pp),
        "gold_ab_top_prep_identical_pct": pct(int(gold_ab_pp["top_prep_identical"].sum()), len(gold_ab_pp)),
        "gold_ab_shared_sym_pct": pct(int(gold_ab_pp["shared_sym_prep"].sum()), len(gold_ab_pp)),
        "putting_shared_b_pct": pct(int(put_both["shared_b"].sum()), len(put_both)),
        "removal_shared_min_pct": pct(int(rem_both["shared_min"].sum()), len(rem_both)),
        "occ_put_frameA_b_pct": pct(int((fa_put["obl_prep"] == "ב").sum()), len(fa_put)),
        "occ_put_frameB_b_pct": pct(int((fb_put["obl_prep"] == "ב").sum()), len(fb_put)),
        "occ_rem_frameA_min_pct": pct(int((fa_rem["obl_prep"] == "מן").sum()), len(fa_rem)),
        "occ_rem_frameB_min_pct": pct(int((fb_rem["obl_prep"] == "מן").sum()), len(fb_rem)),
    }


def plot_fig1_mikra_eval(mikra_vdf: pd.DataFrame) -> None:
    ev = mikra_vdf[mikra_vdf["pred_class"].isin(["A", "A/B", "B"])]
    labels = ["A", "A/B", "B"]
    cm = confusion_matrix(ev["dd_paper_class"], ev["pred_class"], labels=labels)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Panel A: Confusion matrix (counts + row %)
    annot = np.empty_like(cm, dtype=object)
    for i in range(3):
        for j in range(3):
            annot[i, j] = f"{cm[i, j]}\n({100*cm_norm[i, j]:.0f}%)"
    sns.heatmap(
        cm_norm, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1,
        xticklabels=labels, yticklabels=labels, square=True,
        cbar_kws={"label": "Row Recall"}, ax=axes[0],
    )
    axes[0].set_xlabel("Automated Classification (Mikra)")
    axes[0].set_ylabel("Doron & Dubnov (2017) Gold Class")
    axes[0].set_title(f"A. Stage 1 (Tanakh) Confusion Matrix (N={len(ev)} verbs)")

    # Panel B: Template (Binyan) proportions in Automated vs Gold classes
    templates = ["Causative", "Intensive", "Simple"]
    x = np.arange(3)
    w = 0.25
    t_colors = {"Causative": "#2563EB", "Intensive": "#DC2626", "Simple": "#10B981"}
    for idx_t, tmpl in enumerate(templates):
        auto_vals = [
            100.0 * (ev[ev["pred_class"] == cls]["dd_template"] == tmpl).mean()
            if len(ev[ev["pred_class"] == cls]) else 0.0
            for cls in labels
        ]
        gold_vals = [
            100.0 * (ev[ev["dd_paper_class"] == cls]["dd_template"] == tmpl).mean()
            if len(ev[ev["dd_paper_class"] == cls]) else 0.0
            for cls in labels
        ]
        axes[1].bar(x + (idx_t - 1) * w, auto_vals, width=w, color=t_colors[tmpl], alpha=0.88, label=f"{tmpl} (Auto)")
        axes[1].scatter(x + (idx_t - 1) * w, gold_vals, color="black", marker="D", s=38, zorder=5, label="Gold (D&D 2017)" if idx_t == 0 else None)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"Class {c}" for c in labels])
    axes[1].set_ylabel("% of Verbs in Template")
    axes[1].set_ylim(0, 82)
    axes[1].set_title("B. Binyan Correlation: Auto Classes vs. D&D Gold (Diamonds)")
    axes[1].legend(frameon=True, fontsize=8.5, ncol=2)

    fig.suptitle("Stage 1 Evaluation on Biblical Hebrew (Tanakh): Agreement & Morphological Structure", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_1_mikra_confusion_and_binyan.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_preposition_identity(pi_df: pd.DataFrame) -> None:
    p_df = pi_df[pi_df["group"].isin(PERIOD_ORDER)].set_index("group").loc[PERIOD_ORDER].reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    x = np.arange(len(PERIOD_ORDER))

    # Panel A: Verb-level Preposition Identity across 5 periods
    w = 0.25
    axes[0].bar(x - w, p_df["auto_ab_shared_sym_pct"], width=w, color="#2563EB", alpha=0.9, label="Auto A/B: Shared b- or min")
    axes[0].bar(x, p_df["putting_shared_b_pct"], width=w, color="#059669", alpha=0.9, label="Putting Verbs: Shared b-")
    axes[0].bar(x + w, p_df["removal_shared_min_pct"], width=w, color="#D97706", alpha=0.9, label="Removal Verbs: Shared min/mi-")
    for i in range(len(PERIOD_ORDER)):
        for off, col in [(-w, "auto_ab_shared_sym_pct"), (0, "putting_shared_b_pct"), (w, "removal_shared_min_pct")]:
            v = p_df.loc[i, col]
            if not np.isnan(v):
                axes[0].text(i + off, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(PERIOD_ORDER)
    axes[0].set_ylim(0, 118)
    axes[0].set_ylabel("% of Alternating Verbs Exhibiting Preposition Identity")
    axes[0].set_title("A. Verb-Level Preposition Identity Across 3,000 Years")
    axes[0].legend(frameon=True, fontsize=8.5, loc="upper left")

    # Panel B: Occurrence-level share of b- (putting) & min (removal) in Frame A vs Frame B
    axes[1].plot(x, p_df["occ_put_frameA_b_pct"], marker="o", linewidth=2.3, color="#059669", label="Putting Frame A: % b-")
    axes[1].plot(x, p_df["occ_put_frameB_b_pct"], marker="s", linewidth=2.3, linestyle="--", color="#047857", label="Putting Frame B: % b-")
    axes[1].plot(x, p_df["occ_rem_frameA_min_pct"], marker="^", linewidth=2.3, color="#D97706", label="Removal Frame A: % min/mi-")
    axes[1].plot(x, p_df["occ_rem_frameB_min_pct"], marker="v", linewidth=2.3, linestyle="--", color="#B45309", label="Removal Frame B: % min/mi-")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(PERIOD_ORDER)
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("% of PP Complements Using Target Preposition")
    axes[1].set_title("B. Gold A/B Verbs: b- & min Share in Frame A vs. Frame B")
    axes[1].legend(frameon=True, fontsize=8.5, loc="center right")

    fig.suptitle("Empirical Verification of Doron & Dubnov's Locative Alternation Preposition Identity", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_2_preposition_identity_diachronic.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_diachronic_transitions(trans_df: pd.DataFrame, diach_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Panel A: BH Gold Class -> Modern Predicted Class (testing §8.2)
    t_mod = trans_df[trans_df["target_period"] == "Modern"]
    pivot = t_mod.pivot(index="bh_gold_class", columns="target_pred_class", values="count").fillna(0)
    pivot = pivot.reindex(index=["A", "A/B", "B"], columns=["A", "A/B", "B"], fill_value=0)
    pivot_pct = pivot.div(pivot.sum(axis=1).replace(0, 1), axis=0) * 100.0

    bottom = np.zeros(3)
    cls_colors = {"A": "#2563EB", "A/B": "#7C3AED", "B": "#DC2626"}
    x = np.arange(3)
    for col in ["A", "A/B", "B"]:
        vals = pivot_pct[col].values
        cnts = pivot[col].values
        axes[0].bar(x, vals, bottom=bottom, width=0.55, color=cls_colors[col], alpha=0.88, label=f"Modern: {col}")
        for i, (v, c) in enumerate(zip(vals, cnts)):
            if v >= 8:
                axes[0].text(i, bottom[i] + v / 2, f"{v:.0f}%\n(n={int(c)})", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        bottom += vals
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["BH Gold: A", "BH Gold: A/B", "BH Gold: B"])
    axes[0].set_ylabel("% of Surviving Verbs in Modern Hebrew")
    axes[0].set_title("A. Testing D&D §8.2: BH Class → Modern Class")
    axes[0].legend(frameon=True, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=8.5)

    # Panel B: Diachronic survival & class share across all 5 periods
    d = diach_df.set_index("period").loc[PERIOD_ORDER].reset_index()
    x2 = np.arange(len(PERIOD_ORDER))
    axes[1].plot(x2, d["verbs_matched"], marker="o", linewidth=2.3, color="#111827", label="Matched BH Verbs (of 178)")
    axes[1].plot(x2, d["n_pred_A"], marker="s", linewidth=2.0, color="#2563EB", label="Classified: A")
    axes[1].plot(x2, d["n_pred_AB"], marker="^", linewidth=2.0, color="#7C3AED", label="Classified: A/B")
    axes[1].plot(x2, d["n_pred_B"], marker="D", linewidth=2.0, color="#DC2626", label="Classified: B")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(PERIOD_ORDER)
    axes[1].set_ylabel("Number of Distinct Verbs")
    axes[1].set_title("B. Survival & Classification of the 177 BH Verbs Across History")
    axes[1].legend(frameon=True, fontsize=8.5)

    fig.suptitle("Diachronic Evolution of Doron & Dubnov's Verb Classes Across Five Strata", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_3_diachronic_class_transitions.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_iconic_heatmap(iconic_df: pd.DataFrame) -> None:
    piv = iconic_df.pivot(index="label", columns="period", values="p_frame_b")
    piv = piv.reindex(columns=PERIOD_ORDER)
    # Sort by Mikra/mean p_frame_b so Frame A verbs sit at top, A/B middle, B bottom
    piv = piv.loc[piv.mean(axis=1).sort_values().index]

    fig, ax = plt.subplots(figsize=(9.5, 8.2))
    sns.heatmap(
        piv * 100.0,
        annot=True,
        fmt=".0f",
        cmap="RdYlBu_r",
        vmin=0,
        vmax=100,
        linewidths=0.5,
        cbar_kws={"label": "Frame B Share (%)   [0% = Pure Frame A, 100% = Pure Frame B]"},
        ax=ax,
    )
    ax.set_title("Diachronic Frame B Share (%) for 20 Iconic Locative Verbs Across 5 Periods", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_4_iconic_verbs_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    setup_plot_style()

    occ = pd.read_parquet(OCC_PATH)
    print(f"Loaded {len(occ):,} occurrences across {occ['period'].nunique()} periods.")

    # =========================================================================
    # STAGE 1: BIBLICAL HEBREW (MIKRA / TANAKH)
    # =========================================================================
    occ_mikra = occ[occ["period"] == "Mikra"]
    mikra_vdf = aggregate_verbs_for_slice(occ_mikra)
    mikra_vdf.to_csv(TABLES_DIR / "phase5_stage1_mikra_verbs.csv", index=False, encoding="utf-8-sig")

    ev = mikra_vdf[mikra_vdf["pred_class"].isin(["A", "A/B", "B"])]
    labels = ["A", "A/B", "B"]
    cm = confusion_matrix(ev["dd_paper_class"], ev["pred_class"], labels=labels)
    acc3 = accuracy_score(ev["dd_paper_class"], ev["pred_class"])
    mac_f1_3 = f1_score(ev["dd_paper_class"], ev["pred_class"], labels=labels, average="macro", zero_division=0)
    wt_f1_3 = f1_score(ev["dd_paper_class"], ev["pred_class"], labels=labels, average="weighted", zero_division=0)

    # Binary A/(B) vs B accuracy (Doron & Dubnov §8.2 main cluster boundary)
    acc_bin = accuracy_score(ev["dd_cluster"], ev["pred_cluster"])
    f1_bin = f1_score(ev["dd_cluster"], ev["pred_cluster"], pos_label="B", zero_division=0)
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        ev["dd_paper_class"], ev["pred_class"], labels=labels, zero_division=0
    )

    cm_df = pd.DataFrame(cm, index=[f"Gold_{c}" for c in labels], columns=[f"Pred_{c}" for c in labels])
    cm_df.to_csv(TABLES_DIR / "phase5_stage1_confusion_matrix.csv", encoding="utf-8-sig")

    print("\n================ STAGE 1: MIKRA (TANAKH) VS DORON & DUBNOV (2017) ================")
    print(f"Matched DD verbs: {len(mikra_vdf)}/178 | Classified (>=1 Frame A/B): {len(ev)}")
    print(f"3-Class Agreement (A / A-B / B): Accuracy = {100*acc3:.1f}% | Macro-F1 = {100*mac_f1_3:.1f}% | Weighted-F1 = {100*wt_f1_3:.1f}%")
    print(f"2-Cluster Agreement (A/(B) vs B): Accuracy = {100*acc_bin:.1f}% | B-Class F1 = {100*f1_bin:.1f}%")
    print("\nConfusion Matrix (rows=Gold D&D, cols=Auto Predicted):")
    print(cm_df.to_string())
    print("\nPer-class metrics:")
    for lbl, pr, rc, f1v, sp in zip(labels, p_cls, r_cls, f1_cls, sup_cls):
        print(f"  Class {lbl:<3s} (n={sp:>2d}): Precision={100*pr:5.1f}% | Recall={100*rc:5.1f}% | F1={100*f1v:5.1f}%")

    # =========================================================================
    # STAGE 2: ALL 5 PERIODS + 6 MODERN HEBREW GENRES
    # =========================================================================
    diach_rows = []
    pi_rows = []
    trans_rows = []
    period_vdfs: dict[str, pd.DataFrame] = {}

    for period in PERIOD_ORDER:
        sub_occ = occ[occ["period"] == period]
        vdf = aggregate_verbs_for_slice(sub_occ)
        period_vdfs[period] = vdf

        ev_p = vdf[vdf["pred_class"].isin(["A", "A/B", "B"])]
        acc_p = accuracy_score(ev_p["dd_paper_class"], ev_p["pred_class"]) if len(ev_p) else 0.0
        acc_bin_p = accuracy_score(ev_p["dd_cluster"], ev_p["pred_cluster"]) if len(ev_p) else 0.0

        pi = compute_prep_identity_metrics(vdf, sub_occ, period)
        pi_rows.append(pi)

        diach_rows.append({
            "period": period,
            "total_hits": len(sub_occ),
            "ditrans_hits": int((sub_occ["frame_completeness"] == "ditransitive").sum()),
            "verbs_matched": len(vdf),
            "verbs_classified": len(ev_p),
            "n_pred_A": int((ev_p["pred_class"] == "A").sum()),
            "n_pred_AB": int((ev_p["pred_class"] == "A/B").sum()),
            "n_pred_B": int((ev_p["pred_class"] == "B").sum()),
            "pct_frame_A_occ": round(100.0 * (sub_occ["pred_frame"] == "Frame_A").sum() / max((sub_occ["pred_frame"].isin(["Frame_A", "Frame_B"])).sum(), 1), 1),
            "agree_dd_3class_pct": round(100.0 * acc_p, 1),
            "agree_dd_2cluster_pct": round(100.0 * acc_bin_p, 1),
            "auto_ab_shared_sym_pct": pi["auto_ab_shared_sym_pct"],
            "putting_shared_b_pct": pi["putting_shared_b_pct"],
            "removal_shared_min_pct": pi["removal_shared_min_pct"],
        })

        # Transition matrix from BH Gold Class -> Period Predicted Class (testing §8.2!)
        for bh_cls in labels:
            g_sub = ev_p[ev_p["dd_paper_class"] == bh_cls]
            for pred_cls in labels:
                trans_rows.append({
                    "target_period": period,
                    "bh_gold_class": bh_cls,
                    "target_pred_class": pred_cls,
                    "count": int((g_sub["pred_class"] == pred_cls).sum()),
                    "row_total": len(g_sub),
                    "row_pct": round(100.0 * (g_sub["pred_class"] == pred_cls).sum() / max(len(g_sub), 1), 1),
                })

    # Modern genres breakdown
    mod_genre_rows = []
    for subc in ["news", "literary_original", "literary_translated", "kneset", "medical", "blogs", "tapuz"]:
        sub_occ = occ[(occ["period"] == "Modern") & (occ["subcorpus"] == subc)]
        vdf_g = aggregate_verbs_for_slice(sub_occ)
        pi_g = compute_prep_identity_metrics(vdf_g, sub_occ, f"Modern/{subc}")
        pi_rows.append(pi_g)
        ev_g = vdf_g[vdf_g["pred_class"].isin(["A", "A/B", "B"])]
        mod_genre_rows.append({
            "subcorpus": subc,
            "total_hits": len(sub_occ),
            "ditrans_hits": int((sub_occ["frame_completeness"] == "ditransitive").sum()),
            "verbs_matched": len(vdf_g),
            "n_pred_A": int((ev_g["pred_class"] == "A").sum()),
            "n_pred_AB": int((ev_g["pred_class"] == "A/B").sum()),
            "n_pred_B": int((ev_g["pred_class"] == "B").sum()),
            "auto_ab_shared_sym_pct": pi_g["auto_ab_shared_sym_pct"],
            "putting_shared_b_pct": pi_g["putting_shared_b_pct"],
            "removal_shared_min_pct": pi_g["removal_shared_min_pct"],
        })

    diach_df = pd.DataFrame(diach_rows)
    pi_df = pd.DataFrame(pi_rows)
    trans_df = pd.DataFrame(trans_rows)
    mod_genre_df = pd.DataFrame(mod_genre_rows)

    diach_df.to_csv(TABLES_DIR / "phase5_stage2_diachronic_summary.csv", index=False, encoding="utf-8-sig")
    pi_df.to_csv(TABLES_DIR / "phase5_preposition_identity_by_period.csv", index=False, encoding="utf-8-sig")
    trans_df.to_csv(TABLES_DIR / "phase5_section82_transitions.csv", index=False, encoding="utf-8-sig")
    mod_genre_df.to_csv(TABLES_DIR / "phase5_stage2_modern_genres.csv", index=False, encoding="utf-8-sig")

    # Iconic 20 verbs diachronic trajectories
    iconic_rows = []
    for bh_lem, tmpl, label in ICONIC_VERBS:
        for period in PERIOD_ORDER:
            vdf_p = period_vdfs[period]
            match = vdf_p[(vdf_p["dd_lemma"] == bh_lem) & (vdf_p["dd_template"] == tmpl)]
            if not match.empty:
                r = match.iloc[0]
                iconic_rows.append({
                    "label": f"{label} [{r['dd_paper_class']}]",
                    "dd_lemma": bh_lem,
                    "dd_template": tmpl,
                    "dd_paper_class": r["dd_paper_class"],
                    "period": period,
                    "n_total": int(r["n_total"]),
                    "n_frame_a": int(r["n_frame_a"]),
                    "n_frame_b": int(r["n_frame_b"]),
                    "p_frame_b": r["p_frame_b"],
                    "pred_class": r["pred_class"],
                    "top_prep_a": r["top_prep_a"],
                    "top_prep_b": r["top_prep_b"],
                    "shared_sym_prep": bool(r["shared_sym_prep"]),
                })
            else:
                iconic_rows.append({
                    "label": f"{label} [?]",
                    "dd_lemma": bh_lem,
                    "dd_template": tmpl,
                    "dd_paper_class": "",
                    "period": period,
                    "n_total": 0,
                    "n_frame_a": 0,
                    "n_frame_b": 0,
                    "p_frame_b": np.nan,
                    "pred_class": "Absent",
                    "top_prep_a": "",
                    "top_prep_b": "",
                    "shared_sym_prep": False,
                })
    # Normalize label with canonical gold class across all periods
    lex_df = pd.read_csv(LEX_PATH)
    gold_map = {(r.lemma_bh_unvoc, r.template): r.paper_class for r in lex_df.itertuples()}
    for row in iconic_rows:
        gcls = gold_map.get((row["dd_lemma"], row["dd_template"]), "?")
        row["dd_paper_class"] = gcls
        base = row["label"].rsplit(" [", 1)[0]
        row["label"] = f"{base} [{gcls}]"

    iconic_df = pd.DataFrame(iconic_rows)
    iconic_df.to_csv(TABLES_DIR / "phase5_iconic_verbs_diachronic.csv", index=False, encoding="utf-8-sig")

    # Export stratified 150-sentence ditransitive audit sample (75 Mikra + 75 Modern across A, A/B, B)
    audit_parts = []
    for p_name in ["Mikra", "Modern"]:
        cand = occ[(occ["period"] == p_name) & (occ["frame_completeness"] == "ditransitive") & (occ["obl_prep"].isin(["ב", "מן", "על", "אל", "ל"]))]
        for cls in labels:
            sub = cand[cand["dd_paper_class"] == cls]
            if len(sub) > 0:
                audit_parts.append(sub.sample(n=min(25, len(sub)), random_state=42))
    audit_df = pd.concat(audit_parts, ignore_index=True)
    audit_cols = [
        "period", "subcorpus", "sent_id", "dd_lemma", "dd_gloss", "dd_paper_class", "dd_direction",
        "verb_surface", "obj_lex", "obj_def", "obl_prep", "obl_lex", "obl_def",
        "pred_frame", "pred_conf", "pred_reason", "text",
    ]
    audit_df[audit_cols].to_csv(TABLES_DIR / "phase5_gold_audit_sample.csv", index=False, encoding="utf-8-sig")

    # Print Stage 2 summary tables
    print("\n================ STAGE 2: DIACHRONIC SUMMARY (ALL 5 PERIODS) ================")
    print(diach_df.to_string(index=False))

    print("\n================ PREPOSITION IDENTITY BY PERIOD ================")
    pi_show = pi_df[pi_df["group"].isin(PERIOD_ORDER)][[
        "group", "auto_ab_with_both_pp", "auto_ab_shared_sym_pct",
        "gold_ab_with_both_pp", "gold_ab_shared_sym_pct",
        "putting_shared_b_pct", "removal_shared_min_pct",
        "occ_put_frameA_b_pct", "occ_put_frameB_b_pct",
        "occ_rem_frameA_min_pct", "occ_rem_frameB_min_pct",
    ]]
    print(pi_show.to_string(index=False))

    print("\n================ D&D §8.2 TEST: BH GOLD CLASS -> MODERN CLASS ================")
    print(trans_df[trans_df["target_period"] == "Modern"].to_string(index=False))

    # Generate all 4 figures
    plot_fig1_mikra_eval(mikra_vdf)
    plot_fig2_preposition_identity(pi_df)
    plot_fig3_diachronic_transitions(trans_df, diach_df)
    plot_fig4_iconic_heatmap(iconic_df)
    print(f"\nGenerated 4 Phase 5 figures in {FIG_DIR} and 8 CSV tables in {TABLES_DIR}.")


if __name__ == "__main__":
    main()
