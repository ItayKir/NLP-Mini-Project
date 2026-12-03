"""Phase 8 (§8) — Tasks 1, 2, and 3 using Official Local DictaLM-3.0-1.7B-Instruct.

Runs three structured, reproducible computational linguistics experiments offline
on CPU using `models/dictalm-3.0-1.7b-instruct`:
  - Task 1: Semantic Role Disambiguation (Frame A vs Frame B) on 60 stratified
    ditransitive sentences (30 Mikra + 30 Modern) from Phase 5's audit sample,
    benchmarked against our Phase 5 unsupervised heuristic and D&D gold classes.
  - Task 2: Few-Shot Verb Classification (A / A-B / B) on a balanced 60-verb
    subset (20 A, 20 A/B, 20 B) of Doron & Dubnov (2017) with real corpus
    examples, benchmarked head-to-head against Phase 7 ML & Task 4 DictaBERT.
  - Task 3: Minimal-Pair Probing & Distractor Filtering on 25 Phase 6 newly
    discovered alternating candidates + D&D §8.1 MH innovations + known
    manner-ב- distractors (separating true argument alternators from adjuncts).

Outputs:
  - results/tables/phase8_task1_frame_disambig.csv
  - results/tables/phase8_task2_verb_classification.csv
  - results/tables/phase8_task3_minimal_pairs.csv
  - results/tables/phase8_summary_metrics.csv
  - results/figures/fig8_1_llm_and_contextual_comparison.png
"""

from __future__ import annotations

import re
import sys
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

MODEL_DIR = Path("models/dictalm-3.0-1.7b-instruct")
TABLES_DIR = Path("results/tables")
FIG_DIR = Path("results/figures")
OCC_PATH = Path("data/curated/phase5_dd_occurrences.parquet")
LEX_PATH = Path("data/curated/doron_dubnov_177_verbs.csv")

# Curated 25 verbs for Task 3 minimal-pair probing:
# (verb_lemma, gloss, source_group)
TASK3_CANDIDATES: list[tuple[str, str, str]] = [
    # High-density Phase 6 discovered alternating candidates
    ("החליף", "exchange/replace", "Phase6_Discovered"),
    ("שחרר", "release/exempt", "Phase6_Discovered"),
    ("הכניס", "insert/put in", "Phase6_Discovered"),
    ("שילב", "integrate/combine", "Phase6_Discovered"),
    ("חילק", "divide/distribute", "Phase6_Discovered"),
    ("גייס", "mobilize/raise", "Phase6_Discovered"),
    ("חימם", "heat", "Phase6_Discovered"),
    ("הותיר", "leave behind", "Phase6_Discovered"),
    ("הפחית", "reduce", "Phase6_Discovered"),
    ("הפעיל", "activate/apply", "Phase6_Discovered"),
    ("הורשע", "be convicted", "Phase6_Discovered"),
    ("האשים", "accuse", "Phase6_Discovered"),
    ("שילם", "pay", "Phase6_Discovered"),
    ("קידם", "promote/advance", "Phase6_Discovered"),
    ("שיתף", "share/involve", "Phase6_Discovered"),
    # D&D §8.1 Modern Hebrew predicted innovations (rare in formal corpora)
    ("ריסס", "spray", "DD81_MH_Innovation"),
    ("שפשף", "rub/scrub", "DD81_MH_Innovation"),
    ("ניגב", "wipe", "DD81_MH_Innovation"),
    ("קרצף", "scrub", "DD81_MH_Innovation"),
    ("טאטא", "sweep", "DD81_MH_Innovation"),
    # Known Phase 6 manner/instrument ב- adjunct distractors (expected NON-alternating!)
    ("דחה", "reject/postpone", "Manner_Distractor"),
    ("פתר", "solve", "Manner_Distractor"),
    ("עיצב", "design", "Manner_Distractor"),
    ("ניצח", "win/defeat", "Manner_Distractor"),
    ("השלים", "complete", "Manner_Distractor"),
]


def load_dictalm():
    print(f"Loading local DictaLM from {MODEL_DIR} (CPU threads={torch.get_num_threads()})...")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    # bfloat16 cuts RAM in half (~3.4 GB) and runs cleanly on modern x86 PyTorch CPU
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    model.eval()
    print(f"Loaded DictaLM in {time.perf_counter() - t0:.1f}s (dtype={next(model.parameters()).dtype})")
    return tokenizer, model


def generate_reply(tokenizer, model, system_prompt: str, user_prompt: str, max_new_tokens: int = 55) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    # Disable thinking tags if Qwen3 chat template supports enable_thinking
    try:
        prompt_str = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        prompt_str = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    inputs = tokenizer(prompt_str, return_tensors="pt")
    in_len = inputs["input_ids"].shape[1]
    with torch.inference_mode():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    gen_ids = out_ids[0][in_len:]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    # Strip any residual <think>...</think> if emitted
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return text


def parse_frame_label(reply: str) -> str:
    up = reply.upper()
    m = re.search(r"FRAME\s*[:=]\s*(A|B|OTHER)", up)
    if m:
        val = m.group(1)
        return "Frame_A" if val == "A" else ("Frame_B" if val == "B" else "Other")
    if "FRAME_B" in up or "FRAME B" in up or "מבנה B" in reply or "מבנה ב" in reply:
        return "Frame_B"
    if "FRAME_A" in up or "FRAME A" in up or "מבנה A" in reply or "מבנה א" in reply:
        return "Frame_A"
    return "Other"


def parse_verb_class(reply: str) -> str:
    up = reply.upper()
    m = re.search(r"CLASS\s*[:=]\s*(A/B|AB|A|B)\b", up)
    if m:
        val = m.group(1)
        return "A/B" if val in ("A/B", "AB") else val
    if "A/B" in up:
        return "A/B"
    m2 = re.search(r"\b(A|B)\b", up)
    if m2:
        return m2.group(1)
    return "A/B"


def parse_task3_verdict(reply: str) -> str:
    up = reply.upper()
    if "TRUE_LOCATIVE_ALT" in up or "TRUE_ALT" in up:
        return "TRUE_LOCATIVE_ALT"
    if "SYMMETRIC_OTHER_ALT" in up or "SYMMETRIC_ALT" in up:
        return "SYMMETRIC_OTHER_ALT"
    if "NON_ALT" in up or "ADJUNCT" in up:
        return "NON_ALT_ADJUNCT"
    if "כן" in reply[:30] or "מתחלף" in reply[:50]:
        return "TRUE_LOCATIVE_ALT"
    return "NON_ALT_ADJUNCT"


def run_task1_frame_disambig(tokenizer, model) -> pd.DataFrame:
    out_csv = TABLES_DIR / "phase8_task1_frame_disambig.csv"
    audit = pd.read_csv(TABLES_DIR / "phase5_gold_audit_sample.csv")

    # Select balanced 60 sentences: 30 Mikra + 30 Modern (10 each of Gold A, A/B, B)
    parts = []
    for period in ("Mikra", "Modern"):
        for cls in ("A", "A/B", "B"):
            sub = audit[(audit["period"] == period) & (audit["dd_paper_class"] == cls)]
            parts.append(sub.head(10))
    sample = pd.concat(parts, ignore_index=True)

    sys_prompt = (
        "אתה בלשן עברית מומחה למחקרם של דורון ודובנוב (2017) על פעלי לוקייטיב (חילוף מקום).\n"
        "לפועל לוקייטיב שני מבנים:\n"
        "- FRAME: A — אובייקט ההעתקה (Locatum, החומר/החפץ הזז) הוא המושא הישיר, והמקום (Location) הוא בצירוף יחס. דוגמה: 'דני מילא מים במיכל'.\n"
        "- FRAME: B — המקום/המיכל/המשטח/האדם המכוסה (Location) הוא המושא הישיר, ואובייקט ההעתקה (Locatum) הוא בצירוף יחס. דוגמה: 'דני מילא את המיכל במים'.\n"
        "- FRAME: OTHER — אם המשפט אינו שימוש לוקייטיבי.\n"
        "ענה בפורמט מדויק בשתי שורות בלבד:\n"
        "FRAME: <A / B / OTHER>\n"
        "REASON: <הסבר קצר בשורה אחת>"
    )

    print(f"\n=== TASK 1: DictaLM Frame A/B Disambiguation ({len(sample)} stratified sentences) ===")
    rows = []
    t0 = time.perf_counter()
    for r in tqdm(sample.itertuples(index=False), total=len(sample), desc="Task1-Frames"):
        user_p = (
            f"משפט ({r.period}): {r.text[:240]}\n"
            f"פועל מטרה: {r.verb_surface} (למה: {r.dd_lemma}, '{r.dd_gloss}')\n"
            f"מושא ישיר שזוהה: {r.obj_lex} | משלים יחס שזוהה: {r.obl_prep} + {r.obl_lex}\n"
            "מהו המבנה התחבירי של הפועל במשפט זה?"
        )
        reply = generate_reply(tokenizer, model, sys_prompt, user_p, max_new_tokens=50)
        llm_frame = parse_frame_label(reply)
        rows.append({
            "period": r.period,
            "subcorpus": r.subcorpus,
            "sent_id": r.sent_id,
            "dd_lemma": r.dd_lemma,
            "dd_paper_class": r.dd_paper_class,
            "verb_surface": r.verb_surface,
            "obj_lex": r.obj_lex,
            "obl_prep": r.obl_prep,
            "obl_lex": r.obl_lex,
            "phase5_pred_frame": r.pred_frame,
            "llm_pred_frame": llm_frame,
            "llm_raw_reply": reply.replace("\n", " | "),
            "text": r.text,
        })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_csv, index=False, encoding="utf-8-sig")
    dt = time.perf_counter() - t0
    print(f"Task 1 finished in {dt:.1f}s ({dt/len(sample):.2f}s/sent) -> {out_csv}")

    # Evaluate consistency on non-alternating Gold A (must be Frame A) and Gold B (must be Frame B)
    non_alt = df_out[df_out["dd_paper_class"].isin(["A", "B"])].copy()
    non_alt["expected_frame"] = non_alt["dd_paper_class"].map({"A": "Frame_A", "B": "Frame_B"})
    p5_acc = accuracy_score(non_alt["expected_frame"], non_alt["phase5_pred_frame"])
    llm_valid = non_alt[non_alt["llm_pred_frame"].isin(["Frame_A", "Frame_B"])]
    llm_acc_all = accuracy_score(non_alt["expected_frame"], non_alt["llm_pred_frame"])
    llm_acc_valid = accuracy_score(llm_valid["expected_frame"], llm_valid["llm_pred_frame"]) if len(llm_valid) else 0.0
    agree_p5_llm = (df_out["phase5_pred_frame"] == df_out["llm_pred_frame"]).mean()
    print(
        f"  Task 1 Summary (n={len(df_out)}): P5-LLM Agreement={100*agree_p5_llm:.1f}% | "
        f"Non-alt Gold Consistency: Phase5={100*p5_acc:.1f}% vs DictaLM(all)={100*llm_acc_all:.1f}% "
        f"(on non-OTHER n={len(llm_valid)}: {100*llm_acc_valid:.1f}%)"
    )
    print("  DictaLM Frame distribution by Gold Class:")
    print(pd.crosstab(df_out["dd_paper_class"], df_out["llm_pred_frame"]).to_string())
    return df_out


def run_task2_verb_classification(tokenizer, model) -> pd.DataFrame:
    out_csv = TABLES_DIR / "phase8_task2_verb_classification.csv"
    lex = pd.read_csv(LEX_PATH)
    occ = pd.read_parquet(OCC_PATH, columns=["dd_id", "period", "frame_completeness", "text"])

    # Select balanced 60 verbs (20 A, 20 A/B, 20 B) that appear in our corpora (prefer high-count verbs)
    occ_cnt = occ["dd_id"].value_counts()
    lex["n_occ"] = lex["id"].map(occ_cnt).fillna(0).astype(int)
    lex_avail = lex[lex["n_occ"] >= 5].copy()

    parts = []
    for cls in ("A", "A/B", "B"):
        sub = lex_avail[lex_avail["paper_class"] == cls].sort_values("n_occ", ascending=False)
        # Skip the 3 few-shot prompt exemplars (הפיץ, מלא, צפה) to avoid leakage!
        sub = sub[~sub["lemma_bh_unvoc"].isin(["הפיץ", "מלא", "צפה"])]
        parts.append(sub.sample(n=min(20, len(sub)), random_state=42))
    sample = pd.concat(parts, ignore_index=True)

    # Grab up to 2 short ditransitive example sentences per verb
    occ_di = occ[occ["frame_completeness"] == "ditransitive"]
    ex_by_id: dict[int, list[str]] = {}
    for dd_id in sample["id"].tolist():
        s_di = occ_di[occ_di["dd_id"] == dd_id]["text"].head(2).tolist()
        if len(s_di) < 2:
            s_di += occ[occ["dd_id"] == dd_id]["text"].head(2 - len(s_di)).tolist()
        ex_by_id[int(dd_id)] = [t[:140] for t in s_di]

    sys_prompt = (
        "אתה בלשן עברית המסווג פעלי לוקייטיב לפי מאמרם של דורון ודובנוב (2017) לשלוש קטגוריות:\n"
        "- CLASS: A — פועל תנועה שאינו מתחלף; רק אובייקט ההעתקה (Locatum) יכול להיות מושא ישיר. דוגמה: 'הפיץ' (הפיץ ידיעה בערוצים; *הפיץ ערוצים בידיעה).\n"
        "- CLASS: A/B — פועל מתחלף; שני המבנים אפשריים עם אותה מילת יחס (ב-/מ-). דוגמה: 'מילא' (מילא מים במיכל / מילא את המיכל במים).\n"
        "- CLASS: B — פועל יחס חלק-שלם (מראולוגי) שאינו מתחלף; רק המקום (Location) יכול להיות מושא ישיר. דוגמה: 'ציפה' (ציפה קיר בטפט; *ציפה טפט בקיר).\n"
        "ענה בפורמט מדויק בשתי שורות בלבד:\n"
        "CLASS: <A / A/B / B>\n"
        "REASON: <נימוק קצר>"
    )

    print(f"\n=== TASK 2: DictaLM Few-Shot Verb Classification ({len(sample)} balanced verbs: 20 A / 20 A-B / 20 B) ===")
    rows = []
    t0 = time.perf_counter()
    for r in tqdm(sample.itertuples(index=False), total=len(sample), desc="Task2-Verbs"):
        mh_disp = str(r.mh_lemmas).split("|")[0]
        exs = ex_by_id.get(int(r.id), [])
        ex_block = "\n".join(f"  דוגמה {i+1}: {t}" for i, t in enumerate(exs))
        user_p = (
            f"פועל: {mh_disp} (מקראי: {r.lemma_bh_unvoc}, תרגום: {r.gloss}, תבנית: {r.template})\n"
            f"דוגמאות מהקורפוס:\n{ex_block}\n"
            "לאיזו קטגוריה שייך הפועל (A, A/B או B)?"
        )
        reply = generate_reply(tokenizer, model, sys_prompt, user_p, max_new_tokens=50)
        pred_cls = parse_verb_class(reply)
        rows.append({
            "dd_id": int(r.id),
            "lemma_bh": r.lemma_bh_unvoc,
            "mh_lemma": mh_disp,
            "gloss": r.gloss,
            "template": r.template,
            "gold_class": r.paper_class,
            "llm_pred_class": pred_cls,
            "llm_raw_reply": reply.replace("\n", " | "),
        })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_csv, index=False, encoding="utf-8-sig")
    dt = time.perf_counter() - t0

    acc = accuracy_score(df_out["gold_class"], df_out["llm_pred_class"])
    mac_p = precision_score(df_out["gold_class"], df_out["llm_pred_class"], average="macro", zero_division=0)
    mac_r = recall_score(df_out["gold_class"], df_out["llm_pred_class"], average="macro", zero_division=0)
    mac_f1 = f1_score(df_out["gold_class"], df_out["llm_pred_class"], average="macro", zero_division=0)
    wt_f1 = f1_score(df_out["gold_class"], df_out["llm_pred_class"], average="weighted", zero_division=0)
    # Binary A/(B) vs B
    y_bin_g = np.where(df_out["gold_class"] == "B", "B", "A/(B)")
    y_bin_p = np.where(df_out["llm_pred_class"] == "B", "B", "A/(B)")
    bin_acc = accuracy_score(y_bin_g, y_bin_p)
    bin_f1 = f1_score(y_bin_g, y_bin_p, average="macro", zero_division=0)

    print(f"Task 2 finished in {dt:.1f}s ({dt/len(sample):.2f}s/verb) -> {out_csv}")
    print(f"  3-Class: Acc={100*acc:.1f}% | Macro-P={100*mac_p:.1f}% | Macro-R={100*mac_r:.1f}% | Macro-F1={100*mac_f1:.1f}% | Weighted-F1={100*wt_f1:.1f}%")
    print(f"  Binary A/(B) vs B: Acc={100*bin_acc:.1f}% | Macro-F1={100*bin_f1:.1f}%")
    print("  Confusion Matrix (rows=Gold, cols=DictaLM):")
    print(pd.crosstab(df_out["gold_class"], df_out["llm_pred_class"]).to_string())
    return df_out


def run_task3_minimal_pairs(tokenizer, model) -> pd.DataFrame:
    out_csv = TABLES_DIR / "phase8_task3_minimal_pairs.csv"

    sys_prompt = (
        "אתה בלשן עברית הבודק האם פועל מקיים חילוף תחבירי אמיתי (כמו פעלי לוקייטיב: 'מילא מים במיכל' <-> 'מילא את המיכל במים' עם אותה מילת יחס ב-/מ-),\n"
        "או שצירוף ה-'ב-' שלו הוא רק תיאור אופן/כלי/מקום כללי (כמו 'פתר את הבעיה בקלות' — שאינו מתחלף ל-*'פתר קלות בבעיה').\n"
        "סווג כל פועל לאחת משלוש תוויות:\n"
        "- VERDICT: TRUE_LOCATIVE_ALT — חילוף לוקייטיבי אמיתי בין אובייקט למקום.\n"
        "- VERDICT: SYMMETRIC_OTHER_ALT — חילוף תחבירי אמיתי אחר (למשל החלפה/שחרור/שיתוף סימטרי).\n"
        "- VERDICT: NON_ALT_ADJUNCT — אינו מתחלף (צירוף ה-'ב-' הוא תיאור אופן/כלי/רקע בלבד).\n"
        "ענה בפורמט מדויק בשלוש שורות:\n"
        "VERDICT: <TRUE_LOCATIVE_ALT / SYMMETRIC_OTHER_ALT / NON_ALT_ADJUNCT>\n"
        "PAIR: <זוג מינימלי קצר בעברית אם מתחלף, או 'אין'>\n"
        "NOTE: <הסבר בלשני במשפט אחד>"
    )

    print(f"\n=== TASK 3: DictaLM Minimal-Pair Probing ({len(TASK3_CANDIDATES)} Phase 6 & D&D §8.1 candidates) ===")
    rows = []
    t0 = time.perf_counter()
    for verb, gloss, group in tqdm(TASK3_CANDIDATES, desc="Task3-Pairs"):
        user_p = (
            f"פועל בעברית מודרנית: '{verb}' (תרגום: {gloss})\n"
            "בדוק האם הפועל מתיר חילוף תחבירי אמיתי בין המושא הישיר לבין משלים עם 'ב-' או 'מ-', או שמדובר רק בתיאור אופן/כלי."
        )
        reply = generate_reply(tokenizer, model, sys_prompt, user_p, max_new_tokens=75)
        verdict = parse_task3_verdict(reply)
        rows.append({
            "verb_lemma": verb,
            "gloss": gloss,
            "source_group": group,
            "llm_verdict": verdict,
            "llm_raw_reply": reply.replace("\n", " | "),
        })

    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_csv, index=False, encoding="utf-8-sig")
    dt = time.perf_counter() - t0
    print(f"Task 3 finished in {dt:.1f}s ({dt/len(TASK3_CANDIDATES):.2f}s/verb) -> {out_csv}")
    print("\nVerdict breakdown by candidate group:")
    print(pd.crosstab(df_out["source_group"], df_out["llm_verdict"]).to_string())
    return df_out


def plot_phase8_comparison(task1_df: pd.DataFrame, task2_df: pd.DataFrame, task3_df: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.02)
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    t4 = pd.read_csv(TABLES_DIR / "phase8_task4_contextual_dictabert_cv.csv")
    t4_3c = t4[t4["task"] == "3Class_A_AB_B"].sort_values("macro_f1", ascending=False).groupby("representation", as_index=False).first()

    # Compute DictaLM Task 2 metrics
    llm_acc = 100.0 * accuracy_score(task2_df["gold_class"], task2_df["llm_pred_class"])
    llm_f1 = 100.0 * f1_score(task2_df["gold_class"], task2_df["llm_pred_class"], average="macro", zero_division=0)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))

    # Panel A: Unified 3-Class Verb Classification Comparison (Static W2V vs Static DictaBERT vs DictaLM vs Syntactic ML vs Contextual DictaBERT vs Combined)
    comp_rows = [
        ("Majority\nBaseline", 55.1, 23.7, "#9CA3AF"),
        ("DictaLM-3.0\n1.7B (Few-Shot)", llm_acc, llm_f1, "#F59E0B"),
        ("Static\nWord2Vec", float(t4_3c[t4_3c["representation"] == "Static_Word2Vec"]["accuracy"].iloc[0]), float(t4_3c[t4_3c["representation"] == "Static_Word2Vec"]["macro_f1"].iloc[0]), "#64748B"),
        ("Static\nDictaBERT", float(t4_3c[t4_3c["representation"] == "Static_DictaBERT"]["accuracy"].iloc[0]), float(t4_3c[t4_3c["representation"] == "Static_DictaBERT"]["macro_f1"].iloc[0]), "#3B82F6"),
        ("Contextual\nDictaBERT", float(t4_3c[t4_3c["representation"] == "Contextual_DictaBERT"]["accuracy"].iloc[0]), float(t4_3c[t4_3c["representation"] == "Contextual_DictaBERT"]["macro_f1"].iloc[0]), "#1D4ED8"),
        ("Syntactic\nRBF-SVM", float(t4_3c[t4_3c["representation"] == "Syntactic_Only"]["accuracy"].iloc[0]), float(t4_3c[t4_3c["representation"] == "Syntactic_Only"]["macro_f1"].iloc[0]), "#7C3AED"),
        ("All_Ling +\nCtx DictaBERT", float(t4_3c[t4_3c["representation"] == "All_Ling+Ctx_DictaBERT"]["accuracy"].iloc[0]), float(t4_3c[t4_3c["representation"] == "All_Ling+Ctx_DictaBERT"]["macro_f1"].iloc[0]), "#059669"),
    ]
    x = np.arange(len(comp_rows))
    w = 0.36
    axes[0].bar(x - w / 2, [r[2] for r in comp_rows], width=w, color=[r[3] for r in comp_rows], alpha=0.92, label="Macro-F1 (%)")
    axes[0].bar(x + w / 2, [r[1] for r in comp_rows], width=w, color=[r[3] for r in comp_rows], alpha=0.45, hatch="//", edgecolor="black", linewidth=0.5, label="Accuracy (%)")
    for i, (_, acc_v, f1_v, _) in enumerate(comp_rows):
        axes[0].text(i - w / 2, f1_v + 1.0, f"{f1_v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([r[0] for r in comp_rows], fontsize=8, rotation=20, ha="right")
    axes[0].set_ylim(0, 72)
    axes[0].set_ylabel("Score (%)")
    axes[0].set_title("A. Unified 3-Class Model Comparison (D&D-177)")
    axes[0].legend(frameon=True, fontsize=8.5, loc="upper left")

    # Panel B: Task 1 — DictaLM Frame Disambiguation by Gold Class
    ct1 = pd.crosstab(task1_df["dd_paper_class"], task1_df["llm_pred_frame"]).reindex(index=["A", "A/B", "B"], columns=["Frame_A", "Frame_B", "Other"], fill_value=0)
    ct1_pct = ct1.div(ct1.sum(axis=1).replace(0, 1), axis=0) * 100.0
    bottom = np.zeros(3)
    f_cols = {"Frame_A": "#2563EB", "Frame_B": "#DC2626", "Other": "#9CA3AF"}
    for col in ["Frame_A", "Frame_B", "Other"]:
        vals = ct1_pct[col].values
        axes[1].bar(["Gold A", "Gold A/B", "Gold B"], vals, bottom=bottom, width=0.55, color=f_cols[col], alpha=0.88, label=col)
        for i, v in enumerate(vals):
            if v >= 10:
                axes[1].text(i, bottom[i] + v / 2, f"{v:.0f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        bottom += vals
    axes[1].set_ylabel("% of Audited Sentences (n=60)")
    axes[1].set_title("B. Task 1: DictaLM Frame A/B Labeling by Gold Class")
    axes[1].legend(frameon=True, fontsize=8.5, loc="upper right")

    # Panel C: Task 3 — DictaLM Minimal-Pair Verification of Phase 6 Candidates
    grp_order = ["DD81_MH_Innovation", "Phase6_Discovered", "Manner_Distractor"]
    grp_labels = ["D&D §8.1\nMH Innov (n=5)", "Phase 6\nNew A/B (n=15)", "Manner-b-\nDistractors (n=5)"]
    ct3 = pd.crosstab(task3_df["source_group"], task3_df["llm_verdict"]).reindex(
        index=grp_order, columns=["TRUE_LOCATIVE_ALT", "SYMMETRIC_OTHER_ALT", "NON_ALT_ADJUNCT"], fill_value=0
    )
    ct3_pct = ct3.div(ct3.sum(axis=1).replace(0, 1), axis=0) * 100.0
    bottom3 = np.zeros(3)
    v_cols = {
        "TRUE_LOCATIVE_ALT": ("#059669", "True Locative Alt"),
        "SYMMETRIC_OTHER_ALT": ("#7C3AED", "Symmetric Other Alt"),
        "NON_ALT_ADJUNCT": ("#DC2626", "Non-Alt / Manner Adjunct"),
    }
    for col, (c_hex, lbl) in v_cols.items():
        vals = ct3_pct[col].values
        axes[2].bar(grp_labels, vals, bottom=bottom3, width=0.55, color=c_hex, alpha=0.88, label=lbl)
        for i, v in enumerate(vals):
            if v >= 12:
                axes[2].text(i, bottom3[i] + v / 2, f"{v:.0f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        bottom3 += vals
    axes[2].set_ylabel("% of Probed Verbs (n=25)")
    axes[2].set_title("C. Task 3: DictaLM Minimal-Pair Verification")
    axes[2].legend(frameon=True, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)

    fig.suptitle("Phase 8 (§8): Integrating Dicta's LLM (DictaLM-3.0-1.7B) & Contextual DictaBERT", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig8_1_llm_and_contextual_comparison.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure -> {FIG_DIR / 'fig8_1_llm_and_contextual_comparison.png'}")


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    tokenizer, model = load_dictalm()
    t1 = run_task1_frame_disambig(tokenizer, model)
    t2 = run_task2_verb_classification(tokenizer, model)
    t3 = run_task3_minimal_pairs(tokenizer, model)

    # Save concise summary metrics table
    non_alt = t1[t1["dd_paper_class"].isin(["A", "B"])].copy()
    non_alt["expected"] = non_alt["dd_paper_class"].map({"A": "Frame_A", "B": "Frame_B"})
    summary = [
        {
            "task": "Task1_FrameDisambig_NonAlt",
            "n_items": len(non_alt),
            "accuracy_pct": round(100.0 * accuracy_score(non_alt["expected"], non_alt["llm_pred_frame"]), 2),
            "macro_f1_pct": round(100.0 * f1_score(non_alt["expected"], non_alt["llm_pred_frame"], labels=["Frame_A", "Frame_B"], average="macro", zero_division=0), 2),
            "notes": f"Phase5 heuristic consistency on same 40 sents = {100.0*accuracy_score(non_alt['expected'], non_alt['phase5_pred_frame']):.1f}%",
        },
        {
            "task": "Task2_VerbClass_3Class",
            "n_items": len(t2),
            "accuracy_pct": round(100.0 * accuracy_score(t2["gold_class"], t2["llm_pred_class"]), 2),
            "macro_f1_pct": round(100.0 * f1_score(t2["gold_class"], t2["llm_pred_class"], average="macro", zero_division=0), 2),
            "notes": "DictaLM-3.0-1.7B-Instruct few-shot on balanced 60 D&D verbs (20/20/20)",
        },
        {
            "task": "Task3_MinimalPairs_DistractorReject",
            "n_items": len(t3),
            "accuracy_pct": round(100.0 * (t3[t3["source_group"] == "Manner_Distractor"]["llm_verdict"] == "NON_ALT_ADJUNCT").mean(), 2),
            "macro_f1_pct": round(100.0 * (t3[t3["source_group"] == "DD81_MH_Innovation"]["llm_verdict"] != "NON_ALT_ADJUNCT").mean(), 2),
            "notes": "accuracy_pct = distractor rejection rate; macro_f1_pct = D&D §8.1 innovation recognition rate",
        },
    ]
    pd.DataFrame(summary).to_csv(TABLES_DIR / "phase8_summary_metrics.csv", index=False, encoding="utf-8-sig")

    plot_phase8_comparison(t1, t2, t3)
    print("\nAll Phase 8 DictaLM experiments complete!")


if __name__ == "__main__":
    main()
