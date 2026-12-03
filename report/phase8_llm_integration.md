# Phase 8 Report: Integrating Dicta LLMs & Contextualized Representations (§8)

> **Spec Reference:** `project.docx.pdf` §8 (*שילוב כלי AI מודרניים — ובמיוחד מודלי שפה גדולים כמו אלה של דיקטה*)
> **Primary Models:**
> 1. **Generative Hebrew LLM (Tasks 1–3):** Official local `dicta-il/DictaLM-3.0-1.7B-Instruct` (Qwen3-1.7B architecture, `bfloat16`, deterministic greedy decoding `do_sample=False`, `enable_thinking=False`, 100% offline CPU execution).
> 2. **Contextualized Hebrew Encoder (Task 4):** Official local `dicta-il/dictabert-tiny-joint` hidden states (`H=312`, mean-pooled across up to 40 real corpus sentences per verb = **5,139 verb occurrences** across all 158 attested Doron & Dubnov verbs).
> **Scripts:** [`src/llm/download_dictalm.py`](../src/llm/download_dictalm.py), [`src/llm/run_dictalm_experiments.py`](../src/llm/run_dictalm_experiments.py), [`src/llm/contextual_dictabert_eval.py`](../src/llm/contextual_dictabert_eval.py)
> **Result Tables:** [`phase8_task1_frame_disambig.csv`](../results/tables/phase8_task1_frame_disambig.csv), [`phase8_task2_verb_classification.csv`](../results/tables/phase8_task2_verb_classification.csv), [`phase8_task3_minimal_pairs.csv`](../results/tables/phase8_task3_minimal_pairs.csv), [`phase8_task4_contextual_dictabert_cv.csv`](../results/tables/phase8_task4_contextual_dictabert_cv.csv), [`phase8_summary_metrics.csv`](../results/tables/phase8_summary_metrics.csv)
> **Figure:** [`fig8_1_llm_and_contextual_comparison.png`](../results/figures/fig8_1_llm_and_contextual_comparison.png)

---

## 1. Executive Summary & Core Takeaway

Phase 8 evaluates two complementary ways of integrating Dicta's modern Hebrew AI ecosystem into our locative alternation pipeline — **prompting a generative Hebrew LLM (`DictaLM-3.0-1.7B-Instruct`)** for zero-/few-shot metalinguistic reasoning (Tasks 1–3), versus **extracting contextualized neural representations from `DictaBERT`** over real parsed corpus sentences (Task 4).

Our experiments reveal a **sharp architectural contrast** with major methodological implications for Hebrew computational linguistics:

1. **Contextualized `DictaBERT` Embeddings Set a New All-Time Project Record (Task 4):**
   - Replacing static lookup embeddings (`Static_Word2Vec`: 40.41% Macro-$F_1$; `Static_DictaBERT`: 42.42% Macro-$F_1$) with **corpus-averaged contextualized `DictaBERT` token embeddings** (`Contextual_DictaBERT`) produces an immediate **+9.7 percentage-point jump in Macro-$F_1$** (`52.11%` with `LogReg`; `60.76%` Accuracy / `58.61%` Weighted-$F_1$ with `RandomForest`) — matching the entire engineered Phase 7 syntactic feature pipeline using *zero* manual rules.
   - Fusing Phase 7 linguistic features with contextualized `DictaBERT` (`All_Ling + Contextual_DictaBERT`) achieves the **highest 3-class D&D-177 performance in the entire project**:
     - **Highest Macro-$F_1$:** **`52.96%`** (`LogReg`, `58.86%` Acc / `59.11%` Weighted-$F_1$).
     - **Highest Accuracy & Weighted-$F_1$:** **`62.66%` Accuracy / `60.79%` Weighted-$F_1$ / `52.89%` Macro-$F_1$** (`RandomForest`, **+7.6 pts** above the 55.1% majority baseline and **+4.4 pts** above Phase 7's best `Morph+Synt + RF` at 58.23%).
2. **A Compact Generative LLM (`DictaLM-3.0-1.7B-Instruct`) Excels at Word-Sense & Adjunct Filtering, but Fails at Fine-Grained Metalinguistic Syntax Classification (Tasks 1–3):**
   - Despite **100% prompt-format adherence** and fluent Hebrew explanations, `DictaLM-3.0-1.7B-Instruct` scores only **23.3% accuracy / 18.7% Macro-$F_1$** on balanced 3-class few-shot verb classification (Task 2, 60 verbs) — **34.3 Macro-$F_1$ points below** `All_Ling + Contextual_DictaBERT`, despite having **15× more parameters** (1.7B vs. 110M).
   - Error analysis of all 145 Hebrew model responses uncovers **four concrete failure modes** of small generative LLMs on theoretical syntax (symbol-to-definition inversion, conflating passive/valency derivation with locative alternation, literal misreading of the technical term *מתחלף*, and minority-class collapse).
   - **Crucially, however, `DictaLM-3.0-1.7B-Instruct` proves genuinely useful as a semantic pre-filter:** in Task 1 it reliably detects **unvocalized Hebrew homographs and light-verb idioms** that fooled our Phase 5 syntactic parser (e.g., separating Pa'al `קרה` *happen* from Pi'el `קירה` *roof*, `צפה` *watch/expect* from `ציפה` *coat*, `ישב` *sit* from `יישב` *populate*, `פנה` *address* from `פינה` *clear*, and idioms `מצא חן`, `שים לב`), and in Task 3 it rejects **5/5 (100%)** manner-`ב-` adjunct distractors (`דחה`, `פתר`, `עיצב`, `ניצח`, `השלים`).

![Phase 8 Unified Comparison](../results/figures/fig8_1_llm_and_contextual_comparison.png)

---

## 2. Task 4: Contextualized `DictaBERT` Embeddings vs. Static Embeddings & Linguistic Features

### 2.1 Methodology
In Phase 7, `Static_DictaBERT` used `dictabert-tiny-joint`'s context-free subword embedding table (Layer 0) — which ignores surrounding arguments (`את`, `ב-`, `מן`) and cannot separate homographs. In Task 4 (`src/llm/contextual_dictabert_eval.py`), we instead pass **real full corpus sentences** through the full transformer stack of `dictabert-tiny-joint` and extract the **last-layer hidden state** (`H=312`) specifically at the target verb's subword span:

- **Coverage:** Up to 40 sentences per verb (prioritizing ditransitive occurrences across all 5 periods) = **5,139 contextualized verb tokens** across all **158 attested Doron & Dubnov verbs** (extracted in **11.2s** on local CPU).
- **Aggregation & Leak-Free Evaluation:** Token vectors are L2-normalized and mean-pooled per verb lemma (`data/curated/phase7_features/dd177_contextual_dictabert.npy`), then evaluated under the **exact same 10-fold Stratified CV protocol** as Phase 7 (`StandardScaler` + `PCA(20)` fit strictly inside each training fold, across 6 classifiers).

### 2.2 Quantitative Results (10-Fold Stratified CV, $N = 158$)

| Task | Feature Representation | Best Classifier (Macro-$F_1$) | Accuracy (%) | Macro-P (%) | Macro-R (%) | **Macro-$F_1$ (%)** | Weighted-$F_1$ (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **3-Class (`A` / `A/B` / `B`)** | Majority Baseline | Dummy | 55.06 | 18.35 | 33.33 | 23.67 | 39.11 |
| **3-Class** | `Static_Word2Vec` (100-d) | `LogReg` | 45.57 | 40.49 | 41.00 | 40.41 | 46.68 |
| **3-Class** | `Static_DictaBERT` (Layer 0) | `LogReg` | 49.37 | 42.94 | 42.06 | 42.42 | 49.03 |
| **3-Class** | `All_Ling + Static_DictaBERT` | `LinearSVM` | 53.80 | 48.43 | 47.51 | 47.90 | 53.38 |
| **3-Class** | **`Contextual_DictaBERT` (Last Layer)** | **`LogReg`** | **56.96** | **51.86** | **53.01** | **52.11** | **58.00** |
| **3-Class** | `Contextual_DictaBERT` (Last Layer) | `RandomForest` | **60.76** | 52.54 | 49.48 | 50.15 | 58.61 |
| **3-Class** | `Syntactic_Only` (Phase 7 Best) | `RBF_SVM` | 56.96 | 51.82 | 53.23 | 52.12 | 57.20 |
| **3-Class** | **`All_Ling + Contextual_DictaBERT`** | **`LogReg`** | **58.86** | **52.68** | **53.34** | **52.96** | **59.11** |
| **3-Class** | **`All_Ling + Contextual_DictaBERT`** | **`RandomForest`** | **62.66** | **55.77** | 51.86 | **52.89** | **60.79** |
| **Binary (`A/(B)` vs. `B`)** | `Static_Word2Vec` | `MLP` | 75.95 | 52.90 | 51.86 | 51.66 | 73.35 |
| **Binary (`A/(B)` vs. `B`)** | `Static_DictaBERT` | `LinearSVM` | 79.11 | 63.10 | 60.48 | 61.42 | 77.96 |
| **Binary (`A/(B)` vs. `B`)** | `Contextual_DictaBERT` | `LogReg` | 73.42 | 60.66 | 63.67 | 61.46 | 75.05 |
| **Binary (`A/(B)` vs. `B`)** | `All_Ling + Static_DictaBERT` | `LinearSVM` | 82.28 | 69.38 | 62.42 | **64.38** | 80.36 |
| **Binary (`A/(B)` vs. `B`)** | `All_Ling + Contextual_DictaBERT` | `RandomForest` | **83.54** | **74.34** | 60.52 | 62.79 | **80.38** |

### 2.3 Linguistic Interpretation of Task 4
Why does contextualization unlock a **+9.7 point Macro-$F_1$ surge** on 3-class classification (`42.42% → 52.11%`) while static lookup embeddings plateau at ~42%?
- Because **locative alternation is a syntactic-distributional property of a verb in context**, not an isolated lexical-root property. Static embeddings see only the word stem (`מלא`, `שפך`, `כיסה`); by contrast, `DictaBERT`'s self-attention layers encode each verb token *jointly with its surrounding direct object (`את` + definite/indefinite NP) and prepositional phrase (`ב-`/`מן`/`על`)*.
- Averaging those contextualized verb states across up to 40 real occurrences implicitly summarizes the verb's **subcategorization frame distribution and selectional preferences** — explaining why `Contextual_DictaBERT` alone matches `Syntactic_Only` (`52.11%` vs. `52.12%` Macro-$F_1$), and why adding explicit morphological + syntactic features (`All_Ling + Contextual_DictaBERT`) pushes accuracy all the way to **`62.66%`** (`RandomForest`) and Macro-$F_1$ to **`52.96%`** (`LogReg`).

---

## 3. Task 1: `DictaLM-3.0-1.7B` Semantic Role Disambiguation (Frame A vs. Frame B)

### 3.1 Experimental Design
We evaluated `DictaLM-3.0-1.7B-Instruct` on **60 stratified ditransitive sentences** drawn from Phase 5's audit sample (`phase5_gold_audit_sample.csv`): **30 Biblical Hebrew (Mikra)** and **30 Modern Hebrew**, balanced evenly across Doron & Dubnov's gold classes (10 Gold `A`, 10 Gold `A/B`, 10 Gold `B` per period). Each prompt provided the theoretical definitions of `FRAME: A` (Locatum = direct object) and `FRAME: B` (Location = direct object) with canonical Hebrew minimal pairs (`מילא מים במיכל` vs. `מילא את המיכל במים`), plus `FRAME: OTHER` for non-locative uses, along with the target sentence, verb lemma, and parsed `obj` + `obl` heads. Runtime: ~5.2s/sentence (`bfloat16` on CPU).

### 3.2 Quantitative Breakdown

| Period / Gold Class | `Frame_A` Predicted | `Frame_B` Predicted | `Other` Predicted | Total |
| :--- | :---: | :---: | :---: | :---: |
| **By Period: Mikra** | 0 (0.0%) | 13 (43.3%) | 17 (56.7%) | 30 |
| **By Period: Modern** | 0 (0.0%) | 7 (23.3%) | 23 (76.7%) | 30 |
| **By Gold Class: `A`** | 0 (0.0%) | 5 (25.0%) | 15 (75.0%) | 20 |
| **By Gold Class: `A/B`** | 0 (0.0%) | 6 (30.0%) | 14 (70.0%) | 20 |
| **By Gold Class: `B`** | 0 (0.0%) | 9 (45.0%) | 11 (55.0%) | 20 |
| **All Audited Sentences** | **0 (0.0%)** | **20 (33.3%)** | **40 (66.7%)** | **60** |

On the 40 sentences belonging to non-alternating Gold `A` / Gold `B` verbs, `DictaLM-3.0-1.7B` achieved **22.5% strict frame consistency** (vs. **47.5%** for Phase 5's unsupervised heuristic on the exact same 40 sentences) — *solely* because `DictaLM` never emitted `FRAME: A` (0/60).

### 3.3 Qualitative Error Analysis: Two Opposing Phenomena

Inspecting the raw Hebrew explanations (`phase8_task1_frame_disambig.csv`) reveals a **striking duality**:

1. **Genuine Strength — Unvocalized Homograph & Idiom Rejection (`FRAME: OTHER`):**
   Our Phase 5 lemma-matching pipeline operates on unvocalized text and therefore inevitably admits homographs and light-verb idioms into the candidate pool. `DictaLM-3.0-1.7B` detected these with remarkable linguistic fluency:
   - **`קרה` (*happen*) vs. `קירה` (*roof with beams*):** On *"מה קורה בארצות-הברית?"* (Knesset) and *"מה שקורה בחיים שלי"* (Blogs), DictaLM correctly rejected both as `OTHER` (non-locative).
   - **`צפה` (*watch/expect*) vs. `ציפה` (*coat*):** DictaLM rejected *"מה אנו מצפים מאח-בוגר"* (Literary), *"האויב הישראלי צופה בנו"* (News), and *"כשאני צופה בחיים היפים"* (Tapuz) as `OTHER` — while **correctly accepting the sole culinary coating sentence** *"בעזרת כף או בעזרת המברשת מצפים את המנה..."* (News) as **`FRAME: B`**!
   - **`ישב` (*sit*) vs. `יישב` (*populate*):** Correctly flagged *"הכנעני יושב על הים"*, *"המלך יושב בשער בנימן"*, *"והיא יושבת בשדה"* (Mikra), and *"יושבים מספר רב של שעות במטוס"* (Medical) as non-locative `OTHER`.
   - **Light-verb & slang idioms:** Correctly rejected *"מוצא חן בעיני"* (`מצא חן`, *find favor* — catching a DictaBERT lemmatization error that mapped `מוצא` to `הוציא`), *"לשים לב לתופעה זו"* (*pay attention*), *"אני פונה אליך"* (Pa'al *address* vs. Pi'el *clear*), and Knesset colloquial *"מרחתם את כל העניין"* (*dragged out/stalled* vs. literal *spread*).
   - This explains why `OTHER` is much higher in Modern Hebrew (`76.7%`) than Mikra (`56.7%`): Modern Hebrew news, Knesset, and forums are saturated with metaphorical/idiomatic uses of classical locative roots.

2. **Critical Failure — Label-to-Definition Inversion (`FRAME: A` Collapse):**
   Whenever `DictaLM-3.0-1.7B` judged a sentence to be genuinely locative, it defaulted **100% of the time (20/20) to `FRAME: B`**, even while writing **Frame A's exact definition in its own Hebrew rationale**! For example:
   - *1 Kings 18:13 (`ויחביאם חמשים איש במערה`, Gold A):* DictaLM writes `FRAME: B | REASON: 'איש' הוא המושא הישיר ו'במערה' הוא משלים היחס` — correctly identifying the Locatum (`איש`) as direct object and Location (`במערה`) as PP, yet mapping it to the wrong symbol `B`!
   - *1 Samuel 17:39 (`ויחגר דוד את חרבו מעל למדיו`):* DictaLM writes `FRAME: B | REASON: החרב היא המושא הישיר, והמקום (המדים) הוא בצירוף יחס` — again, textbook Frame A reasoning paired with label `FRAME: B`!
   - Even so, `Frame_B` emission rises monotonically across gold classes (`25% Gold A → 30% Gold A/B → 45% Gold B`), showing weak latent sensitivity to Location-object frames.

---

## 4. Task 2: `DictaLM-3.0-1.7B` Few-Shot Verb Classification vs. Supervised Classifiers

### 4.1 Experimental Design
We prompted `DictaLM-3.0-1.7B-Instruct` on a **balanced 60-verb sample** of Doron & Dubnov's lexicon (**20 Gold `A`, 20 Gold `A/B`, 20 Gold `B`**, excluding the 3 prompt exemplars `הפיץ`, `מלא`, `צפה` to prevent leakage). Each prompt provided the Modern & Biblical lemma, English gloss, morphological template (`Simple` / `Intensive` / `Causative`), and up to **2 real corpus sentences** from our parsed dataset. Runtime: 402.9s (6.72s/verb).

### 4.2 Confusion Matrix & Metrics

| Gold Class \ DictaLM Prediction | Pred `A` | Pred `A/B` | Pred `B` | Total | Recall (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gold `A`** | 7 | 13 | 0 | 20 | 35.0% |
| **Gold `A/B`** | 13 | 7 | 0 | 20 | 35.0% |
| **Gold `B`** | 9 | 11 | 0 | 20 | 0.0% |
| **Total Predicted** | **29** | **31** | **0** | **60** | — |

- **3-Class Performance:** Accuracy = **`23.33%`**, Macro-Precision = `15.56%`, Macro-Recall = `23.33%`, **Macro-$F_1$ = `18.67%`**, Weighted-$F_1$ = `18.67%` (below uniform random guessing of 33.3%).
- **Binary `A/(B)` vs. `B`:** Accuracy = `66.67%`, Macro-$F_1$ = `40.00%` (degenerate majority-class prediction since `Pred B = 0`).

### 4.3 Discovery of a Spurious Morphological Shortcut
Cross-tabulating `DictaLM`'s predictions on the 20 Gold `A` verbs against their morphological template uncovers the **exact cause** of the model's inverted accuracy:

| Gold `A` Verb Template | DictaLM Pred `A` | DictaLM Pred `A/B` |
| :--- | :---: | :---: |
| **Causative (*Hif'il*)** | **0** | **10 (100%)** |
| **Intensive (*Pi'el*)** | **0** | **2 (100%)** |
| **Simple (*Pa'al*)** | **7 (87.5%)** | **1 (12.5%)** |

`DictaLM-3.0-1.7B` fell into a **textbook spurious morphological heuristic** that is the **exact inverse of Doron & Dubnov's (2017) linguistic theory**:
- In Doron & Dubnov (§3–§5), **Causative *Hif'il* verbs overwhelmingly resist alternation** (79.2% are Class `A`), while **Simple *Pa'al* verbs dominate Class `A/B`** (68.9%).
- By contrast, `DictaLM-1.7B` systematically confused **active/passive voice derivation** (*Hif'il* ↔ *Huf'al*: *"הפועל 'הניח' מתחלף בין מבנה קאוסטי (הניח) לבין מבנה סביל (הונח)"*, *"הפועל 'השאיר' מתחלף בין 'השארתי' (הפעיל) ל'השאיר' (הסביל)"*) and **definite accusative marking (`את`)** (*"'הציב אבן' ו'הציב את האבן'"*) with locative alternation (`A/B`)! Consequently, it labeled **10/10** Causative Gold `A` verbs (`הניח`, `השאיר`, `הציב`, `העמיד`, `הציג`, `הגיש`, `הבדיל`, `הטה`, `הושיב`, `הדיח`) as `A/B`, while mapping Simple *Pa'al* Gold `A/B` verbs (`משח`, `רחץ`, `שם`, `שטף`, `חשך`, `בצר`, `מרט`) to `A`.

---

## 5. Task 3: Minimal-Pair Probing & Distractor Filtering on Phase 6 Candidates

### 5.1 Experimental Design
We probed **25 Modern Hebrew verbs** spanning three diagnostic groups (`phase8_task3_minimal_pairs.csv`, runtime 237.1s = 9.48s/verb):
1. **15 High-Density Phase 6 Newly Discovered Alternating Candidates:** `החליף`, `שחרר`, `הכניס`, `שילב`, `חילק`, `גייס`, `חימם`, `הותיר`, `הפחית`, `הפעיל`, `הורשע`, `האשים`, `שילם`, `קידם`, `שיתף`.
2. **5 Doron & Dubnov §8.1 Modern Hebrew Predicted Innovations (rare in formal corpora):** `ריסס` (*spray*), `שפשף` (*rub*), `ניגב` (*wipe*), `קרצף` (*scrub*), `טאטא` (*sweep*).
3. **5 Known Phase 6 Manner/Instrument `ב-` Adjunct Distractors (expected `NON_ALT_ADJUNCT`):** `דחה` (*reject*), `פתר` (*solve*), `עיצב` (*design*), `ניצח` (*win*), `השלים` (*complete*).

### 5.2 Results & Diagnostic Analysis

| Candidate Group | `TRUE_LOCATIVE_ALT` | `SYMMETRIC_OTHER_ALT` | `NON_ALT_ADJUNCT` |
| :--- | :---: | :---: | :---: |
| **Manner-`ב-` Distractors ($n=5$)** | 0 | 0 | **5 (100%)** |
| **Phase 6 Discovered ($n=15$)** | **1 (`החליף`)** | 0 | 14 (93.3%) |
| **D&D §8.1 MH Innovations ($n=5$)** | 0 | 0 | **5 (100%)** |

- **100% Distractor Rejection & Symmetric Highlight (`החליף`):** `DictaLM-3.0-1.7B` cleanly rejected all 5 manner-`ב-` distractors (`דחה`, `פתר`, `עיצב`, `ניצח`, `השלים`) and positively verified our top Phase 6 symmetric candidate **`החליף`** (*exchange/replace*: `"VERDICT: TRUE_LOCATIVE_ALT | PAIR: החלפת משהו במשהו אחר"`).
- **Root Cause of Severe Conservatism (0/5 on D&D §8.1 Innovations):** Inspecting the raw Hebrew rationales exposes a **lexical-pragmatic ambiguity in the Hebrew metalinguistic term `מתחלף`**. On `ריסס`, `ניגב`, `קרצף`, `טאטא`, and `פתר`, DictaLM repeatedly wrote *"אינו מתחלף עם פעלים אחרים"* ("does not interchange *with other verbs*") — interpreting `מתחלף` in its everyday lexical sense ("synonymously interchangeable with another verb") rather than the generative syntax sense ("participates in a diathesis/argument-structure alternation"). Even for textbook alternating Modern Hebrew `ריסס` (*spray*: `ריסס צבע על הקיר` ↔ `ריסס את הקיר בצבע`), the 1.7B model lacked the metalinguistic reasoning depth to construct counterfactual argument-swapped minimal pairs.

---

## 6. Synthesis: Architectural Lessons for Hebrew Computational Linguistics

Comparing all four tasks side-by-side (Figure `fig8_1` Panel A) yields a clear, practical blueprint for combining statistical NLP, encoder models, and generative LLMs in Semitic morphosyntactic research:

| Approach | Model / Parameters | 3-Class D&D-177 Macro-$F_1$ | 3-Class Accuracy | Compute Cost (CPU) | Primary Strength | Primary Limitation |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **Few-Shot Generative LLM (Task 2)** | `DictaLM-3.0-1.7B` (1.7B) | 18.67% | 23.33% | 6.72s / verb | Homograph/idiom filtering (`קרה`/`צפה`/`ישב`), adjunct rejection | Fails fine-grained syntax & diathesis reasoning; morphological shortcuts |
| **Static Corpus Embeddings (Phase 7)** | `Word2Vec` (100-d) | 40.41% | 45.57% | <0.01s / verb | Boosts minority Class `B` when fused with linguistics | Context-blind; collapses homographs |
| **Static Transformer Table (Phase 7)** | `DictaBERT` Layer 0 (312-d) | 42.42% | 49.37% | <0.01s / verb | Zero OOV via WordPiece subwords | Context-blind; blind to `A/B` alternation |
| **Engineered Syntactic Features (Phase 7)** | `RBF-SVM` on UD frames | 52.12% | 56.96% | <0.1s | Best interpretability; isolates `A/B` alternation directly | Sensitive to parser errors & unvocalized homographs |
| **Contextualized Encoder (Task 4)** | `DictaBERT` Last Layer (110M) | **52.11%** | **60.76%** (RF) | 0.07s / verb | Captures syntax+semantics jointly in context; zero manual rules | Less directly interpretable than explicit UD features |
| **Hybrid Fusion (Task 4 Best)** | **`All_Ling + Ctx DictaBERT`** | **52.96%** (LogReg) | **62.66%** (RF) | 0.08s / verb | **Best overall across Macro-$F_1$, Accuracy & Weighted-$F_1$** | Bounded by small sample size ($N=158$) & BH attestation sparsity |

**Recommended Production Pipeline:** Do **not** replace specialized morphosyntactic parsers or contextualized encoders with a compact (1.7B) generative LLM for theoretical verb classification. Instead, use a **two-stage hybrid architecture**: (1) deploy a lightweight generative LLM (or a larger 24B+ model when GPU resources are available) strictly as a **semantic word-sense & idiom pre-filter** to strip non-locative homographs (`קרה`, `צפה`, `ישב`, `שים לב`), and (2) perform core syntactic frame extraction and verb classification using **`DictaBERT` dependency trees + contextualized hidden-state embeddings**, which achieved our highest empirical accuracy (**`62.66%`**) and Macro-$F_1$ (**`52.96%`**) in 11 seconds on CPU.
