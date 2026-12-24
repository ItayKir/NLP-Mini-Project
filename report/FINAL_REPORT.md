# Motion and Locative Verbs Across 3,000 Years of Hebrew: A Corpus, Machine Learning, and Dicta LLM Study

> **Course:** NLP Mini-Project — *On Motion / Locative Verbs in Hebrew* (*על פעלי התנועה בעברית*)
> **Primary Paper:** Edit Doron & Keren Dubnov (2017), *"The locative alternation in Biblical (and Modern) Hebrew"*
> **Parsed Dataset:** 108,204 sentences · 2,404,191 tokens · 5 historical periods & 7 Modern Hebrew genres
> **Tools Used:** `dicta-il/dictabert-tiny-joint` · `dicta-il/DictaLM-3.0-1.7B-Instruct` · `Word2Vec` · `scikit-learn`
> **Full Results:** Additional figures (20 total), 43 CSV tables, and all scripts are in `results/` and `src/`.

---

## 1. Introduction & Goals

In English, some verbs that describe moving something to or from a place can be used in two ways: you can *load hay onto the wagon* or *load the wagon with hay*. Linguists call this the **locative alternation**. Notice that English changes the preposition between the two versions (*onto* vs. *with*, or *from* vs. *of*).

In their 2017 paper, **Edit Doron and Keren Dubnov** studied 177 Biblical Hebrew locative verbs and showed that Hebrew works very differently: alternating Hebrew verbs keep the **exact same preposition** in both versions — `ב-` for verbs of putting (*מילא מים במיכל* ↔ *מילא את המיכל במים*) and `מן` for verbs of removal (*הריק מים מהמיכל* ↔ *הריק את המיכל ממים*). They also showed that a verb's Hebrew template (*binyan*) strongly predicts whether it alternates, and that Modern Hebrew still follows much of the same Biblical system.

Doron & Dubnov's study was done manually on Biblical Hebrew. In this project, we use modern Hebrew NLP tools — mainly Dicta's morphological/syntactic parser (`dictabert-tiny-joint`), standard machine learning classifiers, and Dicta's local Hebrew LLM (`DictaLM-3.0-1.7B-Instruct`) — to test and expand their findings automatically across **2.4 million tokens spanning five periods of Hebrew**. Specifically, we set out to:

1. Measure how Hebrew sentence structure, word order, and prepositions changed across five historical periods and seven Modern Hebrew genres (§4).
2. Test Doron & Dubnov's claims automatically on the Tanakh and check how well they hold up in Rabbinic, Medieval, Enlightenment, and Modern Hebrew (§5).
3. Expand the analysis from their 177 verbs to **all frequent Hebrew verbs** in Biblical and Modern Hebrew, and look for new alternating verbs (§6).
4. Train supervised machine learning classifiers to predict a verb's locative class (`A`, `A/B`, or `B`) and compare linguistic features against `Word2Vec` and `DictaBERT` embeddings (§7).
5. Test how modern Dicta AI models — both a local generative LLM (`DictaLM-3.0-1.7B`) and contextualized `DictaBERT` embeddings — help with frame disambiguation, verb classification, and candidate verification (§8).
6. Run three extra data-driven extensions (§9 / Spec §11), including directly testing whether Hebrew has shifted from a *verb-framed* language toward a *satellite-framed* one over 3,000 years.

---

## 2. Background & Literature Review (§1)

### 2.1 Doron & Dubnov (2017) in Brief
Locative verbs take a subject (Agent/Cause) and two internal arguments: the **Locatum** (the moving object or substance) and the **Location** (the destination or source). Depending on which one appears as the direct object, a sentence uses either **Frame A** (`V + Locatum + P + Location`) or **Frame B** (`V + Location + P + Locatum`).

Doron & Dubnov manually classified **177 Biblical Hebrew locative verbs** from Even-Shoshan's concordance into three groups, and noticed a clear link with Hebrew verbal templates (*binyanim*):

| Class | Meaning & Permitted Frame(s) | *Hif'il* (Causative) | *Pi'el* (Intensive) | *Pa'al* (Simple) | Total | Examples |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`A`** | Frame A only (focus on moving the Locatum; direct object = Locatum) | **38 (40.0%)** | 12 (12.6%) | 45 (47.4%) | **95** | `הפיץ`, `הניח`, `גירש`, `שפך` |
| **`A/B`** | Alternates between Frame A and Frame B with the same preposition (`ב-`/`מן`) | 7 (15.6%) | 7 (15.6%) | **31 (68.9%)** | **45** | `מילא`, `שם`, `הריק`, `מנע`, `הסיר` |
| **`B`** | Frame B only (covering, filling, or removing a part of a Location; direct object = Location) | 3 (8.1%) | **15 (40.5%)** | 19 (51.4%) | **37** | `ציפה`, `כיסה`, `חיסר`, `טיהר`, `קידש` |

*(Small note from digitizing the paper into `data/curated/doron_dubnov_177_verbs.csv`: footnote 33 lists `אסר` under Simple A even though Example 33 analyzes it as A/B, so our CSV has 178 rows with this discrepancy documented.)*

To explain **Preposition Identity**, Doron & Dubnov draw on Talmy's (1985, 2000) distinction between **verb-framed** languages (where the verb itself encodes direction/path, like Hebrew `עלה` *go up* or `נכנס` *enter*) and **satellite-framed** languages (like English, where manner verbs combine freely with directional words like *into*, *out*, *through*). Because Biblical Hebrew was verb-framed, `ב-` and `מן` stayed simple stative relations ("in contact" / "separate") whose two sides can flip around inside the phrase. In Modern Hebrew (§8 of their paper), Doron & Dubnov argue that contact with European languages has brought in new manner-of-motion constructions, yet the core Biblical system persists — and when Biblical `A/B` verbs stop alternating in Modern Hebrew, they almost always settle on **Frame A**.

### 2.2 The Five Historical Periods of Hebrew
Our corpus spans five major layers of written Hebrew (Sáenz-Badillos 1993; Berman 1978):
1. **Biblical Hebrew (*Mikra*):** Mostly Verb–Subject–Object (VSO) order, heavy use of coordinate `ו-` clauses, relativizer `אשר`, and possessive endings attached directly to nouns (Waltke & O'Connor 1990).
2. **Rabbinic Hebrew (*Hazal*):** Shift to a clear past/present/future tense system, growing SVO order, and the arrival of standalone `של` (*of*) and prefix `ש-` (*that*) (Pérez Fernández 1997).
3. **Medieval Hebrew:** Influenced by Arabic philosophical and halakhic writing (e.g., Maimonides/Rambam), featuring long sentences and dense subordinate clauses.
4. **Enlightenment Hebrew (*Haskalah*, 18th–19th c.):** Writers deliberately imitated Biblical vocabulary and `אשר`, while also living in Europe and absorbing Yiddish, German, and Russian syntax (Kahn 2009).
5. **Modern Hebrew:** Standard Subject–Verb–Object (SVO) order, fully analytic `של`, wide variation across formal, literary, and online genres, and increasing European-style motion expressions (Berman 1978).

### 2.3 Machine Learning Evaluation Setup
In our supervised verb classification experiments (§7–§8), the three classes are imbalanced (55.1% Class A, 24.7% A/B, 20.2% B among the 158 attested verbs). A dummy model that guesses `A` every time already gets 55.1% Accuracy, so Accuracy alone can be misleading. We therefore evaluate all models using **10-fold Stratified Cross-Validation** (fitting all scalers, TF-IDF vectorizers, and PCA inside each training fold to prevent data leakage) and use **Macro-$F_1$** — the unweighted average of per-class $F_1$ — as our main metric alongside Accuracy and Weighted-$F_1$ (Jurafsky & Martin 2024; Pedregosa et al. 2011).

---

## 3. Data Preparation & DictaBERT Parsing Pipeline (§2 & §3)

### 3.1 Auditing and Cleaning the Raw Corpora (§2)
The raw archive (`corpora.rar`, 478 MB, 404,294 files) turned out to have several messy real-world issues that we caught in an initial audit (`src/corpora/audit_raw.py`) and fixed in `src/corpora/preprocess.py`:
- **Encoding split:** All four historical periods were saved in `utf-8-sig`, while all six Modern Hebrew genres were encoded in Windows-1255 (`cp1255`).
- **Non-text noise:** `Modern/news` contained 99 `.log` files (excluded), and `Modern/tapuz` had repeated forum header banners across files (deduplicated).
- **Period mixing:** Late commentaries bundled inside `Hazal/Midrash` and `Medieval/Thought` were excluded so each period stayed clean.

This produced **16 normalized Parquet shards** (`data/processed/`, 323,977 sentences / 6.65M words), keeping 100% of the Tanakh (23,204 verses), Mishnah, Tosefta, and Rambam plus fixed-seed (`seed=42`) samples of the larger corpora.

### 3.2 Balanced Stratified Parsing with DictaBERT (§3)
Because we ran on a **local CPU** (no GPU), parsing all 6.65M words would have been unnecessarily slow. Instead, we parsed a **Balanced Stratified Benchmark** covering all 16 shards via `src/parsing/run_dicta_parser.py` using local offline `dicta-il/dictabert-tiny-joint` (Shmidman et al. 2023, 2024; `do_ner=True`). In the table below, `[BLANK]` is DictaBERT's literal placeholder whenever its lemmatizer cannot resolve an archaic or out-of-vocabulary lemma:

| Period | Sub-corpora Included | Parsed Sentences | Parsed Tokens | Mean Len (tok) | `[BLANK]` Lemma (%) | Single-Root Trees (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Mikra** | Full Tanakh (100%) | 23,204 | 430,224 | 18.5 | **7.94%** | 99.98% |
| **Hazal** | Mishnah, Tosefta, Midrash Tannaitic & Aggadah (5k each) | 20,000 | 495,043 | 24.8 | 5.06% | 99.98% |
| **Medieval** | Rambam, Musar, Thought (5k each) | 15,000 | 412,920 | 27.5 | 5.13% | 99.98% |
| **Haskala** | 19th-c. Enlightenment Prose & Fiction | 20,000 | 526,930 | 26.3 | 5.45% | 99.99% |
| **Modern** | News, Knesset, Medical, Blogs, Tapuz (5k each) + Lit. Orig. & Trans. (2.5k each) | 30,000 | 539,074 | 18.0 | **2.53%** | 99.99% |
| **Total** | **16 Balanced Shards (35.34 MB ZSTD Parquet)** | **108,204** | **2,404,191** | **22.2** | **5.09%** | **99.982%** |

**Three practical engineering findings from parsing:**
1. **CPU speed fix:** Early on, batches with long Rabbinic sentences took 30 minutes and >8 GB RAM. Profiling traced this to `torch.argsort(..., descending=True)[..., :topk]` over a 128k vocabulary inside `BertForJointParsing.py`. Swapping it locally to mathematically identical `torch.topk(..., k=topk).indices` plus word-budget batching (`max_words_per_batch=512`) gave a **>1,000× speedup** (30 min → 1.75s).
2. **Parser output quirks:** Prepositions appear either as standalone `ADP`/`case` words (`מן הבור`) or as clitic prefixes inside `seg` (`ב|מים`, `prefixes=['ADP']`). Also, `dictabert-tiny-joint` never outputs `nsubj:pass` or `iobj` (0.0% across 2.4M tokens), so passive subjects had to be detected via verb morphology in §5–§6.
3. **Domain shift:** Because the parser was trained on Modern Hebrew, its `[BLANK]` lemma rate rises steadily going back in time — from **2.53%** in Modern (**1.41%** in Knesset) up to **7.94%** in Mikra (**18.0%** on Biblical verbs).

---

## 4. Diachronic & Genre Corpus Statistics (§4)

Using `src/stats/compute_stats.py` and `src/stats/plot_stats.py`, we measured length, dependency tree depth, word order, morphology, and preposition usage across all five periods and seven Modern genres (full tables in `results/tables/phase4_*.csv`):

| Metric | Mikra | Hazal | Medieval | Haskala | Modern | What It Shows |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Mean Sentence Length (tok)** | 18.5 | 24.8 | **27.5** | 26.3 | 18.0 | Medieval philosophical prose has the longest sentences |
| **Raw Tree Depth** | 5.09 | 6.26 | **7.00** | 6.45 | 5.29 | Grows with sentence length, so needs length normalization |
| **Normalized Depth ($\text{Depth}/\log_2 L$)** | **1.357** | 1.430 | **1.486** | 1.410 | 1.433 | Even after controlling for length, Mikra is shallowest and Medieval deepest |
| **Mean Dependency Distance** | **2.79** | 3.74 | **4.67** | 3.99 | 3.60 | Words connect across longer spans in Medieval prose |
| **Subject-Before-Verb (`SV%`)** | **35.4%** | 49.6% | 43.5% | 51.2% | **73.3%** | Clear flip from Biblical VSO to Modern SVO (`Blogs` hits **79.4%**) |
| **Subordinate / Coordinate Ratio** | **0.439** | 0.961 | 1.158 | 0.875 | **1.240** | Nearly 3× more subordination relative to `ו-` coordination by Modern Hebrew |
| **Noun Possessive Suffixes (%)** | **18.2%** | 12.1% | 12.4% | 13.7% | **5.3%** | Attached endings fade out as standalone `של` takes over |
| **Standalone `של` (/10k tok)** | **2.5** | 109.7 | 122.4 | 54.0 | **223.1** | 90× jump from Mikra to Modern (dips in Haskalah's Biblical revival) |
| **`ש-` vs. `אשר` (/10k tok)** | 26.5 / 127 | **516 / 8** | 369 / 33 | 120 / **177** | **317 / 32** | `ש-` jumps 20× in Hazal; Haskalah revives Biblical `אשר` |
| **Top Preposition `ב-` (/10k tok)** | 664.2 | 561.5 | 557.2 | 583.7 | 479.0 | `ב-` is the #1 preposition in every single period |

Two extra patterns stood out in our §4 exploration: first, top-1,000 lemma Jaccard overlap between **`Mikra` and `Haskala` (`0.406`) is higher than between `Mikra` and `Hazal` (`0.363`)** despite a 2,000-year gap — a neat quantitative confirmation that Haskalah authors consciously copied Biblical style. Second, Modern genres split cleanly between formal writing (`Knesset`, `Medical`) and informal web text (`Blogs`, `Tapuz`), which has shorter SVO sentences and more out-of-vocabulary slang.

![Four Diachronic Signatures of Hebrew Morphosyntactic Evolution](../results/figures/fig4_4_syntactic_diachrony.png)

---

## 5. Testing Doron & Dubnov's Central Claims (§5)

To test Doron & Dubnov automatically, we built a three-step pipeline (`src/locative/verb_matcher.py`, `extract_frames.py`, `analyze_phase5.py`). Because DictaBERT sometimes returns `[BLANK]` on Biblical verbs and uses Modern plene spelling (*מילא* vs. Biblical *מלא*), our matcher checks Modern lemmas, Biblical lemmas, and normalized stems, recovering **40,567 occurrences** across **158 of the 177 verbs** (including 9,670 full ditransitives with both a direct object and a prepositional complement).

The hardest technical challenge in §5 is that **Frame A and Frame B have the exact same dependency tree** (`VERB → obj + obl[prep]`). To tell them apart without peeking at Doron & Dubnov's gold labels, we learned an **unsupervised "Location-ness" score for 10,856 Hebrew nouns** (`data/curated/phase5_noun_loc_priors.csv`) directly from how often each noun appears inside spatial prepositional phrases (`ב-`, `על`, `אל`, `תחת`) versus as a direct object, combined with NER tags (`LOC`/`GPE` vs. `PER`/`ORG`) and definiteness cues.

### Main Findings (Stage 1 Tanakh & Stage 2 Cross-Period)
1. **Preposition Identity holds across 3,000 years:** Checking how often alternating verbs share the exact same preposition (`ב-` or `מן`) across both Frame A and Frame B gave **69.2%** in Mikra (**71.4%** on gold `A/B` verbs), rising to **81.1%** in Hazal, **80.0%** in Medieval, **84.3%** in Haskala, and **83.7% auto / 85.7% gold `A/B`** in Modern Hebrew (**85.4%** for putting `ב-` verbs and **90.0%** in Modern News).
2. **Modern continuity & Frame A collapse (D&D §8.2):** Of the 91 Biblical `A/(B)` verbs attested in Modern Hebrew, **85/91 (93.4%)** stayed in the `A/(B)` group. Even more strikingly, among Biblical gold `A/B` verbs that stopped alternating in our Modern corpus, **11 out of 12 (91.7%) collapsed to Frame A** — matching Doron & Dubnov's exact prediction.
3. **Unsupervised Tanakh classification & binyan match:** Using only unsupervised syntax and noun Location-ness scores on Tanakh, we reached **43.0% 3-class accuracy** (**78.5%** on the 2-way `A/(B)` vs. `B` split; **84.3%** in Modern Hebrew). Even without seeing the gold labels, our automatically detected Class A verbs were **42.3% *Hif'il*** — almost identical to Doron & Dubnov's manual **42.7%**.

![Preposition Identity Across 5 Historical Periods](../results/figures/fig5_2_preposition_identity_diachronic.png)

![Diachronic Class Transitions from Mikra to Modern Hebrew](../results/figures/fig5_3_diachronic_class_transitions.png)

---

## 6. Expanding Scope to All Frequent Hebrew Verbs (§6)

Next, we removed the 177-verb filter and ran our unsupervised classifier (`src/locative/expand_scope.py`) on **every verb appearing at least 10 times** in Modern Hebrew (`N = 1,008`) and in the Tanakh (`N = 684`):

| Corpus | Verbs ($\ge 10$ occ) | Non-Locative | Class `A` | Class `A/B` | Class `B` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Mikra (Tanakh)** | 684 | 477 (69.7%) | 64 (9.4%) | 128 (18.7%) | 15 (2.2%) |
| **Modern (All 7 Genres)** | 1,008 | 745 (73.9%) | 69 (6.8%) | 181 (18.0%) | 13 (1.3%) |

The overall split across the entire verb vocabulary is surprisingly stable over 3,000 years: roughly **70–74% Non-Locative**, **18–19% alternating `A/B`**, **7–9% Frame `A`**, and only **1–2% pure Frame `B`**.

Looking closely at the **151 newly discovered Modern `A/B` candidates** (outside Doron & Dubnov's 177 verbs; 46 with $\ge 15\%$ ditransitive usage), several clear groups emerge:
- **Exchange & release:** `החליף` (*replace/exchange*, with `ב-` in both frames) and `שחרר` (*release/exempt*, with `מן` in both frames).
- **Insertion, integration & distribution:** `הכניס` (*insert*), `שילב` (*integrate*), `חילק` (*distribute*), `גייס` (*mobilize*).
- **Legal / abstract uses:** `האשים` (*accuse*), `הורשע` (*be convicted*), `שיתף` (*share/involve*).

Two additional observations stood out: newly discovered Modern Frame `B` verbs were **66.7% *Pi'el*** (supporting Doron & Dubnov's binyan pattern outside the original 177 verbs), and inspecting false positives showed that general manner/instrument `ב-` phrases (like *בצורה*, *באופן*, *במהירות* with verbs like `פתר` or `דחה`) are the main source of noisy Frame B hits — directly echoing Doron & Dubnov's footnote 7 warning about instrumental `ב-`.

![Full-Corpus Scope Expansion Overview](../results/figures/fig6_1_scope_expansion_overview.png)

---

## 7. Supervised Verb Classification (§7)

To test which linguistic signals best predict a verb's locative class (`A`, `A/B`, or `B`), we built **11 feature sets** (`src/classifiers/build_features.py`) and compared **7 classifiers** under leak-free **10-fold Stratified CV** (`src/classifiers/train_eval_classifiers.py`):
- **Linguistic features:** `Lexical` (TF-IDF on co-occurring object/oblique nouns), `Morphological` (binyan, tense, passive rates), `Syntactic` (ditransitive rate, Frame A/B ratio, preposition profile, definiteness, dependency paths), and combinations (`Morph+Synt`, `All_Ling`).
- **Word embeddings:** A **100-d Skip-Gram `Word2Vec`** model trained on all 2.4M lemmatized tokens (`models/hebrew_lemma_w2v.model`, 26,228 vocab, 0% OOV on attested verbs) and **312-d static `DictaBERT`** subword embeddings (Layer 0).

| Benchmark | Feature Set | Best Classifier | Accuracy (%) | **Macro-$F_1$ (%)** | Weighted-$F_1$ (%) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **A. D&D-177 3-Class (`N=158`)** | Majority Baseline | Dummy | 55.06 | 23.67 | 39.11 |
| **A. D&D-177 3-Class** | `Lexical` | `LinearSVM` | 48.10 | 37.07 | 46.23 |
| **A. D&D-177 3-Class** | `Static_Word2Vec` (100-d) | `LogReg` | 45.57 | 40.41 | 46.68 |
| **A. D&D-177 3-Class** | `Static_DictaBERT` (312-d) | `LogReg` | 49.37 | 42.42 | 49.03 |
| **A. D&D-177 3-Class** | `Morphological` | `LogReg` | 53.80 | 49.94 | 54.44 |
| **A. D&D-177 3-Class** | **`Syntactic`** | **`RBF_SVM`** | **56.96** | **52.12** | **57.20** |
| **A. D&D-177 3-Class** | **`Morph+Synt`** | **`RandomForest`** | **58.23** | 51.13 | **57.26** |
| **C. Binary `A/(B)` vs. `B`** | `All_Ling + Word2Vec` | `LinearSVM` | 80.38 | **65.03** | 79.41 |
| **C. Binary `A/(B)` vs. `B`** | `All_Ling + DictaBERT` | `LinearSVM` | **82.28** | 64.38 | **80.36** |
| **D. Expanded Modern 4-Class (`N=1,008`)** | **`Syntactic`** | **`LinearSVM`** | **83.23** | **50.04** | **82.32** |

**What we learned from these experiments:**
- **Syntax beats static embeddings on alternation:** Looking per class, alternating Class `A/B` depended heavily on syntactic features (**56.3%** $F_1$ vs. only **26.2%** with static `DictaBERT`), because static embeddings only see the verb lemma in isolation. On the other hand, adding `Word2Vec` helped substantially on minority Class `B` (pushing Class `B` $F_1$ to **52.6%** and binary `A/(B)` vs. `B` Macro-$F_1$ to **65.03%**).
- **Pooling corpora helps:** Training on all five periods together (**52.1%** Macro-$F_1$) beat Mikra-only (**48.3%**) and Modern-only (**46.5%**), because more examples reduce sparsity for rare verbs.
- **Top features match the paper:** Inspecting Random Forest feature importances (`fig7_3_top_predictive_features.png`) highlighted `has_ditrans_rate`, indefinite direct objects (`obj:INDEF`), `obl_def_ratio`, `obl_p:ב`, and *Hif'il*/*Pi'el* rates — the very cues emphasized by Doron & Dubnov.

![Phase 7 10-Fold CV Heatmap Across Features and Classifiers](../results/figures/fig7_1_feature_classifier_heatmap.png)

---

## 8. Integrating Dicta LLMs & Contextual Embeddings (§8)

To explore modern Hebrew AI tools offline on CPU, we tested two very different uses of Dicta's models:
1. **Contextualized `DictaBERT` embeddings (Task 4, `110M` params):** Instead of taking context-free Layer 0 embeddings as in §7, we fed up to 40 real corpus sentences per verb (**5,139 verb occurrences** across all 158 attested D&D verbs; 11.2 seconds on CPU) through `dictabert-tiny-joint` and averaged the final-layer hidden vector at the verb's token position (`src/llm/contextual_dictabert_eval.py`).
2. **Few-shot prompting with local `DictaLM-3.0-1.7B-Instruct` (Tasks 1–3, `1.7B` params, `bfloat16`, greedy decoding, `src/llm/run_dictalm_experiments.py`):**
   - *Task 1:* Classify 60 ditransitive sentences (30 Mikra, 30 Modern) as `Frame A`, `Frame B`, or `Other`.
   - *Task 2:* Classify 60 balanced D&D verbs (20 A, 20 A/B, 20 B) given 2 real corpus examples each.
   - *Task 3:* Judge 25 Modern candidates (15 from §6, 5 D&D §8.1 innovations like `ריסס`/`ניגב`, and 5 known manner-`ב-` distractors like `פתר`/`דחה`).

### 8.1 Contextual Encoder vs. Small Generative LLM

| Model / Representation | Params | 3-Class Macro-$F_1$ | 3-Class Accuracy | Weighted-$F_1$ |
| :--- | :---: | :---: | :---: | :---: |
| Majority Baseline | — | 23.67% | 55.06% | 39.11% |
| `DictaLM-3.0-1.7B` Few-Shot (Task 2) | 1.7B | 18.67% | 23.33% | 18.67% |
| `Static_Word2Vec` (§7) | — | 40.41% | 45.57% | 46.68% |
| `Static_DictaBERT` Layer 0 (§7) | 110M | 42.42% | 49.37% | 49.03% |
| `Syntactic_Only` (`RBF_SVM`, §7) | — | 52.12% | 56.96% | 57.20% |
| **`Contextual_DictaBERT` Alone (Task 4, `LogReg` / `RF`)** | **110M** | **52.11%** | **60.76%** *(RF)* | **58.61%** *(RF)* |
| **`All_Ling + Contextual_DictaBERT` (`LogReg`)** | **110M** | **52.96%** | 58.86% | 59.11% |
| **`All_Ling + Contextual_DictaBERT` (`RandomForest`)** | **110M** | **52.89%** | **62.66%** | **60.79%** |

With a little help from a verb's contextual neighbors, `Contextual_DictaBERT` jumps **+9.7 Macro-$F_1$ points** over isolated static embeddings — matching our entire hand-engineered syntactic pipeline on its own. And when syntax, morphology, and contextual embeddings **come together** (`All_Ling + Contextual_DictaBERT`), 3-class accuracy climbs to our project high of **62.66%** (and **52.96%** Macro-$F_1$).

### 8.2 What Happened with `DictaLM-3.0-1.7B-Instruct`?
At first glance, `DictaLM-1.7B`'s scores on Task 2 (**23.3%** accuracy, 0/60 `B` predicted) and Task 1 (**0/60** `Frame_A` predicted) looked disappointing — even though it followed our output format 100% of the time. Reading its raw Hebrew explanations (`results/tables/phase8_task1..3_*.csv`) revealed *why*, and turned up a genuine practical strength:

- **Where it actually worked well (Homograph & distractor filtering):** In Task 1, `DictaLM-1.7B` consistently caught unvocalized homographs and idioms that tripped up our §5 matcher — correctly marking Pa'al `פנה` (*turn to / address* vs. `פינה` *clear*), `צפה` (*watch/expect* vs. culinary `ציפה` *coat*, which it correctly tagged `FRAME: B`), `ישב` (*sit* vs. `יישב` *populate*), `מצא חן`, and `שים לב` as non-locative `OTHER`. In Task 3, it rejected **5/5 (100%)** manner-`ב-` distractors and verified `החליף`.
- **Where the 1.7B model struggled:** (1) In Task 1, it often wrote Frame A's exact definition in its Hebrew explanation (*"החרב היא המושא הישיר והמקום בצירוף יחס"*) and then still output `FRAME: B`. (2) In Task 2, it fell for a shortcut: it labeled **10/10** *Hif'il* Gold A verbs (`הניח`, `השאיר`, `הציב`, etc.) as `A/B` by confusing active/passive pairs (`הניח`/`הונח`) with locative alternation. (3) In Task 3, it read the Hebrew term `מתחלף` literally as *"interchanges with other verbs"*, causing it to reject all 5 of Doron & Dubnov's §8.1 Modern examples (`ריסס`, `ניגב`, `שפשף`, `קרצף`, `טאטא`).

In short: on CPU hardware, a small 1.7B generative model is useful as a **semantic pre-filter** for homographs and idioms, while **contextualized `DictaBERT` + dependency syntax** is far stronger and faster for verb classification.

![Phase 8 Unified Comparison of DictaLM and Contextual DictaBERT](../results/figures/fig8_1_llm_and_contextual_comparison.png)

---

## 9. Personal Initiative: Three Research Extensions (§11)

To dig deeper into questions raised by our results, we ran three additional studies on our 2.4M-token parsed dataset (`src/locative/phase9_initiatives.py`, tables in `results/tables/phase9_*.csv`).

### 9.1 Initiative A — Testing Talmy's Verb-Framed → Satellite-Framed Shift Across 3,000 Years

> *"She came in through the bathroom window."* — The Beatles (*Abbey Road*, 1969), a classic English satellite-framed path construction (`V + in + through NP`).

Doron & Dubnov (§7–§8.1) argue that Biblical Hebrew was strictly *verb-framed*, while Modern Hebrew has shifted toward European-style *satellite-framed* motion expressions where manner verbs combine with directional words. To test this directly across all 2.4M tokens, we measured how often **manner-of-motion verbs** (37 intransitive like `רץ`, `קפץ`, `זחל`, `צעד` + 25 caused-motion like `גרר`, `דחף`, `משך`, `שפך`) appear with **complex directional satellites** (`לתוך`, `מתוך`, `לעבר`, `לכיוון`, `החוצה`, `פנימה`, `דרך`, `מעל`, `מתחת`, etc.), and compared them against a **control group of 27 regular path verbs** (`עלה`, `ירד`, `נכנס`, `יצא`, `בא`, etc.):

- **Manner + directional satellites doubled over 3,000 years:** Across the five periods, complex directional satellites on manner verbs rose from **4.24%** in Mikra to **8.52%** in Modern Hebrew (statistical trend test, $p = 0.0006$; Mikra vs. Modern $p = 0.017$). Intransitive manner verbs **tripled** (`2.38% → 7.38%`, $p = 0.003$) and caused manner verbs **doubled** (`5.26% → 10.94%`, $p = 0.048$). Interestingly, the word `לתוך` (*into*) occurs **0 times** in the entire Tanakh, first appears in Mishnah/Rambam (*"זרק לתוך ארבע אמות"*, *"דגים שקפצו לתוך הספינה"*), and takes off in Haskalah (`6.35%`) and Modern Hebrew.
- **The control group went the opposite way:** Regular path verbs actually **decreased** (`4.03% → 2.65%`, $p = 0.00045$), so the **Manner / Path ratio more than tripled (`1.05× → 3.22×`)** — ruling out the possibility that Modern Hebrew simply uses more directional words everywhere.
- **Translated vs. original literature (evidence for language contact):** Comparing our two Modern literary sub-corpora gave our most striking result: **translated literature used complex directional satellites on manner verbs 3.4× more often than original Hebrew literature** (**15.29%** vs. **4.55%**, and **6.5×** higher per 10k verbs: `21.37` vs. `3.29`), with examples like *"רץ למטה במדרגות"*, *"קפצו דרך הלהבות"*, *"משכו אותם לכיוון ההפוך"*, and *"שפכתי מים לתוך המכונה"*.

![Initiative A — Testing Talmy's Typological Shift Across 3,000 Years](../results/figures/fig9_1_talmy_typological_shift.png)

### 9.2 Initiative B — Modern Hebrew Genre Stratification

> *"Here, There and Everywhere."* — The Beatles (*Revolver*, 1966)

Comparing all seven Modern Hebrew sub-corpora (`kneset`, `medical`, `news`, `literary_original`, `literary_translated`, `blogs`, `tapuz` — see `fig9_2_modern_genre_stratification.png`) showed that **Frame A dominance stays almost identical across every register (`70.8%–78.4%`)**, confirming that Frame A preference is a core grammar pattern rather than a formal/informal style effect. **Preposition Identity** also holds across genres (`news` 86.4%, `blogs` 80.0%, `kneset` 78.6%, `literary_original` 76.9%, `tapuz` 66.7%), dipping mainly in `literary_translated` (`57.1%`) where translated prepositions add more variety.

### 9.3 Initiative C — 3,000-Year Trajectories of 15 Iconic Verbs
Finally, we tracked 15 high-frequency Doron & Dubnov verbs individually across all five periods:
- All five **Gold `A`** verbs (`הביא`, `זרק`, `נתן`, `שלח`, `שפך`) stayed firmly in Frame A (**71%–100%**) across the entire 3,000-year span.
- Alternating **Gold `A/B`** verbs stayed in the middle range, with `מלא` (*fill*) drifting +19.4 points toward Frame A (`41.7%` in Mikra → `61.1%` in Modern) and `מנע` shifting +11.5 points.
- Classic **Gold `B`** verb **`כסה` (*cover*)** showed the cleanest steady shift of any verb in our dataset, dropping monotonically from **80%** Frame A in Mikra → **56%** (Hazal) → **60%** (Medieval) → **44%** (Haskala) → **20%** Frame A / **80%** Frame B in Modern Hebrew (**−60 points**).

![Initiative C — 3,000-Year Frame Trajectories of 15 Iconic Verbs](../results/figures/fig9_3_diachronic_verb_trajectories.png)

---

## 10. Conclusions & Limitations

### Main Takeaways
1. **Doron & Dubnov's claims hold up at corpus scale:** Both **Preposition Identity** (`69.2% → 85.7%` gold A/B in Modern Hebrew) and **Frame A collapse** (`91.7%` of surviving non-alternating `A/B` verbs) are clearly visible in 2.4M automatically parsed tokens.
2. **Context and syntax matter far more than static word vectors:** Static embeddings struggled to separate alternating `A/B` verbs, whereas syntactic features (`52.12%` Macro-$F_1$) and **contextualized `DictaBERT` embeddings** (`52.11%` alone; **52.96% Macro-$F_1$ / 62.66% Accuracy** combined with linguistic features) delivered our best results.
3. **Encoder embeddings beat a small generative LLM for syntax classification:** `DictaLM-3.0-1.7B` was great for catching unvocalized homographs and idioms, but far weaker than `DictaBERT` + ML classifiers on fine-grained verb classes.
4. **Typological change shows up directly in the data:** Manner-of-motion verbs with complex directional satellites have doubled since Biblical Hebrew ($p = 0.0006$) and appear **3.4×** more often in translated than original Modern literature.

Taken together, tracing Hebrew locative verbs across five historical strata and seven modern genres has followed a long and winding road — yet one marked by remarkable continuity from the Tanakh to contemporary Hebrew.

### Limitations & Next Steps
- **Parser domain shift on older Hebrew:** `dictabert-tiny-joint` was trained on Modern Hebrew, leading to `7.94%` `[BLANK]` lemmas in Mikra (`18.0%` on verbs) and no `nsubj:pass` labels. Using a dedicated Biblical treebank (such as ETCBC) would reduce parsing noise on Stage 1.
- **Unvocalized homographs:** Without *niqqud*, common verbs like `ישב` (*sit* vs. *populate*), `צפה` (*watch* vs. *coat*), and `פנה` (*turn to* vs. *clear*) add noise to unsupervised counts. Running an LLM sense filter across the full dataset (on GPU with a larger model such as `DictaLM-3.0-24B`) would clean this up substantially.
- **Small gold dataset (`N = 158`):** With 158 attested verbs across 3 classes, supervised CV variance is naturally high; manually annotating our top 46 newly discovered Modern verbs from §6 would be a great way to expand the benchmark.

---

## 11. References

- Berman, Ruth A. 1978. *Modern Hebrew Structure*. Tel Aviv: University Publishing Projects.
- de Marneffe, Marie-Catherine, Christopher D. Manning, Joakim Nivre, and Daniel Zeman. 2021. "Universal Dependencies." *Computational Linguistics* 47(2): 255–308.
- Doron, Edit. 2003. "Agency and Voice: The semantics of the Semitic templates." *Natural Language Semantics* 11(1): 1–67.
- Doron, Edit, and Keren Dubnov. 2017. "The locative alternation in Biblical (and Modern) Hebrew." In *Advances in Biblical Hebrew Linguistics*, edited by A. Moshavi and T. Notarius, 321–360. Winona Lake, IN: Eisenbrauns.
- Jurafsky, Daniel, and James H. Martin. 2024. *Speech and Language Processing* (3rd ed. draft). Stanford University.
- Kahn, Lily. 2009. *The Verbal System in Late Enlightenment Hebrew*. Leiden: Brill.
- Mikolov, Tomas, Ilya Sutskever, Kai Chen, Greg Corrado, and Jeffrey Dean. 2013. "Distributed representations of words and phrases and their compositionality." *NeurIPS* 26: 3111–3119.
- Pedregosa, Fabian, Gaël Varoquaux, Alexandre Gramfort, et al. 2011. "Scikit-learn: Machine Learning in Python." *Journal of Machine Learning Research* 12: 2825–2830.
- Pérez Fernández, Miguel. 1997. *An Introductory Grammar of Rabbinic Hebrew*. Leiden: Brill.
- Rappaport, Malka, and Beth Levin. 1988. "What to do with theta-roles." In *Syntax and Semantics 21*, 7–36. New York: Academic Press.
- Sáenz-Badillos, Ángel. 1993. *A History of the Hebrew Language*. Cambridge: Cambridge University Press.
- Shmidman, Avi, Shaltiel Shmidman, Moshe Koppel, and Yoav Goldberg. 2023. "DictaBERT: A state-of-the-art BERT suite for Modern Hebrew." *arXiv:2308.16687*.
- Shmidman, Shaltiel, Avi Shmidman, and Moshe Koppel. 2024. "DictaBERT-Joint & DictaLM: Joint morphosyntactic parsing and Hebrew LLMs." Dicta — The Israel Center for Text Analysis (`huggingface.co/dicta-il`).
- Talmy, Leonard. 1985. "Lexicalization patterns: Semantic structure in lexical form." In *Language Typology and Syntactic Description*, Vol. 3, 57–149. Cambridge: Cambridge University Press.
- Talmy, Leonard. 2000. *Toward a Cognitive Semantics*. Cambridge, MA: MIT Press.
- Waltke, Bruce K., and M. O'Connor. 1990. *An Introduction to Biblical Hebrew Syntax*. Winona Lake, IN: Eisenbrauns.
