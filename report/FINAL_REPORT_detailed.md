# Locative Alternation and Motion Verbs Across 3,000 Years of Hebrew: A Diachronic Corpus, Machine Learning, and Dicta LLM Study

> **Course:** Computational Linguistics Mini-Project — *On Motion / Locative Verbs in Hebrew* (*על פעלי התנועה בעברית*)
> **Primary Theoretical Reference:** Edit Doron & Keren Dubnov (2017), *"The locative alternation in Biblical (and Modern) Hebrew"*
> **Corpus Scale:** 108,204 parsed sentences · 2,404,191 tokens · 16 sub-corpora across 5 historical strata & 7 Modern Hebrew genres · 40,567 D&D locative verb occurrences
> **Models:** `dicta-il/dictabert-tiny-joint` (morphosyntactic parsing & contextualized embeddings) · `dicta-il/DictaLM-3.0-1.7B-Instruct` (local Hebrew LLM) · Corpus-trained 100-d Skip-Gram `Word2Vec` · 7 supervised ML classifiers
> **Companion Artifacts:** Full phase reports (`report/phase4..9_*.md`), 43 quantitative CSV tables (`results/tables/`), 20 high-DPI figures (`results/figures/`), and fully reproducible codebase (`src/`).

---

## Abstract

We present an end-to-end computational linguistic investigation of **Hebrew locative and motion verbs** spanning 3,000 years of written Hebrew — from Biblical Hebrew (Tanakh), through Rabbinic (*Hazal*), Medieval, and Enlightenment (*Haskalah*) Hebrew, to seven contemporary Modern Hebrew genres (Knesset, Medical, News, Original Literature, Translated Literature, Blogs, and Tapuz Forums). Grounded in Doron & Dubnov's (2017) landmark study of 177 Biblical Hebrew locative verbs, we construct a clean, normalized 6.65M-word corpus and parse a balanced stratified benchmark of **108,204 sentences (2,404,191 tokens)** using Dicta's joint morphosyntactic parser (`dicta-il/dictabert-tiny-joint`).

Our study delivers six core empirical results:
1. **Diachronic Morphosyntax (§4):** Hebrew exhibits a monotonic VSO→SVO flip (`35.4%` SV in Mikra → `73.3%` in Modern; `79.4%` in Blogs), a nearly 3× rise in hypotaxis/parataxis (`0.439 → 1.240`), a dramatic synthetic→analytic shift (possessive noun suffixes drop `18.2% → 5.3%` while `של` surges 90×), and peak length-normalized tree depth in Medieval philosophical prose (`1.486`).
2. **Empirical Confirmation of Doron & Dubnov (§5):** Across 40,567 verb occurrences, Hebrew's **Preposition Identity** (`ב-` for putting, `מן` for removal shared across Frame A and Frame B) strengthens from `69.2%` (`Mikra`) to **`83.7%` auto / `85.7%` gold A/B** in Modern Hebrew (`85.4%` putting `ב-` identity). Confirming D&D §8.2, **`91.7%` (11/12)** of surviving Biblical alternating verbs that lose alternation in Modern Hebrew collapse to Frame A, and **`93.4%` (85/91)** of `A/(B)` verbs remain in the `A/(B)` cluster.
3. **Full-Lexicon Scope Expansion (§6):** Classifying all verbs with $\ge 10$ occurrences in Modern (`N=1,008`) and Mikra (`N=684`) reveals a remarkably stable verb-space distribution (`~70–74%` Non-Locative, `7–9%` A, `18–19%` A/B, `1–2%` B), discovers **151 non-D&D Modern alternating candidates** (e.g., `החליף` w/ `ב-`, `שחרר` w/ `מן`, `הכניס`, `שילב`, `חילק`), and confirms *Pi'el* dominance (`66.7%`) among novel Frame B verbs.
4. **Supervised Verb Classification (§7):** Under leak-free 10-fold Stratified CV on D&D-177 (`N=158`), **engineered syntactic features (`RBF-SVM`)** achieve `52.12%` Macro-$F_1$ (`56.96%` Acc), outperforming static `DictaBERT` (`42.42%`) and `Word2Vec` (`40.41%`). Top features (`has_ditrans_rate`, `obj:INDEF`, `obl_def_ratio`, `obl_p:ב`) independently rediscover D&D's definiteness and Locatum-incorporation rules.
5. **Dicta LLM & Contextual Representations (§8):** Replacing static lookup tables with **contextualized `DictaBERT` hidden states** averaged over 5,139 real corpus occurrences produces a **+9.7-point Macro-$F_1$ surge (`42.42% → 52.11%`)**, and fusing linguistic features + contextual `DictaBERT` sets a **new all-time project record: `52.96%` Macro-$F_1$ (`LogReg`) and `62.66%` Accuracy / `60.79%` Weighted-$F_1$ (`RandomForest`)**. By contrast, local generative **`DictaLM-3.0-1.7B-Instruct`** excels at unvocalized homograph/idiom filtering (`קרה`, `צפה`, `ישב`, `שים לב`) and rejects 5/5 manner-`ב-` distractors, but fails fine-grained metalinguistic syntax classification (`23.3%` Acc / `18.7%` Macro-$F_1$) due to spurious morphological shortcuts (`10/10` *Hif'il* → `A/B`).
6. **Personal Initiative — Testing Talmy's Typological Shift (§11):** Complex directional satellites (`לתוך`, `לעבר`, `לכיוון`, `החוצה`, `דרך`) on Manner-of-Motion verbs double from `4.24%` (`Mikra`) to **`8.52%`** (`Modern`, trend $p=0.00061$; intransitive manner triples `2.38% → 7.38%`, $p=0.0030$), while Path-verb controls *decrease* (`4.03% → 2.65%`, $p=0.00045$), tripling the Manner/Path ratio (`1.05× → 3.22×`). Crucially, **`literary_translated` (`15.29%`) exceeds `literary_original` (`4.55%`) by 3.4× (6.5× in density)**, offering direct quantitative evidence for European language contact (D&D §8.1).

---

## 1. Introduction & Research Questions

The **locative alternation** — whereby a single ditransitive verb realizes its *Locatum* (moving substance/object) and *Location* (goal or source) in alternating direct-object vs. prepositional-object positions (e.g., *load hay onto the wagon* ↔ *load the wagon with hay*) — is one of the central testbeds of lexical semantics and argument-structure theory (Rappaport & Levin 1988; Clark & Clark 1979; Talmy 1985, 2000). In a seminal study of Biblical and Modern Hebrew, **Edit Doron & Keren Dubnov (2017)** demonstrated that Hebrew diverges dramatically from Indo-European languages through **Preposition Identity** (using the *same* stative preposition — `ב-` for putting, `מן` for removal — in both alternants), strong **binyan-to-class correlations**, and remarkable **diachronic continuity** from Biblical Hebrew (BH) into Modern Hebrew (MH).

While Doron & Dubnov's analysis rests on painstaking manual concordance work over 177 Biblical verbs, modern Hebrew NLP tools — specifically **Dicta's joint morphosyntactic dependency parser (`dictabert-tiny-joint`)** and **Hebrew LLMs (`DictaLM-3.0-1.7B-Instruct`)** — enable us to test, scale, and extend their claims computationally across **millions of tokens and three millennia**. This mini-project addresses seven core research questions mapped directly to Sections 1–11 of the project specification:

1. **RQ1 (§4):** How do sentence length, dependency tree depth, word order, morphology, and preposition distributions evolve across the five historical strata of Hebrew and six contemporary Modern Hebrew genres?
2. **RQ2 (§5):** To what extent can unsupervised morphosyntactic extraction replicate Doron & Dubnov's 177-verb Biblical classification, verify **Preposition Identity** across 3,000 years, and test their diachronic claims regarding Modern Hebrew continuity and Frame A collapse?
3. **RQ3 (§6):** When expanded from 177 curated verbs to the **entire verb lexicon** of Biblical and Modern Hebrew, what share of Hebrew verbs participate in locative frames, and what novel alternating verbs emerge in Modern Hebrew?
4. **RQ4 (§7):** Which linguistic representations (lexical, morphological, syntactic, static `Word2Vec`, static `DictaBERT`) and supervised classifiers best predict a verb's locative class (`A`, `A/B`, `B`) under leak-free 10-fold Stratified CV, and how strongly does classification depend on historical corpus?
5. **RQ5 (§8):** How do modern Dicta AI models — specifically **generative few-shot prompting (`DictaLM-3.0-1.7B-Instruct`)** versus **contextualized encoder representations (`DictaBERT` hidden states)** — compare against classical syntactic pipelines for frame disambiguation, verb classification, and candidate verification?
6. **RQ6 (§11):** Can we empirically verify **Talmy's Verb-Framed → Satellite-Framed typological shift** (D&D §7–§8.1) across 3,000 years — and isolate **European language contact** by contrasting translated vs. original Modern Hebrew literature?

---

## 2. Literature Review & Theoretical Background (§1)

*(Detailed companion reviews: [`literature_review_doron_dubnov.md`](literature_review_doron_dubnov.md) and [`literature_review_background.md`](literature_review_background.md).)*

### 2.1 Doron & Dubnov (2017): Locative Alternation in Biblical and Modern Hebrew

Doron & Dubnov (2017) investigate **177 ditransitive locative verbs** compiled from Even-Shoshan's concordance (1982), taking an external **Agent/Cause** argument and two internal arguments: **Locatum** (moving entity) and **Location** (Goal for *putting* verbs; Source for *removal* verbs):

- **Frame A (`Locatum` as direct object):** `Agent/Cause  V  Locatum  P+Location` — e.g., `מִלֵּא מַיִם בַּמֵּיכָל` (*filled water in the tank*), `הֵרִיק מַיִם מֵהַמֵּיכָל` (*emptied water from the tank*).
- **Frame B (`Location` as direct object):** `Agent/Cause  V  Location  P+Locatum` — e.g., `מִלֵּא אֶת הַמֵּיכָל בְּמַיִם` (*filled the tank with water*), `הֵרִיק אֶת הַמֵּיכָל מִמַּיִם` (*emptied the tank of water*).

Their central empirical discovery is **Locative Alternation Preposition Identity**: unlike English (`in/into` vs. `with`; `from` vs. `of`), Hebrew allows the **exact same preposition** — `ב-` (*b-*) for putting and `מן` (*min*) for removal — in both frames (showing in fn. 7 that Frame B `ב-` is *not* instrumental *with*). They divide the 177 BH verbs into three classes grounded in three distinct small-clause structures (Hoekstra 2004; Hale & Keyser 2002; Folli & Harley 2006) and strongly correlated with Semitic templates (*binyanim*; Doron 2003, 2008):

| Class | Syntactic Structure & Semantics | Causative (*Hif'il*) | Intensive (*Pi'el*) | Simple (*Pa'al*) | Total (BH) | Core Examples |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`A`** (Non-alt Frame A) | Directed motion of `Locatum`; `V` directly selects `Locatum`, blocking alternation. Optional *Cause* subject. | **38 (40.0%)** | 12 (12.6%) | 45 (47.4%) | **95** | `הֵפִיץ`, `הִנִּיחַ`, `גֵּרֵשׁ`, `הִגְלָה`, `שָׁפַךְ` |
| **`A/B`** (Alternating) | Directed action toward result state; `V` selects a small-clause PP headed by **symmetric stative** `ב-`/`מן`, so arguments reverse freely. Obligatory *Agent*. | 7 (15.6%) | 7 (15.6%) | **31 (68.9%)** | **45** | `מִלֵּא`, `שָׂם`, `הֵרִיק`, `מָנַע`, `הֵסִיר`, `רָחַץ` |
| **`B`** (Non-alt Frame B) | Mereological part-whole relation (acquiring/losing integral part) or **Locatum incorporation** into root; `V` directly selects `Location`. | 3 (8.1%) | **15 (40.5%)** | 19 (51.4%) | **37** | `צִפָּה`, `כִּסָּה`, `חִסֵּר`, `טִהֵר`, `סִקֵּל`, `קִדֵּשׁ` |

*(Digitization note: our curated lexicon [`doron_dubnov_177_verbs.csv`](../data/curated/doron_dubnov_177_verbs.csv) contains 178 rows because fn. 33 prints `אסר` under Simple A while Example 33 analyzes it as A/B — documented explicitly.)*

Typologically (§7–§8), Doron & Dubnov derive Preposition Identity from **Talmy's (1985, 2000) typology**: Biblical Hebrew is a **verb-framed language** (path lexicalized in the verb, leaving `ב-`/`מן` stative and symmetric). In **Modern Hebrew (§8)**, they make two testable diachronic claims: (1) under contact with satellite-framed European languages, Modern Hebrew innovates **manner-of-motion** verbs with directional path satellites and new alternating verbs (`ריסס`, `ניגב`, `שפשף`, `גרר`, `גלגל`); yet (2) Modern Hebrew preserves the core BH classification and Preposition Identity — and when surviving BH `A/B` verbs lose alternation in MH, they almost always **collapse to Frame A** (§8.2).

### 2.2 Five Historical Strata of Hebrew Morphology & Syntax

Hebrew offers a unique 3,000-year diachronic laboratory spanning five major linguistic strata (Sáenz-Badillos 1993; Khan 2013; Rabin 2000):

1. **Biblical Hebrew (*Mikra*, ~1200–200 BCE):** Predominantly **VSO** with narrative *wayyiqtol* chains, aspect-prominent verbal system, synthetic pronominal object/possessive suffixes, frequent paratactic coordination (`ו-`), and classic relativizer `אשר` (Gesenius et al. 1910; Waltke & O'Connor 1990; Joüon & Muraoka 2006; Holmstedt 2013).
2. **Rabbinic Hebrew (*Hazal*, ~1st–5th c. CE):** Loss of *wayyiqtol*; shift to tripartite tense system (past `qatal`, present/participle `benoni`, future `yiqtol`); emergence of analytic genitive **`של`** and proclitic subordinator **`ש-`**; rising SVO order in legal/casuistic prose (Segal 1927; Pérez Fernández 1997; Bar-Asher 2013; Breuer 2013).
3. **Medieval Hebrew (*Yemei HaBeinayim*, ~6th–18th c. CE):** Intense contact with Judeo-Arabic (Tibbonide translations, Maimonides' halakhic & philosophical prose), yielding deep hypotactic subordination, participial/nominalized clause complexes, and specialized technical prepositions (Goshen-Gottstein 2006; Sáenz-Badillos 1993).
4. **Enlightenment Hebrew (*Haskalah*, late 18th–19th c. CE):** Conscious stylistic **Biblical purism** (*melitzah*) reviving `אשר`, *wayyiqtol*, and elevated lexical registers, yet simultaneously shaped syntactically by Eastern/Central European contact (Yiddish, German, Russian) in modern fiction and journalism (Patterson 1988; Kahn 2009, 2013).
5. **Modern Hebrew (*Ivrit Chadasha*, late 19th c.–present):** Established **SVO** canonical order, fully analytic genitives (`של`), productive `ב-`/`מן` locative constructions, strong genre stratification across formal/literary/informal web registers, and growing European-influenced satellite-framed motion constructions (Berman 1978, 1997; Glinert 1989; Coffin & Bolozky 2005).

### 2.3 Supervised Classification & Evaluation Methodology

To classify verbs into imbalanced locative categories (`55.1%` A, `24.7%` A/B, `20.2%` B among the 158 attested D&D verbs) without overfitting or data leakage, we follow best practices from statistical learning (Hastie et al. 2009; Bishop 2006; Kohavi 1995; Sokolova & Lapalme 2009; Powers 2011; Jurafsky & Martin 2024):
- **Models evaluated:** Logistic Regression (`LogReg`), Linear & RBF Support Vector Machines (`LinearSVM`, `RBF_SVM`), Random Forest (`RF`), Histogram Gradient Boosting (`HistGradBoost`), Multi-Layer Perceptron (`MLP`), and `ComplementNB` / `Dummy` baselines.
- **Validation protocol:** **10-fold Stratified Cross-Validation**, with all scalers, TF-IDF vectorizers, and PCA/SVD reducers fitted **strictly inside each training fold** inside a `scikit-learn` `Pipeline`.
- **Primary metric:** Because majority-class Accuracy alone yields `55.1%` without learning, **Macro-$F_1$** (unweighted harmonic mean across classes) serves as our primary metric alongside **Weighted-$F_1$**, **Accuracy**, and per-class $F_1$.

---

## 3. Corpora Acquisition, Preprocessing & DictaBERT Parsing Pipeline (§2 & §3)

### 3.1 Corpus Audit & Normalization (§2)
The raw archive (`corpora.rar`, 478 MB, **404,294 files**, ~186.5M words) was audited via [`src/corpora/audit_raw.py`](../src/corpora/audit_raw.py), uncovering four critical engineering pitfalls resolved deterministically in [`src/corpora/preprocess.py`](../src/corpora/preprocess.py):
1. **Encoding split:** All historical strata (`Mikra`, `Hazal`, `Medieval`, `Haskala`) are `utf-8-sig`, whereas **all 6 Modern Hebrew genres are Windows-1255 (`cp1255`)**.
2. **Non-text pollution:** Excluded 99 `.log` files bundled inside `Modern/news`, and deduplicated repeated cross-file forum header banners in `Modern/tapuz`.
3. **Diachronic purity:** Excluded late bundled commentaries inside `Hazal/Midrash` and `Medieval/Thought` so each historical stratum reflects its authentic era.
4. **Clean Parquet Staging:** Normalized into **16 Parquet shards** (`data/processed/`, 323,977 sentences / 6.65M words) preserving 100% of Tanakh (23,204 verses), Mishnah, Tosefta, and Rambam alongside deterministic (`seed=42`) stratified samples of larger sub-corpora.

### 3.2 Balanced Stratified Parsing with DictaBERT (§3)
Using local offline `dicta-il/dictabert-tiny-joint` (Shmidman et al. 2023, 2024; `do_ner=True`), we parsed a **Balanced Stratified Benchmark** across all **16 shards** via [`src/parsing/run_dicta_parser.py`](../src/parsing/run_dicta_parser.py) (where `[BLANK]` denotes DictaBERT's literal placeholder token whenever its lemmatizer cannot resolve an out-of-vocabulary or archaic lemma):

| Period | Sub-corpora Included | Parsed Sentences | Parsed Tokens | Mean Len (tok) | `[BLANK]` Lemma (%) | Single-Root MST (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Mikra** | Full Tanakh (100%) | 23,204 | 430,224 | 18.5 | **7.94%** | 99.98% |
| **Hazal** | Mishnah, Tosefta, Midrash Tannaitic & Aggadah (5k each) | 20,000 | 495,043 | 24.8 | 5.06% | 99.98% |
| **Medieval** | Rambam, Musar, Thought (5k each) | 15,000 | 412,920 | 27.5 | 5.13% | 99.98% |
| **Haskala** | 19th-c. Enlightenment Prose & Fiction | 20,000 | 526,930 | 26.3 | 5.45% | 99.99% |
| **Modern** | News, Knesset, Medical, Blogs, Tapuz (5k each) + Lit. Orig. & Trans. (2.5k each) | 30,000 | 539,074 | 18.0 | **2.53%** | 99.99% |
| **Total** | **16 Balanced Shards (35.34 MB ZSTD Parquet)** | **108,204** | **2,404,191** | **22.2** | **5.09%** | **99.982%** |

**Critical Engineering Optimization & Parser Domain-Shift Findings:**
- Profiling revealed a severe CPU memory/runtime bottleneck inside `BertForJointParsing.py` (`torch.argsort(logits, descending=True)[..., :topk]` over 128k vocabulary allocating >8 GB RAM on long Rabbinic sentences). Replacing it locally with mathematically identical `torch.topk(logits, k=topk).indices` plus dynamic word-budget batching (`max_words_per_batch=512`) achieved a **>1,000× speedup** (30 min → 1.75s per 32 long sentences).
- **Schema & Domain-Shift Insights:** (1) Prepositions surface both as standalone `ADP`/`case` tokens (`מן הבור`) and as clitic prefixes (`seg=('ב','מים')`, `prefixes=['ADP']`); (2) DictaBERT never emits `nsubj:pass` or `iobj` (`0.0%` across all 2.4M tokens), requiring passive-subject recovery via verbal morphology in §5–§6; (3) the **`[BLANK]` lemma rate drops monotonically from `7.94%` in Mikra (`18.0%` on `VERB` tokens) down to `2.53%` in Modern (`1.41%` in Knesset)** — directly quantifying modern-to-classical parser domain shift.

---

## 4. Diachronic & Genre Corpus Statistics (§4)

*(Full breakdown: [`phase4_corpus_statistics.md`](phase4_corpus_statistics.md), 9 CSVs `phase4_*.csv`, 7 figures `fig4_1..7`.)*

| Metric | Mikra | Hazal | Medieval | Haskala | Modern | Diachronic Linguistic Interpretation |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Mean Sentence Length (tok)** | 18.5 | 24.8 | **27.5** | 26.3 | 18.0 | Medieval philosophical periods are longest; Mikra verses & Modern web/news are shortest |
| **Raw Dependency Tree Depth** | 5.09 | 6.26 | **7.00** | 6.45 | 5.29 | Strongly length-dependent; requires $\log_2(L)$ normalization |
| **Normalized Depth ($\text{Depth}/\log_2 L$)** | **1.357** | 1.430 | **1.486** | 1.410 | 1.433 | **True structural complexity:** Mikra is genuinely shallowest (paratactic); Medieval deepest |
| **Mean Dependency Distance (MDD)** | **2.79** | 3.74 | **4.67** | 3.99 | 3.60 | Mirrors syntactic embedding depth (Tibbonide hypotaxis peaks in Medieval) |
| **SV Word Order (`SV%`)** | **35.4%** | 49.6% | 43.5% | 51.2% | **73.3%** | Classic **VSO → SVO** typological flip (`Blogs` hits **`79.4%`** SV!) |
| **Hypotaxis / Parataxis Ratio** | **0.439** | 0.961 | 1.158 | 0.875 | **1.240** | Nearly **3× rise** in subordinate vs. coordinate clauses (`Mikra` → `Modern`) |
| **Noun Possessive Suffixes (%)** | **18.2%** | 12.1% | 12.4% | 13.7% | **5.3%** | Classic **Synthetic → Analytic** nominal morphology shift |
| **Analytic Genitive `של` (/10k tok)** | **2.5** | 109.7 | 122.4 | 54.0 | **223.1** | **90× explosion** from Mikra to Modern (dips in Haskalah purism!) |
| **Relativizer `ש-` vs. `אשר` (/10k)** | 26.5 / 127 | **516 / 8** | 369 / 33 | 120 / **177** | **317 / 32** | **`ש-` surges 20× in Hazal**; Haskalah revives Biblical `אשר` (`177/10k`) |
| **Top Preposition `ב-` (/10k tok)** | 664.2 | 561.5 | 557.2 | 583.7 | 479.0 | `ב-` is the #1 preposition in **all 5 strata**, underwriting locative grammar |

![Sentence Length and Tree Depth Across 5 Periods](../results/figures/fig4_1_sent_length_and_tree_depth.png)

![Syntactic Diachrony: VSO to SVO and Hypotaxis](../results/figures/fig4_4_syntactic_diachrony.png)

Two additional §4 findings directly anchor later phases:
- **Lexical Overlap Confirms Haskalah Purism:** Top-1,000 lemma Jaccard overlap between **`Mikra–Haskala` (`0.406`) exceeds `Mikra–Hazal` (`0.363`)** despite a 2,000-year gap — quantitatively proving Maskilic *melitzah* revivalism.
- **Zipfian Power-Law Scaling:** All 5 strata obey Zipf's law closely ($R^2 > 0.98$), while Modern Hebrew genres span sharp stylistic poles (`Knesset` / `Medical` formal analytic syntax vs. `Tapuz` / `Blogs` short SVO clauses with high `[BLANK]` OOV slang).

---

## 5. Empirical Evaluation of Doron & Dubnov's Central Claims (§5)

*(Full breakdown: [`phase5_doron_dubnov_evaluation.md`](phase5_doron_dubnov_evaluation.md), 8 CSVs `phase5_*.csv`, 4 figures `fig5_1..4`.)*

### 5.1 Verb Matching & Unsupervised Frame A/B Extraction
Using a 3-tier morphological matcher (`src/locative/verb_matcher.py`) covering both BH defective and MH plene lemmas plus unvocalized surface stems, we extracted **40,567 occurrences** of Doron & Dubnov's 177 verbs across all 5 periods (**158/177 verbs attested**, 9,670 full ditransitives). Because Frame A (`V Locatum P+Location`) and Frame B (`V Location P+Locatum`) share identical surface dependency trees (`VERB → obj + obl[case]`), we built an **unsupervised distributional semantic disambiguator** (`src/locative/extract_frames.py`):
- Learned **unsupervised Location-ness priors for 10,856 Hebrew nouns** (`data/curated/phase5_noun_loc_priors.csv`) directly from their corpus-wide ratio of appearing inside spatial PPs (`ב-`/`על`/`אל`/`תחת`) vs. direct objects.
- Combined noun Location-ness contrast ($\Delta_{\text{Loc}} = L(\text{obl}) - L(\text{obj})$) with NER tags (`LOC`/`FAC`/`GPE` vs. `PER`/`ORG`), definiteness asymmetry, and directional preposition cues — strictly **verb-class-agnostic** (never peeking at D&D gold labels!).

### 5.2 Stage 1 (Biblical Hebrew Replication) & Stage 2 (3,000-Year Continuity)

1. **Preposition Identity Strongly Confirmed Across All 5 Periods (`fig5_2`):**
   - Measuring the percentage of alternating ditransitive verbs sharing the **exact same preposition (`ב-` or `מן`) across both Frame A and Frame B**:
     - **`Mikra`: `69.2%` auto (`71.4%` gold A/B)** → **`Hazal`: `81.1%`** → **`Medieval`: `80.0%`** → **`Haskala`: `84.3%`** → **`Modern`: `83.7%` auto (`85.7%` gold A/B; `85.4%` for putting `ב-` verbs; `90.0%` in Modern News!)**.
   - This provides the first large-scale quantitative verification of Doron & Dubnov's centerpiece claim across 3,000 years of Hebrew.

2. **Diachronic Continuity & Frame A Collapse Confirmed (D&D §8.2, `fig5_3`):**
   - Among surviving Biblical gold `A/(B)` verbs (`N=91` attested in Modern Hebrew), **`85/91` (`93.4%`) remain inside the `A/(B)` cluster**.
   - Crucially, among surviving Biblical gold `A/B` verbs that **lose alternation** in Modern Hebrew, **`11/12` (`91.7%`) collapse specifically to Frame A** (not Frame B) — directly validating D&D §8.2's exact diachronic prediction!

3. **Unsupervised Tanakh Classification & Binyan Replication (`fig5_1`):**
   - Purely unsupervised syntax + distributional noun priors achieve **`43.0%` 3-class accuracy (`44.0%` Weighted-$F_1$)** on Tanakh and **`78.5%` 2-cluster (`A/(B)` vs. `B`) accuracy** (`84.3%` in Modern Hebrew).
   - Independently, our unsupervised Auto Class `A` reproduces Doron & Dubnov's morphological signature almost to the decimal: **Auto Class A is `42.3%` *Hif'il*** (vs. D&D Gold **`42.7%`**)!

![Preposition Identity Across 5 Periods](../results/figures/fig5_2_preposition_identity_diachronic.png)

![Diachronic Class Transitions Mikra to Modern](../results/figures/fig5_3_diachronic_class_transitions.png)

---

## 6. Expanding Scope to the Entire Hebrew Verb Lexicon (§6)

*(Full breakdown: [`phase6_scope_expansion.md`](phase6_scope_expansion.md), 4 CSVs `phase6_*.csv`, 2 figures `fig6_1..2`.)*

Extending our unsupervised frame extractor beyond the 177 curated verbs to **every Hebrew verb with $\ge 10$ corpus occurrences** (`src/locative/expand_scope.py`) yields complete lexicons for **`Modern` ($N = 1,008$ verbs)** and **`Mikra` ($N = 684$ verbs)**:

| Corpus | Eligible Verbs ($\ge 10$) | Non-Locative (%) | Class `A` (%) | Class `A/B` (%) | Class `B` (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Mikra (Full Tanakh)** | 684 | 477 (**69.7%**) | 64 (**9.4%**) | 128 (**18.7%**) | 15 (**2.2%**) |
| **Modern (All 7 Genres)** | 1,008 | 745 (**73.9%**) | 69 (**6.8%**) | 181 (**18.0%**) | 13 (**1.3%**) |

### Linguistic Characterization of Newly Discovered Modern Verbs
1. **Structural Stability Across Millennia:** The macro-distribution of the entire Hebrew verb space (`~70–74%` Non-Locative, `~18–19%` A/B, `~7–9%` A, `~1–2%` B) is extraordinarily stable across 3,000 years.
2. **151 Non-D&D Modern Alternating Candidates (46 High-Density $\ge 15\%$ Ditransitive):** Cluster into five cohesive semantic families:
   - *Symmetric exchange / replacement:* **`החליף`** (*replace/exchange* with `ב-` in both frames: `החליף את X ב-Y`).
   - *Institutional removal / release:* **`שחרר`** (*release/exempt* with **`מן` in both frames**: `שחרר אסירים מהכלא` ↔ `שחרר את האדם מחובה`).
   - *Insertion & integration:* **`הכניס`** (*insert*), **`שילב`** (*integrate/combine*), **`חיבר`** (*connect*).
   - *Distribution & mobilization:* **`חילק`** (*divide/distribute*), **`גייס`** (*mobilize/raise*).
   - *Legal / epistemic attribution:* **`האשים`** (*accuse*), **`הורשע`** (*be convicted*), **`שיתף`** (*involve/share*).
3. **Morphological Generalization Holds Outside D&D-177:** Newly discovered Modern Frame `B` verbs are **`66.7%` *Pi'el***, independently extending D&D's binyan correlation to the open Modern lexicon.
4. **Manner-of-Motion & Polysemous `ב-` Distractors:** D&D §8.1 manner verbs (`משך` + `לתוך`, `גרר` + `אל`, `גלגל` + `על`) surface as directional Frame `A` verbs, while error inspection identifies **polysemous manner/instrument `ב-` adjuncts** (`בצורה`, `באופן`, `במהירות` with `פתר`, `דחה`, `עיצב`) as the primary source of false Frame `B` noise — empirically reinforcing D&D fn. 7.

![Scope Expansion Overview](../results/figures/fig6_1_scope_expansion_overview.png)

![Newly Discovered Alternating Verbs Profile](../results/figures/fig6_2_new_alternating_verbs_profile.png)

---

## 7. Supervised Verb Classification Experiments (§7)

*(Full breakdown: [`phase7_verb_classifiers.md`](phase7_verb_classifiers.md), 6 CSVs `phase7_*.csv`, 3 figures `fig7_1..3`.)*

### 7.1 Feature Representations & Experimental Protocol
We constructed **11 leak-free feature sets** (`src/classifiers/build_features.py`) and evaluated **7 supervised classifiers** under **10-fold Stratified CV** (`src/classifiers/train_eval_classifiers.py`) across 4 benchmarks:
- **Linguistic Feature Families:** `Lexical` (TF-IDF on co-occurring `obj`/`obl` lemmas), `Morphological` (binyan distribution, tense/voice/passive ratios, affixation), `Syntactic` (ditransitive rate, Frame A/B ratios, preposition profile `ב-`/`מן`/`על`/`אל`, definiteness asymmetry `obj:INDEF` / `obl_def_ratio`, dependency path n-grams), and combinations (`Morph+Synt`, `All_Ling`).
- **Distributional Embeddings:** Corpus-trained **100-d Skip-Gram `Word2Vec`** (`models/hebrew_lemma_w2v.model`, trained on all 2.4M lemmatized tokens, 26,228 vocab, 0% OOV on attested verbs) and **312-d static `DictaBERT`** subword embeddings (Layer 0).

### 7.2 Main Results (Benchmarks A–D)

| Benchmark | Feature Set | Best Classifier | Accuracy (%) | **Macro-$F_1$ (%)** | Weighted-$F_1$ (%) | Key Insight |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **A. D&D-177 3-Class (`N=158`)** | Majority Baseline | Dummy | 55.06 | 23.67 | 39.11 | Imbalance floor |
| **A. D&D-177 3-Class** | `Lexical` | `LinearSVM` | 48.10 | 37.07 | 46.23 | High-dim sparsity on small $N$ |
| **A. D&D-177 3-Class** | `Static_Word2Vec` (100-d) | `LogReg` | 45.57 | 40.41 | 46.68 | Context-blind; weak on `A/B` |
| **A. D&D-177 3-Class** | `Static_DictaBERT` (312-d) | `LogReg` | 49.37 | 42.42 | 49.03 | Beats W2V slightly; still blind to `A/B` |
| **A. D&D-177 3-Class** | `Morphological` | `LogReg` | 53.80 | 49.94 | 54.44 | **Strongest single compact signal** (binyanim!) |
| **A. D&D-177 3-Class** | **`Syntactic`** | **`RBF_SVM`** | **56.96** | **52.12** | **57.20** | **Best Phase 7 Macro-$F_1$** (+28.4 pts over baseline) |
| **A. D&D-177 3-Class** | **`Morph+Synt`** | **`RandomForest`** | **58.23** | 51.13 | **57.26** | Best Phase 7 Accuracy & Weighted-$F_1$ |
| **C. Binary `A/(B)` vs. `B`** | `All_Ling + Word2Vec` | `LinearSVM` | 80.38 | **65.03** | 79.41 | Embeddings strongly boost Class `B`! |
| **C. Binary `A/(B)` vs. `B`** | `All_Ling + DictaBERT` | `LinearSVM` | **82.28** | 64.38 | **80.36** | Best binary accuracy (Phase 7) |
| **D. Expanded Modern 4-Class (`N=1,008`)** | **`Syntactic`** | **`LinearSVM`** | **83.23** | **50.04** | **82.32** | Scales cleanly to full Modern verb space |

### 7.3 Class-Specificity, Corpus Dependence & Feature Importance
- **Why Syntax Beats Static Embeddings (`fig7_1`):** Per-class breakdown proves that alternating Class **`A/B` critically requires syntactic features** (`56.3%` $F_1$ with `Syntactic` vs. only `26.2%` with `Static_DictaBERT`), whereas mereological Class **`B`** benefits strongly from distributional semantics (`52.6%` $F_1$ with `All_Ling + Word2Vec`).
- **Corpus Dependence (`fig7_2`, Benchmark B):** Pooling **All 5 Periods (`52.1%` Macro-$F_1$)** decisively beats **Mikra-only (`48.3%`)** and **Modern-only (`46.5%`)**, confirming diachronic data pooling mitigates lexical sparsity; `Morphological` features are the most corpus-invariant across millennia.
- **Data-Driven Rediscovery of Linguistic Theory (`fig7_3`):** Top-ranked Random Forest / `LogReg` features — **`has_ditrans_rate`**, **`obj:INDEF`** (indefinite direct objects), **`obl_def_ratio`**, **`obl_p:ב`**, and *Hif'il*/*Pi'el* template ratios — independently rediscover Doron & Dubnov's definiteness asymmetry and Locatum-incorporation diagnostics.

![Phase 7 Feature x Classifier Heatmap](../results/figures/fig7_1_feature_classifier_heatmap.png)

![Phase 7 Top Predictive Features](../results/figures/fig7_3_top_predictive_features.png)

---

## 8. Integrating Dicta LLMs & Contextualized Representations (§8)

*(Full breakdown: [`phase8_llm_integration.md`](phase8_llm_integration.md), 5 CSVs `phase8_*.csv`, `fig8_1`.)*

We evaluated two complementary paradigms within Dicta's Hebrew AI ecosystem — **100% locally and reproducibly on CPU**:
1. **Task 4 — Contextualized `DictaBERT` Encoder Representations (`110M` params):** Extracted last-layer (`H=312`) token hidden states at the exact verb span across **5,139 real corpus occurrences** (up to 40 sentences per verb for all 158 attested D&D verbs; 11.2s on CPU) and evaluated under the exact Phase 7 10-fold Stratified CV protocol (`src/llm/contextual_dictabert_eval.py`).
2. **Tasks 1–3 — Generative Few-Shot Prompting with Official Local `DictaLM-3.0-1.7B-Instruct` (`1.7B` params, `bfloat16`, deterministic greedy decoding, `src/llm/run_dictalm_experiments.py`):**
   - **Task 1:** Frame A vs. Frame B disambiguation on **60 stratified ditransitive sentences** (30 Mikra + 30 Modern).
   - **Task 2:** 3-class few-shot verb classification on **60 balanced D&D verbs** (20 A, 20 A/B, 20 B) with real corpus examples (exemplars excluded to prevent leakage).
   - **Task 3:** Minimal-pair probing on **25 Modern candidates** (15 Phase 6 discoveries + 5 D&D §8.1 innovations + 5 manner-`ב-` distractors).

### 8.1 Sharp Architectural Contrast: Contextual Encoder vs. Compact Generative LLM

| Paradigm / Model | Params | 3-Class Macro-$F_1$ | 3-Class Accuracy | Weighted-$F_1$ | Key Empirical Takeaway |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Majority Baseline | — | 23.67% | 55.06% | 39.11% | Imbalance floor |
| **`DictaLM-3.0-1.7B` Few-Shot (Task 2)** | 1.7B | **18.67%** | **23.33%** | 18.67% | Fails metalinguistic syntax; 0/60 `B` predicted |
| `Static_Word2Vec` (Phase 7) | — | 40.41% | 45.57% | 46.68% | Context-blind |
| `Static_DictaBERT` Layer 0 (Phase 7) | 110M | 42.42% | 49.37% | 49.03% | Context-blind |
| `Syntactic_Only` (`RBF_SVM`, Phase 7) | — | 52.12% | 56.96% | 57.20% | Best engineered-only baseline |
| **`Contextual_DictaBERT` Alone (Task 4, `LogReg` / `RF`)** | **110M** | **52.11%** | **60.76%** *(RF)* | **58.61%** *(RF)* | **+9.7 pts Macro-$F_1$ over static DictaBERT!** |
| **`All_Ling + Contextual_DictaBERT` (`LogReg`)** | **110M** | **52.96%** | 58.86% | 59.11% | **New all-time project high Macro-$F_1$!** |
| **`All_Ling + Contextual_DictaBERT` (`RandomForest`)** | **110M** | **52.89%** | **62.66%** | **60.79%** | **New all-time project high Acc & Weighted-$F_1$!** |

With a little help from a verb's contextual neighbors, `Contextual_DictaBERT` jumps **+9.7 Macro-$F_1$ points** over isolated static lookup tables — and when syntax, morphology, and contextual embeddings **come together** (`All_Ling + Contextual_DictaBERT`), 3-class accuracy climbs to a project high of **`62.66%`**.

### 8.2 Diagnostic Analysis of `DictaLM-3.0-1.7B-Instruct` (Strengths vs. Failure Modes)
Despite **100% prompt-format compliance**, auditing all 145 Hebrew responses reveals **where compact generative LLMs help vs. fail**:
- **Genuine Practical Strength — Semantic Homograph & Adjunct Filtering:**
  - In **Task 1**, `DictaLM-1.7B` reliably caught **unvocalized Hebrew homographs and idioms** that fooled our Phase 5 lemma matcher — rejecting Pa'al `קרה` (*happen*) vs. `קירה` (*roof*), `צפה` (*watch/expect*) vs. culinary `ציפה` (*coat*, which it correctly tagged `FRAME: B`!), `ישב` (*sit*) vs. `יישב` (*populate*), `פנה` (*address*) vs. `פינה` (*clear*), and idioms `מצא חן`, `שים לב`, `מרחתם את העניין`.
  - In **Task 3**, it rejected **5/5 (`100%`)** manner-`ב-` distractors (`דחה`, `פתר`, `עיצב`, `ניצח`, `השלים`) and verified **`החליף`** (`TRUE_LOCATIVE_ALT`).
- **Four Concrete Metalinguistic Failure Modes:**
  1. *Symbol-to-definition inversion (Task 1):* Emitted `Frame_A` **0/60 times**, labeling textbook Frame A sentences (`ויחביאם חמשים איש במערה`, `ויחגר דוד את חרבו מעל למדיו`) as `FRAME: B` even while writing Frame A's exact definition in its Hebrew rationale.
  2. *Spurious morphological shortcut (Task 2):* Mapped **10/10 (`100%`)** Causative *Hif'il* Gold `A` verbs (`הניח`, `השאיר`, `הציב`, `העמיד`, etc.) to `A/B` — the **exact inverse of Doron & Dubnov's theory** — by conflating active/passive voice alternation (`הניח`/`הונח`) and `את`-definiteness with locative alternation.
  3. *Literal misreading of technical terminology (Task 3):* Misread Hebrew `מתחלף` as "interchanges *with other verbs*" (*"אינו מתחלף עם פעלים אחרים"*), rejecting **5/5** D&D §8.1 Modern innovations (`ריסס`, `ניגב`, `שפשף`, `קרצף`, `טאטא`).
  4. *Minority-class collapse:* Emitted `Class B` 0/60 times in Task 2 and `Frame_A` 0/60 times in Task 1.

**Takeaway:** For Hebrew computational linguistics on modest hardware, **contextualized encoder states (`DictaBERT`) + UD syntax decisively beat a 15× larger generative LLM** (`52.96%` vs. `18.67%` Macro-$F_1$), while compact `DictaLM` is best deployed upstream as a **word-sense/homograph pre-filter**.

![Phase 8 Unified LLM and Contextual DictaBERT Comparison](../results/figures/fig8_1_llm_and_contextual_comparison.png)

---

## 9. Personal Initiative: Three Research Extensions (§11)

*(Full breakdown: [`phase9_personal_initiative.md`](phase9_personal_initiative.md), 6 CSVs `phase9_*.csv`, 3 figures `fig9_1..3`.)*

### 9.1 Initiative A — Empirical Proof of Talmy's Verb-Framed → Satellite-Framed Shift Across 3,000 Years

> *"She came in through the bathroom window."* — The Beatles (*Abbey Road*, 1969), a textbook English satellite-framed stacked-path construction (`V + in + through NP`).

Scanning all **2.4M parsed tokens** (`src/locative/phase9_initiatives.py`), we compared **Manner-of-Motion verbs** (37 intransitive + 25 caused-motion lemmas) against **27 Path-of-Motion control verbs** for co-occurrence with **complex directional path satellites** (`לתוך`, `מתוך`, `לעבר`, `לכיוון`, `מחוץ`, `מתחת`, `מעל`, `דרך`, `החוצה`, `פנימה`, `למעלה`, `למטה`, etc.):

- **Highly Significant 3,000-Year Rise in Manner + Complex Satellites:** Doubles from **`4.24%` (`Mikra`) → `8.52%` (`Modern`)** (Cochran–Armitage 5-period trend **$z = +3.43, p = 0.00061$**; direct Mikra→Modern $p = 0.0174$). Intransitive manner verbs **triple** (`2.38% → 7.38%`, $p = 0.0030$), and caused manner verbs **double** (`5.26% → 10.94%`, $p = 0.0483$). Note that `לתוך` (*into*) occurs **0 times** in the entire Tanakh, first appearing in Mishnah/Rambam halakhic physics (*"זרק לתוך ארבע אמות"*, *"דגים שקפצו לתוך הספינה"*) before surging in Haskalah (`6.35%`) and Modern Hebrew (`8.52%`).
- **Opposite-Direction Control:** `Path_Control` verbs *decrease* from `4.03%` (`Mikra`) to `2.65%` (`Modern`, $p = 0.00045$), causing the **Manner / Path satellite ratio to triple (`1.05× → 3.22×`)** — ruling out generic prepositional inflation.
- **European Contact Smoking Gun (`literary_translated` vs. `literary_original`):** Translated Modern literature shows **`15.29%`** complex directional satellites on manner verbs (**`21.37`/10k verbs**) vs. **`4.55%`** (**`3.29`/10k verbs**) in original Hebrew literature — a **3.4× higher rate and 6.5× higher density**, directly instantiating European-influenced calques (*"רץ למטה במדרגות"*, *"קפצו דרך הלהבות"*, *"משכו אותם לכיוון ההפוך"*, *"שפכתי מים לתוך המכונה"*).

![Initiative A — Talmy Typological Shift](../results/figures/fig9_1_talmy_typological_shift.png)

### 9.2 Initiative B — Modern Hebrew Register & Genre Stratification

> *"Here, There and Everywhere."* — The Beatles (*Revolver*, 1966)

Mapping all **7 Modern Hebrew sub-corpora** along a Formal (`kneset`, `medical`, `news`) → Literary (`original`, `translated`) → Informal Web (`blogs`, `tapuz`) axis shows that **Frame A dominance is register-invariant (`70.8%–78.4%`)**, confirming D&D §8.2 as a core grammatical constraint. **Preposition Identity** holds across registers (`news` `86.4%`, `blogs` `80.0%`, `kneset` `78.6%`, `literary_original` `76.9%`, `tapuz` `66.7%`), dipping in `literary_translated` (`57.1%`) as translated prepositions diversify oblique marking.

![Initiative B — Modern Genre Stratification](../results/figures/fig9_2_modern_genre_stratification.png)

### 9.3 Initiative C — 3,000-Year Diachronic Trajectories of 15 Iconic Verbs
Tracking 15 high-attestation D&D verbs across all 5 periods reveals striking lexical stability alongside targeted diachronic drift:
- **Core Class `A`** (`הביא`, `זרק`, `נתן`, `שלח`, `שפך`) remains locked at **`71%–100%` Frame A** for three millennia.
- **Class `A/B`** (`מלא` +19.4 pts `41.7% → 61.1%`; `מנע` +11.5 pts) persists in the balanced alternation zone with moderate drift toward Frame A.
- **Iconic Class `B` verb `כסה` (*cover*)** crystallizes monotonically into pure Frame B: **`80%` (`Mikra`) → `56%` (`Hazal`) → `60%` (`Medieval`) → `44%` (`Haskala`) → `20%` Frame A / `80%` Frame B (`Modern`)** (**−60.0 percentage points!**).

![Initiative C — 15 Iconic Verb Diachronic Trajectories](../results/figures/fig9_3_diachronic_verb_trajectories.png)

---

## 10. Conclusions, Limitations & Future Work

### 10.1 Synthesis of Core Conclusions
1. **Doron & Dubnov's (2017) Theoretical Framework Passes Large-Scale Computational Scrutiny:** Both **Preposition Identity** (`69.2% → 85.7%` gold A/B in Modern Hebrew) and **diachronic continuity with Frame A collapse** (`91.7%` of non-alternating survivors) hold robustly across 2.4M automatically parsed tokens.
2. **Syntax & Contextualized Representations Are Essential for Argument-Structure Alternations:** Static word embeddings fail on alternating Class `A/B`, whereas UD syntactic paths (`52.12%` Macro-$F_1$) and **contextualized `DictaBERT` hidden states** (`52.11%` alone; **`52.96%` Macro-$F_1$ / `62.66%` Acc** fused with linguistic features) unlock substantial predictive power.
3. **Right Tool for the Right Task in Hebrew AI:** Compact generative LLMs (`DictaLM-3.0-1.7B`) are valuable upstream for **homograph and adjunct filtering**, but cannot substitute for morphosyntactic parsers or contextualized encoders on fine-grained theoretical syntax.
4. **Hebrew's Typological Evolution Is Measurable in Real Time:** Complex directional satellites on manner verbs have doubled since Biblical Hebrew ($p = 0.00061$) and occur at **3.4× the rate in translated vs. original Modern literature**, quantitatively capturing Talmy's Verb-Framed → Satellite-Framed shift under European contact.

Taken together, tracing Hebrew locative verbs across five historical strata and seven modern genres has followed a long and winding road — yet one marked by striking grammatical continuity from the Tanakh to contemporary Hebrew.

### 10.2 Limitations & Future Directions
- **Parser Historical Domain Shift:** `dictabert-tiny-joint` was trained primarily on Modern Hebrew, producing `7.94%` `[BLANK]` lemmas in Mikra (`18.0%` on `VERB` tokens) and zero `nsubj:pass`/`iobj` labels. Fine-tuning a dedicated **Biblical/Rabbinic UD parser** (or integrating ETCBC Biblical Hebrew syntactic trees) would sharpen Stage 1 accuracy.
- **Unvocalized Homography:** Without diacritics (*niqqud*), high-frequency homographs (`ישב` *sit* vs. `יישב` *populate*; `צפה` *watch* vs. `ציפה` *coat*; `קרה` *happen* vs. `קירה` *roof*) add noise to unsupervised frame counts. Running our Task 1 `DictaLM` semantic pre-filter (or a GPU-hosted 24B+ Hebrew LLM such as `DictaLM-3.0-24B-Thinking`) at full corpus scale would cleanly remove these non-locative uses.
- **Small Supervised Sample Size (`N = 158`):** 3-class supervised classification on D&D-177 is inherently variance-bounded by 158 verbs; semi-supervised self-training leveraging our 1,008 expanded Modern verbs (§6) with human-verified gold annotations on the 46 high-density novel candidates is a natural next step.

---

## 11. References

- Bar-Asher, Moshe. 2013. "Rabbinic Hebrew." In *Encyclopedia of Hebrew Language and Linguistics*, edited by Geoffrey Khan, Vol. 3, 315–323. Leiden: Brill.
- Berman, Ruth A. 1978. *Modern Hebrew Structure*. Tel Aviv: University Publishing Projects.
- Berman, Ruth A. 1997. "Modern Hebrew." In *The Semitic Languages*, edited by Robert Hetzron, 312–333. London: Routledge.
- Bishop, Christopher M. 2006. *Pattern Recognition and Machine Learning*. New York: Springer.
- Breuer, Yochanan. 2013. "Rabbinic Hebrew: Syntax." In *Encyclopedia of Hebrew Language and Linguistics*, edited by Geoffrey Khan, Vol. 3. Leiden: Brill.
- Clark, Eve V., and Herbert H. Clark. 1979. "When nouns surface as verbs." *Language* 55(4): 767–811.
- Coffin, Edna Amir, and Shmuel Bolozky. 2005. *A Reference Grammar of Modern Hebrew*. Cambridge: Cambridge University Press.
- de Marneffe, Marie-Catherine, Christopher D. Manning, Joakim Nivre, and Daniel Zeman. 2021. "Universal Dependencies." *Computational Linguistics* 47(2): 255–308.
- Doron, Edit. 2003. "Agency and Voice: The semantics of the Semitic templates." *Natural Language Semantics* 11(1): 1–67.
- Doron, Edit. 2008. "The contribution of the template to verb meaning" [Hebrew]. In *Modern Linguistics of Hebrew*, edited by Galia Hatav, 57–88. Jerusalem: Magnes Press.
- Doron, Edit, and Keren Dubnov. 2017. "The locative alternation in Biblical (and Modern) Hebrew." In *Advances in Biblical Hebrew Linguistics: Data, Methods and Analyses*, edited by Adina Moshavi and Tania Notarius, 321–360. Winona Lake, IN: Eisenbrauns.
- Folli, Raffaella, and Heidi Harley. 2006. "On the licensing of causatives of directed motion: Waltzing Matilda all over." *Studia Linguistica* 60(2): 121–155.
- Gesenius, Wilhelm, Emil Kautzsch, and Arthur E. Cowley. 1910. *Gesenius' Hebrew Grammar*. 2nd English ed. Oxford: Clarendon Press.
- Glinert, Lewis. 1989. *The Grammar of Modern Hebrew*. Cambridge: Cambridge University Press.
- Goshen-Gottstein, Moshe H. 2006. *Syntax and Vocabulary of Mediaeval Hebrew as Influenced by Arabic* [Hebrew], revised by Shraga Assif and Uri Melammed. Jerusalem: Ben-Zvi Institute.
- Hale, Kenneth, and Samuel Jay Keyser. 2002. *Prolegomenon to a Theory of Argument Structure*. Cambridge, MA: MIT Press.
- Hastie, Trevor, Robert Tibshirani, and Jerome Friedman. 2009. *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*. 2nd ed. New York: Springer.
- Hoekstra, Teun. 2004. *Arguments and Structure: Studies on the Architecture of the Sentence*. Berlin: Mouton de Gruyter.
- Holmstedt, Robert D. 2013. "Word Order: Biblical Hebrew." In *Encyclopedia of Hebrew Language and Linguistics*, edited by Geoffrey Khan, Vol. 3. Leiden: Brill.
- Joüon, Paul, and Takamitsu Muraoka. 2006. *A Grammar of Biblical Hebrew*. 2nd revised ed. (*Subsidia Biblica* 27). Rome: Editrice Pontificio Istituto Biblico.
- Jurafsky, Daniel, and James H. Martin. 2024. *Speech and Language Processing*. 3rd ed. draft. Stanford University.
- Kahn, Lily. 2009. *The Verbal System in Late Enlightenment Hebrew*. Leiden / Boston: Brill.
- Kahn, Lily. 2013. "Maskilic Hebrew." In *Encyclopedia of Hebrew Language and Linguistics*, edited by Geoffrey Khan, Vol. 2. Leiden: Brill.
- Khan, Geoffrey (Ed.-in-Chief). 2013. *Encyclopedia of Hebrew Language and Linguistics* (4 vols.). Leiden: Brill.
- Kohavi, Ron. 1995. "A study of cross-validation and bootstrap for accuracy estimation and model selection." *Proceedings of IJCAI-95*, 1137–1143.
- Kübler, Sandra, Ryan McDonald, and Joakim Nivre. 2009. *Dependency Parsing*. San Rafael, CA: Morgan & Claypool.
- Mikolov, Tomas, Ilya Sutskever, Kai Chen, Greg Corrado, and Jeffrey Dean. 2013. "Distributed representations of words and phrases and their compositionality." *Advances in Neural Information Processing Systems (NeurIPS)* 26: 3111–3119.
- Patterson, David. 1988. *A Phoenix in Fetters: Studies in Nineteenth and Early Twentieth Century Hebrew Fiction*. Savage, MD: Rowman & Littlefield.
- Pedregosa, Fabian, Gaël Varoquaux, Alexandre Gramfort, et al. 2011. "Scikit-learn: Machine Learning in Python." *Journal of Machine Learning Research* 12: 2825–2830.
- Pérez Fernández, Miguel. 1997. *An Introductory Grammar of Rabbinic Hebrew* (trans. John F. Elwolde). Leiden: Brill.
- Powers, David M. W. 2011. "Evaluation: From Precision, Recall and F-Measure to ROC, Informedness, Markedness & Correlation." *Journal of Machine Learning Technologies* 2(1): 37–63.
- Rabin, Chaim. 2000. *The Development of the Syntax of Post-Biblical Hebrew*. Leiden: Brill.
- Rappaport, Malka, and Beth Levin. 1988. "What to do with theta-roles." In *Syntax and Semantics 21: Thematic Relations*, edited by Wendy Wilkins, 7–36. New York: Academic Press.
- Sáenz-Badillos, Ángel. 1993. *A History of the Hebrew Language* (trans. John Elwolde). Cambridge: Cambridge University Press.
- Segal, M. H. 1927. *A Grammar of Mishnaic Hebrew*. Oxford: Clarendon Press.
- Shmidman, Avi, Shaltiel Shmidman, Moshe Koppel, and Yoav Goldberg. 2023. "DictaBERT: A state-of-the-art BERT suite for Modern Hebrew." *arXiv:2308.16687*.
- Shmidman, Shaltiel, Avi Shmidman, and Moshe Koppel. 2024. "DictaBERT-Joint & DictaLM: Joint morphosyntactic parsing and large language models for Hebrew." Dicta — The Israel Center for Text Analysis (`huggingface.co/dicta-il`).
- Sokolova, Marina, and Guy Lapalme. 2009. "A systematic analysis of performance measures for classification tasks." *Information Processing & Management* 45(4): 427–437.
- Talmy, Leonard. 1985. "Lexicalization patterns: Semantic structure in lexical form." In *Language Typology and Syntactic Description*, Vol. 3, edited by Timothy Shopen, 57–149. Cambridge: Cambridge University Press.
- Talmy, Leonard. 2000. *Toward a Cognitive Semantics*. Cambridge, MA: MIT Press.
- Waltke, Bruce K., and M. O'Connor. 1990. *An Introduction to Biblical Hebrew Syntax*. Winona Lake, IN: Eisenbrauns.
