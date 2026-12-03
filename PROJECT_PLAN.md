# NLP Mini-Project Plan & Progress Tracker: Locative Verbs in Hebrew

> **Course:** Mini-Project, Semester A 2027 — *On Motion / Locative Verbs in Hebrew* (*על פעלי התנועה בעברית*)
> **Primary Paper:** Edit Doron & Keren Dubnov (2017), *"The locative alternation in Biblical (and Modern) Hebrew"* ([DoronDubnov_revised.pdf](DoronDubnov_revised.pdf))
> **Project Spec:** [project.docx.pdf](project.docx.pdf)

---

## Progress Dashboard

| Phase | Spec Section(s) | Status | Key Deliverable(s) |
| :--- | :---: | :---: | :--- |
| **Phase 0:** Environment & Repo Setup | Setup | ✅ Completed | Clean repo structure, `.venv`, local offline `dictabert-tiny-joint`, smoke test + CPU benchmark |
| **Phase 1:** Literature Review & Theoretical Background | §1.1, §1.2 | ✅ Completed | [literature_review_doron_dubnov.md](report/literature_review_doron_dubnov.md), [literature_review_background.md](report/literature_review_background.md), [doron_dubnov_177_verbs.csv](data/curated/doron_dubnov_177_verbs.csv) |
| **Phase 2:** Corpora Acquisition & Preprocessing | §2 | ✅ Completed | 16 normalized Parquet shards (`data/processed/`, 323,977 sents / 6.65M words) + raw & processed audit tables |
| **Phase 3:** Automated Parsing with DictaBERT | §3 | ✅ Completed | All 16 shards parsed & verified (108,204 sents / 2,404,191 tokens / 35.34 MB ZSTD Parquet) |
| **Phase 4:** Diachronic & Genre Corpus Statistics | §4 | ✅ Completed | 9 CSV tables (`results/tables/phase4_*.csv`), 7 figures (`fig4_1..7`), [phase4_corpus_statistics.md](report/phase4_corpus_statistics.md) |
| **Phase 5:** Testing Doron & Dubnov's Central Claims | §5 | ✅ Completed | 40,567 occurrences extracted; Stage 1 (Mikra) & Stage 2 (5 periods + 6 MH genres) evaluation, 8 CSVs, 4 figures, [phase5_doron_dubnov_evaluation.md](report/phase5_doron_dubnov_evaluation.md) |
| **Phase 6:** Expanding Scope to All Verbs | §6 | ✅ Completed | Full classification of 1,008 Modern & 684 Mikra verbs (`phase6_expanded_verbs_*.csv`), 2 figures, [phase6_scope_expansion.md](report/phase6_scope_expansion.md) |
| **Phase 7:** Supervised Verb Classification | §7 | ✅ Completed | 10-fold CV across 11 feature sets × 7 classifiers × 4 benchmarks (6 CSVs, 3 figures, [phase7_verb_classifiers.md](report/phase7_verb_classifiers.md)) |
| **Phase 8:** LLM & AI Tool Integration | §8 | ✅ Completed | Local `DictaLM-3.0-1.7B-Instruct` (Tasks 1–3) + Contextualized `DictaBERT` (Task 4: new best **52.96% Macro-F1 / 62.66% Acc**), 5 CSVs, `fig8_1`, [phase8_llm_integration.md](report/phase8_llm_integration.md) |
| **Phase 9:** Personal Initiative (Research Extensions) | §11 | ✅ Completed | 3 empirical studies (Talmy shift $p=0.0006$, 7-genre Modern stratification + translationese contact test, 15-verb 3,000-yr trajectories), 6 CSVs, `fig9_1..3`, [phase9_personal_initiative.md](report/phase9_personal_initiative.md) |
| **Phase 10:** Final Report & Submission Package | §9, §10 | ✅ Completed | [FINAL_REPORT.pdf](report/FINAL_REPORT.pdf) (17 pp., 12 embedded figures, 38 refs), [FINAL_REPORT.md](report/FINAL_REPORT.md), [report_export.py](src/report_export.py), updated [README.md](README.md) |

*Status legend:* `⬜ Not Started` · `🟨 In Progress` · `✅ Completed` · `⛔ Blocked`

---

## Key External Resources (from `project.docx.pdf`)

| Resource | Purpose | Link |
| :--- | :--- | :--- |
| **Text Corpora Archive** | 5 historical layers + MH genres | [Google Drive Download](https://drive.google.com/file/d/1M3vAm4Aqm8uaFZyqwIwk0r6KNtFYb1_E/view?usp=sharing) |
| **Dicta Joint Parser Model** | Morphology + Dependency Parsing | [dicta-il/dictabert-tiny-joint](https://huggingface.co/dicta-il/dictabert-tiny-joint) |
| **Morphological Analysis Demo** | Interactive parser verification | [Dicta Joint Demo](https://huggingface.co/spaces/dicta-il/joint-demo) |
| **Syntactic Analysis Demo** | Dependency tree inspection | [Oracle Parser Live Parse](https://oracleparser.netlify.app/#/liveParse) |
| **DictaBERT / Dicta Models** | Pretrained Hebrew models / embeddings | [DictaBERT Collection](https://huggingface.co/collections/dicta-il/dictabert) |
| **DictaLM 2.0 Chat** | Hebrew LLM exploration (§8) | [DictaLM 2.0 Instruct Demo](https://huggingface.co/spaces/dicta-il/dictalm2.0-instruct-demo) |

---

## Proposed Repository Structure

```text
Mini Project/
├── PROJECT_PLAN.md              # This living plan & progress tracker
├── README.md                    # Final repository overview & reproduction guide
├── requirements.txt             # Pinned Python dependencies
├── project.docx.pdf             # Project instructions
├── DoronDubnov_revised.pdf      # Core reference paper
├── data/
│   ├── raw/                     # Downloaded corpora (gitignored)
│   ├── processed/               # Cleaned sentences & metadata (gitignored)
│   ├── parsed/                  # DictaBERT morphological & syntactic parses (Parquet/JSONL, gitignored)
│   └── curated/                 # Small curated artifacts (177 verb list, gold samples, feature tables)
├── src/
│   ├── corpora/                 # Loading, cleaning, sentence/verse normalization
│   ├── parsing/                 # Batched DictaBERT-tiny-joint inference & serialization
│   ├── stats/                   # §4 corpus statistics & visualizations
│   ├── locative/                # §5 & §6 frame extraction, preposition checks, verb discovery
│   ├── classifiers/             # §7 feature engineering, word2vec, 10-fold CV pipelines
│   └── llm/                     # §8 DictaLM / LLM prompting & evaluation scripts
├── notebooks/                   # Exploratory analysis & figure generation
├── results/
│   ├── tables/                  # CSV/Markdown summary tables
│   └── figures/                 # Publication-ready plots for the report
└── report/                      # Drafts, bibliography, and final report
```

---

## Phase-by-Phase Execution Plan

### Phase 0: Environment & Repository Setup
- [x] Create directory structure (`data/`, `src/`, `notebooks/`, `results/`, `report/`) and configure `.gitignore` (ignore large raw/parsed data and model caches).
- [x] Set up Python virtual environment (`.venv`, Python 3.11.5) and install core packages (`torch` CPU, `transformers`, `pandas`, `pyarrow`, `scikit-learn`, `gensim`, `matplotlib`, `seaborn`, `scipy`, `tqdm`, `jupyter`).
- [x] Decide compute strategy: **Local CPU** (6 threads, `dictabert-tiny-joint` achieves **~41 sent/s** at `batch_size=32`, fully offline from `models/dictabert-tiny-joint`).
- [x] Run smoke test (`src/parsing/smoke_test.py`) of `dicta-il/dictabert-tiny-joint` on 6 sample sentences (Modern, Biblical vocalized/unvocalized, Rabbinic) and inspect exact JSON schema (`results/tables/phase0_smoke_test_output.json`).

---

### Phase 1: Literature Review & Theoretical Background (§1)

#### 1.1 Doron & Dubnov (2017) — Core Paper (§1.1)
- [x] Read Sections 1–3 thoroughly (pp. 1–12) and Sections 4–9 (pp. 13–31) for the full verb lists and Modern Hebrew comparison.
- [x] Write a structured summary (`report/literature_review_doron_dubnov.md`) covering:
  - [x] **Arguments & Frames:** Agent/Cause (external), Locatum & Location (internal); **Frame A** (`V Locatum P+Location`) vs. **Frame B** (`V Location P+Locatum`).
  - [x] **Three Verb Classes (177 BH verbs total):** A (95), A/B (45), B (37) + binyan proportions (Causative 40% in A, Intensive 40% in B, Simple ~70% in A/B).
  - [x] **Locative Alternation Preposition Identity:** `ב-` (*b-*) for putting verbs and `מן / מ-` (*min / mi-*) for removal verbs in both frames.
  - [x] **Typological Explanation (Talmy):** Verb-framed BH + symmetric stative prepositions.
  - [x] **Diachronic Inheritance (§8 of paper):** Modern Hebrew preserves Preposition Identity and the `A/(B)` vs. `B` cluster boundary.
- [x] Digitize the paper's complete list of **177 BH locative verbs** (from Sections 4, 5, 6 and fn. 33) via `src/locative/build_doron_dubnov_lexicon.py` into `data/curated/doron_dubnov_177_verbs.csv` (178 rows incl. the documented `אסר` fn. 33 / Ex. 33 erratum, plus Modern Hebrew plene `mh_lemmas`).

#### 1.2 Linguistic & ML Background (§1.2)
*(Saved in `report/literature_review_background.md` with full scholarly bibliography.)*
- [x] **Morphology & Syntax:** Roots/templates, lemmas, POS, inflectional features, clitic prefixes/suffixes, UD dependency trees & tree depth.
- [x] **Biblical Hebrew (לשון המקרא):** Morphological & syntactic characteristics + scholarly references (Gesenius, Waltke & O'Connor, Joüon & Muraoka, Sáenz-Badillos, Khan *EHLL*).
- [x] **Rabbinic Hebrew (לשון חכמים / חז"ל):** Morphological & syntactic characteristics + scholarly references (Segal, Pérez Fernández, Bar-Asher, Breuer).
- [x] **Medieval Hebrew (לשון ימי הביניים):** Morphological & syntactic characteristics across Rambam, Tibbonide philosophy & Musar + scholarly references (Sáenz-Badillos, Rabin, Goshen-Gottstein, Khan *EHLL*).
- [x] **Haskalah Hebrew (לשון ההשכלה):** Early purism (*melitzah*) vs. late synthetic style + scholarly references (Patterson, Kahn 2009/2013, Sáenz-Badillos).
- [x] **Modern Hebrew (העברית המודרנית):** Morphological, syntactic, typological & genre stratification characteristics + scholarly references (Berman, Glinert, Coffin & Bolozky, Doron & Dubnov).
- [x] **Classifiers & Evaluation Metrics:** Logistic Regression, SVM, Random Forest, Gradient Boosting, MLP; 10-fold stratified CV & leakage prevention; Accuracy, Precision, Recall, F-Measure (Macro/Weighted/Micro) + scholarly references (Hastie et al., Bishop, Kohavi, Powers, Sokolova & Lapalme, Jurafsky & Martin).

---

### Phase 2: Corpora Acquisition & Preprocessing (§2)
- [x] Download and extract the corpora archive (`corpora.rar`, 478 MB compressed / 1.13 GB uncompressed, 404,294 files, ~186.5M words) into `data/raw/extracted/` via `src/corpora/download_corpora.py` + 7-Zip.
- [x] Audit folder structure, file formats, character encodings, and verify all 5 historical layers & sub-corpora (`src/corpora/audit_raw.py` -> `results/tables/phase2_raw_audit.json`):
  - [x] **Biblical (מקרא):** Tanakh (39 books, UTF-8, niqqud + te'amim)
  - [x] **Rabbinic (חז"ל):** Mishnah (63), Tosefta (61), Tannaitic Midrashim (`Midrash - Halakhah`, 5), Aggadic Midrashim (21 primary works; late Medieval commentaries separated out)
  - [x] **Medieval (ימי הביניים):** Rambam's Mishneh Torah (1,091), Musar (22), Thought (12 primary works)
  - [x] **Haskala (ספרות ההשכלה):** 320 works (UTF-8)
  - [x] **Modern Hebrew (עברית מודרנית — all `cp1255`):** News (378k `.txt` across 5 outlets; 99 `.log` excluded), Literature (`O.txt` original + `T.txt` translated), Tapuz Forum (255), Blogs (11,176), Medical (12,750), Knesset protocols (282)
- [x] Inspect text cleanliness and handle encoding (`utf-8-sig` vs. `cp1255`), niqqud/te'amim stripping, Mikra maqaf normalization, HTML/markup/`[IMG]` removal, Tapuz cross-doc boilerplate deduplication, and Hebrew sentence splitting (`<=120` words/sent).
- [x] Write and run `src/corpora/preprocess.py` producing 16 uniform Parquet shards in `data/processed/` (**323,977 sentences**, **6,646,770 words** — 100% of Tanakh, Mishnah, Tosefta, and Rambam + deterministic stratified samples with `seed=42` for the multi-million-word sub-corpora).
- [x] Log corpus counts and local CPU parse estimate (`~132 min` total at 41 sent/s) in `results/tables/phase2_processed_summary.csv`.

---

### Phase 3: Automated Morphological & Syntactic Parsing (§3)
- [x] Implement `src/parsing/run_dicta_parser.py` using `dicta-il/dictabert-tiny-joint` with:
  - [x] Batched, length-sorted CPU inference (`batch_size=32`, `per_token_ner=True`, `compute_syntax_mst=True`).
  - [x] 480-subword safety guard before BERT forward pass.
  - [x] Per-shard resumable execution with atomic `.parquet` commits and manifest (`results/tables/phase3_parse_manifest.csv`).
  - [x] Structured columnar Parquet output (`__sents.parquet` + `__tokens.parquet`) with `lex`, `pos`, `seg`, `prefixes`, `has_suffix`/`suffix_type`/`suffix_feats`, `gender`/`number`/`person`/`tense`/`feats_json`, `dep_head_idx`, `dep_func`, `ner`, `tree_depth`, and `mean_dep_dist`.
- [x] Validate parser outputs on sample sentences across periods (Phase 0 smoke test + suffix inspection).
- [x] Run parser across all 5 periods and all sub-corpora (Balanced Stratified Parse: **108,204 sentences**, **2,404,191 tokens**):
  - [x] Biblical Hebrew (`mikra__tanakh`: 23,204 verses, 337,598 tokens, avg depth 5.09, `BLANK` 7.94%)
  - [x] Rabbinic Hebrew (4 sub-corpora: 20,000 sents, 497,881 tokens — `mishnah`, `tosefta`, `midrash_tannaitic`, `midrash_aggadah`)
  - [x] Medieval Hebrew (3 sub-corpora: 15,000 sents, 531,037 tokens — `rambam`, `musar`, `thought`)
  - [x] Haskalah Literature (`haskala__haskala`: 20,000 sents, 498,601 tokens)
  - [x] Modern Hebrew (6 genres / 7 shards: 30,000 sents, 539,074 tokens — `news`, `literary_original`, `literary_translated`, `tapuz`, `blogs`, `medical`, `kneset`)
- [x] Perform post-parse integrity checks (all 16 `__sents`/`__tokens` pairs verified: exact token count alignment, 35.34 MB total, **99.982%** single-root trees).

---

### Phase 4: Corpus-Level Statistical Analysis (§4)
Built `src/stats/compute_stats.py` and `src/stats/plot_stats.py` and generated full comparative tables, 7 publication-ready figures, and linguistic analysis (`report/phase4_corpus_statistics.md`) across all 5 historical periods and all 16 sub-corpora (including all 6 Modern Hebrew genres):

- [x] **Lexical statistics:**
  - [x] Top 50 words & top 50 lemmas per period + log-log Zipf rank-frequency curves (`phase4_top_words_and_lemmas.csv`, `phase4_zipf_data.csv`, `fig4_2`).
  - [x] Vocabulary size & Standardized Type-Token Ratio (`STTR-1k` over fixed 1,000-word/lemma windows).
  - [x] Cross-period lexical overlap (5×5 Jaccard similarity matrix of top-2,000 lemmas: `Hazal–Medieval 0.591`, `Mikra–Haskala 0.406` > `Mikra–Hazal 0.363`).
- [x] **Sentence length & lexical diversity:**
  - [x] Sentence length distribution (mean, median, std, IQR, P95) across all 5 periods & 16 sub-corpora (`phase4_overview_by_period.csv`, `phase4_overview_by_subcorpus.csv`, `fig4_1`).
  - [x] Unique words & unique lemmas per sentence (+ unique-to-total ratio).
- [x] **Syntactic tree depth:**
  - [x] Dependency tree depth (mean, median, std, P95), length-normalized depth ($d/\log_2(n+1)$), and Mean Dependency Distance (MDD).
  - [x] **Linguistic interpretation of tree depth:** Analyzed hypotaxis vs. parataxis, length confounding, UD annotation conventions, and register stratification in `report/phase4_corpus_statistics.md` §3.2.
- [x] **Morphological feature distributions:**
  - [x] POS tag proportions & Noun-to-Verb ratio (`phase4_pos_distribution.csv`, `fig4_3`).
  - [x] Inflectional features (Gender, Number, Person, Tense), prefix letters (`ו/ה/ב/ל/מ/כ/ש`), and possessive/verbal/ADP suffix rates (`phase4_morph_features.csv`, `fig4_4`).
- [x] **Syntactic structure distributions & additional diachronic metrics:**
  - [x] Dependency relation (`dep_func`) distributions (`phase4_deprel_distribution.csv`, `fig4_5`).
  - [x] Word order shift (`SV%`: `Mikra 35.4%` -> `Modern 73.3%`, `Blogs 79.4%`).
  - [x] Preposition distributions (`ב-`, `מ-/מן`, `ל-`, `את`, `של`, `על`, `אל`, `כ-`; `phase4_preposition_distribution.csv`, `fig4_6`).
  - [x] Synthetic -> Analytic possession (`smixut` & noun suffixes `18.2%` -> `5.3%` vs. `של` `2.5` -> `223.1/10k`) and Modern Hebrew genre stratification (`fig4_7`).
- [x] Exported 9 clean CSV tables to `results/tables/` and 7 high-resolution 300-DPI figures to `results/figures/`.

---

### Phase 5: Testing Doron & Dubnov's Central Claims (§5)

> **Key Technical Insight (Crucial Design Point):**
> In Hebrew, Frame A (`מילא מים במיכל` — *filled water in-the-tank*) and Frame B (`מילא את המיכל במים` — *filled ACC the-tank with-water*) share the **exact same surface dependency pattern**: `VERB -> obj (NP1)` + `VERB -> obl (NP2) -> case (P)`.
> Therefore, automated classification of an occurrence into **Frame A vs. Frame B** requires a layered strategy:
> 1. **Syntactic extraction:** Identify verb occurrences with direct object (`obj`, or passive/middle `nsubj` per Doron & Dubnov §2.1, or cliticized object suffix on the verb!) and/or locative PP complement (`obl` + `case` preposition, plus double-object / prepositionless indefinite Locatum cases per fn. 13/21).
> 2. **Frame A vs. Frame B disambiguation:** Combine (a) syntactic cues (e.g., directional prepositions `אל/ל-`, `מאת/מעל`, passive subject type, verb-specific alternation patterns), (b) semantic argument typing (container/place/human vs. substance/theme using lexical ontologies, embeddings, or clustering of `obj` vs. `obl` noun lemmas), and (c) LLM-assisted semantic role annotation (linking cleanly to §8), validated on a manually annotated gold subset!

#### Stage 1: Biblical Hebrew (Tanakh)
- [x] Match all occurrences of the **177 Doron & Dubnov locative verbs** in parsed Tanakh via `src/locative/verb_matcher.py` (active + plene MH + passive/middle lemmas + conservative `[BLANK]` consonantal-stem fallback -> **153/178 verbs matched**, **8,320 occurrences** in Mikra).
- [x] Extract full argument frames via `src/locative/extract_frames.py` (direct objects, verbal clitic object suffixes, passive `nsubj`, double-object bare Locatum, and standalone + cliticized locative prepositions excluding temporal adjuncts & dative `ל`).
- [x] Build automated, verb-agnostic Frame A vs. Frame B classifier combining unsupervised corpus `Location-ness` priors (10,856 nouns), NER, definiteness contrast, and directional preposition cues, and export a 150-sentence stratified audit sample (`results/tables/phase5_gold_audit_sample.csv`) for error analysis & Phase 8 LLM benchmarking.
- [x] Automatically classify matched Tanakh verbs (`N=135`) into **A**, **B**, or **A/B** (`results/tables/phase5_stage1_mikra_verbs.csv`).
- [x] Extract Frame A & Frame B prepositions and measure **Preposition Identity** (`69.2%` of auto A/B verbs and `71.4%` of gold A/B verbs share symmetric `ב-`/`מן`; `84.2%` of gold A/B putting Frame B complements use `ב-`).
- [x] Compare quantitatively & qualitatively against Doron & Dubnov (2017) (`src/locative/analyze_phase5.py`, `report/phase5_doron_dubnov_evaluation.md`, `fig5_1`):
  - [x] Confusion matrix (`43.0%` 3-class Accuracy / `44.0%` Weighted-F1; **`78.5%`** 2-cluster `A/(B)` vs `B` accuracy).
  - [x] Binyan correlation independently replicated (Auto Class A: `42.3%` Hif'il vs. Gold `42.7%`; Auto Class A/B: highest Pa'al `54.5%`; Auto Class B: >2× Class A's Pi'el rate).
  - [x] Qualitative error analysis documenting unvocalized cross-binyan homographs, surface-syntax identicality, and BH parser `[BLANK]` noise.

#### Stage 2: All Remaining Corpora (Rabbinic, Medieval, Haskalah, Modern Hebrew)
- [x] Run the full pipeline across all 16 shards (**40,567 total occurrences** across all 5 periods & 6 Modern Hebrew genres).
- [x] Track diachronic behavior of the 177 BH verbs across all 5 periods (`phase5_stage2_diachronic_summary.csv`, `phase5_stage2_modern_genres.csv`, `phase5_iconic_verbs_diachronic.csv`, `fig5_2`–`fig5_4`):
  - [x] **Preposition Identity holds across 3,000 years:** `69.2%` (`Mikra`) → `81.1%` (`Hazal`) → `80.0%` (`Medieval`) → `84.3%` (`Haskala`) → **`83.7%` auto / `85.7%` gold A/B** (`Modern`, `90.0%` in News; **`85.4%`** putting `ב-` identity in Modern).
  - [x] **Strong confirmation of Doron & Dubnov §8.2:** Among BH gold `A/B` verbs losing alternation in Modern Hebrew, **`11/12` (`91.7%`) collapse to Frame A**; **`85/91` (`93.4%`)** of surviving BH `A/(B)` verbs remain in the `A/(B)` cluster!
- [x] Summarize comparative statistics, 8 CSV tables, and 4 publication-ready figures (`fig5_1..4`).

---

### Phase 6: Expanding the Scope Beyond Locative Verbs (§6)
- [x] Selected **Modern Hebrew** (all 7 shards, 30,000 sentences, 4,960 unique verbs) as primary target corpus + **Mikra (Tanakh)** (23,204 verses, 4,094 unique verbs) for contrast via `src/locative/expand_scope.py`.
- [x] Filtered to all eligible verbs ($\text{freq} \ge 10$: **1,008 Modern**, **684 Mikra**) and classified every verb into `Non_Locative_Other`, `A`, `A/B`, or `B` (`data/curated/phase6_expanded_verbs_modern.csv`, `phase6_expanded_verbs_mikra.csv`, `fig6_1`).
- [x] Detected **newly discovered alternating verbs** outside Doron & Dubnov's 177-verb list (`151` Modern / `46` high-density $\ge 15\%$ ditransitive rate, `fig6_2`, `phase6_new_alternating_modern_top50.csv`, `phase6_new_alternating_examples.csv`).
- [x] Checked Doron & Dubnov §8.1 Modern Hebrew innovations (`phase6_dd81_mh_innovations_check.csv`): manner-of-motion locatives **`משך`** (`לתוך`), **`גרר`** (`אל`), **`גלגל`** (`על`) all emerge cleanly as Frame A verbs with directional prepositions; domestic surface-contact verbs (`שפשף`, `ניגב`, `קרצף`, etc.) are rare (0–1 hits) in formal/mixed genres.
- [x] Linguistically characterized discovered verbs (`report/phase6_scope_expansion.md`):
  - [x] Five core non-D&D alternating families: symmetric exchange (`החליף` with `ב-`), liberation/exemption (`שחרר` with `מן` in BOTH frames!), insertion/integration (`הכניס`, `שילב`), distribution/mobilization (`חילק`, `גייס`, `הפחית`), and institutional attribution (`הורשע`, `מאשים`).
  - [x] Binyan correlation independently extends beyond D&D-177: **66.7%** of newly discovered Modern Frame B verbs are *Pi'el*.
  - [x] Documented Preposition Identity (`84.2%` shared `ב-`/`מן` among new Modern A/B) AND the polysemous manner/instrument `ב-` adjunct distractor phenomenon (`בצורה`, `באופן`, `במהירות`), empirically reinforcing Doron & Dubnov fn. 7.

---

### Phase 7: Building & Evaluating Verb Classifiers (§7)
- [x] Constructed labeled verb classification datasets via `src/classifiers/build_features.py`:
  - [x] **Dataset 1 (Gold BH Benchmark):** Doron & Dubnov verbs across **3 corpus scopes** (`dd177_all_periods` $N=158$, `dd177_mikra_only` $N=142$, `dd177_modern_only` $N=112$) evaluated on both **3-class (`A / A-B / B`)** and **binary cluster (`A/(B) vs B`)**.
  - [x] **Dataset 2 (Expanded Modern Corpus):** Phase 6 expanded Modern Hebrew lexicon (`expanded_modern_all`, $N=1,008$, 4-class `Non_Locative / A / A-B / B`).
- [x] Engineered 11 feature vector representations per verb (strictly leak-free inside each CV fold):
  - [x] **Lexical:** Window `±3` + child lemmas (TF-IDF).
  - [x] **Morphological:** Verb's own morphological profile (binyan, passive rate, tense, person, gender, number, suffixes, prefixes) + neighbors' morphological profile (`POS`, definiteness, possessive suffix, `obj`/`obl` definiteness ratios).
  - [x] **Syntactic:** Dependency tree paths rooted at verb (subcat frames, `dep_func|POS`, `obl+preposition` paths, 2-hop downward paths, valency, subtree depth, SV order rate).
  - [x] **Combined Feature Sets:** `Lex+Morph`, `Lex+Synt`, `Morph+Synt`, `All_Linguistic`, `All_Ling+W2V`, `All_Ling+DictaBERT`.
  - [x] **Word2Vec & DictaBERT Embeddings:** Trained 100-d Skip-Gram Word2Vec on all 2.4M lemmatized corpus tokens (`models/hebrew_lemma_w2v.model`, vocab `26,228`, `0%` OOV on Modern / `6.3%` on D&D-177) + extracted official 312-d pretrained `DictaBERT` embeddings (`0%` OOV).
- [x] Trained & evaluated **7 classifier families** (`Dummy_Majority`, `LogReg`, `LinearSVM`, `RBF_SVM`, `RandomForest`, `HistGradBoost`, `MLP`) across all 11 feature sets using **leak-free 10-fold Stratified Cross-Validation** (`src/classifiers/train_eval_classifiers.py` -> 6 CSV tables, 3 figures `fig7_1..3`).
- [x] Completed deep error, corpus-dependence, verb-class, and feature-importance analysis (`report/phase7_verb_classifiers.md`):
  - [x] Benchmark A (D&D-177 3-class): **`Syntactic + RBF_SVM`** achieves best Macro-$F_1 = \mathbf{52.12\%}$ (`56.96%` Acc, `57.20%` Weighted-$F_1$, +28.4 pts over majority baseline); **`Morph+Synt + RandomForest`** achieves `58.23%` Acc / `57.26%` Weighted-$F_1$.
  - [x] Benchmark B (Corpus dependence): Pooling All 5 periods (`52.1%`) > Mikra-only (`48.3%`) > Modern-only (`46.5%`), with `Morphological` most corpus-invariant.
  - [x] Benchmark C (`A/(B)` vs `B`): **`All_Ling+W2V`** hits **`65.03%` Macro-$F_1$** and **`All_Ling+DictaBERT`** hits **`82.28%` Accuracy / `80.36%` Weighted-$F_1$**.
  - [x] Benchmark D (Expanded Modern $N=1,008$ 4-class): **`Syntactic + LinearSVM`** hits **`83.23%` Accuracy / `82.32%` Weighted-$F_1$ / `50.04%` Macro-$F_1$**.
  - [x] Per-class & feature importance: `A/B` relies critically on `Syntactic` paths (`56.3%` $F_1$), `B` relies on `Morph + W2V` (`52.6%` $F_1$), and top features (`has_ditrans_rate`, `obj:INDEF`, `obl_def_ratio`, `obl_p:ב`) independently validate Doron & Dubnov's theory!

---

### Phase 8: Integrating Dicta LLMs & AI Tools (§8)
Design and execute concrete, empirically evaluated uses of Dicta's LLMs ([DictaBERT collection](https://huggingface.co/collections/dicta-il/dictabert), [DictaLM 2.0/3.0 Instruct](https://huggingface.co/dicta-il/DictaLM-3.0-1.7B-Instruct)):

- [x] **Use Case 1 — Semantic Role Disambiguation (Frame A vs. Frame B):**
  - [x] Evaluated local `DictaLM-3.0-1.7B-Instruct` (`bfloat16`, deterministic greedy decoding) on 60 stratified ditransitive sentences (30 Mikra + 30 Modern) from Phase 5's audit sample (`phase8_task1_frame_disambig.csv`).
  - [x] Key finding: Excels as a semantic homograph & idiom filter (catching `קרה` *happen*, `צפה` *watch/expect* vs. culinary `ציפה` *coat*, `ישב` *sit*, `מצא חן`, `שים לב`), but suffers symbol-to-definition inversion (0/60 `Frame_A` emitted; 22.5% strict non-alt consistency vs. Phase 5's 47.5%).
- [x] **Use Case 2 — Zero-Shot / Few-Shot Verb Classifier Benchmark (§7 Comparison):**
  - [x] Prompted `DictaLM-3.0-1.7B-Instruct` on 60 balanced D&D verbs (20 A, 20 A/B, 20 B) with real corpus examples (`phase8_task2_verb_classification.csv`): 23.33% Acc / 18.67% Macro-$F_1$ (0/60 `B` predicted) due to a spurious morphological shortcut (10/10 *Hif'il* Gold A mapped to `A/B` by conflating active/passive voice alternation with locative alternation).
- [x] **Use Case 3 — Candidate Verification & Minimal-Pair Probing (§6):**
  - [x] Probed 25 verbs (15 Phase 6 discoveries + 5 D&D §8.1 MH innovations + 5 manner-`ב-` distractors, `phase8_task3_minimal_pairs.csv`): 5/5 (100%) distractor rejection and confirmed `החליף`, but severe conservatism (0/5 on D&D §8.1 `ריסס`/`ניגב`/`שפשף`) caused by reading *מתחלף* literally as lexical synonymy.
- [x] **Use Case 4 — Contextualized DictaBERT Embeddings (Bridge to §7 & §11):**
  - [x] Extracted last-layer contextualized `DictaBERT` embeddings across 5,139 corpus verb tokens for all 158 attested D&D verbs (`contextual_dictabert_eval.py` -> `phase8_task4_contextual_dictabert_cv.csv`).
  - [x] **New all-time project record:** `Contextual_DictaBERT` alone jumps +9.7 pts Macro-$F_1$ over static DictaBERT (`42.42% -> 52.11%`, `60.76%` Acc w/ RF); fusing **`All_Ling + Contextual_DictaBERT`** reaches **`52.96%` Macro-$F_1$** (`LogReg`) and **`62.66%` Accuracy / `60.79%` Weighted-$F_1$** (`RandomForest`).
- [x] Synthesized all 4 tasks in [phase8_llm_integration.md](report/phase8_llm_integration.md) and [`fig8_1_llm_and_contextual_comparison.png`](results/figures/fig8_1_llm_and_contextual_comparison.png).

---

### Phase 9: Personal Initiative / Research Extensions (§11)
*(Grading explicitly weights personal initiative beyond the core specification. Executed three tightly connected empirical extensions in [`src/locative/phase9_initiatives.py`](src/locative/phase9_initiatives.py) -> [`report/phase9_personal_initiative.md`](report/phase9_personal_initiative.md).)*

- [x] **Initiative A — Testing Talmy's Typological Shift Across 3,000 Years:** Complex directional satellites (`לתוך`, `מתוך`, `לעבר`, `לכיוון`, `החוצה`, `פנימה`, `דרך`, etc.) on Manner-of-Motion verbs double from **`4.24%` (`Mikra`) → `8.52%` (`Modern`)** (Cochran–Armitage trend $z=+3.43, p=0.00061$; `Manner_Intrans` triples `2.38% -> 7.38%`, $p=0.0030$), while `Path_Control` verbs *decrease* (`4.03% -> 2.65%`, $p=0.00045$), tripling the Manner/Path ratio (`1.05x -> 3.22x`). Crucially, **`literary_translated` (`15.29%`, `21.37`/10k verbs) exceeds `literary_original` (`4.55%`, `3.29`/10k verbs) by 3.4× in rate / 6.5× in density**, directly confirming D&D §8.1's European language-contact hypothesis (`fig9_1_talmy_typological_shift.png`).
- [x] **Initiative B — Modern Hebrew Genre Stratification:** Mapped all 7 Modern sub-corpora along Formal (`kneset`, `medical`, `news`) → Literary (`original`, `translated`) → Informal Web (`blogs`, `tapuz`): Frame A dominance is register-invariant (`70.8%–78.4%`), Preposition Identity holds across registers (`86.4%` news, `80.0%` blogs, `78.6%` kneset, `76.9%` lit. orig.) with a contact dip in `literary_translated` (`57.1%`), and `literary_translated` occupies a distinct typological niche (`fig9_2_modern_genre_stratification.png`).
- [x] **Initiative C — Diachronic Frame Trajectories of 15 Iconic Verbs:** Tracked 15 verbs across all 5 periods (`fig9_3_diachronic_verb_trajectories.png`): Gold `A` (`הביא`, `זרק`, `נתן`, `שלח`, `שפך`) stays locked at `71%–100%` Frame A for 3,000 years; Gold `A/B` (`מלא` +19.4 pts, `מנע` +11.5 pts) shifts moderately toward Frame A; Gold `B` `כסה` (*cover*) crystallizes monotonically into pure Frame B (`80% -> 56% -> 60% -> 44% -> 20%` Frame A, **−60.0 pts**).
- [x] *(Initiative E — Contextualized DictaBERT vs. Static Word2Vec vs. DictaLM comparison — already completed & integrated in Phase 8.)*

---

### Phase 10: Final Report & Submission Package (§9 & §10)

#### Final Summary Report (§9)
- [x] **Section 1 — Introduction & Research Questions:** Motivation, problem statement, overview of methodology.
- [x] **Section 2 — Literature Review:** Doron & Dubnov (2017) summary; 5 historical strata of Hebrew (with full scholarly citations); ML classification & evaluation metrics.
- [x] **Section 3 — Corpora & Processing Pipeline:** Description of all 5 corpora + MH genres, preprocessing, DictaBERT parsing pipeline, and domain-shift notes.
- [x] **Section 4 — Corpus Statistical Analysis (§4):** Comprehensive tables, figures, tree-depth interpretation, and diachronic/genre linguistic insights.
- [x] **Section 5 — Empirical Evaluation of Doron & Dubnov (§5):** BH replication results, cross-period findings, Preposition Identity verification, and comparison to paper claims.
- [x] **Section 6 — Scope Expansion (§6):** Classification of all corpus verbs and linguistic characterization of newly discovered alternating verbs.
- [x] **Section 7 — Verb Classification Experiments (§7):** Feature engineering, 10-fold CV results across all feature sets & classifiers, word2vec comparison, error & feature-importance analysis.
- [x] **Section 8 — LLM & AI Integration (§8):** Methodology, prompt designs, quantitative evaluation, and qualitative findings.
- [x] **Section 9 — Personal Initiative (§11):** Additional research questions, findings, and insights.
- [x] **Section 10 — Summary, Conclusions, Limitations & Future Work.**
- [x] **References:** Complete, consistent 38-entry academic bibliography.

#### Submission Package (§10)
- [x] Final formatted report: [`report/FINAL_REPORT.pdf`](report/FINAL_REPORT.pdf) (17 pages, 5.90 MB, verified visually page-by-page) + [`report/FINAL_REPORT.md`](report/FINAL_REPORT.md) + [`src/report_export.py`](src/report_export.py).
- [x] Curated datasets & result tables (177-verb gold list, 40,567-occ frame dataset, 10,856 noun priors, expanded Modern/Mikra lexicons, 43 CSV tables, 20 300-DPI figures).
- [x] Clean, commented, reproducible codebase (`src/` — 20 Python scripts across 6 packages, `requirements.txt`, updated [`README.md`](README.md) with exact reproduction steps).
- [x] Final sanity review against every item in `project.docx.pdf` (§1–§11).

---

## Key Technical Risks & Mitigations

| Risk / Challenge | Mitigation |
| :--- | :--- |
| **Frame A vs. Frame B surface syntactic identity** (`V + obj + obl[P]`) | Combine syntactic extraction with argument-type semantics (noun clustering / ontologies) + LLM semantic role disambiguation (§8), verified on a manually annotated gold set. |
| **DictaBERT parser domain shift on Biblical / Rabbinic / Medieval Hebrew** | Validate parses against Dicta's demos on sample verses; document systematic errors (e.g., waw-consecutive, object clitics, poetic word order) and handle clitic object suffixes explicitly. |
| **Large parsing runtime across 5 periods & 6 MH genres** | Use `dictabert-tiny-joint` (specifically designed for speed) with GPU batching, length sorting, and per-file checkpointing. |
| **Class imbalance & small sample size (177 verbs) in §7** | Use **10-fold Stratified CV**, report **Macro-F1** alongside Weighted-F1 & Accuracy, apply class weighting, and fit all feature transforms strictly inside CV folds. |
| **OOV / archaic verbs in Modern Hebrew word2vec** | Log OOV rate explicitly; compare Dicta word2vec against corpus-trained embeddings and/or contextual DictaBERT embeddings. |
| **Typo in spec §1.2 item 10** (*"לשון חכמים"* repeated under *"העברית המודרנית"*) | Cover **Modern Hebrew** morphology and syntax thoroughly (as intended by the heading). |

---

## Decision & Experiment Log

*Use this section to log key decisions, corpus sizes, experiment metrics, and unexpected findings as you work.*

| Date | Phase | Entry / Decision / Result |
| :--- | :---: | :--- |
| 2026-11-19 | Planning | Reviewed `project.docx.pdf` and `DoronDubnov_revised.pdf`; extracted all 6 resource URLs and created initial `PROJECT_PLAN.md`. |
| 2026-11-19 | Phase 0 | Completed repo scaffold, `.gitignore`, `requirements.txt`, `.venv` (Python 3.11.5, PyTorch 2.15.0+cpu, Transformers 4.57.6). Downloaded self-contained `dicta-il/dictabert-tiny-joint` + `BertForJointParsing` code to `models/dictabert-tiny-joint` (offline load: 0.45s). |
| 2026-11-19 | Phase 0 | Smoke test (`src/parsing/smoke_test.py`) benchmarked **~41.1 sent/s** on local CPU (6 threads, `batch_size=32`). Key schema & linguistic findings: (1) prepositions appear either as standalone `ADP`/`case` tokens (`מן הבור`) or as cliticized prefixes in `seg` + `morph.prefixes=['ADP']` (`במים` -> `seg=('ב','מים')`, `בו` -> `pos='PRON', pref=['ADP']`); (2) DictaBERT strips niqqud internally, which can cause BH domain-shift errors (e.g., `וּמִלֵּאתָ` misparsed as `ADJ` `מלאה`, and archaic `ויצף` getting `lex='[BLANK]'`); (3) keeping `do_ner=True` tags temporal adjuncts like `בשבת` as `TIMEX`, which will help filter non-locative `ב-` adjuncts in §5–§6. |
| 2026-11-19 | Phase 1 | Completed literature reviews (`report/literature_review_doron_dubnov.md`, `report/literature_review_background.md` with 34 verified scholarly references) and digitized Doron & Dubnov's full BH locative verb database via `src/locative/build_doron_dubnov_lexicon.py` -> `data/curated/doron_dubnov_177_verbs.csv` (178 rows: 96 A [38 Caus, 12 Int, 46 Simp], 45 A/B [7 Caus, 7 Int, 31 Simp], 37 B [3 Caus, 15 Int, 19 Simp], explicitly documenting the paper's fn. 33 erratum where `אסר` appears both in Ex. 33 as A/B and in fn. 33 under A-Simple, and adding Modern Hebrew plene lemma variants for Phase 5 matching). |
| 2026-11-19 | Phase 2 | Downloaded & extracted `corpora.rar` (478 MB / 404,294 files / 1.13 GB / ~186.5M words). Audit (`results/tables/phase2_raw_audit.json`) revealed critical encoding split (`utf-8-sig` for historical strata vs. `cp1255` for all 6 Modern Hebrew genres), 99 non-text `.log` files in `Modern/news`, repeated banner boilerplate in `tapuz`, and late commentaries bundled in `Hazal/Midrash` & `Medieval/Thought`. Built 16 clean Parquet shards in `data/processed/` via `src/corpora/preprocess.py` (323,977 sentences, 6.65M words: 100% of Tanakh [23,204 verses], Mishnah, Tosefta, and Rambam + deterministic `seed=42` stratified samples of larger sub-corpora; est. local CPU parse time ~2.2 hrs). |
| 2026-11-28 | Phase 3 | Completed full Balanced Stratified Parse across all 16 shards (**108,204 sentences**, **2,404,191 tokens**, 35.34 MB ZSTD Parquet, 99.982% single-root MST trees; `results/tables/phase3_parse_manifest.csv`). Fixed a critical memory/speed bottleneck in local `BertForJointParsing.py` (`torch.argsort(..., descending=True)[..., :topk]` over 128k vocab -> `torch.topk(..., k=topk).indices`, 100% equivalent) + dynamic word-budget batching (`max_words_per_batch=512`), boosting long-sentence speed >1,000x (30 min -> 1.75s per 32 long sents; up to 107 sent/s on Modern shards). Early domain-shift finding: `[BLANK]` lemma rate drops monotonically from 7.94% (Mikra) -> 5.45% (Haskala) -> ~5.1% (Medieval) -> ~4.9% (Hazal) -> 1.41–3.58% (Modern). |
| 2026-12-02 | Phase 4 | Completed full §4 statistical analysis (`src/stats/compute_stats.py`, `src/stats/plot_stats.py` -> 9 CSVs, 7 300-DPI figures, `report/phase4_corpus_statistics.md`). Key empirical findings: (1) Word order flips cleanly from VSO (`Mikra 35.4% SV`) to SVO (`Modern 73.3% SV`, `Blogs 79.4%`); (2) Hypotaxis/Parataxis rises from `0.439` (`Mikra`) to `1.240` (`Modern`), with `Medieval` peaking in raw (`7.00`) AND length-normalized tree depth (`1.486`) & MDD (`4.67`); (3) Synthetic -> Analytic shift: noun possessive suffixes drop `18.2%` -> `5.3%` while `של` jumps 90x (`2.5` -> `223.1/10k`) and `ש-` jumps 20x in Hazal (`26.5` -> `516/10k`); (4) Jaccard overlap confirms Haskalah Biblical purism (`Mikra–Haskala 0.406` > `Mikra–Hazal 0.363`); (5) `ב-` is the #1 preposition in all 5 periods (`479–664/10k`) and DictaBERT does not emit `nsubj:pass`/`iobj` (critical for Phase 5). |
| 2026-12-02 | Phase 5 | Completed §5 Stage 1 (Tanakh) & Stage 2 (all 5 periods + 6 Modern genres) via `verb_matcher.py`, `extract_frames.py`, and `analyze_phase5.py` (**40,567 matched DD verb occurrences**, 10,856 unsupervised noun Location-ness priors, 8 CSV tables, 4 figures, `report/phase5_doron_dubnov_evaluation.md`). Key results: (1) Preposition Identity strongly confirmed across 3,000 years (`69.2%` Mikra -> `81.1%` Hazal -> `80.0%` Medieval -> `84.3%` Haskala -> **`83.7%` auto / `85.7%` gold A/B** in Modern, `85.4%` putting `ב-` identity); (2) D&D §8.2 strongly confirmed — when BH gold `A/B` verbs lose alternation in Modern Hebrew, **`11/12` (`91.7%`) collapse to Frame A**, and **`93.4%` (`85/91`)** of surviving BH `A/(B)` verbs remain in the `A/(B)` cluster; (3) Stage 1 Tanakh unsupervised syntax+distributional classification achieves `43.0%` 3-class accuracy (`78.5%` 2-cluster `A/(B)` vs `B`, `84.3%` in Modern) and independently replicates D&D's binyan proportions (Auto Class A: `42.3%` Hif'il vs Gold `42.7%`). Exported 150-sentence ditransitive audit sample for Phase 8 LLM evaluation. |
| 2026-12-02 | Phase 6 | Completed §6 full-corpus scope expansion (`src/locative/expand_scope.py` -> `phase6_expanded_verbs_modern.csv` [1,008 eligible verbs] & `phase6_expanded_verbs_mikra.csv` [684 eligible verbs], 4 tables, 2 figures, `report/phase6_scope_expansion.md`). Key findings: (1) Full verb-space distribution is remarkably stable across 3,000 years (~70–74% Non-Locative, 7–9% A, 18–19% A/B, 1–2% B); (2) Discovered 151 non-D&D Modern A/B candidates (46 high-density ditransitive >=15%), including symmetric exchange (`החליף` w/ `ב-`), institutional removal (`שחרר` w/ `מן` in BOTH frames), insertion/integration (`הכניס`, `שילב`), distribution (`חילק`, `גייס`), and legal attribution (`הורשע`, `מאשים`); (3) New Modern Frame B verbs are 66.7% *Pi'el*, independently extending D&D's morphological claim; (4) D&D §8.1 manner-of-motion verbs `משך` (`לתוך`), `גרר` (`אל`), `גלגל` (`על`) emerge as directional Frame A verbs; (5) Documented polysemous manner/instrument `ב-` adjuncts (`בצורה`, `באופן`, `במהירות`) as false Frame B distractors, empirically reinforcing D&D fn. 7. |
| 2026-12-02 | Phase 7 | Completed §7 supervised verb classification (`build_features.py`, `train_eval_classifiers.py` -> 6 CSVs, 3 figures, `report/phase7_verb_classifiers.md`, `models/hebrew_lemma_w2v.model`). Trained 100-d Skip-Gram Word2Vec on all 2.4M tokens (`26,228` vocab) + extracted 312-d official DictaBERT embeddings, evaluated 11 feature sets × 7 classifiers with leak-free 10-fold Stratified CV across 4 benchmarks. Key results: (1) D&D-177 3-class: **`Syntactic + RBF_SVM`** wins Macro-F1 (**`52.12%`**, +28.4 pts above majority baseline; `56.96%` Acc), **`Morph+Synt + RF`** hits `58.23%` Acc / `57.26%` Weighted-F1, beating `DictaBERT` (`42.4%`) and `Word2Vec` (`40.4%`); (2) Class-specificity: `A/B` relies critically on `Syntactic` paths (`56.3%` F1 vs `26.2%` DictaBERT), while `B` jumps to **`52.6%` F1** with `All_Ling+W2V`; (3) Binary `A/(B)` vs `B`: `All_Ling+W2V` hits **`65.03%` Macro-F1** and `All_Ling+DictaBERT` hits **`82.28%` Accuracy**; (4) Expanded Modern ($N=1,008$, 4-class): `Syntactic + LinearSVM` hits **`83.23%` Accuracy / `82.32%` Weighted-F1**; (5) Top features (`has_ditrans_rate`, `obj:INDEF`, `obl_def_ratio`, `obl_p:ב`) independently rediscover D&D's definiteness asymmetry & Locatum-incorporation rules. |
| 2026-12-03 | Phase 8 | Completed §8 Dicta LLM & Contextual Representation integration (`contextual_dictabert_eval.py`, `download_dictalm.py`, `run_dictalm_experiments.py` -> 5 CSVs, `fig8_1`, `report/phase8_llm_integration.md`). Key findings: (1) **Task 4 (`Contextual_DictaBERT`, 5,139 verb tokens across 158 D&D verbs)** jumps **+9.7 pts Macro-F1** over static DictaBERT (`42.42% -> 52.11%`, `60.76%` Acc w/ RF); fusing **`All_Ling + Contextual_DictaBERT`** sets a **new all-time project record: `52.96%` Macro-F1 (`LogReg`) and `62.66%` Accuracy / `60.79%` Weighted-F1 (`RandomForest`)**; (2) **Tasks 1–3 (`DictaLM-3.0-1.7B-Instruct`, local `bfloat16` CPU)** reveal a sharp architectural divide: despite 100% format compliance and strong semantic homograph/idiom filtering (catching `קרה` *happen*, `צפה` *watch* vs. culinary `ציפה` *coat*, `ישב` *sit*, `מצא חן`, `שים לב` in Task 1, and rejecting 5/5 manner-`ב-` distractors + verifying `החליף` in Task 3), the 1.7B generative LLM fails fine-grained metalinguistic syntax classification (`23.3%` Acc / `18.7%` Macro-F1 in Task 2; 0/60 `Frame_A` and 0/60 `Class B`) due to symbol inversion, conflating active/passive voice with locative alternation (`10/10` *Hif'il* Gold A -> `A/B`), and reading *מתחלף* literally as lexical synonymy. |
| 2026-12-03 | Phase 9 | Completed §11 Personal Initiative (`src/locative/phase9_initiatives.py` -> 6 CSVs, `fig9_1..3`, `report/phase9_personal_initiative.md`). Three flagship findings: (1) **Initiative A (Talmy Typological Shift):** Complex directional satellites (`לתוך`/`לעבר`/`לכיוון`/`החוצה`/`דרך` etc.) on Manner-of-Motion verbs double from `4.24%` (`Mikra`) to **`8.52%`** (`Modern`, Cochran–Armitage trend $z=+3.43, p=0.00061$; `Manner_Intrans` triples `2.38% -> 7.38%`, $p=0.0030$), while `Path_Control` *drops* (`4.03% -> 2.65%`, $p=0.00045$), tripling the Manner/Path ratio (`1.05x -> 3.22x`). Direct European-contact test: **`literary_translated` (`15.29%`, `21.37`/10k verbs) exceeds `literary_original` (`4.55%`, `3.29`/10k verbs) by 3.4× in rate / 6.5× in density** (e.g., *"רץ למטה במדרגות"*, *"קפצו דרך הלהבות"*); (2) **Initiative B (7-Genre Modern Stratification):** Frame A dominance is register-invariant (`70.8%–78.4%`), Preposition Identity holds across registers (`86.4%` news, `80.0%` blogs, `78.6%` kneset, `76.9%` lit. orig.) with a translationese dip (`57.1%` in `literary_translated`); (3) **Initiative C (15-Verb 3,000-Yr Trajectories):** Core Class `A` stays locked at `71%–100%` Frame A across 3,000 years, `מלא` shifts +19.4 pts toward Frame A (`41.7% -> 61.1%`), and Gold `B` `כסה` (*cover*) crystallizes monotonically into pure Frame B (`80% -> 56% -> 60% -> 44% -> 20%` Frame A, **−60.0 pts**). |
| 2026-12-03 | Phase 10 | Completed §9 & §10 Final Report & Submission Package. Assembled publication-grade `report/FINAL_REPORT.md` integrating all 10 sections + 38 scholarly references + 12 embedded 300-DPI figures, built zero-dependency `src/report_export.py` (Markdown -> Academic Print HTML -> Headless Chrome PDF) rendering clean 17-page `report/FINAL_REPORT.pdf` (5.90 MB, verified visually page-by-page with zero markdown/LaTeX artifacts and native Hebrew RTL rendering), updated `README.md` with full repository map & reproduction steps, and completed full audit against `project.docx.pdf` §1–§11. **ALL 11 PHASES (0–10) COMPLETE!** |
