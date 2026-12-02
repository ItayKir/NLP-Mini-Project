# Phase 4 (§4): Corpus-Level Statistical Analysis Across Five Historical Strata of Hebrew

> **Data Source:** Balanced stratified parse of **108,204 sentences** (**2,404,191 tokens**; **2,085,165 non-punctuation words**) across all **5 historical periods** (`Mikra`, `Hazal`, `Medieval`, `Haskala`, `Modern`) and **16 sub-corpora** (including all 6 Modern Hebrew genres), parsed with `dicta-il/dictabert-tiny-joint`.
> **Code:** [compute_stats.py](../src/stats/compute_stats.py) · [plot_stats.py](../src/stats/plot_stats.py)
> **Tables:** `results/tables/phase4_*.csv` · **Figures:** `results/figures/fig4_*.png`

---

## 1. Macro Overview Across the Five Historical Periods

| Period | Sentences | Words (non-punct) | Lemma Vocab | STTR-1k (Lemmas) | Mean / Med Length | Mean Unique Lemmas / Sent | Mean Tree Depth | Norm. Depth ($d/\log_2(n+1)$) | Mean Dep. Dist (MDD) | SV Word Order % | Hypotaxis / Parataxis | Noun / Verb | `[BLANK]` Lex % |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mikra** | 23,204 | 309,813 | 9,274 | 0.454 | 13.35 / 12 | 10.81 | 5.09 | 1.357 | 2.79 | **35.4%** | **0.439** | 1.80 | 7.94% |
| **Hazal** | 20,000 | 428,701 | 11,404 | 0.428 | 21.44 / 13 | 15.05 | 5.75 | 1.420 | 4.00 | **49.6%** | **0.861** | 1.46 | 5.06% |
| **Medieval** | 15,000 | 482,047 | 12,118 | 0.450 | **32.14 / 26** | **23.23** | **7.00** | **1.486** | **4.67** | **43.5%** | **0.969** | 1.62 | 5.13% |
| **Haskala** | 20,000 | 416,578 | 15,537 | 0.545 | 20.83 / 14 | 16.94 | 5.55 | 1.375 | 3.66 | **51.2%** | **0.725** | 1.94 | 5.45% |
| **Modern** | 30,000 | 448,026 | **20,137** | **0.578** | 14.93 / 12 | 13.23 | 5.25 | 1.387 | 2.84 | **73.3%** | **1.240** | **2.20** | **2.53%** |

---

## 2. Lexical Distributions, Vocabulary Richness & Diachronic Continuity

*Figures:* [fig4_2_zipf_and_lexical_overlap.png](../results/figures/fig4_2_zipf_and_lexical_overlap.png) · *Tables:* `phase4_top_words_and_lemmas.csv`, `phase4_lexical_overlap_jaccard.csv`, `phase4_zipf_data.csv`

1. **Zipfian Power Law:** All five periods adhere closely to Zipf's Law on a log-log rank-frequency plot, though **Mikra** and **Hazal** show steeper drop-offs (heavier reliance on a smaller set of high-frequency formulaic & religious/legal vocabulary), while **Modern** and **Haskala** exhibit heavier tails.
2. **Size-Controlled Lexical Diversity (STTR-1k):** Standardized Type-Token Ratio (computed over fixed 1,000-lemma windows to remove corpus-size bias) rises sharply in the modern era: `Hazal` (`0.428`, highly formulaic halakhic phrasing) < `Medieval` (`0.450`) ≈ `Mikra` (`0.454`) << `Haskala` (`0.545`) < `Modern` (`0.578`, with `20,137` unique lemmas — more than double Tanakh's `9,274`).
3. **Cross-Period Lemma Continuity (Top-2,000 Lemma Jaccard Matrix):**
   - **Rabbinic–Medieval Core (`0.591`):** The single highest pairwise overlap in Hebrew history is between `Hazal` and `Medieval`, directly reflecting Rambam's Mishnaic prose and Rabbinic terminology across Musar and Jewish Thought.
   - **Empirical Proof of Haskalah Biblical Purism (*Melitzah*):** `Mikra <-> Haskala` overlap (`0.406`) is **higher** than both `Mikra <-> Hazal` (`0.363`) and `Mikra <-> Medieval` (`0.360`), quantitatively confirming the Maskilic revival of Biblical vocabulary (Kahn 2009; Sáenz-Badillos 1993).
   - **Chronological Gradient into Modern Hebrew:** Modern Hebrew's top-2,000 lemma overlap increases monotonically with recency: `Mikra` (`0.226`) < `Hazal` (`0.253`) < `Medieval` (`0.300`) < `Haskala` (`0.355`).

---

## 3. Sentence Length, Unique Words per Sentence & Interpreting Syntactic Tree Depth

*Figure:* [fig4_1_sent_length_and_tree_depth.png](../results/figures/fig4_1_sent_length_and_tree_depth.png)

### 3.1 Sentence Length & Within-Sentence Lexical Diversity
- **Medieval Hebrew** exhibits by far the longest sentences (mean **32.14 words**, median **26**, P95 **81**), led by Maimonides' casuistic *Mishneh Torah* (**41.9 words**) and Tibbonide philosophical treatises (*Thought*, **31.2 words**), which pack multi-condition legal or syllogistic chains into single periods.
- **Mikra** (mean **13.35**, median **12**, P95 **24**) and **Modern Hebrew** (mean **14.93**, median **12**, P95 **34**) have the most compact sentences, though Modern Hebrew shows far greater genre variance (`News` **18.5** vs. `Blogs` **11.3**).
- **Unique Lemmas per Sentence:** Tracks sentence length closely (`Mikra 10.81`, `Modern 13.23`, `Hazal 15.05`, `Haskala 16.94`, `Medieval 23.23`), while the within-sentence unique-word ratio peaks in `Modern` (**0.916**) and `Mikra` (**0.913**) and dips in `Medieval` (**0.822**) and `Hazal` (**0.858**) due to repetitive legal/casuistic clauses.

### 3.2 What Does Dependency Tree Depth Mean Linguistically?
Section 4 of the project specification explicitly asks us to reflect on **the linguistic meaning of dependency tree depth** (*"עומקי המשפטים, על פי העץ התחבירי — נסו לחשוב מה משמעותו"*). Our data reveals **three distinct mechanisms** that drive tree depth:

1. **Syntactic Embedding & Hierarchical Complexity (Hypotaxis vs. Parataxis):**
   A flat clause with coordinated predicates (`X and Y and Z`, classic UD head-first coordination) or simple `Subject–Verb–Object` arguments stays shallow, whereas **nested subordination** (relative clauses `acl:relcl` inside adverbial conditionals `advcl` inside clausal complements `ccomp`) and **deeply nested noun phrases** (chained construct states `compound:smixut`, prepositional `nmod` modifiers) push leaves deeper down the dependency tree.
2. **Confounding Effect of Sentence Length — Why Normalization Matters:**
   Raw tree depth correlates strongly with sentence length ($r > 0.9$ across sub-corpora): `Medieval/Rambam` (mean length `41.9`, depth `8.04`) and `Hazal/Tosefta` (length `37.6`, depth `7.62`) sit at the top right of Panel C, while `Hazal/Mishnah` (`10.6`, depth `4.52`) and `Modern/Blogs` (`11.3`, depth `4.37`) sit at the bottom left.
   - To separate **true structural nesting** from mere sentence length, we compute **length-normalized depth** $d / \log_2(n_{\text{words}} + 1)$ alongside **Mean Dependency Distance (MDD)** (a psycholinguistic measure of working-memory load during sentence processing).
   - **Crucial finding:** Even *after* normalizing by $\log_2(\text{length}+1)$, **Medieval Hebrew still has the deepest hierarchical syntax (`1.486`)** and highest MDD (`4.67`), reflecting heavy Arabic-influenced hypotaxis and casuistic embedding. Conversely, **Mikra has the shallowest normalized depth (`1.357`)** and lowest MDD (`2.79`), quantitatively confirming classical Biblical **parataxis** (clauses chained side-by-side with `ו-` rather than deeply nested).
   - **Within Modern Hebrew (Register Effect):** At nearly identical sentence lengths, formal `News` (norm. depth **`1.450`**, `smixut` `982/10k`) and `Literary Original` (**`1.442`**) are markedly deeper per word than informal `Blogs` (**`1.292`**, `smixut` `307/10k`) and `Tapuz Forum` (**`1.357`**).
3. **UD Annotation Convention Caveat:**
   In Universal Dependencies, chained `conj` elements attach to the *first* conjunct (star-like, adding +1 depth), whereas nested `case -> obl -> acl:relcl -> obj -> compound:smixut` chains grow depth linearly. Thus, tree depth is most diagnostic when interpreted jointly with our **Hypotaxis-to-Parataxis ratio** (`subordinate clauses / conj`) and **MDD**.

---

## 4. Morphological Evolution (POS, Inflection, Prefixes & Suffixes)

*Figures:* [fig4_3_pos_and_morph_evolution.png](../results/figures/fig4_3_pos_and_morph_evolution.png) · [fig4_4_syntactic_diachrony.png](../results/figures/fig4_4_syntactic_diachrony.png) · *Tables:* `phase4_pos_distribution.csv`, `phase4_morph_features.csv`

1. **Nominalization & Adjective Expansion:**
   - **Noun-to-Verb ratio** rises from `1.46` (`Hazal`) and `1.80` (`Mikra`) to **`2.20`** (`Modern`), peaking in technical/formal registers (`Medical` **`2.89`**, `News` **`2.74`**) vs. verb-heavy conversational `Blogs` (**`1.21`**).
   - **Adjectives (`ADJ`)** grow monotonically across all 3,000 years: `Mikra` **`2.37%`** → `Hazal` **`4.31%`** → `Medieval` **`4.80%`** → `Haskala` **`6.57%`** → `Modern` **`7.88%`** (`11.03%` in Literary Original, `10.27%` in Medical).
2. **Restructuring of the Verbal Tense System:**
   - In **Mikra**, present-tense *benoni* accounts for only **`2.53%`** of tense-marked verbs (while `49.7%` are tagged `Fut`, combining genuine *yiqtol* with *waw*-consecutive *wayyiqtol* forms whose prefix morphology resembles future tense to a Modern-trained tagger).
   - In **Hazal**, present-tense *benoni* surges **9.3×** to **`23.58%`** (`29.35%` in Mishnah), empirically confirming the Rabbinic crystallization of the tripartite Past/Present/Future system (Segal 1927; Pérez Fernández 1997).
   - In **Modern Hebrew**, Present reaches **`34.79%`** (and **`55.95%`** in `Medical` prose!).
3. **Synthetic → Analytic Morphosyntactic Shift:**
   - **Possessive suffixes on nouns** drop more than **3×** from **`18.19%`** of all nouns in `Mikra` (revived to **`15.73%`** in purist `Haskala`) down to **`5.34%`** in `Modern` (`2.48%` in `Medical`, `2.74%` in `Tapuz`). Simultaneously, the analytic genitive **`של`** explodes **90×**, from `2.5` per 10k words in `Mikra` → `93.9` in `Hazal` (`116.5` in Mishnah) → **`223.1`** in `Modern` (`332.8` in Literary Original).
   - **Direct-object clitic suffixes on verbs** (`מצאתיו`) decline **6.5×** from **`1.63%`** of verbs in `Mikra` down to **`0.25%`** in `Modern`.
   - **Prefix Shifts:** Coordinating `ו-` drops nearly **4×** from **`1,620/10k`** in `Mikra` (over 1 in 6 words!) down to **`436/10k`** in `Modern`. Conversely, the subordinating prefix `ש-` jumps **20×** from `26.5/10k` in `Mikra` (where `אשר` dominates) to `516/10k` in `Hazal` and `676/10k` in `Medieval`, dips in Biblical-purist `Haskala` (`232/10k`), and stabilizes at `391/10k` in `Modern`.

---

## 5. Syntactic Structures & Prepositions (Bridge to Phase 5)

*Figures:* [fig4_4_syntactic_diachrony.png](../results/figures/fig4_4_syntactic_diachrony.png) · [fig4_5_deprel_heatmap.png](../results/figures/fig4_5_deprel_heatmap.png) · [fig4_6_prepositions_diachronic.png](../results/figures/fig4_6_prepositions_diachronic.png) · *Tables:* `phase4_deprel_distribution.csv`, `phase4_preposition_distribution.csv`

1. **Word Order Shift (Biblical VSO → Modern SVO):**
   Measuring explicit `nsubj -> VERB` pairs reveals a dramatic, unambiguous diachronic reversal:
   - `Mikra`: **`35.4%` SV** (`64.6%` VS — canonical verb-initial Biblical syntax)
   - `Hazal`: **`49.6%` SV** (balanced transition)
   - `Medieval`: **`43.5%` SV** (conservative literary/legal VS retention)
   - `Haskala`: **`51.2%` SV** (European SVO competing with Biblical imitation)
   - `Modern`: **`73.3%` SV** (unmistakable SVO, peaking at **`79.4%`** in `Blogs`!)
2. **Parataxis → Hypotaxis:**
   Coordination (`conj`) drops from **`12.2%`** of all tokens in `Mikra` to **`5.34%`** in `Modern`, driving the **Hypotaxis-to-Parataxis ratio** from **`0.439`** (`Mikra`) → `0.861` (`Hazal`) → `0.969` (`Medieval`) → `0.725` (`Haskala` purist dip) → **`1.240`** (`Modern`).
3. **Prepositions (`ב-`, `מ-/מן`, `אל`) — Directly Setting Up §5:**
   - **`ב-` (*b-*, the putting locative preposition)** is the **#1 most frequent preposition in EVERY period** (`479` → `576` → `620` → `664` → `599` per 10k words).
   - **`מ-/מן` (*min*, the removal locative preposition)** stays consistently productive across all 5 periods (`175` → `195` → `245` → `212` → `149` per 10k words).
   - By contrast, Biblical directional **`אל`** drops **12.5×** from `187.8/10k` in `Mikra` to `15.0/10k` in `Modern` (partially absorbed by `ל-` and compound prepositions).
4. **Parser Tagset & Domain-Shift Notes Critical for Phase 5:**
   - DictaBERT's `[BLANK]` lemma rate exhibits a clean historical domain-shift gradient (`Mikra 7.94%` > `Haskala 5.45%` > `Medieval 5.13%` > `Hazal 5.06%` > `Modern 2.53%`), underscoring why Phase 5 must handle `[BLANK]` verb lemmas via root/surface fallback matching.
   - DictaBERT does **not** emit the `nsubj:pass` or `iobj` UD subtypes (`0.0%` across all corpora); passive subjects are labeled `nsubj`, and indirect/locative PP complements are consistently labeled `obl`.

---

## 6. Register & Genre Stratification Within Modern Hebrew

*Figure:* [fig4_7_modern_genres_profile.png](../results/figures/fig4_7_modern_genres_profile.png) · *Table:* `phase4_overview_by_subcorpus.csv`

Modern Hebrew is not monolithic — its 6 genres span a wide linguistic continuum:
- **Formal / Informational (`News`, `Medical`, `Knesset`):** High nominalization (`Noun/Verb` `2.16–2.89`), dense construct chains (`smixut` `898–982/10k`), low `[BLANK]` rates (`1.41%` in Knesset!), and deep normalized trees (`1.41–1.45`).
- **Literary (`Original` vs. `Translated`):** Original Hebrew literature has heavier construct-chain density (`769` vs. `606/10k`), higher `Noun/Verb` (`2.50` vs. `1.94`), and higher `ADJ` rate (`11.0%` vs. `7.9%`), whereas Translated literature shows slightly more verbal/past-tense narrative (`75.8%` Past vs. `64.5%`) and higher `[BLANK]` (`3.58%`) due to transliterated foreign names.
- **Informal CMC (`Blogs`, `Tapuz Forum`):** Shortest clauses (`Blogs` `11.3` words, depth `4.37`, norm. depth `1.292`), strongest SVO (`79.4%` in Blogs), heavy 1st-person pronouns (`38.3%` in Blogs vs. `5.9%` in News), lowest `smixut` (`307/10k`), and highest `Tapuz` `[BLANK]` rate (`3.53%`) from colloquialisms/typos.
