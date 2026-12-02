# Phase 5 (§5): Empirical Evaluation of Doron & Dubnov's (2017) Central Claims

> **Code:** [verb_matcher.py](../src/locative/verb_matcher.py) · [extract_frames.py](../src/locative/extract_frames.py) · [analyze_phase5.py](../src/locative/analyze_phase5.py)
> **Data:** [doron_dubnov_177_verbs.csv](../data/curated/doron_dubnov_177_verbs.csv) · `data/curated/phase5_dd_occurrences.parquet` (**40,567 occurrences**) · [phase5_gold_audit_sample.csv](../results/tables/phase5_gold_audit_sample.csv)
> **Tables:** `results/tables/phase5_*.csv` · **Figures:** `results/figures/fig5_1..4.png`

---

## 1. Methodology & Key Computational Challenge

### 1.1 High-Recall Verb Matching Across Historical Strata
Matching Doron & Dubnov's 177 Biblical Hebrew locative verbs (178 curated rows including the documented `אסר` fn. 33 erratum) across 3,000 years of parsed Hebrew required overcoming two parser challenges:
1. **Orthographic & Diathesis Coverage:** DictaBERT lemmatizes Modern Hebrew verbs in *ktiv male* (e.g., `מילא`, `כיסה`, `ציפה`, `רוקן`, `גירש`) and emits distinct lemmas for passive/middle forms (`מולא`, `התמלא`, `הוגלה`, `נשלח`, `הוסר`, `נמנע`). Following Doron & Dubnov §2.1 — who explicitly include passive and middle verbs because both promote the underlying direct object to subject (`nsubj`) — [verb_matcher.py](../src/locative/verb_matcher.py) links active, plene, and passive/middle forms back to their canonical verb entry.
2. **Biblical Hebrew `[BLANK]` Recovery:** On `mikra__tanakh`, `18.0%` (`11,356 / 63,075`) of `VERB` tokens receive `lex='[BLANK]'` due to archaic *wayyiqtol* and suffixed morphology. A conservative consonantal-stem fallback applied *only* to `[BLANK]` `VERB` tokens raises Tanakh lexicon coverage from **125/178 (70.2%)** to **153/178 (86.0%)**, yielding **40,567 matched occurrences** across all 5 periods (`8,320` Mikra, `10,306` Hazal, `9,855` Medieval, `6,688` Haskala, `5,398` Modern).

### 1.2 Automated Frame A vs. Frame B Disambiguation (Surface-Syntax Identicality)
A fundamental linguistic challenge in Hebrew is that **Frame A** (`מילא מים במיכל`) and **Frame B** (`מילא את המיכל במים`) share the **exact same surface dependency tree**: `VERB → obj (NP1)` + `VERB → obl (P + NP2)`. Purely syntactic patterns therefore cannot separate Frame A from Frame B without semantic argument typing.

To classify occurrences **automatically and with zero verb-label leakage**, [extract_frames.py](../src/locative/extract_frames.py) combines:
1. **Strict Locative Preposition Extraction:** Captures both standalone `case` prepositions (`מן`, `על`, `אל`, `מעל`, `בתוך`, `מתוך`) and cliticized `ADP` prefixes (`ב|מים`, `מ|מים`, fused `בו`/`ממנו`), excluding temporal adjuncts (`TIMEX` NER + temporal nouns) and non-locative dative `ל-` / comitative `עם`.
2. **Unsupervised Distributional `Location-ness` Prior (`phase5_noun_loc_priors.csv`):** Learned across all 2.4M tokens for **10,856 Hebrew noun lemmas** via Empirical Bayes log-odds of appearing under unambiguous spatial prepositions (`אל`, `בתוך`, `מעל`, `תחת`, `לפני`, `סביב`, `אצל`, `ליד`) or `LOC`/`FAC` NER versus appearing as an indefinite bare `obj`.
3. **Syntactic + Semantic Frame Scoring:** Directional prepositions (`אל`, `לתוך`, `מאת`, `מעם`, `מעל`, `מתחת`) mark Location inside the PP → **Frame A**; double-object bare-Locatum clauses (Doron & Dubnov fn. 13) → **Frame B**; symmetric-PP ditransitive clauses (`ב-`, `מן`) contrast `loc_score(obl) - loc_score(obj)` plus definiteness asymmetry (`def obj + indef obl` leans Frame B). Crucially, we exclude people/nations (`PER`, `ישראל`, `מצרים`, `עם`, `גוי`) from Location anchors because Hebrew motion verbs (`גרש`, `הפיץ`, `הגלה`, `הוציא`) routinely move people/nations as the **Locatum**.

---

## 2. Stage 1 Results: Biblical Hebrew (Tanakh) vs. Doron & Dubnov (2017)

*Figure:* [fig5_1_mikra_confusion_and_binyan.png](../results/figures/fig5_1_mikra_confusion_and_binyan.png) · *Tables:* `phase5_stage1_mikra_verbs.csv`, `phase5_stage1_confusion_matrix.csv`

### 2.1 Classification Agreement Matrix (N = 135 Classified Tanakh Verbs)

| Doron & Dubnov Gold \ Automated | Pred `A` | Pred `A/B` | Pred `B` | Row Total | Row Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gold `A`** | **33** | 36 | 6 | 75 | 44.0% |
| **Gold `A/B`** | 12 | **19** | 5 | 36 | 52.8% |
| **Gold `B`** | 7 | 11 | **6** | 24 | 25.0% |
| **Column Total** | 52 | 66 | 17 | **135** | — |

- **3-Class Agreement (`A` / `A/B` / `B`):** Accuracy = **`43.0%`**, Macro-$F_1$ = **`39.5%`**, Weighted-$F_1$ = **`44.0%`** (Class A $F_1 = 52.0\%$, Class A/B $F_1 = 37.3\%$, Class B $F_1 = 29.3\%$).
- **2-Cluster Agreement (`A/(B)` vs. `B`, Doron & Dubnov §8.2 boundary):** Accuracy = **`78.5%`** on `Mikra` (rising to **`84.3%`** on `Modern`!).

### 2.2 Independent Replication of Doron & Dubnov's Morphological (Binyan) Correlation
Even though our automated classifier was **completely blind to verb template (*binyan*)**, the template proportions of our automatically classified Tanakh verb classes closely replicate Doron & Dubnov's (§4–§6) core morphological claim (`fig5_1` Panel B):
- **Auto Class `A`:** **42.3% Causative (*Hif'il*)**, 11.5% Intensive (*Pi'el*), 46.2% Simple (*Pa'al*) — virtually identical to Doron & Dubnov's gold proportions (`42.7% / 10.7% / 46.7%` on these 75 verbs)!
- **Auto Class `A/B`:** **54.5% Simple (*Pa'al*)** (highest Simple share, matching Gold A/B's Simple predominance).
- **Auto Class `B`:** **23.5% Intensive (*Pi'el*)** (>2× Class A's Intensive rate) and low Causative (`17.6%` vs. `42.3%` in A).

### 2.3 Error Analysis: Why Purely Automated BH Classification Caps Around ~43% (3-Class)
Inspecting disagreements reveals **three concrete, linguistically instructive bottlenecks**:
1. **Unvocalized Cross-Binyan & Polysemous Homographs:** Without niqqud, DictaBERT conflates rare B-verb senses with high-frequency non-locative homographs — e.g., `צָפָה` (*watch*, non-locative) vs. `צִפָּה` (*coat/overlay*, B), `כִּפֵּר` (*atone* `על`) vs. `כָּפַר` (*tar*, B), `זִמֵּר` (*sing*) vs. `זָמַר` (*prune*, B), `שָׁחַט` (*slaughter*, A) vs. `שָׁחַט` (*squeeze*, B), and `גָּמַל` (*repay*) vs. `גָּמַל` (*wean*, B). (Eliminating the obvious `יָשַׁב` *sit* vs. `יִשֵּׁב` *populate* collision alone removed 741 spurious tokens.)
2. **Surface-Syntax Identicality & Abstract/Metaphorical Arguments:** In verses like `וַהֲפִצֹתִי אֶת-מִצְרַיִם בַּגּוֹיִם`, both arguments are `GPE`/group nouns, making purely distributional contrast noisy without world knowledge — directly motivating **Phase 8 (LLM semantic role disambiguation)** on our exported 150-sentence audit sample (`phase5_gold_audit_sample.csv`).
3. **Biblical Domain Shift & Data Sparsity:** Many Doron & Dubnov B and A/B verbs occur only 1–5 times in the entire Tanakh, where a single parser error (`7.94%` overall / `18.0%` VERB `[BLANK]` rate) flips a verb's automated label.

---

## 3. Stage 2 Results: Diachronic Evaluation Across All 5 Periods & 6 Modern Genres

*Figures:* [fig5_2_preposition_identity_diachronic.png](../results/figures/fig5_2_preposition_identity_diachronic.png) · [fig5_3_diachronic_class_transitions.png](../results/figures/fig5_3_diachronic_class_transitions.png) · [fig5_4_iconic_verbs_heatmap.png](../results/figures/fig5_4_iconic_verbs_heatmap.png)
*Tables:* `phase5_stage2_diachronic_summary.csv`, `phase5_preposition_identity_by_period.csv`, `phase5_section82_transitions.csv`, `phase5_stage2_modern_genres.csv`, `phase5_iconic_verbs_diachronic.csv`

### 3.1 Strong Empirical Confirmation of Preposition Identity Across 3,000 Years

| Period | Matched BH Verbs (of 178) | Auto A/B Verbs w/ Both PPs | **Auto A/B Shared `ב-`/`מן`** | **Gold A/B Shared `ב-`/`מן`** | Putting: Shared **`ב-`** | Removal: Shared **`מן`** | Gold A/B Putting `% ב-` (Frame A / B) | Gold A/B Removal `% מן` (Frame A / B) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mikra** | 153 | 52 | **69.2%** | **71.4%** | 58.7% | 43.2% | 25.6% / 84.2% | 17.9% / 27.3% |
| **Hazal** | 146 | 53 | **81.1%** | **69.2%** | 68.2% | **51.5%** | 42.6% / 76.9% | 34.5% / 30.8% |
| **Medieval** | 153 | 65 | **80.0%** | **70.6%** | 71.4% | 46.7% | 35.8% / 65.0% | 33.0% / 32.6% |
| **Haskala** | 153 | 70 | **84.3%** | **76.2%** | 78.8% | 47.6% | 38.8% / 73.9% | 27.2% / 26.8% |
| **Modern** | 133 | 43 | **83.7%** | **85.7%** | **85.4%** | 41.4% | **63.0% / 85.2%** | 22.2% / 40.0% |

**Key Findings:**
1. **Preposition Identity Holds Strongly in EVERY Historical Stratum:** Across 3,000 years, **`69.2%–84.3%`** of automatically detected alternating verbs (and **`69.2%–85.7%`** of Doron & Dubnov's gold A/B verbs!) share the exact symmetric preposition (`ב-` or `מן`) in both Frame A and Frame B — rising to **`85.7%`** in Modern Hebrew where DictaBERT parsing is cleanest (`90.0%` in `Modern/news`, `88.9%` in `Modern/literary_translated`, `75.0%` in `Modern/tapuz`).
2. **Putting `ב-` vs. Removal `מן` Asymmetry:** Putting verbs exhibit extraordinarily strong `ב-` identity (reaching **`85.4%`** of alternating putting verbs in Modern Hebrew, with `63.0%` of Frame A and `85.2%` of Frame B complements taking `ב-`). In Biblical Hebrew, Frame A putting verbs often alternate between `ב-` and `על` (*on*, e.g. `עמס על`, `המטיר על`, `הלביש על` — exactly as Doron & Dubnov note in **footnote 22**!), explaining why Mikra Frame A `ב-` is `25.6%` while Frame B `ב-` is `84.2%`. Removal verbs consistently share `מן/מ-` in **`41.4%–51.5%`** of alternating verbs across all 5 eras (with remaining removal clauses using `מעל`, `מתוך`, or `ב-` for spatial location of the event).

### 3.2 Striking Confirmation of Doron & Dubnov §8.2 (Asymmetric Loss of Alternation)
Doron & Dubnov (§8.2, p. 30) make a bold historical prediction:
> *Historically, BH `A/(B)` verbs do not cross over to become `B`-only verbs in Modern Hebrew, and **when alternation is lost, it is always Frame A which is preserved**.*

Our diachronic transition matrix from BH Gold classes to Modern Hebrew (`phase5_section82_transitions.csv`, `fig5_3` Panel A) provides **remarkably strong quantitative confirmation**:
- **BH Gold `A/B` verbs surviving in Modern Hebrew ($n=26$):**
  - **`14 / 26` (`53.8%`)** continue to alternate as `A/B` (e.g., `מילא`, `רוקן`, `זרע`, `ניקה`, `מנע`, `פרק`, `פינה`).
  - Among the **12 verbs where alternation is lost in Modern Hebrew**: **`11 / 12` (`91.7%`!) collapse to Frame A (`A`)** (e.g., `הסיר`, `ירה`, `אסף`, `גזל`, `חשך`, `מחה`), while only **1 (`8.3%`)** appears Frame-B-only!
- **Preservation of the `A/(B)` vs. `B` Boundary:** Across all **91 surviving BH `A/(B)` verbs** (`65 A + 26 A/B`), **`85 / 91` (`93.4%`)** remain in the `A/(B)` cluster in Modern Hebrew (only 6 appear `B`-only, mostly sparse counts).

### 3.3 Iconic Verb Case Studies (`fig5_4_iconic_verbs_heatmap.png`)
- **Stable Frame A:** `זרק` (*throw*) stays pure Frame A across all 5 periods (`14% → 16% → 14% → 0% → 0%` Frame B).
- **Continuous Alternators:** `מילא` (*fill*: `79% → 31% → 44% → 56% → 39%`), `מנע` (*withhold*: `56% → 20% → 29% → 23% → 38%`), `רוקן/הריק` (*empty*: `40%` Haskala, `50%` Modern), and `ניקה` (*clean*: `50% → 33% → 50% → 60%`) alternate robustly across history.
- **Stable/Rising Frame B:** `כיסה` (*cover*, Gold B) rises to **`83%` Frame B** in Modern Hebrew.
- **Collapse toward Frame A:** `הסיר` (*remove*, Gold A/B) stays predominantly Frame A (`20%` Frame B in Modern), matching Doron & Dubnov §8.2 (`הסיר` loses alternation in MH and retains Frame A).
