# Phase 6 (§6): Expanding the Scope Beyond Doron & Dubnov's 177 Locative Verbs

> **Code:** [expand_scope.py](../src/locative/expand_scope.py)
> **Curated Datasets (Feeding Phase 7):** [phase6_expanded_verbs_modern.csv](../data/curated/phase6_expanded_verbs_modern.csv) (`1,008` Modern verbs) · [phase6_expanded_verbs_mikra.csv](../data/curated/phase6_expanded_verbs_mikra.csv) (`684` Mikra verbs)
> **Tables:** `phase6_summary_comparison.csv`, `phase6_new_alternating_modern_top50.csv`, `phase6_new_alternating_examples.csv`, `phase6_dd81_mh_innovations_check.csv`
> **Figures:** [fig6_1_scope_expansion_overview.png](../results/figures/fig6_1_scope_expansion_overview.png) · [fig6_2_new_alternating_verbs_profile.png](../results/figures/fig6_2_new_alternating_verbs_profile.png)

---

## 1. Full-Corpus Verb Classification (Modern Hebrew & Biblical Hebrew)

Applying our verb-agnostic active ditransitive frame extractor to **every valid verb lemma** across all 7 Modern Hebrew genres (`30,000` sentences, `4,960` unique verb lemmas) and the full Tanakh (`23,204` verses, `4,094` unique verb lemmas) classifies every eligible verb ($\text{freq} \ge 10$) into Doron & Dubnov's categories (`Non-Locative/Other`, `Frame A`, `Alternating A/B`, `Frame B`):

| Corpus | Unique Verb Lemmas | Eligible ($\text{freq}\ge 10$) | Non-Locative / Other | Frame `A` | Alternating `A/B` | Frame `B` | **New Non-D&D `A/B`** | New `A/B` Shared `ב-`/`מן` | New `A/B` Shared `ב-` | New `A/B` Shared `מן` |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Modern Hebrew** | 4,960 | **1,008** | 745 (73.9%) | 69 (6.8%) | 181 (18.0%) | 13 (1.3%) | **151** | **84.2%** | 82.7% | 8.6% |
| **Mikra (Tanakh)** | 4,094 | **684** | 477 (69.7%) | 64 (9.4%) | 128 (18.7%) | 15 (2.2%) | **101** | **83.2%** | 76.8% | 31.6% |

### Key Structural Findings
1. **Cross-Period Stability of the Verb Space:** Remarkably, the macro distribution of the entire verbal lexicon is nearly identical between Biblical Hebrew and Modern Hebrew — roughly **70–74%** non-locative, **7–9%** Frame A, **18–19%** appearing in both Frame A and Frame B structures, and **1–2%** Frame B-only.
2. **Independent Generalization of Doron & Dubnov's Intensive (*Pi'el*) Correlation (`fig6_1` Panel C):** Even among **newly discovered Modern Hebrew verbs outside Doron & Dubnov's 177-verb list**, Frame B verbs are overwhelmingly in the **Intensive (*Pi'el*) binyan (`66.7%`)**, versus `42%` in New Frame A and `44%` in New A/B — extending the paper's morphological generalization beyond its original Biblical lexicon!
3. **High Preposition Identity Among Newly Discovered Alternating Verbs (`fig6_1` Panel B):** **`84.2%`** of newly discovered Modern `A/B` verbs (`83.2%` in Mikra) share `ב-` or `מן` across both frames (`67.6%` have the exact same dominant preposition in both frames), mirroring the `90%` rate of Doron & Dubnov's core `A/B` verbs.

---

## 2. Linguistic Characterization of Newly Discovered Alternating Verbs

Filtering the `151` non-D&D Modern Hebrew `A/B` candidates to **high-density ditransitive verbs** ($\text{ditrans\_rate} \ge 15\%$, $n_{\text{ditrans}} \ge 5$, yielding **46 core verbs**, `fig6_2`) and inspecting their extracted Frame A & Frame B argument pairs (`phase6_new_alternating_examples.csv`) reveals **five coherent semantic families** — plus one crucial theoretical caveat regarding Hebrew `ב-`:

### 2.1 Genuine Alternating / Symmetric-Relation Verb Families Outside Doron & Dubnov
1. **Symmetric Exchange & Substitution Verbs (`ב-` Identity):**
   - **`החליף`** (*exchange / replace / swap*, Hif'il, `7 A / 7 B`, `ב-` in both frames: `החליף את X ב-Y` ↔ `החליף את Y ב-X`).
   - *Linguistic explanation:* Directly extends Doron & Dubnov's **symmetric stative relation** theory! Just as `ב-` denotes symmetric spatial co-location (*being together*), in substitution verbs `ב-` links two interchangeable entities in a symmetric equivalence relation, permitting both alignments with identical `ב-`.
2. **Liberation, Exemption & Institutional Removal Verbs (`מן` Identity):**
   - **`שחרר`** (*release / free / exempt*, Pi'el quad., `7 A / 3 B`, **`מן` in BOTH frames**): alternates cleanly between **Frame A** (`שחרר אסיר מהכלא` — Locatum = prisoner, Source = prison) and **Frame B** (`שחרר את הממשלה מצורך / מאחריות` — Location/Person = direct object, removed burden = Locatum)!
   - *Linguistic explanation:* Exact Modern Hebrew structural parallel to Doron & Dubnov's BH removal A/B verbs (`פרק`, `נקה`, `פנה`, `הסיר`), demonstrating that Preposition Identity with `מן` actively extends to abstract/institutional deprivation and exemption.
3. **Insertion, Integration & Assembly Verbs (`ב-` / `לתוך`):**
   - **`הכניס`** (*insert / put into*, Hif'il, `9 A / 7 B`, `לתוך`/`ב`), **`שילב`** (*integrate / combine*, Pi'el, `4 A / 2 B`, `ב-` in both: `שילב היבט במערכת` ↔ `שילב מוצר ב-X`), **`חימם`** (*heat*, Pi'el, `4 A / 5 B`, `ב`/`על`).
4. **Distribution, Allocation & Mobilization Verbs (`ב-` / `מאת`):**
   - **`חילק`** (*divide / distribute*, Pi'el, `4 A / 3 B`), **`גייס`** (*mobilize / raise funds or troops*, Pi'el, `8 A / 3 B`, `ב-`), **`הפחית`** (*reduce*, Hif'il, `3 A / 3 B`, `ב-`), **`הותיר`** (*leave behind*, Hif'il, `6 A / 2 B`, `אחרי`/`ב`), **`שילם`** (*pay*, Pi'el, `8 A / 4 B`, `ב-`).
5. **Legal, Cognitive & Communicative Attribution Verbs (`ב-`):**
   - **`הורשע`** (*convicted of*, Huf'al, `ditrans_rate = 61.5%`, `ב-`), **`מאשים`** (*accuses of*, Pi'el, `ב-`), **`הנהיג`** (*introduced/led*, Hif'il, `ב-`), **`קידם`** (*promoted*, Pi'el, `ב-`), **`הפעיל`** (*activated/applied*, Hif'il, `על`/`ב`).

### 2.2 Clean Newly Discovered Non-Alternating Frame A Verbs (Directed Transfer & Expression)
Among high-density non-D&D verbs restricted cleanly to **Frame A** (`ditrans_rate >= 15%`), we find canonical Modern directed-transfer, investment, and expression verbs:
- **`השקיע`** (*invest*, Hif'il: `9 A / 2 B`, `השקיע כסף בחברה`, `ב-`)
- **`הפנה`** (*direct toward*, Hif'il: `10 A / 0 B`, `הפנה גב/אצבע אל`, `אל`)
- **`עורר`** (*arouse/provoke*, `13 A / 0 B`, `עורר סערה בבית/בארה"ב`, `ב-`)
- **`הביע`** (*express*, Hif'il: `9 A / 0 B`, `הביע חשש/אמון ב-`, `ב-`)
- **`רשם`** (*record/register*, Pa'al: `10 A / 1 B`, `ב-`)
- **`כלל`** (*include*, Pa'al: `3 A / 0 B`, `ב-`)

### 2.3 Check of Doron & Dubnov §8.1 Predicted Modern Hebrew Innovations
Checking the specific Modern Hebrew manner-of-motion verbs highlighted in Doron & Dubnov §8.1 (p. 29) in our 30,000-sentence Modern corpus (`phase6_dd81_mh_innovations_check.csv`):
- **Manner-of-motion locatives emerge cleanly as Frame A with directional PPs:**
  - **`משך`** (*pull*, Pa'al): `14` total, `4/4` Frame A with **`לתוך`** (*into*)!
  - **`גרר`** (*drag*, Pa'al): `13` total, `5/5` Frame A with **`אל`** (*to/toward*)!
  - **`גלגל`** (*roll*, Pi'el quad.): `8` total, `2/2` Frame A with **`על`** (*onto*)!
  - Directly corroborates Doron & Dubnov §8.1's claim that Modern Hebrew (unlike verb-framed BH) freely combines manner-of-motion verbs with directional prepositions!
- **Low corpus frequency of household surface-contact verbs:** Domestic cleaning verbs (`שפשף`, `ניגב`, `קרצף`, `צחצח`, `הבריש`, `טאטא`, `מירק`, `גירף`, `זיקק`, `עיסה`) occur only `0–1` times in our 30k-sentence balanced Modern sample (dominated by news, Knesset, medical, and literary prose) — a clear genre-coverage finding showing why colloquial/domestic corpora or LLM minimal-pair probing (Phase 8) are needed to study low-frequency physical contact verbs.

### 2.4 Crucial Linguistic Discovery: Polysemous Manner/Instrument `ב-` as a False-Alternation Distractor
Inspecting the extracted `top_obl_b` arguments of lower-density non-locative transitive verbs (`דחה` *reject*, `פתר` *solve*, `עיצב` *design*, `השלים` *complete*, `ניצל` *exploit*, `נישק` *kiss*) uncovers an important systematic phenomenon:
- Their `obl(ב-)` dependents in apparent "Frame B" clauses are frequently **Manner / Instrument / Measure adjuncts** (`באופן`, `בצורה`, `במהירות`, `בעדינות`, `בקלות`, `באכזריות`, `בכמות`, `בשיעור`), **NOT** alternating Locatum arguments!
- This empirically validates why **Doron & Dubnov (fn. 7)** devoted substantial argumentation to distinguishing **Locatum `ב-`** from **Instrument/Manner `ב-`**, and demonstrates why Phase 8's **LLM minimal-pair grammaticality probing** is an ideal complement to corpus-driven syntactic discovery.
