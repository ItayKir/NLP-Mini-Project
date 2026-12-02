"""Phase 5 (§5): Extract locative verb argument frames across all 16 parsed shards
and classify occurrences into Frame A vs. Frame B using purely automated syntactic,
distributional, and NER cues (zero verb-label leakage).

Outputs:
  - data/curated/phase5_noun_loc_priors.csv     (unsupervised corpus Location-ness scores)
  - data/curated/phase5_dd_occurrences.parquet  (all matched Doron-Dubnov verb frames)
"""

from __future__ import annotations

import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.locative.verb_matcher import DoronDubnovMatcher

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PARSED_DIR = Path("data/parsed")
CURATED_DIR = Path("data/curated")

SHARD_ORDER = [
    "mikra__tanakh",
    "hazal__mishnah",
    "hazal__tosefta",
    "hazal__midrash_tannaitic",
    "hazal__midrash_aggadah",
    "medieval__rambam",
    "medieval__musar",
    "medieval__thought",
    "haskala__haskala",
    "modern__news",
    "modern__literary_original",
    "modern__literary_translated",
    "modern__kneset",
    "modern__medical",
    "modern__blogs",
    "modern__tapuz",
]

# Temporal nouns to exclude from locative oblique PPs (alongside NER=TIMEX)
TEMPORAL_LEMMAS = {
    "יום", "שנה", "חודש", "שבוע", "שעה", "דקה", "שנייה", "רגע", "לילה", "בוקר",
    "ערב", "צהריים", "עת", "זמן", "תקופה", "שבת", "מועד", "חג", "חורף", "קיץ",
    "אביב", "סתיו", "דור", "עידן", "תחילה", "סוף", "אחרית", "ראשית", "תמיד",
    "עכשיו", "היום", "אתמול", "מחר", "אמש", "שחר", "פעם", "פעמיים", "גיל",
}

# Unambiguous spatial/location prepositions used to learn unsupervised noun Location-ness
PURE_SPATIAL_PREPS = {"אל", "בתוך", "תוך", "לתוך", "מתוך", "לפני", "אחרי", "תחת", "סביב", "אצל", "ליד", "מחוץ", "מעל", "בקרב"}

# True locative prepositions (excluding dative ל, comitative עם, comparative כ, causal בגלל)
LOCATIVE_PREPS = {
    "ב", "מן", "על", "מעל", "אל", "בתוך", "מתוך", "לתוך",
    "תחת", "בין", "מאת", "מעם", "מחוץ", "סביב", "אצל", "ליד", "בקרב", "לפני", "אחרי", "עד",
}

# Prepositions that strongly mark a directional Goal/Source Location in the PP (-> Frame A)
DIRECTIONAL_FRAME_A_PREPS = {"אל", "לתוך", "מאת", "מעם", "לפני", "אחרי", "עד", "תחת", "מחוץ", "מעל"}

# Domain-general, verb-agnostic semantic anchors (NOT conditioned on any verb class!)
# Note: People/nations (ישראל, מצרים, עם, גוי) are EXCLUDED from LOCATION_ANCHORS because
# in Hebrew motion/removal verbs (גרש, הפיץ, הגלה, הוציא, שלח) people/nations are frequently
# the displaced Locatum rather than the Location!
LOCATION_ANCHORS = {
    # Containers, surfaces, architecture, vessels, body parts, land/fields
    "בית", "חדר", "שדה", "מדבר", "ים", "נהר", "נחל", "הר", "גבעה", "עמק", "עיר", "ארץ",
    "דרך", "שער", "חומה", "מזבח", "מקדש", "משכן", "אוהל", "היכל", "חצר", "מחנה", "קבר",
    "כלי", "מיכל", "בור", "באר", "קיר", "שולחן", "כוס", "סל", "ארון", "תיבה", "סיר", "קדרה",
    "חבית", "בקבוק", "שק", "תיק", "כיס", "מחסן", "מטבח", "גג", "רצפה", "קרקע", "אדמה",
    "שמים", "מקום", "אזור", "שטח", "מרכז", "כפר", "רחוב", "שוק", "כרם", "גן", "פרדס", "יער",
    "מרכבה", "עגלה", "ספינה", "אונייה", "מכונית", "רכב", "חלון", "דלת", "פתח", "משקוף",
    "חושן", "אפוד", "מיטה", "כיסא", "ספה", "כלא", "משרד", "מפעל", "בניין", "מבנה",
    "ראש", "פנים", "יד", "כף", "רגל", "גוף", "עור", "עין", "לב", "אוזן", "פה", "שפה",
    "שכם", "צוואר", "גב", "בטן", "זקן", "מצח", "חזה", "ברך", "ירך", "מותן", "נפש",
    "ערוץ", "אתר", "מערכת", "חשבון", "דף", "טבלה", "רשימה", "קובץ",
}

LOCATUM_ANCHORS = {
    # Substances, liquids, granular materials, items, garments, abstract states/afflictions/goods
    "מים", "יין", "שמן", "דם", "אש", "אבן", "עפר", "חול", "מלח", "זהב", "כסף", "נחושת",
    "ברזל", "עץ", "קש", "תבן", "צמר", "פשתן", "חלב", "דבש", "לחם", "אוכל", "מזון", "בשר",
    "פרי", "ענב", "תאנה", "זית", "זרע", "חיטה", "שעורה", "דגן", "קמח", "סולת", "תבואה",
    "יבול", "קציר", "גשם", "מטר", "טל", "שלג", "ברד", "גופרית", "אבק", "לכלוך", "בוץ",
    "צבע", "טיח", "זפת", "כופר", "טפט", "פוך", "בושם", "קטורת", "מנחה", "קרבן", "זבח",
    "טומאה", "עוון", "חטא", "פשע", "אשמה", "כבוד", "הדר", "שמחה", "ששון", "גיל", "ברכה",
    "קללה", "חולי", "מחלה", "נגע", "צרעת", "מגפה", "מכה", "פצע", "דמעה", "זיעה", "רוח",
    "נשמה", "חיים", "כוח", "חכמה", "דעת", "תורה", "מצווה", "משפט", "צדק", "חסד", "אמת",
    "שלל", "בזה", "רכוש", "ממון", "הון", "שכר", "מס", "תרומה", "מעשר", "מתנה", "סחורה",
    "נשק", "חץ", "חרב", "חנית", "אבן", "עול", "משא", "סבל", "עבודה", "חובה", "זכות",
    "ידיעה", "מידע", "חדשה", "מסר", "הודעה", "דבר", "מילה", "קול", "שיר", "תפילה",
    "אור", "חושך", "עשן", "ריח", "אוויר", "גז", "חמצן", "דלק", "חומר", "אבקה", "סם",
    "תרופה", "רעל", "חומר", "פסולת", "אשפה", "זבל", "כביסה", "לבוש", "מדים", "ציוד",
    "חפץ", "מוצר", "כספים", "תקציב", "נתון", "מסמך", "טופס", "בקשה", "שאלה", "תשובה",
}

# Preposition normalization map
FUSED_PREP_MAP = {
    "בו": "ב", "בה": "ב", "בם": "ב", "בהם": "ב", "בהן": "ב", "בך": "ב", "בי": "ב", "בנו": "ב", "בכם": "ב", "בכן": "ב",
    "ממנו": "מן", "ממנה": "מן", "מהם": "מן", "מהן": "מן", "ממך": "מן", "ממני": "מן", "ממנו": "מן", "מאיתנו": "מן", "מכם": "מן", "מכן": "מן", "מני": "מן",
    "עליו": "על", "עליה": "על", "עליהם": "על", "עליהן": "על", "עלי": "על", "עליך": "על", "עלינו": "על", "עליכם": "על",
    "אליו": "אל", "אליה": "אל", "אליהם": "אל", "אליהן": "אל", "אלי": "אל", "אליך": "אל", "אלינו": "אל", "אליכם": "אל",
    "לו": "ל", "לה": "ל", "להם": "ל", "להן": "ל", "לי": "ל", "לך": "ל", "לנו": "ל", "לכם": "ל", "לכן": "ל", "למו": "ל",
    "עמו": "עם", "עמה": "עם", "עמהם": "עם", "עמם": "עם", "עמי": "עם", "עמך": "עם", "עמנו": "עם",
    "איתו": "עם", "איתה": "עם", "איתם": "עם", "איתן": "עם", "איתי": "עם", "איתך": "עם", "איתנו": "עם",
    "תחתיו": "תחת", "תחתיה": "תחת", "תחתיהם": "תחת", "תחתי": "תחת",
    "אחריו": "אחרי", "אחריה": "אחרי", "אחריהם": "אחרי", "אחרי": "אחרי",
    "לפניו": "לפני", "לפניה": "לפני", "לפניהם": "לפני", "לפני": "לפני",
    "בתוכו": "בתוך", "בתוכה": "בתוך", "בתוכם": "בתוך", "מתוכו": "מתוך", "מתוכה": "מתוך", "מתוכם": "מתוך",
    "מעליו": "מעל", "מעליה": "מעל", "מעליהם": "מעל", "מעליך": "מעל", "מעלי": "מעל",
    "מאיתו": "מאת", "מאתו": "מאת", "מאתה": "מאת", "מאתם": "מאת", "מאתי": "מאת", "מאתך": "מאת",
    "מעמו": "מעם", "מעמה": "מעם", "מעמם": "מעם", "מעמי": "מעם", "מעמך": "מעם",
}


def normalize_prep(raw_prep: str) -> str:
    p = raw_prep.strip()
    if p in FUSED_PREP_MAP:
        return FUSED_PREP_MAP[p]
    if p in ("מ", "מן", "מ-"):
        return "מן"
    if p in ("ב", "ב-"):
        return "ב"
    if p in ("ל", "ל-"):
        return "ל"
    if p in ("כ", "כמו", "כ-"):
        return "כ"
    if p in ("על", "אל", "עם", "בין", "עד", "תחת", "אחרי", "לפני", "בתוך", "מתוך", "לתוך", "מעל", "מאת", "מעם", "סביב", "ליד", "אצל", "מחוץ", "בקרב", "נגד", "בעד", "למען", "בגלל", "בלי", "ללא", "דרך"):
        return p
    if p == "אחר":
        return "אחרי"
    if p == "תוך":
        return "בתוך"
    return p


def get_obl_preposition(
    tok_idx: int,
    tokens: list[dict],
    children_map: dict[int, list[int]],
) -> tuple[str, bool]:
    """Extract canonical preposition for an `obl` token.

    Returns (prep_canonical, is_fused_pron_prep).
    Handles both standalone `case` child tokens AND cliticized ADP prefixes.
    """
    t = tokens[tok_idx]
    # 1. Check standalone `case` children first (including compound prepositions like מעל, מתוך, בתוך, על פני)
    case_children = [
        c for c in children_map.get(tok_idx, ())
        if tokens[c]["dep_func"] in ("case", "mark") or (tokens[c]["pos"] == "ADP" and tokens[c]["dep_func"].startswith("case"))
    ]
    if case_children:
        # Sort by token order
        case_children.sort()
        parts = []
        for c in case_children:
            ct = tokens[c]
            val = ct["lex"] if (ct["lex"] and ct["lex"] != "[BLANK]") else ct["token"]
            # Handle cliticized compound case like 'מ|על' or 'ב|תוך'
            seg = ct["seg"]
            if "|" in seg:
                pref_part, stem = seg.split("|", 1)
                if "מ" in pref_part and stem in ("על", "תוך", "תחת", "את", "עם", "חוץ", "אחורי", "פני"):
                    parts.append("מ" + stem)
                    continue
                if "ב" in pref_part and stem in ("תוך", "קרב"):
                    parts.append("ב" + stem)
                    continue
                if "ל" in pref_part and stem in ("תוך", "פני", "יד"):
                    parts.append("ל" + stem)
                    continue
            parts.append(val)
        joined = "".join(parts) if len(parts) == 2 and parts[0] in ("מ", "ב", "ל") else parts[0]
        return normalize_prep(joined), False

    # 2. Check fused pronominal preposition token (e.g. בו, ממנו, עליו, אליו)
    surf = t["token"]
    lex = t["lex"]
    if surf in FUSED_PREP_MAP:
        return FUSED_PREP_MAP[surf], True
    if lex in FUSED_PREP_MAP:
        return FUSED_PREP_MAP[lex], True

    # 3. Check cliticized ADP prefix on the obl token itself (seg='ב|מים', prefixes='DET|ADP')
    prefs = t["prefixes"]
    seg = t["seg"]
    if "ADP" in prefs:
        if "|" in seg:
            pref_part, stem = seg.split("|", 1)
            # Check compound locatives like 'בתוך', 'מעל'
            if "מ" in pref_part:
                if stem == "על":
                    return "מעל", False
                if stem == "תוך":
                    return "מתוך", False
                return "מן", False
            if "ב" in pref_part:
                if stem == "תוך":
                    return "בתוך", False
                return "ב", False
            if "ל" in pref_part:
                if stem == "תוך":
                    return "לתוך", False
                return "ל", False
            if "כ" in pref_part:
                return "כ", False
        else:
            # Fused PRON/ADP without pipe
            if surf.startswith("ב"):
                return "ב", True
            if surf.startswith("מ"):
                return "מן", True
            if surf.startswith("ל"):
                return "ל", True
            if surf.startswith("כ"):
                return "כ", True

    return "", False


def build_unsupervised_noun_loc_priors() -> dict[str, float]:
    """Learn an empirical Location-ness score in [-1, +1] for every noun lemma
    directly from the 2.4M parsed tokens (unsupervised, verb-agnostic).

    A noun's Location-ness reflects:
      - How often it appears in `obl` with pure spatial prepositions (אל, בתוך,
        מעל, תחת, לפני, אחרי, סביב, אצל, ליד, מתוך, לתוך) or tagged LOC/GPE/FAC
      - Versus how often it appears as an indefinite `obj` (prototypical theme/locatum)
    """
    spatial_cnt: Counter[str] = Counter()
    indef_obj_cnt: Counter[str] = Counter()
    total_noun_cnt: Counter[str] = Counter()

    for shard in SHARD_ORDER:
        t_df = pd.read_parquet(
            PARSED_DIR / f"{shard}__tokens.parquet",
            columns=["sent_id", "tok_idx", "token", "lex", "pos", "dep_head_idx", "dep_func", "seg", "prefixes", "ner"],
        )
        # Fast vectorized pass for NER LOC/GPE/FAC and indefinite obj
        is_nom = t_df["pos"].isin(["NOUN", "PROPN"])
        nom = t_df[is_nom]
        valid_lex = nom["lex"].where(nom["lex"] != "[BLANK]", nom["token"])

        total_noun_cnt.update(valid_lex.tolist())

        # NER LOC/GPE/FAC bonus
        loc_ner = valid_lex[nom["ner"].astype(str).str.endswith(("LOC", "GPE", "FAC"))]
        spatial_cnt.update(loc_ner.tolist())
        spatial_cnt.update(loc_ner.tolist())  # weight 2x

        # Indefinite direct object (obj without DET prefix and not PROPN)
        indef_obj_mask = (nom["dep_func"] == "obj") & (nom["pos"] == "NOUN") & (~nom["prefixes"].astype(str).str.contains("DET", regex=False))
        indef_obj_cnt.update(valid_lex[indef_obj_mask].tolist())

        # Pure spatial prepositions: standalone case child whose lex is in PURE_SPATIAL_PREPS
        case_rows = t_df[
            (t_df["dep_func"] == "case")
            & (t_df["lex"].isin(PURE_SPATIAL_PREPS) | t_df["token"].isin(PURE_SPATIAL_PREPS))
        ][["sent_id", "dep_head_idx"]].rename(columns={"dep_head_idx": "tok_idx"})
        if not case_rows.empty:
            spatial_heads = case_rows.merge(
                nom[["sent_id", "tok_idx", "lex", "token"]],
                on=["sent_id", "tok_idx"],
                how="inner",
            )
            sp_lex = spatial_heads["lex"].where(spatial_heads["lex"] != "[BLANK]", spatial_heads["token"])
            spatial_cnt.update(sp_lex.tolist())

    # Compute smoothed log-odds Location-ness score
    priors: dict[str, float] = {}
    rows_out = []
    # Global baseline rates
    tot_sp = sum(spatial_cnt.values())
    tot_io = sum(indef_obj_cnt.values())
    tot_all = sum(total_noun_cnt.values())
    base_sp = tot_sp / max(tot_all, 1)
    base_io = tot_io / max(tot_all, 1)

    alpha = 5.0  # Empirical Bayes smoothing
    for lem, tot in total_noun_cnt.items():
        if tot < 5:
            continue
        sp = spatial_cnt.get(lem, 0)
        io = indef_obj_cnt.get(lem, 0)
        p_sp = (sp + alpha * base_sp) / (tot + alpha)
        p_io = (io + alpha * base_io) / (tot + alpha)
        # Positive = more spatial/location-like; Negative = more indefinite-theme/locatum-like
        score = math.log((p_sp / max(base_sp, 1e-6)) / (p_io / max(base_io, 1e-6)))
        score = max(-2.5, min(2.5, score))
        priors[lem] = round(score, 4)
        if tot >= 30:
            rows_out.append({
                "lemma": lem,
                "total_count": tot,
                "spatial_count": sp,
                "indef_obj_count": io,
                "loc_prior": round(score, 4),
            })

    rows_out.sort(key=lambda r: -r["loc_prior"])
    pd.DataFrame(rows_out).to_csv(CURATED_DIR / "phase5_noun_loc_priors.csv", index=False, encoding="utf-8-sig")
    print(f"Learned unsupervised Location-ness priors for {len(priors):,} noun lemmas (saved top {len(rows_out):,} with freq>=30).")
    return priors


def noun_location_score(
    lemma: str,
    pos: str,
    ner: str,
    is_def: bool,
    has_poss_suff: bool,
    is_clitic_pron: bool,
    loc_priors: dict[str, float],
) -> float:
    """Compute a verb-agnostic Location-ness score for an argument NP.

    Positive => Location-like (container, place, surface, body part, recipient).
    Negative => Locatum-like (substance, liquid, material, theme, abstract object).
    """
    score = 0.0
    if lemma in LOCATION_ANCHORS:
        score += 1.8
    if lemma in LOCATUM_ANCHORS:
        score -= 1.8

    # Unsupervised distributional prior (scaled to [-1.25, +1.25])
    if lemma in loc_priors:
        score += 0.55 * loc_priors[lemma]

    # NER signal (only true physical locations LOC/FAC get strong Location bonus;
    # PER/GPE/ORG are neutral because people/nations are routinely moved as Locatums!)
    ner_clean = ner[2:] if ner.startswith(("B-", "I-")) else ner
    if ner_clean in ("LOC", "FAC"):
        score += 1.6
    elif ner_clean == "GPE":
        score += 0.35

    # Definiteness mild signal
    if is_def or has_poss_suff:
        score += 0.15
    elif pos == "NOUN":
        score -= 0.15

    return score


def classify_occurrence_frame(
    obj_info: dict | None,
    obl_info: dict | None,
    has_double_obj: bool,
    is_passive: bool,
    loc_priors: dict[str, float],
) -> tuple[str, float, str]:
    """Classify a single verb occurrence into ('Frame_A', 'Frame_B', or 'Ambiguous').

    Returns (predicted_frame, confidence_score, decision_reason).
    Sign convention: margin > 0 => Frame A; margin < 0 => Frame B.
    """
    # Case 1: Double object with indefinite second object & no locative PP (Doron & Dubnov fn 13)
    if has_double_obj and obl_info is None:
        return "Frame_B", 1.2, "double_obj_bare_locatum"

    # Case 2: Complete ditransitive frame (both obj/passive-subj and locative obl present!)
    if obj_info is not None and obl_info is not None:
        prep = obl_info["prep"]

        # Unambiguous directional prepositions mark Location in the PP => Frame A
        if prep in DIRECTIONAL_FRAME_A_PREPS:
            return "Frame_A", 2.0, f"directional_prep({prep})"

        # Compute Location-ness contrast: loc(obl) - loc(obj)
        s_obj = noun_location_score(
            obj_info["lex"], obj_info["pos"], obj_info["ner"],
            obj_info["is_def"], obj_info["has_poss"], obj_info["is_clitic"],
            loc_priors,
        )
        s_obl = noun_location_score(
            obl_info["lex"], obl_info["pos"], obl_info["ner"],
            obl_info["is_def"], obl_info["has_poss"], obl_info["is_clitic"],
            loc_priors,
        )
        margin = s_obl - s_obj

        # Extra definiteness contrast bonus (classic Frame B: def Location obj + indef Locatum obl)
        if obj_info["is_def"] and not obl_info["is_def"] and obl_info["pos"] == "NOUN":
            margin -= 0.45
        elif not obj_info["is_def"] and obj_info["pos"] == "NOUN" and obl_info["is_def"]:
            margin += 0.45

        # Prepositions על / בתוך / מתוך lean moderately toward Location in PP (Frame A)
        if prep in ("על", "בתוך", "מתוך", "בין", "סביב", "ליד", "אצל", "בקרב"):
            margin += 0.6

        if margin >= 0.30:
            return "Frame_A", round(abs(margin), 3), f"ditrans_loc_contrast({s_obl:.2f}>{s_obj:.2f})"
        elif margin <= -0.35:
            return "Frame_B", round(abs(margin), 3), f"ditrans_loc_contrast({s_obj:.2f}>{s_obl:.2f})"
        else:
            return "Ambiguous", round(abs(margin), 3), f"ditrans_tie({s_obl:.2f}~{s_obj:.2f})"

    # Case 3: Partial frame — Direct object (or passive subject) only, no locative PP
    # Require high confidence so bare transitive clauses don't drown out true ditransitive frames!
    if obj_info is not None and obl_info is None:
        if obj_info["is_clitic"] or obj_info["pos"] in ("PRON", "PROPN"):
            return "Ambiguous", 0.0, "partial_pron_propn_obj"
        s_obj = noun_location_score(
            obj_info["lex"], obj_info["pos"], obj_info["ner"],
            obj_info["is_def"], obj_info["has_poss"], False,
            loc_priors,
        )
        if s_obj >= 1.55:
            return "Frame_B", round(s_obj, 3), f"partial_obj_is_location({s_obj:.2f})"
        elif s_obj <= -1.25:
            return "Frame_A", round(abs(s_obj), 3), f"partial_obj_is_locatum({s_obj:.2f})"
        return "Ambiguous", round(abs(s_obj), 3), f"partial_obj_uncertain({s_obj:.2f})"

    # Case 4: Partial frame — Oblique PP only (direct object elided/missing)
    if obl_info is not None and obj_info is None:
        prep = obl_info["prep"]
        if prep in DIRECTIONAL_FRAME_A_PREPS:
            return "Frame_A", 1.5, f"partial_obl_directional({prep})"
        if obl_info["is_clitic"] or obl_info["pos"] == "PRON":
            return "Ambiguous", 0.0, "partial_pron_obl"
        s_obl = noun_location_score(
            obl_info["lex"], obl_info["pos"], obl_info["ner"],
            obl_info["is_def"], obl_info["has_poss"], False,
            loc_priors,
        )
        if s_obl >= 1.20:
            return "Frame_A", round(s_obl, 3), f"partial_obl_is_location({s_obl:.2f})"
        elif s_obl <= -1.35:
            return "Frame_B", round(abs(s_obl), 3), f"partial_obl_is_locatum({s_obl:.2f})"
        return "Ambiguous", round(abs(s_obl), 3), f"partial_obl_uncertain({s_obl:.2f})"

    return "Ambiguous", 0.0, "no_internal_args"


def is_definite_arg(tok_idx: int, tokens: list[dict], children_map: dict[int, list[int]]) -> bool:
    t = tokens[tok_idx]
    if t["pos"] in ("PROPN", "PRON") or t["has_suffix"]:
        return True
    if "DET" in t["prefixes"]:
        return True
    for c in children_map.get(tok_idx, ()):
        ct = tokens[c]
        if ct["dep_func"] in ("case:acc", "det"):
            return True
        # Definite smixut chain inherits definiteness from its final nomen rectum
        if ct["dep_func"] == "compound:smixut":
            if "DET" in ct["prefixes"] or ct["pos"] == "PROPN" or ct["has_suffix"]:
                return True
    return False


def extract_shard_occurrences(
    shard: str,
    matcher: DoronDubnovMatcher,
    loc_priors: dict[str, float],
) -> list[dict]:
    s_df = pd.read_parquet(PARSED_DIR / f"{shard}__sents.parquet", columns=["sent_id", "period", "subcorpus", "text"])
    t_df = pd.read_parquet(
        PARSED_DIR / f"{shard}__tokens.parquet",
        columns=["sent_id", "tok_idx", "token", "lex", "pos", "dep_head_idx", "dep_func", "seg", "prefixes", "has_suffix", "tense", "ner"],
    )

    sent_meta = dict(zip(s_df["sent_id"], zip(s_df["period"], s_df["subcorpus"], s_df["text"])))

    # Group tokens by sentence using contiguous boundaries for speed
    sid_arr = t_df["sent_id"].values
    change_pts = np.flatnonzero(sid_arr[1:] != sid_arr[:-1]) + 1
    starts = np.concatenate(([0], change_pts))
    ends = np.concatenate((change_pts, [len(t_df)]))

    # Pre-convert columns to Python lists once (orders of magnitude faster than iterrows)
    c_tok_idx = t_df["tok_idx"].tolist()
    c_token = t_df["token"].tolist()
    c_lex = t_df["lex"].tolist()
    c_pos = t_df["pos"].astype(str).tolist()
    c_head = t_df["dep_head_idx"].tolist()
    c_dep = t_df["dep_func"].astype(str).tolist()
    c_seg = t_df["seg"].tolist()
    c_pref = t_df["prefixes"].astype(str).tolist()
    c_suff = t_df["has_suffix"].tolist()
    c_tense = t_df["tense"].astype(str).tolist()
    c_ner = t_df["ner"].astype(str).tolist()

    records: list[dict] = []

    for st, en in zip(starts, ends):
        # Quick pre-check: does this sentence contain any matching DD verb?
        matched_verbs: list[tuple[int, object, str]] = []
        for k in range(st, en):
            if c_pos[k] == "VERB":
                ent, tier = matcher.match(c_lex[k], c_token[k], c_seg[k], c_pos[k])
                if ent is not None:
                    matched_verbs.append((k - st, ent, tier))
        if not matched_verbs:
            continue

        sid = str(sid_arr[st])
        period, subcorpus, text = sent_meta[sid]

        # Materialize lightweight token list & children adjacency map for this sentence only
        sent_tokens = [
            {
                "tok_idx": c_tok_idx[k],
                "token": c_token[k],
                "lex": c_lex[k],
                "pos": c_pos[k],
                "dep_head_idx": c_head[k],
                "dep_func": c_dep[k],
                "seg": c_seg[k],
                "prefixes": c_pref[k],
                "has_suffix": c_suff[k],
                "tense": c_tense[k],
                "ner": c_ner[k],
            }
            for k in range(st, en)
        ]
        children_map: dict[int, list[int]] = defaultdict(list)
        for i_local, tok in enumerate(sent_tokens):
            h = tok["dep_head_idx"]
            if 0 <= h < len(sent_tokens):
                children_map[h].append(i_local)

        for v_idx, ent, tier in matched_verbs:
            v_tok = sent_tokens[v_idx]
            kids = children_map.get(v_idx, [])

            # 1. Direct objects (obj)
            obj_kids = [c for c in kids if sent_tokens[c]["dep_func"] == "obj"]
            has_double_obj = False
            obj_info: dict | None = None

            if len(obj_kids) >= 2:
                # Check if one is definite and one is indefinite (Frame B bare locatum!)
                defs = [is_definite_arg(c, sent_tokens, children_map) for c in obj_kids]
                if any(defs) and not all(defs):
                    has_double_obj = True
                # Primary obj = first definite one (or first)
                primary_c = next((c for c, d in zip(obj_kids, defs) if d), obj_kids[0])
                ot = sent_tokens[primary_c]
                obj_info = {
                    "token": ot["token"],
                    "lex": ot["lex"] if ot["lex"] != "[BLANK]" else ot["token"],
                    "pos": ot["pos"],
                    "ner": ot["ner"],
                    "is_def": is_definite_arg(primary_c, sent_tokens, children_map),
                    "has_poss": ot["has_suffix"],
                    "is_clitic": False,
                    "source": "obj",
                }
            elif len(obj_kids) == 1:
                oc = obj_kids[0]
                ot = sent_tokens[oc]
                obj_info = {
                    "token": ot["token"],
                    "lex": ot["lex"] if ot["lex"] != "[BLANK]" else ot["token"],
                    "pos": ot["pos"],
                    "ner": ot["ner"],
                    "is_def": is_definite_arg(oc, sent_tokens, children_map),
                    "has_poss": ot["has_suffix"],
                    "is_clitic": False,
                    "source": "obj",
                }
            elif v_tok["has_suffix"]:
                # Verbal direct-object clitic suffix (e.g. וירגמוהו, מלאוה, משחתיו)
                obj_info = {
                    "token": "<CLITIC_OBJ>",
                    "lex": "<CLITIC_OBJ>",
                    "pos": "PRON",
                    "ner": "O",
                    "is_def": True,
                    "has_poss": False,
                    "is_clitic": True,
                    "source": "verb_suffix",
                }
            elif ent.is_passive_form:
                # Passive/middle verb: grammatical nsubj is the underlying direct object!
                subj_kids = [c for c in kids if sent_tokens[c]["dep_func"] in ("nsubj", "nsubj:pass")]
                if subj_kids:
                    sc = subj_kids[0]
                    st_tok = sent_tokens[sc]
                    obj_info = {
                        "token": st_tok["token"],
                        "lex": st_tok["lex"] if st_tok["lex"] != "[BLANK]" else st_tok["token"],
                        "pos": st_tok["pos"],
                        "ner": st_tok["ner"],
                        "is_def": is_definite_arg(sc, sent_tokens, children_map),
                        "has_poss": st_tok["has_suffix"],
                        "is_clitic": False,
                        "source": "passive_nsubj",
                    }

            # 2. Oblique / Prepositional complements (obl), excluding pure temporal adjuncts
            obl_candidates: list[dict] = []
            for c in kids:
                ct = sent_tokens[c]
                if ct["dep_func"] not in ("obl", "iobj"):
                    continue
                c_lex_eff = ct["lex"] if ct["lex"] != "[BLANK]" else ct["token"]
                # Filter out temporal adjuncts (TIMEX NER or temporal noun)
                if ct["ner"].endswith("TIMEX") or c_lex_eff in TEMPORAL_LEMMAS:
                    continue
                prep, is_fused = get_obl_preposition(c, sent_tokens, children_map)
                if not prep or prep not in LOCATIVE_PREPS:
                    continue
                obl_candidates.append({
                    "token": ct["token"],
                    "lex": c_lex_eff,
                    "pos": ct["pos"],
                    "ner": ct["ner"],
                    "prep": prep,
                    "is_def": is_definite_arg(c, sent_tokens, children_map) or is_fused,
                    "has_poss": ct["has_suffix"],
                    "is_clitic": is_fused,
                })

            # Prefer canonical locative prepositions (ב, מן, על, אל, ל, בתוך, מתוך, מעל) if multiple obl children exist
            PRIORITY_PREPS = {"ב": 0, "מן": 0, "על": 1, "מעל": 1, "אל": 1, "בתוך": 1, "מתוך": 1, "לתוך": 1, "ל": 2, "תחת": 2, "בין": 2, "מאת": 2, "מעם": 2}
            obl_info: dict | None = None
            if obl_candidates:
                obl_candidates.sort(key=lambda d: PRIORITY_PREPS.get(d["prep"], 5))
                obl_info = obl_candidates[0]

            pred_frame, conf, reason = classify_occurrence_frame(
                obj_info=obj_info,
                obl_info=obl_info,
                has_double_obj=has_double_obj,
                is_passive=ent.is_passive_form,
                loc_priors=loc_priors,
            )

            frame_completeness = (
                "ditransitive" if (obj_info is not None and obl_info is not None)
                else "double_obj" if has_double_obj
                else "partial_obj" if obj_info is not None
                else "partial_obl" if obl_info is not None
                else "none"
            )

            records.append({
                "period": period,
                "subcorpus": subcorpus,
                "shard": shard,
                "sent_id": sid,
                "verb_tok_idx": v_idx,
                "verb_surface": v_tok["token"],
                "verb_lex": v_tok["lex"],
                "verb_tense": v_tok["tense"],
                "match_tier": tier,
                "is_passive": ent.is_passive_form,
                "dd_id": ent.dd_id,
                "dd_lemma": ent.lemma_bh,
                "dd_gloss": ent.gloss,
                "dd_paper_class": ent.paper_class,
                "dd_cluster": ent.cluster,
                "dd_template": ent.template,
                "dd_direction": ent.direction,
                "frame_completeness": frame_completeness,
                "obj_source": obj_info["source"] if obj_info else "",
                "obj_lex": obj_info["lex"] if obj_info else "",
                "obj_pos": obj_info["pos"] if obj_info else "",
                "obj_ner": obj_info["ner"] if obj_info else "",
                "obj_def": obj_info["is_def"] if obj_info else False,
                "obl_prep": obl_info["prep"] if obl_info else "",
                "obl_lex": obl_info["lex"] if obl_info else "",
                "obl_pos": obl_info["pos"] if obl_info else "",
                "obl_ner": obl_info["ner"] if obl_info else "",
                "obl_def": obl_info["is_def"] if obl_info else False,
                "pred_frame": pred_frame,
                "pred_conf": conf,
                "pred_reason": reason,
                "text": text,
            })

    return records


def main() -> None:
    CURATED_DIR.mkdir(parents=True, exist_ok=True)
    matcher = DoronDubnovMatcher()
    loc_priors = build_unsupervised_noun_loc_priors()

    all_records: list[dict] = []
    for shard in SHARD_ORDER:
        recs = extract_shard_occurrences(shard, matcher, loc_priors)
        n_di = sum(1 for r in recs if r["frame_completeness"] == "ditransitive")
        n_fa = sum(1 for r in recs if r["pred_frame"] == "Frame_A")
        n_fb = sum(1 for r in recs if r["pred_frame"] == "Frame_B")
        print(f"  {shard:<28s}: {len(recs):>6,d} hits | ditrans={n_di:>5,d} | FrameA={n_fa:>5,d} | FrameB={n_fb:>5,d}")
        all_records.extend(recs)

    out_df = pd.DataFrame(all_records)
    out_path = CURATED_DIR / "phase5_dd_occurrences.parquet"
    out_df.to_parquet(out_path, index=False, compression="zstd")
    print(f"\nSaved {len(out_df):,} total Doron-Dubnov verb occurrences to {out_path}")

    # Quick summary by period
    print("\n=== OCCURRENCES SUMMARY BY PERIOD ===")
    for p in ["Mikra", "Hazal", "Medieval", "Haskala", "Modern"]:
        sub = out_df[out_df["period"] == p]
        print(
            f"  {p:<9s}: hits={len(sub):>6,d} | unique DD verbs={sub['dd_id'].nunique():>3d}/178 | "
            f"ditrans={int((sub['frame_completeness']=='ditransitive').sum()):>5,d} | "
            f"FrameA={int((sub['pred_frame']=='Frame_A').sum()):>5,d} | "
            f"FrameB={int((sub['pred_frame']=='Frame_B').sum()):>5,d}"
        )


if __name__ == "__main__":
    main()
