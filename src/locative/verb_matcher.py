"""High-recall, binyan-aware matcher for Doron & Dubnov's (2017) 177 locative verbs.

Handles:
  1. Active BH unvocalized and Modern Hebrew plene (ktiv male) lemmas from
     data/curated/doron_dubnov_177_verbs.csv.
  2. Passive and middle diathesis lemmas (Nif'al, Pu'al, Hitpa'el, Huf'al)
     and participial lemmas (since DictaBERT sometimes lemmatizes participles
     as e.g. 'ממלא', and Doron & Dubnov §2.1 explicitly include passive/middle
     occurrences because both target the direct object).
  3. Consonantal-stem fallback specifically for tokens where DictaBERT outputs
     pos='VERB' with lex='[BLANK]' (18.0% of Biblical Hebrew VERB tokens!).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

LEXICON_CSV = Path("data/curated/doron_dubnov_177_verbs.csv")

# Manual high-precision supplement of passive/middle/irregular DictaBERT lemmas
# (e.g. hollow/defective/weak roots where simple string rules miss forms)
EXTRA_PASSIVE_MIDDLE_LEMMAS: dict[tuple[str, str], list[str]] = {
    ("הרים", "Causative"): ["הורם", "מורם", "מרים"],
    ("העלה", "Causative"): ["הועלה", "מועלה", "מעלה"],
    ("הוריד", "Causative"): ["הורד", "מורד", "מוריד"],
    ("הביא", "Causative"): ["הובא", "מובא", "מביא"],
    ("הגיש", "Causative"): ["הוגש", "מוגש", "מגיש"],
    ("הטיל", "Causative"): ["הוטל", "מוטל", "מטיל"],
    ("הקים", "Causative"): ["הוקם", "מוקם", "מקים"],
    ("הניח", "Causative"): ["הונח", "מונח", "מניח"],
    ("השאיר", "Causative"): ["הושאר", "מושאר", "משאיר"],
    ("הפיץ", "Causative"): ["הופץ", "מופץ", "מפיץ"],
    ("העמיד", "Causative"): ["הועמד", "מועמד", "מעמיד"],
    ("הציב", "Causative"): ["הוצב", "מוצב", "מציב"],
    ("הציג", "Causative"): ["הוצג", "מוצג", "מציג"],
    ("הטביע", "Causative"): ["הוטבע", "מוטבע", "מטביע"],
    ("הושיב", "Causative"): ["הושב", "מושב", "מושיב"],
    ("השכיב", "Causative"): ["הושכב", "מושכב", "משכיב"],
    ("הדביק", "Causative"): ["הודבק", "מודבק", "מדביק"],
    ("החביא", "Causative"): ["הוחבא", "מוחבא", "מחביא"],
    ("הסתיר", "Causative"): ["הוסתר", "מוסתר", "מסתיר"],
    ("הליט", "Causative"): ["הולט", "מליט"],
    ("הניס", "Causative"): ["הובס", "מניס"],
    ("האביד", "Causative"): ["הואבד", "מאביד"],
    ("הבדיל", "Causative"): ["הובדל", "מובדל", "מבדיל"],
    ("החסיר", "Causative"): ["הוחסר", "מחסיר"],
    ("העביר", "Causative"): ["הועבר", "מועבר", "מעביר"],
    ("המיש", "Causative"): ["ממיש"],
    ("העתיק", "Causative"): ["הועתק", "מועתק", "מעתיק"],
    ("הגלה", "Causative"): ["הוגלה", "מוגלה", "מגלה"],
    ("השליך", "Causative"): ["הושלך", "מושלך", "משליך"],
    ("הדיח", "Causative"): ["הודח", "מודח", "מדיח"],
    ("הוציא", "Causative"): ["הוצא", "מוצא", "מוציא"],
    ("הכרית", "Causative"): ["הוכרת", "נכרת", "מכרית"],
    ("הרחיק", "Causative"): ["הורחק", "מורחק", "מרחיק"],
    ("הזיל", "Causative"): ["מזיל"],
    ("הפיל", "Causative"): ["הופל", "מופל", "מפיל"],
    ("הטה", "Causative"): ["הוטה", "מוטה", "מטה"],
    ("הסב", "Causative"): ["הוסב", "מוסב", "מסב"],
    ("הסיע", "Causative"): ["הוסע", "מוסע", "מסיע"],
    ("הלביש", "Causative"): ["הולבש", "מולבש", "מלביש"],
    ("הזה", "Causative"): ["הוזה", "מזה"],
    ("המטיר", "Causative"): ["הומטר", "ממטיר"],
    ("הסיר", "Causative"): ["הוסר", "מוסר", "מסיר"],
    ("הפשיט", "Causative"): ["הופשט", "מופשט", "מפשיט"],
    ("הריק", "Causative"): ["הורק", "מורק", "מריק", "רוקן", "מרוקן", "התרוקן"],
    ("הקצה", "Causative"): ["הוקצה", "מוקצה", "מקצה"],
    ("האכיל", "Causative"): ["הואכל", "מאכיל"],
    ("השקה", "Causative"): ["הושקה", "מושקה", "משקה"],
    ("הנעיל", "Causative"): ["הונעל", "מנעיל"],
    # Intensive passive/middle/participle
    ("מלא", "Intensive"): ["מולא", "ממלא", "ממולא", "התמלא", "נמלא"],
    ("גלח", "Intensive"): ["גולח", "מגלח", "מגולח", "התגלח"],
    ("חטא", "Intensive"): ["חוטא", "מחטא", "התחטא"],
    ("נקה", "Intensive"): ["נוקה", "מנקה", "מנוקה", "התנקה"],
    ("כבס", "Intensive"): ["כובס", "מכבס", "מכובס"],
    ("פנה", "Intensive"): ["פונה", "מפנה", "מפונה", "התפנה"],
    ("שלח", "Intensive"): ["שולח", "משלח", "משולח"],
    ("חפה", "Intensive"): ["חופה", "מחפה", "מחופה"],
    ("צפה", "Intensive"): ["צופה", "מצפה", "מצופה"],
    ("קרה", "Intensive"): ["קורה", "מקרה", "מקורה"],
    ("כסה", "Intensive"): ["כוסה", "מכסה", "מכוסה", "התכסה"],
    ("עטר", "Intensive"): ["עוטר", "מעטר", "מעוטר"],
    ("רפד", "Intensive"): ["רופד", "מרפד", "מרופד"],
    ("גשם", "Intensive"): ["גושם", "מגשם"],
    ("ישב", "Intensive"): ["יושב", "מיישב", "מיושב"],
    ("דשן", "Intensive"): ["דושן", "מדשן", "מדושן"],
    ("סקל", "Intensive"): ["סוקל", "מסקל"],
    ("שרש", "Intensive"): ["שורש", "משרש"],
    ("טמא", "Intensive"): ["טומא", "מטמא", "מטומא", "נטמא", "היטמא"],
    ("טהר", "Intensive"): ["טוהר", "מטהר", "מטוהר", "היטהר"],
    ("קדש", "Intensive"): ["קודש", "מקדש", "מקודש", "התקדש"],
    ("חסר", "Intensive"): ["חוסר", "מחסר"],
    ("פזר", "Intensive"): ["פוזר", "מפזר", "מפוזר", "התפזר"],
    ("קבץ", "Intensive"): ["קובץ", "מקבץ", "מקובץ", "התקבץ"],
    ("נתק", "Intensive"): ["נותק", "מנתק", "מנותק", "התנתק"],
    ("בלע", "Intensive"): ["בולע", "מבלע"],
    ("מלט", "Intensive"): ["מולט", "ממלט", "נמלט", "הימלט"],
    ("פלט", "Intensive"): ["פולט", "מפלט"],
    ("גרש", "Intensive"): ["גורש", "מגרש", "מגורש"],
    ("חלץ", "Intensive"): ["חולץ", "מחלץ", "מחולץ"],
    ("נשל", "Intensive"): ["נושל", "מנשל", "מנושל"],
    ("שכן", "Intensive"): ["שוכן", "משכן", "משוכן"],
    # Simple passive/Nif'al/participle high-value verbs
    ("שם", "Simple"): ["מושם", "הושם"],
    ("נתן", "Simple"): ["ניתן", "נתון"],
    ("לקח", "Simple"): ["נלקח", "לוקח"],
    ("שפך", "Simple"): ["נשפך", "שפוך"],
    ("זרק", "Simple"): ["נזרק", "זרוק"],
    ("שלח", "Simple"): ["נשלח", "שלוח"],
    ("אסף", "Simple"): ["נאסף", "אסוף"],
    ("זרע", "Simple"): ["נזרע", "זרוע"],
    ("עמס", "Simple"): ["נעמס", "עמוס", "הועמס", "מועמס", "מעמיס"],
    ("רגם", "Simple"): ["נרגם"],
    ("מנע", "Simple"): ["נמנע", "מנוע"],
    ("פרק", "Simple"): ["נפרק", "פרוק", "פורק", "מפרק"],
    ("רחץ", "Simple"): ["נרחץ", "התרחץ"],
    ("רפא", "Simple"): ["נרפא", "רופא", "מרפא", "התרפא"],
    ("שטף", "Simple"): ["נשטף", "שטוף"],
    ("בזז", "Simple"): ["נבזז"],
    ("גזל", "Simple"): ["נגזל", "גזול"],
    ("גזז", "Simple"): ["נגזז", "גזוז"],
    ("עצר", "Simple"): ["נעצר", "עצור"],
    ("חשף", "Simple"): ["נחשף", "חשוף"],
    ("מחה", "Simple"): ["נמחה"],
    ("טמן", "Simple"): ["נטמן", "טמון"],
    ("קבר", "Simple"): ["נקבר", "קבור"],
    ("תלה", "Simple"): ["נתלה", "תלוי"],
    ("תקע", "Simple"): ["נתקע", "תקוע"],
    ("קשר", "Simple"): ["נקשר", "קשור"],
    ("נטע", "Simple"): ["ניטע", "נטוע"],
    ("עזב", "Simple"): ["נעזב", "עזוב"],
    ("נטש", "Simple"): ["ננטש", "נטוש"],
    ("כרת", "Simple"): ["נכרת", "כרות"],
    ("גנב", "Simple"): ["נגנב", "גנוב"],
    ("סתם", "Simple"): ["נסתם", "סתום"],
    ("סבב", "Simple"): ["נסב", "סובב", "מסובב"],
    ("חגר", "Simple"): ["חגור"],
    ("טען", "Simple"): ["נטען", "טעון"],
    ("נעל", "Simple"): ["ננעל", "נעול"],
    ("גמל", "Simple"): ["נגמל", "גמול"],
    ("בצר", "Simple"): ["נבצר"],
    ("קצר", "Simple"): ["נקצר"],
    ("מרח", "Simple"): ["נמרח", "מרוח"],
    ("יצק", "Simple"): ["נוצק", "יצוק"],
    ("טבל", "Simple"): ["נטבל"],
    ("צפן", "Simple"): ["נצפן", "צפון"],
    ("פרש", "Simple"): ["נפרש", "פרוש", "נפרס", "פרוס"],
    ("אסר", "Simple"): ["נאסר", "אסור"],
    ("שלף", "Simple"): ["נשלף", "שלוף"],
    ("שאב", "Simple"): ["נשאב"],
    ("דלה", "Simple"): ["נדלה"],
    ("הדף", "Simple"): ["נהדף"],
    ("חבש", "Simple"): ["נחבש", "חבוש"],
    ("משח", "Simple"): ["נמשח", "משוח"],
    ("ירה", "Simple"): ["נורה"],
    ("טח", "Simple"): ["טוח"],
    ("סך", "Simple"): ["סוך"],
}

PASSIVE_MIDDLE_PREFIX_SET: set[str] = set()
for _lst in EXTRA_PASSIVE_MIDDLE_LEMMAS.values():
    for _form in _lst:
        if _form.startswith(("הו", "מו", "נ", "הת", "הי")) or _form in (
            "מולא", "גולח", "חוטא", "נוקה", "כובס", "פונה", "שולח", "חופה", "צופה",
            "קורה", "כוסה", "עוטר", "רופד", "גושם", "יושב", "דושן", "סוקל", "שורש",
            "טומא", "טוהר", "קודש", "חוסר", "פוזר", "קובץ", "נותק", "בולע", "מולט",
            "פולט", "גורש", "חולץ", "נושל", "שוכן", "ממולא", "מגולח", "מנוקה",
            "מכובס", "מפונה", "משולח", "מחופה", "מצופה", "מקורה", "מכוסה", "מעוטר",
            "מרופד", "מיושב", "מדושן", "מטומא", "מטוהר", "מקודש", "מפוזר", "מקובץ",
            "מנותק", "מגורש", "מחולץ", "מנושל", "משוכן", "עמוס", "קשור", "תלוי",
            "טמון", "קבור", "נתון", "זרוק", "שפוך", "שלוח", "אסוף", "זרוע", "מנוע",
            "פרוק", "שטוף", "גזול", "גזוז", "עצור", "חשוף", "נטוע", "עזוב", "נטוש",
            "כרות", "גנוב", "סתום", "חגור", "טעון", "נעול", "גמול", "מרוח", "יצוק",
            "צפון", "פרוש", "פרוס", "אסור", "שלוף", "חבוש", "משוח", "תקוע", "מרוקן",
        ):
            PASSIVE_MIDDLE_PREFIX_SET.add(_form)


@dataclass(frozen=True)
class VerbEntry:
    dd_id: int
    lemma_bh: str
    gloss: str
    paper_class: str       # A, A/B, B
    cluster: str           # A/(B), B
    template: str          # Causative, Intensive, Simple
    direction: str         # putting, removal, both
    is_passive_form: bool


# Inflectional stripping regexes for [BLANK] BH VERB fallback
INFLECT_PREFIX_RE = re.compile(r"^[אתינמה]")
INFLECT_SUFFIX_RE = re.compile(
    r"(תיהם|תיהן|תיכם|תיכן|תיו|תיך|תינו|תים|תין|תני|תנו|תהו|תה|תם|תן|תי|נה|ים|ות|ני|נו|הו|הם|הן|כם|כן|ך|ם|ן|ו|ה|י|ת)$"
)


def strip_matres_if_long(s: str) -> str:
    """Drop internal י/ו vowel letters for consonantal root matching on 3-letter roots."""
    if len(s) <= 3:
        return s
    return s[0] + s[1:-1].replace("י", "").replace("ו", "") + s[-1]


class DoronDubnovMatcher:
    """Fast O(1) dictionary matcher + conservative [BLANK] surface fallback."""

    def __init__(self, csv_path: Path = LEXICON_CSV) -> None:
        self.df = pd.read_csv(csv_path)
        self.lex_to_entry: dict[str, VerbEntry] = {}
        self.stem3_to_entry: dict[str, VerbEntry] = {}

        # Priority order so unambiguous plene/Causative/Intensive forms win over homographs:
        # Process Simple first, then Intensive, then Causative (or handle collisions carefully!)
        # Wait: for dual-template roots (שלח Simple=A vs Intensive=A/B; זרה Simple=A vs Intensive=A;
        # קבץ Simple=A vs Intensive=A; חלץ Simple=A vs Intensive=A):
        # keep unvocalized bare 'שלח' mapped to Simple ('שלח'), while plene 'שילח'/'שולח'/'משלח' -> Intensive!
        rows = list(self.df.itertuples(index=False))

        # Pass 1: register primary active BH + MH lemmas (Simple before Intensive for bare forms,
        # so bare 'שלח' -> Simple, while plene 'שילח' -> Intensive; Intensive plene overwrites nothing conflicting)
        template_priority = {"Simple": 0, "Intensive": 1, "Causative": 2}
        rows_sorted = sorted(rows, key=lambda r: template_priority.get(r.template, 9))

        for r in rows_sorted:
            active_entry = VerbEntry(
                dd_id=int(r.id),
                lemma_bh=str(r.lemma_bh_unvoc),
                gloss=str(r.gloss),
                paper_class=str(r.paper_class),
                cluster=str(r.cluster_ab_vs_b),
                template=str(r.template),
                direction=str(r.direction),
                is_passive_form=False,
            )
            passive_entry = VerbEntry(
                dd_id=int(r.id),
                lemma_bh=str(r.lemma_bh_unvoc),
                gloss=str(r.gloss),
                paper_class=str(r.paper_class),
                cluster=str(r.cluster_ab_vs_b),
                template=str(r.template),
                direction=str(r.direction),
                is_passive_form=True,
            )

            # Active lemmas (skip bare unvocalized 'ישב' for Intensive 'יִשֵּׁב' [populate]
            # because bare 'ישב' is overwhelmingly Simple Pa'al 'sit/dwell')
            cands = [str(r.lemma_bh_unvoc)] + [x.strip() for x in str(r.mh_lemmas).split("|") if x.strip()]
            if str(r.lemma_bh_unvoc) == "ישב" and str(r.template) == "Intensive":
                cands = [c for c in cands if c != "ישב"]
            for c in cands:
                # Don't let Intensive overwrite an already-registered bare Simple lemma (e.g. שלח, קבץ, חלץ, זרה)
                if c not in self.lex_to_entry:
                    self.lex_to_entry[c] = active_entry

            # Extra passive/middle/participle lemmas
            for ext in EXTRA_PASSIVE_MIDDLE_LEMMAS.get((str(r.lemma_bh_unvoc), str(r.template)), []):
                if ext not in self.lex_to_entry:
                    is_pass = ext in PASSIVE_MIDDLE_PREFIX_SET
                    self.lex_to_entry[ext] = passive_entry if is_pass else active_entry

            # Build conservative 3+ consonant stem table for [BLANK] VERB fallback
            bh = str(r.lemma_bh_unvoc)
            if r.template == "Causative" and bh.startswith("ה") and len(bh) >= 4:
                # e.g., השכיב -> שכב, הגלה -> גלה, הזיל -> זל (skip <3)
                core = strip_matres_if_long(bh[1:])
                if len(core) >= 3:
                    self.stem3_to_entry.setdefault(("H", core), active_entry)
            elif len(bh) >= 3:
                core = strip_matres_if_long(bh)
                if len(core) >= 3:
                    self.stem3_to_entry.setdefault(("R", core), active_entry)

    def match(self, lex: str, token: str, seg: str, pos: str) -> tuple[VerbEntry | None, str]:
        """Return (VerbEntry, match_tier) or (None, '')."""
        if pos != "VERB":
            return None, ""

        # Tier 1: Direct lemma match (active, MH plene, or passive/middle)
        if lex and lex != "[BLANK]":
            ent = self.lex_to_entry.get(lex)
            if ent is not None:
                tier = "lex_passive" if ent.is_passive_form else "lex_active"
                return ent, tier
            return None, ""

        # Tier 2: Conservative surface-stem fallback ONLY when lex == '[BLANK]'
        stem_word = seg.split("|")[-1] if "|" in seg else token
        if len(stem_word) < 3:
            return None, ""

        # Check exact stem first
        if stem_word in self.lex_to_entry:
            ent = self.lex_to_entry[stem_word]
            return ent, "blank_exact"

        # Strip one inflectional suffix, then optional tense/binyan prefix
        w = INFLECT_SUFFIX_RE.sub("", stem_word)
        if len(w) < 3:
            w = stem_word

        # Try Hif'il/Huf'al pattern (starts with ה or מ + 3+ consonants)
        if len(w) >= 4 and w[0] in ("ה", "מ"):
            c_h = strip_matres_if_long(w[1:])
            if ("H", c_h) in self.stem3_to_entry:
                return self.stem3_to_entry[("H", c_h)], "blank_hifil_stem"

        # Strip 1 verbal prefix (א/ת/י/נ/מ/ה)
        w2 = INFLECT_PREFIX_RE.sub("", w) if len(w) >= 4 else w
        c_r = strip_matres_if_long(w2)
        if len(c_r) == 3 and ("R", c_r) in self.stem3_to_entry:
            return self.stem3_to_entry[("R", c_r)], "blank_root_stem"
        # Also try after stripping a second suffix (e.g. verb + obj suffix like וירגמוהו)
        w3 = INFLECT_SUFFIX_RE.sub("", w2)
        if len(w3) >= 3:
            c_r3 = strip_matres_if_long(w3)
            if len(c_r3) == 3 and ("R", c_r3) in self.stem3_to_entry:
                return self.stem3_to_entry[("R", c_r3)], "blank_root_stem2"

        return None, ""


if __name__ == "__main__":
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    matcher = DoronDubnovMatcher()
    for shard in ["mikra__tanakh", "modern__news"]:
        t = pd.read_parquet(
            f"data/parsed/{shard}__tokens.parquet",
            columns=["token", "lex", "pos", "seg"],
        )
        v = t[t["pos"] == "VERB"]
        found_ids = set()
        tiers: dict[str, int] = {}
        for tok, lx, sg, ps in zip(v["token"], v["lex"], v["seg"], v["pos"]):
            ent, tier = matcher.match(lx, tok, sg, ps)
            if ent is not None:
                found_ids.add(ent.dd_id)
                tiers[tier] = tiers.get(tier, 0) + 1
        print(f"{shard}: matched {len(found_ids)}/{len(matcher.df)} DD verbs | total hits={sum(tiers.values()):,} | tiers={tiers}")
