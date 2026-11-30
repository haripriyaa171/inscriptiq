"""DHARMA Tamil Nadu epigraphy corpus (real, scholar-edited inscriptions) - loader, search, sites, rulers.
Data: knowledge/corpus.json built by build_corpus.py. Licence CC BY-SA 4.0 - credit DHARMA (https://dharmalekha.info)."""
import os, json, re, unicodedata
from functools import lru_cache
from config import KB_DIR

CREDIT = ("Inscription texts: DHARMA project, Task Force A Tamil Nadu epigraphic corpus (https://dharmalekha.info), "
          "licence CC BY-SA 4.0. Tamil-script lines are an automatic transliteration, not an edition.")
# Approximate centres of the main sites (town level, for the map only). Verify before publication.
SITE_COORDS = {"Pirāṉmalai": (10.07, 78.55), "Nākappaṭṭiṉam": (10.77, 79.84), "Tirunaḷḷāṟu": (10.92, 79.76),
               "Kāñcipuram": (12.83, 79.70), "Tiruvoṟṟiyūr": (13.16, 80.30), "Tārācuram / Darasuram": (10.95, 79.36)}


def fold(s):
    """lower-case, strip diacritics: 'Rājarāja' == 'rajaraja' (users type without diacritics)."""
    s = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in s if not 0x300 <= ord(c) <= 0x36F)      # Latin accents only; Tamil signs stay


@lru_cache(maxsize=1)
def load():
    p = os.path.join(KB_DIR, "corpus.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else []


def available():
    return bool(load())


def by_id(i):
    return next((d for d in load() if d["id"] == i), None)


def sites():
    """[{place, n, rulers, with_translation, ids}] sorted by size."""
    S = {}
    for d in load():
        k = d["place"] or "(unknown)"
        s = S.setdefault(k, {"place": k, "n": 0, "rulers": set(), "with_translation": 0, "ids": [], "sites": set()})
        s["n"] += 1; s["ids"].append(d["id"])
        if d["ruler"]: s["rulers"].add(d["ruler"])
        if d["site"]: s["sites"].add(d["site"])
        if d["translation_en"]: s["with_translation"] += 1
    out = []
    for s in S.values():
        s["rulers"] = sorted(s["rulers"]); s["sites"] = sorted(s["sites"]); out.append(s)
    return sorted(out, key=lambda x: -x["n"])


def rulers():
    R = {}
    for d in load():
        if d["ruler"]: R.setdefault(d["ruler"], []).append(d["id"])
    return dict(sorted(R.items(), key=lambda kv: -len(kv[1])))


def stats():
    D = load()
    return {"inscriptions": len(D), "with English translation": sum(1 for d in D if d["translation_en"]),
            "Tamil (Latin edition)": sum(1 for d in D if d["language"].startswith("tam")),
            "Vaṭṭeḻuttu-labelled": sum(1 for d in D if "vaṭṭeḻuttu" in d["script"].lower()),
            "places": len({d["place"] for d in D}), "rulers named": len(rulers()),
            "words (edition)": sum(d["words"] for d in D)}


def filter_docs(place=None, ruler=None, only_translated=False, q=""):
    out = []
    qf = fold(q)
    for d in load():
        if place and d["place"] != place: continue
        if ruler and d["ruler"] != ruler: continue
        if only_translated and not d["translation_en"]: continue
        if qf and qf not in fold(" ".join([d["title"], d["edition_latin"], d["translation_en"]])): continue
        out.append(d)
    return out


def _norm(s):
    s = fold(s)
    return "".join(ch for ch in s if unicodedata.category(ch)[0] in "LM")


def _shingles(s, n=4):
    return {s[i:i + n] for i in range(max(0, len(s) - n + 1))}


@lru_cache(maxsize=1)
def _index():
    return [(d["id"], _shingles(_norm(d["edition_latin"])), _shingles(_norm(d["edition_tamil"]))) for d in load()]


def match(text, min_score=0.5):
    """Is this text (Latin transliteration OR Tamil script) part of a published inscription? -> (doc, score) or (None, best).
    Score = share of the input's 4-letter chunks found in that inscription. Used to show the scholarly translation."""
    sh = _shingles(_norm(text))
    if len(sh) < 8: return None, 0.0
    best, bid = 0.0, None
    for i, lat, tam in _index():
        for ref in (lat, tam):
            if ref:
                sc = len(sh & ref) / len(sh)
                if sc > best: best, bid = sc, i
    return (by_id(bid), best) if best >= min_score else (None, best)
