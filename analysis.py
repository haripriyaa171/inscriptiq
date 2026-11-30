"""Module 10 - Historical analysis: entity + date extraction grounded in knowledge/*.json.
Rule-based (gazetteer) so it never invents facts; LLM only summarises retrieved evidence."""
import os, re, json
from config import KB_DIR
import rag, llm, corpus, translit

DATE_RE = re.compile(r"(\d{3,4})\s*(CE|AD|BCE|BC|கி\.பி\.|கி\.மு\.)", re.I)
REGNAL_RE = re.compile(r"(\d{1,2})\s*(?:ஆம்|ஆவது)?\s*(?:ஆண்டு|year)", re.I)


def gazetteer():
    G = []
    p = os.path.join(KB_DIR, "entities.json")
    if os.path.exists(p):
        G += json.load(open(p, encoding="utf-8"))
    tp = os.path.join(KB_DIR, "temples.json")
    if os.path.exists(tp):
        for t in json.load(open(tp, encoding="utf-8")):
            G.append({"type": "temple", "name": t["name"], "aliases": [t["name"], t["place"]]})
            G.append({"type": "ruler", "name": t["builder"], "aliases": [t["builder"]]})
    if corpus.available():           # real names from the DHARMA corpus (rulers, places, temples)
        seen = set()
        for d in corpus.load():
            for typ, name in (("ruler", d["ruler"]), ("place", d["place"]), ("temple", d["site"])):
                if len(name) >= 5 and (typ, name) not in seen and "bronze" not in name.lower() and "plate" not in name.lower():
                    seen.add((typ, name))
                    al = [x.strip() for x in name.split("/")]
                    G.append({"type": typ, "name": name, "aliases": al + [translit.to_tamil(x) for x in al], "source": "DHARMA corpus"})
    return G


def extract(text):
    found, low = [], corpus.fold(text)
    for g in gazetteer():
        for a in g.get("aliases", []) + [g["name"]]:
            if a and corpus.fold(a) in low:
                found.append({"type": g["type"], "name": g["name"], "matched": a}); break
    seen, uniq = set(), []
    for f in found:
        k = (f["type"], f["name"])
        if k not in seen: seen.add(k); uniq.append(f)
    dates = [m.group(0) for m in DATE_RE.finditer(text)]
    regnal = [m.group(0) for m in REGNAL_RE.finditer(text)]
    return {"entities": uniq, "dates": dates, "regnal_years": regnal}


def analyze(text, use_llm=False):
    ex = extract(text)
    q = " ".join([e["name"] for e in ex["entities"]] + [text[:200]])
    hits = rag.KB().search(q, k=4, min_score=0.1)
    out = {**ex, "evidence": hits, "summary": None}
    if use_llm and hits and llm.available():
        ctx = "\n".join(f"[{h['id']}] {h['text']}" for h in hits)
        out["summary"] = llm.ask("Explain the inscription context using ONLY the passages. Cite ids like [T1]. "
                                 "If passages are insufficient, say so. No outside facts.", f"Inscription text:\n{text}\n\nPassages:\n{ctx}")
    return out
