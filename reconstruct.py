"""Module 7 - Paragraph reconstruction: ordered characters/lines -> words -> paragraph."""


def _tok(it, uncertain_policy):
    t = it.get("tamil") or it.get("class")
    if it.get("uncertain"):
        if uncertain_policy == "drop": return ""
        if uncertain_policy == "mark": return f"[{t}?]"
    return t


def from_result(result, uncertain_policy="mark"):
    """result = pipeline.recognize_paragraph(...) -> dict(paragraph, lines, words, stats)"""
    lines = []
    for ln in sorted(result["lines"], key=lambda l: l["items"][0]["box"][1] if l["items"] else 0):
        s = ""
        for it in ln["items"]:
            s += (" " if it.get("space_before") else "") + _tok(it, uncertain_policy)
        lines.append(s.strip())
    return _pack(lines, sum(i["uncertain"] for l in result["lines"] for i in l["items"]),
                 sum(len(l["items"]) for l in result["lines"]))


def from_sequences(seqs, label_map=None, spaces_after=None):
    """seqs: list of lists of class names (e.g. CRNN output). label_map: class -> Tamil."""
    label_map = label_map or {}
    lines = [" ".join(label_map.get(c) or c for c in seq).replace(" ", "") for seq in seqs]
    return _pack(lines, 0, sum(len(s) for s in seqs))


def _pack(lines, n_unc, n_chars):
    paragraph = " ".join(l for l in lines if l)
    words = [w for w in paragraph.split() if w]
    return {"paragraph": paragraph, "lines": lines, "words": words,
            "stats": {"lines": len(lines), "words": len(words), "characters": n_chars,
                      "uncertain": n_unc, "uncertain_pct": round(100 * n_unc / max(n_chars, 1), 1)}}


def merge_manual(paragraph, corrections):
    """corrections: {'[x?]': 'y'} -> replace uncertain markers with the human reading."""
    for k, v in corrections.items():
        paragraph = paragraph.replace(k, v)
    return paragraph
