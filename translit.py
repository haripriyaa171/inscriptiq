"""Latin (DHARMA / IAST-style) -> Tamil script. Best-effort AUTOMATIC transliteration of already-edited
Tamil text. It is a reading aid, not an epigraphic edition. Vatteluttu text -> Tamil script is NOT done here."""
import re, unicodedata

CONS = {"k": "க", "ṅ": "ங", "c": "ச", "ñ": "ஞ", "ṭ": "ட", "ṇ": "ண", "t": "த", "n": "ந", "p": "ப", "m": "ம",
        "y": "ய", "r": "ர", "l": "ல", "v": "வ", "ḻ": "ழ", "ḷ": "ள", "ṟ": "ற", "ṉ": "ன",
        "j": "ஜ", "ś": "ஶ", "ṣ": "ஷ", "s": "ஸ", "h": "ஹ", "ṃ": "ம", "ṁ": "ம"}
# grantha stops sometimes written g,d,b,... in Sanskritic words: keep readable Tamil equivalents
CONS.update({"g": "க", "d": "த", "b": "ப", "ḍ": "ட", "ḥ": "ஃ"})
VOW_IND = {"a": "அ", "ā": "ஆ", "i": "இ", "ī": "ஈ", "u": "உ", "ū": "ஊ", "e": "எ", "ē": "ஏ",
           "ai": "ஐ", "o": "ஒ", "ō": "ஓ", "au": "ஔ", "ṛ": "ருʼ", "r̥": "ரு"}
VOW_SGN = {"a": "", "ā": "ா", "i": "ி", "ī": "ீ", "u": "ு", "ū": "ூ", "e": "ெ", "ē": "ே",
           "ai": "ை", "o": "ொ", "ō": "ோ", "au": "ௌ", "r̥": "ு"}
PULLI = "்"
ASPIR = {"kh": "k", "gh": "k", "ch": "c", "jh": "j", "ṭh": "ṭ", "ḍh": "ṭ", "th": "t", "dh": "t", "ph": "p", "bh": "p"}   # Tamil script has no aspirates
VOWELS = set(VOW_IND)


def _tokens(w):
    i, out = 0, []
    while i < len(w):
        two = w[i:i + 2]
        if two in ("ai", "au", "r̥"): out.append(two); i += 2
        elif two in ASPIR: out.append(ASPIR[two]); i += 2
        else: out.append(w[i]); i += 1
    return out


def word(w):
    toks, out, i = _tokens(w), [], 0
    while i < len(toks):
        t = toks[i]
        if t in CONS:
            nxt = toks[i + 1] if i + 1 < len(toks) else None
            if nxt in VOW_SGN:
                out.append(CONS[t] + VOW_SGN[nxt]); i += 2
            else:
                out.append(CONS[t] + (PULLI if t != "ḥ" else "")); i += 1
            if t == "ḥ": out[-1] = "ஃ"
        elif t in VOW_IND:
            out.append(VOW_IND[t]); i += 1
        else:
            out.append(t); i += 1
    return "".join(out)


def clean(s):
    s = unicodedata.normalize("NFC", s)
    s = s.replace("‡", "").replace("·", "").replace("=", "").replace("’", "").replace("'", "")
    s = re.sub(r"(?<=\w)-(?=\w)", "", s)          # compound hyphens -> one word
    return s


def to_tamil(text):
    out_lines = []
    for line in text.split("\n"):
        line = clean(line).lower() if False else clean(line)
        parts = re.split(r"(\s+|[.,;:!?()\[\]*+<>|/…—–])", line)
        res = []
        for p in parts:
            if not p or re.fullmatch(r"\s+|[.,;:!?()\[\]*+<>|/…—–]", p): res.append(p)
            elif re.fullmatch(r"[A-Za-zāīūēōṭṇḷḻṟṉṅñśṣṃṁḥḍṛ̥ĀĪŪĒŌṬṆḶḺṞṈṄÑŚṢṂṀ]+", p):
                res.append(word(p.lower()))
            else: res.append(p)
        out_lines.append("".join(res))
    return "\n".join(out_lines)
