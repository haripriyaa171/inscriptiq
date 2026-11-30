"""Module 8 - Vatteluttu class -> Modern Tamil.
Core = label_map.json (class folder -> Modern Tamil text). YOU must fill it: only you know which
glyph is which letter. Optional orthography rules + optional LLM clean-up (never invents text)."""
import os, re, json, unicodedata
from config import LABEL_MAP_PATH, KB_DIR
import llm

RULES_PATH = os.path.join(KB_DIR, "orthography_rules.json")


def load_map():
    return json.load(open(LABEL_MAP_PATH, encoding="utf-8")) if os.path.exists(LABEL_MAP_PATH) else {}


PLACEHOLDER = re.compile(r"^class_\d+$")


def is_merged(cls):
    return "_and_" in cls or " and " in cls


def auto_label(cls):
    """Folder named after the letter (e.g. 'கா') is its own label. 'எ_and_ஏ' -> 'எ/ஏ' (two letters in ONE folder:
    cannot be told apart until you split the folder). 'class_012' style names have no automatic label."""
    if PLACEHOLDER.match(cls): return ""
    return unicodedata.normalize("NFC", re.sub(r"\s*(?:_|\s)and(?:_|\s)\s*", "/", cls))


def effective_map(classes=None):
    """user label_map.json entries win; empty ones fall back to the folder-name label."""
    m = load_map()
    if classes is None:
        p = os.path.join(os.environ.get("KAVETTU_OUT", "outputs"), "classes.json")
        classes = json.load(open(p, encoding="utf-8")).get("classes", []) if os.path.exists(p) else []
    out = dict(m)
    for c in set(classes) | set(m):
        if not (out.get(c) or "").strip(): out[c] = auto_label(c)
    return out


def save_map(m):
    json.dump(m, open(LABEL_MAP_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=1, sort_keys=True)


def coverage(classes, m):
    done = [c for c in classes if (m.get(c) or "").strip()]
    return {"mapped": len(done), "total": len(classes), "missing": [c for c in classes if c not in done]}


def load_rules():
    return json.load(open(RULES_PATH, encoding="utf-8")) if os.path.exists(RULES_PATH) else []


def normalize(text, rules=None):
    text = unicodedata.normalize("NFC", text)
    for r in (rules if rules is not None else load_rules()):
        text = text.replace(r["from"], r["to"])
    return " ".join(text.split()) if "\n" not in text else "\n".join(" ".join(l.split()) for l in text.split("\n"))


def convert_classes(seq, m):
    """list of class names -> Modern Tamil string; unmapped classes stay as <class_xxx>."""
    return "".join((m.get(c) or "").strip() or f"<{c}>" for c in seq)


def llm_clean(tamil_text):
    if not llm.available(): raise RuntimeError("ANTHROPIC_API_KEY set pannunga")
    return llm.ask("You post-edit OCR output of Tamil inscriptions. Fix only obvious spelling slips and spacing. "
                   "Keep markers like [x?] and <class_xxx> unchanged. Never invent words, never fill gaps.", tamil_text)


