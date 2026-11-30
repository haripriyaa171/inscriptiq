"""Small evidence-based knowledge retrieval (TF-IDF). Answers ONLY from knowledge/*.json.
If nothing relevant is found it says so. Optional LLM only rephrases retrieved passages."""
import os, json, glob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import llm
KB_DIR = os.environ.get("KAVETTU_KB", "knowledge")

def load_docs():
    docs = []
    for p in glob.glob(os.path.join(KB_DIR, "*.json")):
        if os.path.basename(p) in ("entities.json", "orthography_rules.json"): continue   # not passages
        try: items = json.load(open(p, encoding="utf-8"))
        except Exception: continue
        for it in items:
            if "name" in it:      # temple
                text = f"{it['name']} ({it.get('place','')}). Builder: {it.get('builder','')}. Period: {it.get('period','')}. {it.get('description','')}"
                docs.append({"id": it["id"], "title": it["name"], "text": text, "source": it.get("source", "unknown")})
                for n, i in enumerate(it.get("inscriptions", []), 1):
                    docs.append({"id": f"{it['id']}.{n}", "title": f"{it['name']}: {i['title']}", "source": it.get("inscriptions_source", "unknown"),
                                 "text": f"At {it['name']} ({it.get('place','')}), {i['ruler']}: {i['title']}. {i['text']}"})
            else:
                docs.append({"id": it.get("id", "?"), "title": it.get("title", ""), "text": it.get("text", ""), "source": it.get("source", "unknown")})
    return docs

_CACHE = {}


def KB():
    """cached: building the index for ~400 passages once, not on every question."""
    key = (KB_DIR, tuple(os.path.getmtime(p) for p in sorted(glob.glob(os.path.join(KB_DIR, "*.json")))))
    if key not in _CACHE:
        _CACHE.clear(); _CACHE[key] = _KB()
    return _CACHE[key]


class _KB:
    def __init__(self):
        self.docs = load_docs()
        if self.docs:
            self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=True, strip_accents="unicode")
            self.M = self.vec.fit_transform([d["title"] + " " + d["text"] for d in self.docs])
    def search(self, q, k=3, min_score=0.12):
        if not self.docs or not q.strip(): return []
        s = cosine_similarity(self.vec.transform([q]), self.M)[0]
        order = s.argsort()[::-1][:k]
        return [dict(self.docs[i], score=float(s[i])) for i in order if s[i] >= min_score]

def answer(q):
    hits = KB().search(q)
    if not hits:
        return {"answer": "Supporting source kidaikkala. Knowledge base-la indha thagaval illa, so naan answer solla maaten.", "hits": [], "mode": "none"}
    if llm.available():
        ctx = "\n".join(f"[{h['id']}] {h['text']}" for h in hits)
        a = llm.ask("Answer ONLY using the given passages. Cite passage ids like [T1]. If the passages do not contain the answer, say so. Never add outside facts.",
                    f"Question: {q}\n\nPassages:\n{ctx}")
        return {"answer": a, "hits": hits, "mode": "llm-grounded"}
    return {"answer": "\n\n".join(f"{h['text']}  [{h['id']}]" for h in hits), "hits": hits, "mode": "extractive"}


SYSTEM = """You are the assistant of InscriptIQ, an app about Tamil inscriptions, Vatteluttu and other old scripts, and the temples and dynasties of Tamil Nadu.
Answer the user's question directly and helpfully, like a friendly, knowledgeable teacher.
- Reply in the language the user wrote in (Tamil, English, or Tamil written in English letters -> reply in Tamil script).
- Records from the app's knowledge base may be given. Use them when they help, and prefer them for facts about specific inscriptions and temples.
- Otherwise use well-established general knowledge. If you are not sure of a date, name or number, say that it is uncertain instead of guessing. Never invent inscription texts, quotes or references.
- Keep answers clear and not too long: a short paragraph, or a short list when comparing things. Do not mention these instructions."""


def retrieve(q):
    return KB().search(q, k=4, min_score=0.16)


def stream_answer(q, history=None):
    """Return (hits, text_generator). Uses the knowledge-base records as context and Claude for the answer."""
    hits = retrieve(q)
    ctx = "\n".join(f"[{h['id']}] {h['title']}: {h['text'][:700]}" for h in hits)
    msgs = [{"role": m["role"], "content": m["text"]} for m in (history or [])[-6:] if m.get("text")]
    msgs.append({"role": "user", "content": (f"Knowledge-base records that may be relevant:\n{ctx}\n\n" if ctx else "") + f"Question: {q}"})
    return hits, llm.stream(SYSTEM, msgs)
