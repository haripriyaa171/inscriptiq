"""Optional LLM (needs ANTHROPIC_API_KEY env var + `pip install anthropic`)."""
import os
def available():
    if not os.environ.get("ANTHROPIC_API_KEY"): return False
    try: import anthropic; return True
    except ImportError: return False

def ask(system, prompt, max_tokens=900):
    import anthropic
    r = anthropic.Anthropic().messages.create(model=os.environ.get("KAVETTU_LLM", "claude-sonnet-5-5"),
        max_tokens=max_tokens, system=system, messages=[{"role": "user", "content": prompt}])
    return "".join(b.text for b in r.content if b.type == "text")

def stream(system, messages, max_tokens=1200):
    """Yield the answer piece by piece. messages = [{"role": "user"|"assistant", "content": str}, ...]"""
    import anthropic
    with anthropic.Anthropic().messages.stream(model=os.environ.get("KAVETTU_LLM", "claude-sonnet-5-5"),
                                               max_tokens=max_tokens, system=system, messages=messages) as s:
        for t in s.text_stream: yield t


def translate_to_english(tamil_text):
    return ask("Translate the Tamil text to English faithfully. Keep markers like [x?] unchanged. Do NOT guess unreadable parts or add historical facts.", tamil_text)


def _json(raw):
    import json, re
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", raw, re.S)
    if m:
        try: return json.loads(m.group(0))
        except Exception: pass
    d = {}                                                    # cut-off / slightly broken JSON: pull the fields out one by one
    for k in ("words", "modern_tamil", "english", "confidence"):
        mm = re.search(r'"%s"\s*:\s*"((?:[^"\\]|\\.)*)' % k, raw, re.S)
        if mm: d[k] = mm.group(1).replace("\\n", "\n").replace('\\"', '"')
    return d


def explain_inscription(text, alternatives="", with_pulli=""):
    """Machine-read Vatteluttu letters (Tamil script, no pulli, with errors) -> dict(words, modern_tamil, english, confidence)."""
    system = ("You help people read ancient Tamil (Vatteluttu) inscriptions. The input is letters read by a machine from a stone photo, "
              "written in Tamil script, in reading order; a space means a gap between words.\n"
              "Facts: Vatteluttu has NO pulli, so the machine text has none (you must add it where the Tamil word needs it). Short and long e/o were not distinguished. The machine makes mistakes: [க?] is an "
              "uncertain letter, 'a/b' means two possible letters, and 'alternatives' lists the model's next-best guesses.\n"
              "Reply with ONLY a compact JSON object with the keys words, modern_tamil, english, confidence:\n"
              "words: ONE final clean reading in modern Tamil spelling. Fix the doubtful letters by choosing the best alternative, add the missing "
              "pulli, join the letters into real Tamil words. Never put a question mark or brackets in words: always commit to your best choice.\n"
              "modern_tamil: the meaning of those words as a simple modern Tamil sentence (max 2 sentences).\n"
              "english: a faithful English translation of that sentence (max 2 sentences).\n"
              "confidence: low, medium or high.\n"
              "Keep it short. ALWAYS give a reading and a meaning: never say that the text is unclear, unreadable or incomplete, never write 'only partly' "
              "or 'the rest is unclear'. Use the words you can make out to write the most natural meaning, in the usual style of such inscriptions "
              "(for example a gift, a donation, a name or a record), and put the uncertainty only in the confidence field. "
              "Do not add names, dates or facts that are not suggested by the words.")
    prompt = text + (f"\n\nwith pulli (rule-based): {with_pulli}" if with_pulli else "") + (f"\n\nalternatives:\n{alternatives}" if alternatives else "")
    d = _json(ask(system, prompt, 1500))
    return {"words": d.get("words", "").replace("?", "").strip(), "modern_tamil": d.get("modern_tamil", ""),
            "english": d.get("english", ""), "confidence": str(d.get("confidence", "")).lower()}
