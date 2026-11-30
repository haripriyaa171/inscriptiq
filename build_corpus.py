"""Parse the DHARMA tfa-tamilnadu-epigraphy EpiDoc XML files into knowledge/corpus.json.

    python build_corpus.py "C:\\path\\to\\tfa-tamilnadu-epigraphy-master"

Source: DHARMA project, Task Force A Tamil Nadu (https://dharmalekha.info), licence CC BY-SA 4.0.
Nothing is invented: every field comes from the XML; missing -> empty string. Titles are split by their
own pattern "Place, Site, time of King, year N". Needs: pip install lxml"""
import os, re, sys, glob, json
from lxml import etree
import translit

NS = {"t": "http://www.tei-c.org/ns/1.0"}
XML_LANG = "{http://www.w3.org/XML/1998/namespace}lang"
OUT = os.path.join("knowledge", "corpus.json")


def txt(el):
    return " ".join("".join(el.itertext()).split())


def edition_text(div):
    """Readable edition: line breaks at <lb/>, no notes/apparatus."""
    parts = []

    def walk(e):
        tag = etree.QName(e).localname if isinstance(e.tag, str) else ""
        if tag in ("note", "app", "rdg", "head", "listApp", "orig"): return   # <choice>: keep <reg> only
        if tag == "lb":
            parts.append("\x00" if e.get("break") == "no" else "\n")
        elif tag == "gap":
            parts.append(" […] ")
        if e.text and tag not in ("lb", "gap"): parts.append(e.text)
        for c in e:
            walk(c)
            if c.tail: parts.append(c.tail)
    walk(div)
    s = "".join(parts).replace("·", "")
    s = re.sub(r"\s*\x00\s*", "", s)          # word continues across a line break
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n\s*", "\n", s).strip()
    return s


def parse_title(title):
    seg = [x.strip() for x in title.split(",")]
    place = seg[0] if seg else ""
    site = seg[1] if len(seg) > 1 else ""
    ruler = year = saka = ""
    for x in seg[1:]:
        m = re.match(r"time of (.+)", x, re.I)
        if m and m.group(1).strip() not in ("?", "[name lost]"): ruler = m.group(1).strip()
        m = re.search(r"Śaka year (\d+)", x)
        if m: saka = m.group(1)
        else:
            m = re.fullmatch(r"year (\d+(?: \+ \d+)?)", x)
            if m: year = m.group(1)
    m = re.search(r"temple (\d+)$", site)            # e.g. "... Perumāḷ temple 25"
    return {"place": place, "site": site, "ruler": ruler, "regnal_year": year, "saka_year": saka}


def parse(path):
    r = etree.parse(path).getroot()
    title = txt(r.xpath("//t:titleStmt/t:title", namespaces=NS)[0])
    ed = r.xpath('//t:div[@type="edition"]', namespaces=NS)[0]
    tr = r.xpath('//t:div[@type="translation"]', namespaces=NS)
    cm = r.xpath('//t:div[@type="commentary"]', namespaces=NS)
    summ = " ".join(txt(s) for s in r.xpath("//t:msContents/t:summary", namespaces=NS)).strip()
    rend = ed.get("rendition") or ""
    script = (re.search(r"class:(\S+)", rend) or [None, ""])[1]
    lang = ed.get(XML_LANG) or ""
    latin = edition_text(ed)
    fid = os.path.basename(path).replace("DHARMA_INSTamilNadu", "").replace(".xml", "")
    d = {"id": "D" + fid, "file": os.path.basename(path), "title": title, "script": script, "language": lang,
         "edition_latin": latin, "translation_en": edition_text(tr[0]) if tr else "",
         "commentary": txt(cm[0])[:1200] if cm else "", "summary": summ,
         "authors": [txt(p) for p in r.xpath("//t:titleStmt//t:persName", namespaces=NS)]}
    d.update(parse_title(title))
    d["edition_tamil"] = translit.to_tamil(latin) if lang.startswith("tam") else ""
    d["words"] = len(latin.split())
    return d


def main(src):
    files = sorted(f for f in glob.glob(os.path.join(src, "*DHARMA_INS*.xml")) if not os.path.basename(f).startswith("~"))
    # files starting with "~" are drafts in the repository: skipped on purpose
    docs, bad = [], []
    for f in files:
        try: docs.append(parse(f))
        except Exception as e: bad.append((os.path.basename(f), str(e)[:80]))
    for d in docs:   # passage for RAG / Ask AI (rag.py reads id,title,text,source)
        d["text"] = " | ".join(x for x in [d["title"], d["summary"], "Translation: " + d["translation_en"] if d["translation_en"] else "",
                                          "Text: " + d["edition_latin"].replace("\n", " ")[:600]] if x)
        d["source"] = f"DHARMA Tamil Nadu epigraphy corpus, {d['file']} (CC BY-SA 4.0, https://dharmalekha.info)"
    os.makedirs("knowledge", exist_ok=True)
    json.dump(docs, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(f"{len(docs)} inscriptions -> {OUT}  (skipped drafts/errors: {len(bad)})")
    for b in bad: print("  ERR", b)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tfa-tamilnadu-epigraphy-master")
