"""Epigraphy Corpus page: browse the real DHARMA Tamil Nadu inscriptions, find the one matching your text."""
import pandas as pd
import streamlit as st
import corpus
from ui_helpers import header, SS


def _row(d):
    return {"id": d["id"], "place": d["place"], "site": d["site"], "ruler": d["ruler"],
            "regnal year": d["regnal_year"], "Saka year": d["saka_year"], "script": d["script"],
            "words": d["words"], "English": "yes" if d["translation_en"] else ""}


def _detail(d, ns):
    st.subheader(f"{d['id']}  -  {d['title']}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Place", d["place"] or "-"); c2.metric("Ruler", d["ruler"] or "not stated")
    c3.metric("Year", d["regnal_year"] or (f"Saka {d['saka_year']}" if d["saka_year"] else "not stated")); c4.metric("Script (as encoded)", d["script"] or "-")
    t1, t2, t3, t4 = st.tabs(["Transliteration (Latin)", "Tamil script (automatic)", "English translation", "Commentary"])
    with t1: st.text(d["edition_latin"] or "-")
    with t2:
        st.text(d["edition_tamil"] or "Not available (non-Tamil text)")
        st.caption("Automatic letter-by-letter conversion of the scholarly edition. Reading aid only.")
    with t3: st.write(d["translation_en"] or "No published translation in this corpus for this inscription.")
    with t4: st.write(d["commentary"] or "No commentary.")
    st.caption(f"Source file: {d['file']}  |  {corpus.CREDIT}")
    b1, b2 = st.columns(2)
    if b1.button("Send to modules 8-10, 13, 17", key=f"send_{ns}_{d['id']}"):
        SS["final_tamil"] = d["edition_tamil"] or d["edition_latin"]; SS["modern"] = d["edition_tamil"]
        SS["english"] = d["translation_en"]; SS["last"] = {"text": SS["final_tamil"], "model": d["edition_latin"], "file": d["file"], "conf": 1.0}
        st.success("Set aachu. Ippo Modern Tamil / Translation / Analysis / Audio / Reports pages-la use pannalaam.")
    b2.download_button("Download as text", f"{d['title']}\n\n{d['edition_latin']}\n\n{d['edition_tamil']}\n\n{d['translation_en']}\n\n{corpus.CREDIT}",
                       d["id"] + ".txt", key=f"dl_{ns}_{d['id']}")


def corpus_page():
    header(0, "Epigraphy Corpus (DHARMA)", "Real, scholar-edited Tamil Nadu inscriptions with sources", "XML (EpiDoc) parsing + TF-IDF search")
    if not corpus.available():
        st.error("knowledge/corpus.json illa. Run: python build_corpus.py <path to tfa-tamilnadu-epigraphy-master>"); return
    stats = corpus.stats(); cols = st.columns(4)
    for i, (k, v) in enumerate(stats.items()): cols[i % 4].metric(k, f"{v:,}")
    tab_browse, tab_match, tab_about = st.tabs(["Browse", "Find my text in the corpus", "About this data"])
    with tab_browse:
        places = [s["place"] for s in corpus.sites()]; rul = list(corpus.rulers())
        c1, c2, c3 = st.columns(3)
        place = c1.selectbox("Place", ["All"] + places, format_func=lambda p: p if p == "All" else f"{p} ({next(s['n'] for s in corpus.sites() if s['place'] == p)})")
        ruler = c2.selectbox("Ruler", ["All"] + rul)
        only_tr = c3.checkbox("Only with English translation")
        q = st.text_input("Search (title / text / translation; works without diacritics, e.g. rajaraja)")
        docs = corpus.filter_docs(None if place == "All" else place, None if ruler == "All" else ruler, only_tr, q)
        st.write(f"**{len(docs)}** inscriptions")
        if docs:
            df = pd.DataFrame([_row(d) for d in docs])
            st.dataframe(df, hide_index=True, height=240)
            st.download_button("Download list (CSV)", df.to_csv(index=False).encode("utf-8-sig"), "kavettu_corpus_list.csv", "text/csv")
            pick = st.selectbox("Open inscription", docs, format_func=lambda d: f"{d['id']}  {d['title'][:90]}")
            _detail(pick, "browse")
    with tab_match:
        txt = st.text_area("Paste Latin transliteration or Tamil script text", SS.get("final_tamil", ""), height=110)
        if st.button("Search corpus") and txt.strip():
            d, sc = corpus.match(txt)
            if d: st.success(f"Match: {d['id']} (about {sc:.0%} of your text is found in it)"); _detail(d, "match")
            else: st.warning(f"Corpus-la indha text illa (best overlap {sc:.0%}). Ithu corpus-la illaadha inscription-a irukkalaam.")
    with tab_about:
        st.markdown(f"""**What this is.** {stats['inscriptions']} inscription editions from the DHARMA project (Task Force A, Tamil Nadu), parsed from EpiDoc XML.
Most are **Latin transliterations** of Tamil text, with English translations for {stats['with English translation']}. Draft files (names starting with `~`) are skipped.

**What it is not.** It has **no photographs**, so it cannot train the image recogniser. Only {stats['Vaṭṭeḻuttu-labelled']} entries are labelled vaṭṭeḻuttu.
Place, ruler and year come from each file's title; the files themselves say dates and coordinates are "as per external metadata", so no dates are invented here.

**Uses in Kavettu AI.** Evidence for Ask AI / Historical Analysis (every answer cites a file), real names for entity detection, published translations next to your recognised text, and real Tamil text for later sequence-OCR training once your glyph labels are mapped.

**Licence.** {corpus.CREDIT}""")
