"""Home, technology overview and modules 1-10."""
import os, json, random
import cv2, numpy as np, streamlit as st
from config import *
import db, rag, llm, corpus, analysis, reconstruct, modern_tamil, enhancement, detection, crnn
import dataset_io as dio
from segmentation import segment_paragraph, draw_boxes
from preprocess import to_gray
from pipeline import recognize_paragraph
from ui_helpers import *

MODULES = [  # no, name, status function key, technology
    (1, "Scan Inscription", "Streamlit, OpenCV"), (2, "Image Enhancement", "OpenCV, CLAHE"),
    (3, "Inscription Detection", "RT-DETR / YOLO (+ classical OpenCV)"), (4, "Line Segmentation", "Computer Vision"),
    (5, "Character Recognition", "CNN / EfficientNet"), (6, "Sequence OCR", "CRNN, BiLSTM, CTC"),
    (7, "Paragraph Reconstruction", "Python, NLP"), (8, "Modern Tamil Conversion", "label map + NLP, LLM"),
    (9, "English Translation", "LLM"), (10, "Historical Analysis", "NER gazetteer + RAG"),
    (11, "Temple Explorer", "Database + RAG"), (12, "Ask AI", "LLM + RAG"), (13, "Audio History", "Text-to-Speech"),
    (14, "Historical Map", "Maps"), (15, "Learn Vatteluttu", "ML + Quiz"), (16, "My Collection", "Database"),
    (17, "Reports", "Python report tools")]


def _status():
    S = {}
    m = classifier.model_status()
    has_model = m["keras"] or m["sklearn"]
    llm_ok = llm.available()
    S.update({1: "Ready" if has_model else "Needs trained model", 2: "Ready", 3: "Ready (classical) / YOLO needs weights",
              4: "Ready", 5: "Ready" if has_model else "Needs trained model",
              6: "Ready" if crnn.available() else "Train CRNN (needs TensorFlow)", 7: "Ready", 
              8: "Ready - fill label map", 9: "Ready" if llm_ok else "Needs ANTHROPIC_API_KEY",
              10: "Ready (+LLM summary if key)", 11: "Ready", 12: "Ready" if llm_ok else "Ready (extractive)",
              13: "Needs gTTS + internet", 14: "Ready", 15: "Ready", 16: "Ready", 17: "Ready (HTML -> PDF)"})
    return S


# ================================================================= Home / tech stack
def home():
    st.title("Discover Ancient Tamil Heritage with AI")
    st.write("Kavettu AI: Vatteluttu inscription -> Modern Tamil -> English -> evidence-based history. "
             "Uncertain characters are highlighted, never hidden; historical facts come only from sources in knowledge/*.json.")
    idx = files_index(); m = classifier.model_status()
    c = st.columns(4)
    c[0].metric("Dataset classes", len(class_list()) or "dataset illa")
    c[1].metric("Images", sum(len(v) for s in idx.values() for v in s.values()) if idx else 0)
    c[2].metric("Model", ("Keras CNN" if m["keras"] else "HOG+sklearn") if (m["keras"] or m["sklearn"]) else "not trained")
    c[3].metric("LLM", "connected" if llm.available() else "API key illa")
    if m["metrics"]:
        v = m["metrics"]["val"]; t = m["metrics"].get("test")
        st.success(f"Last training: val accuracy {v['accuracy']:.1%}" + (f" | TEST accuracy {t['accuracy']:.1%}" if t else " | test split illa"))
    st.subheader("All 17 modules")
    S = _status()
    st.dataframe([{"#": n, "Module": name, "Technology": tech, "Status": S[n]} for n, name, tech in MODULES], hide_index=True)
    st.info("Order: Dataset Audit -> Train Model -> Model Evaluation -> Label Mapper (module 8) -> Scan Inscription.")


def tech_stack():
    st.title("Technology Stack - 5 Advanced Categories")
    st.graphviz_chart("""digraph G { rankdir=LR; node [shape=box, style=rounded, fontsize=11];
      U[label="Upload image"]; P[label="1-2 Preprocess\\n(OpenCV, CLAHE)"]; D[label="3 Detect\\n(YOLO/RT-DETR)"];
      L[label="4 Line segmentation"]; C[label="5 Character CNN"]; S[label="6 CRNN+CTC"];
      R[label="7 Reconstruct"]; M[label="8 Modern Tamil"]; E[label="9 English (LLM)"]; H[label="10 History (RAG)"]; O[label="Output + Audio + Report"];
      U->P->D->L; L->C->R; L->S->R; R->M->E->H->O; }""")
    rows = [
        ("1. Computer Vision", "OpenCV, CLAHE, morphology, projection profiles", "enhancement.py, detection.py, segmentation.py", "Working"),
        ("2. Machine Learning", "SVM, Random Forest, KNN on HOG features", "ml_lab.py (page: ML Lab)", "Working (scikit-learn)"),
        ("3. Deep Learning", "CNN / EfficientNet, CRNN+BiLSTM+CTC, YOLO/RT-DETR", "classifier.py, crnn.py, detection.py", "CNN ready to train; CRNN ready to train; YOLO needs YOUR annotated boxes; TrOCR not built"),
        ("4. Generative AI + NLP", "LLM translation, RAG answers, entity extraction", "llm.py, rag.py, analysis.py, modern_tamil.py", "Needs ANTHROPIC_API_KEY for LLM parts; RAG/NER work offline"),
        ("5. Data Engineering", "SQLite, JSON/CSV, TF-IDF index, augmentation, audit", "db.py, dataset_io.py, dataset_analyzer.py, tile_lines.py", "Working (vector DB = TF-IDF; swap for FAISS later)")]
    st.table([{"Category": a, "Technologies": b, "Files": c, "Status": d} for a, b, c, d in rows])
    st.caption("TrOCR needs labelled LINE images of real Vatteluttu; you only have isolated glyphs, so it is not implemented.")


# ================================================================= 1 Scan
def _enhance_ui(img, key):
    on = st.checkbox("Enhance first (CLAHE + denoise)", value=False, key=key)
    return enhancement.enhance_pipeline(img, 2.0, 5, 0.4)[0] if on else img


def scan():
    header(1, "Scan Inscription", "Upload -> enhance -> detect lines/characters -> recognise -> Modern Tamil", "Streamlit, OpenCV")
    banner()
    p = predictor(); cp = crnn_predictor()
    routes = ["Character route (CNN)"] + (["Sequence route (CRNN)"] if cp else []) + (["Detector route (RF-DETR + CNN)"] if (p is not None and detection.rfdetr_available()) else [])
    if p is None and cp is None: need_model(); return
    c = st.columns(3)
    route = c[0].radio("Recognition route", routes)
    thr = c[1].slider("Confidence threshold", 0.1, 0.95, CONF_THRESHOLD)
    img = current_image()
    if img is None: return
    img = _enhance_ui(img, "scan_enh")
    lm = label_map()
    with st.spinner("Recognizing..."):
        if route.startswith("Character"):
            if p is None: need_model(); return
            res = recognize_paragraph(img, p, label_map=lm, conf_threshold=thr)
        elif route.startswith("Detector"):
            import letter_pipeline
            res = letter_pipeline.recognize_with_detector(img, p, letter_pipeline.get_detector(), label_map=lm, conf_threshold=thr)
        else:
            seg = segment_paragraph(img); raw = to_gray(img)
            lines = build_result_from_crnn([cp.read(raw[l["y0"]:l["y1"]]) for l in seg["lines"]], lm, thr)
            res = {"lines": lines, "vis": draw_boxes(img, seg), "bw": seg["bw"], "avg_conf": float(np.mean([l["avg_conf"] for l in lines])) if lines else 0.0,
                   "n_uncertain": sum(i["uncertain"] for l in lines for i in l["items"]), "text": ""}
    rc = reconstruct.from_result(res); res["text"] = "\n".join(rc["lines"])
    SS["result"] = res
    t1, t2, t3, t4 = st.tabs(["Image stages", "Recognized text", "English & History", "Per-character"])
    with t1:
        a, b = st.columns(2)
        a.image(rgb(img), caption="Input"); b.image(rgb(res["vis"]), caption="Detected characters / lines")
        st.image(res["bw"], caption="Binary mask used for segmentation (not fed to the CNN)")
    with t2:
        m = st.columns(3); m[0].metric("Average confidence", f"{res['avg_conf']:.1%}"); m[1].metric("Uncertain chars", res["n_uncertain"]); m[2].metric("Lines", rc["stats"]["lines"])
        st.caption("[x?] = uncertain. Unmapped classes show as class_xxx until you fill the label map (module 8).")
        fixed = st.text_area("Edit / correct", res["text"], height=160)
        SS["last"] = {"text": fixed, "model": res["text"], "file": SS.get("img_name", "image"), "conf": res["avg_conf"]}
        b = st.columns(3)
        if b[0].button("Save correction"): db.add_history(uid(), SS.get("img_name", "image"), res["text"], fixed, res["avg_conf"]); st.success("History-la save aachu.")
        if b[1].button("Add to collection"): db.add_collection(uid(), SS.get("img_name", "image"), fixed); st.success("Collection-la save aachu.")
        st.caption("Next: 7 Paragraph Reconstruction -> 8 Modern Tamil -> 9 English -> 10 Historical Analysis.")
    with t3:
        txt = SS["last"]["text"]
        if st.button("Translate to English"):
            if llm.available():
                try: SS["english"] = llm.translate_to_english(txt)
                except Exception as e: st.error(f"LLM error: {e}")
            else: st.warning("ANTHROPIC_API_KEY set pannunga (+ pip install anthropic).")
        if SS.get("english"): st.subheader("English (LLM-generated, not verified)"); st.write(SS["english"])
        ex = analysis.extract(txt)
        st.subheader("Entities found"); st.write(ex["entities"] or "None matched in knowledge base."); st.write({"dates": ex["dates"], "regnal_years": ex["regnal_years"]})
    with t4:
        for l in res["lines"]:
            st.dataframe([{"pred": it["tamil"], "class": it["class"], "conf": round(it["conf"], 3), "uncertain": it["uncertain"],
                           "top3": ", ".join(f"{c}:{q:.2f}" for c, q in it["top3"])} for it in l["items"]])


# ================================================================= 2 Enhancement
def enhancement_page():
    header(2, "Image Enhancement", "Make blurred / low-contrast stone photos readable", "OpenCV, CLAHE")
    img = current_image(key="enh_up")
    if img is None: return
    c = st.columns(5)
    clip = c[0].slider("CLAHE clip", 1.0, 8.0, 2.0, 0.5); den = c[1].slider("Denoise", 0, 20, 5)
    sh = c[2].slider("Sharpen", 0.0, 2.0, 0.5, 0.1); gm = c[3].slider("Gamma", 0.4, 2.5, 1.0, 0.1); ds = c[4].checkbox("Auto-deskew")
    with st.expander("Perspective correction (photo taken at an angle)"):
        use = st.checkbox("Apply perspective correction")
        d = [(0, 0), (100, 0), (100, 100), (0, 100)]; pts = []
        cols = st.columns(4)
        for i, nm in enumerate(["Top-left", "Top-right", "Bottom-right", "Bottom-left"]):
            with cols[i]:
                x = st.slider(f"{nm} x %", 0, 100, d[i][0], key=f"px{i}"); y = st.slider(f"{nm} y %", 0, 100, d[i][1], key=f"py{i}"); pts.append((x, y))
    src = enhancement.perspective(img, pts) if use else img
    with st.spinner("Enhancing..."):
        out, info = enhancement.enhance_pipeline(src, clip, den, sh, gm, ds)
    a, b = st.columns(2); a.image(rgb(src), caption="Before"); b.image(rgb(out), caption="After")
    if info: st.caption(f"Skew corrected: {info['skew_deg']:.1f} deg")
    if st.button("Use enhanced image as current image"): SS["img"] = out; st.success("Idhu ippo current image.")
    st.download_button("Download enhanced PNG", cv2.imencode(".png", out)[1].tobytes(), "enhanced.png", "image/png")


# ================================================================= 3 Detection
def detection_page():
    header(3, "Inscription Detection", "Find the text regions on a stone / wall photo", "RT-DETR / YOLO + classical OpenCV")
    avail = detection.detector_available()
    img = current_image(key="det_up")
    if img is None: return
    method = st.radio("Method", ["classical"] + (["yolo"] if avail else []) + (["rfdetr"] if detection.rfdetr_available() else []), horizontal=True)
    if not avail: st.info("YOLO/RT-DETR: annotated inscription boxes venum -> train with ultralytics -> save weights as outputs/detector.pt. Ippo classical method work aagum.")
    regs = detection.detect(img, method)
    st.image(rgb(detection.draw(img, regs)), caption=f"{len(regs)} region(s)")
    if regs:
        st.dataframe([{"#": i + 1, "x": r["box"][0], "y": r["box"][1], "w": r["box"][2], "h": r["box"][3], "score": r["score"]} for i, r in enumerate(regs)], hide_index=True)
        k = st.number_input("Use region #", 1, len(regs), 1)
        crop = detection.crop_regions(img, [regs[k - 1]])[0]
        st.image(rgb(crop), caption=f"Region {k}")
        if st.button("Use this region as current image"): SS["img"] = crop; st.success("Set aachu.")


# ================================================================= 4 Line segmentation
def line_page():
    header(4, "Line Segmentation", "Split the inscription into text lines and characters", "Computer Vision (projection profile + connected components)")
    img = current_image(key="line_up")
    if img is None: return
    seg = segment_paragraph(img)
    a, b = st.columns(2)
    vis = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for l in seg["lines"]: cv2.rectangle(vis, (0, l["y0"]), (vis.shape[1] - 1, l["y1"]), (0, 160, 0), 2)
    a.image(rgb(vis), caption=f"{len(seg['lines'])} line(s)"); b.image(rgb(draw_boxes(img, seg)), caption="Characters")
    st.image(seg["bw"], caption="Binary mask")
    raw = to_gray(img)
    for i, l in enumerate(seg["lines"], 1):
        st.image(raw[l["y0"]:l["y1"]], caption=f"Line {i}: {len(l['chars'])} characters")
    if not seg["lines"]: st.warning("Lines kidaikkala. Enhancement (module 2) try pannunga.")
    st.caption("Limitation: binarisation-based segmentation struggles on heavily textured stone. The CRNN route (module 6) avoids character cutting.")


# ================================================================= 5 Character recognition
def char_page():
    header(5, "Character Recognition", "Predict the class of a single Vatteluttu glyph", "CNN / EfficientNet (HOG+SVM fallback)")
    p = need_model()
    if p is None: return
    lm = label_map(); st.caption(f"Model: {p.name}")
    t1, t2 = st.tabs(["Single glyph", "Characters from last scan"])
    with t1:
        src = st.radio("Source", ["Upload glyph", "Random from dataset"], horizontal=True)
        g = None
        if src == "Upload glyph":
            up = st.file_uploader("Glyph image", type=["png", "jpg", "jpeg", "bmp", "webp"], key="cg")
            if up is not None: g = decode_upload(up)
        else:
            cls = class_list()
            if not cls: st.warning("Dataset path set pannunga (KAVETTU_DATASET)."); return
            if st.button("New random sample") or "cg_path" not in SS:
                c = random.choice(cls); SS["cg_path"] = (c, sample_path(c))
            true_c, path = SS["cg_path"]
            if path: g = cv2.cvtColor(load_rgb(path), cv2.COLOR_RGB2BGR); st.caption(f"True class (from folder): {true_c}")
        if g is not None:
            r = p.predict([g])[0]
            a, b = st.columns([1, 2]); a.image(rgb(g), width=160)
            b.metric("Prediction", f"{lm.get(r[0]) or r[0]}  ({r[0]})", f"{r[1]:.1%} confidence")
            b.bar_chart({c: q for c, q in r[2]})
    with t2:
        res = SS.get("result")
        if not res: st.info("Munnadi 'Scan Inscription' run pannunga.")
        else:
            cols = st.columns(8); n = 0
            for l in res["lines"]:
                for it in l["items"]:
                    cols[n % 8].write(f"**{it['tamil']}**  \n{it['conf']:.0%}" + (" ?" if it["uncertain"] else "")); n += 1


# ================================================================= 6 Sequence OCR
def seq_page():
    header(6, "Sequence OCR", "Read a whole line without cutting characters", "CRNN + BiLSTM + CTC")
    cp = crnn_predictor()
    if cp is None:
        st.warning("CRNN model illa. Train: `python crnn.py` (TensorFlow venum). Training lines un dataset glyphs-la irundhu auto-generate aagum.")
        st.code("pip install tensorflow\npython train.py          # first the character model\npython crnn.py           # then the CRNN (synthetic tile lines)", language="bash")
    else:
        st.success(f"CRNN ready (val CER {cp.meta.get('val_cer', 0):.3f} on synthetic tile lines)")
        lm = label_map()
        up = st.file_uploader("Single-line image", type=["png", "jpg", "jpeg", "bmp", "webp"], key="crnn_up")
        if up is not None:
            im = decode_upload(up); seq, conf = cp.read(im); st.image(rgb(im))
            st.write("Classes:", " ".join(seq)); st.write("Modern Tamil:", modern_tamil.convert_classes(seq, lm)); st.write("Mean conf:", round(float(np.mean(conf)), 3) if conf else None)
    st.subheader("Training-line generator (from your real glyphs)")
    idx = files_index()
    if idx and st.button("Preview 3 synthetic lines"):
        import tile_lines
        D = dio.load_all(); b = tile_lines.bank(*D["train"], D["classes"]); imgs, labs = tile_lines.sample_batch(b, 3)
        for im, l in zip(imgs, labs): st.image(im, caption=" ".join(l))
    st.caption("Honest note: tiled-glyph lines are only a starting point; real accuracy needs real annotated inscription lines.")


# ================================================================= 7 Reconstruction
def recon_page():
    header(7, "Paragraph Reconstruction", "Join characters and lines into words and a paragraph", "Python, NLP")
    res = SS.get("result")
    if not res: st.info("Munnadi 'Scan Inscription' run pannunga."); return
    pol = st.radio("Uncertain characters", ["mark", "keep", "drop"], horizontal=True, format_func={"mark": "Mark as [x?]", "keep": "Keep as predicted", "drop": "Drop"}.get)
    rc = reconstruct.from_result(res, pol)
    st.json(rc["stats"]); st.subheader("Lines")
    for i, l in enumerate(rc["lines"], 1): st.write(f"{i}. {l}")
    st.subheader("Paragraph"); par = st.text_area("Edit", rc["paragraph"], height=140)
    if st.button("Use this as final Tamil text"): SS["final_tamil"] = par; SS["last"] = {**SS.get("last", {}), "text": par}; st.success("Final text set aachu (modules 8-10, 13, 17 use it).")


# ================================================================= 8 Modern Tamil
def modern_page():
    header(8, "Modern Tamil Conversion", "Vatteluttu class -> Modern Tamil text", "label_map.json + NLP + optional LLM")
    classes = class_list() or sorted(modern_tamil.load_map()); m = modern_tamil.effective_map(classes)
    cov = modern_tamil.coverage(classes, m)
    st.progress(cov["mapped"] / max(cov["total"], 1), text=f"Label map: {cov['mapped']}/{cov['total']} classes mapped (folder names count as labels)")
    merged = [c for c in classes if modern_tamil.is_merged(c)]
    if merged: st.warning(f"{len(merged)} folders hold TWO letters ({', '.join(merged[:6])}). They are recognised as one class (shown as e.g. எ/ஏ). Split the folder into two to tell them apart.")
    t1, t2, t3 = st.tabs(["Convert", "Label Mapper", "Orthography rules"])
    with t1:
        txt = st.text_area("Recognized text / class sequence (e.g. class_003 class_017)", (SS.get("last") or {}).get("text", ""), height=120)
        if st.button("Convert class names"):
            seq = [w for w in txt.replace("\n", " ").split() if w in m]
            if seq: SS["modern"] = modern_tamil.normalize(modern_tamil.convert_classes(seq, m))
            else: st.info("Class names illa - text already converted-a irukkalaam.")
        if SS.get("modern"): st.success(SS["modern"])
        if st.button("LLM clean-up (spelling/spacing only)"):
            try: st.write(modern_tamil.llm_clean(txt))
            except Exception as e: st.error(str(e))
    with t2:
        st.caption("Ovvoru class image-ai paarthu Modern Tamil ezhuthai type pannunga. Neengal mattume theriyum - naan guess panna maaten.")
        per = 12; pages = max((len(classes) + per - 1) // per, 1)
        pg = st.number_input("Page", 1, pages, 1)
        edited = {}
        cols = st.columns(4)
        for i, c in enumerate(classes[(pg - 1) * per: pg * per]):
            with cols[i % 4]:
                path = sample_path(c)
                if path: st.image(load_rgb(path), width=110)
                edited[c] = st.text_input(c, m.get(c, ""), key=f"lm_{c}")
        if st.button("Save this page"):
            m.update(edited); modern_tamil.save_map(m); st.success("label_map.json save aachu."); st.rerun()
        c1, c2 = st.columns(2)
        c1.download_button("Download label_map.json", json.dumps(m, ensure_ascii=False, indent=1), "label_map.json")
        upj = c2.file_uploader("Upload label_map.json", type=["json"], key="lm_up")
        if upj is not None and st.button("Import"): modern_tamil.save_map({**m, **json.load(upj)}); st.rerun()
        if cov["missing"]: st.caption(f"Missing: {', '.join(cov['missing'][:15])}{' ...' if len(cov['missing']) > 15 else ''}")
    with t3:
        st.write("knowledge/orthography_rules.json:  [{\"from\": \"old\", \"to\": \"new\"}, ...]  - verified spelling rules mattum add pannunga.")
        st.json(modern_tamil.load_rules())


# ================================================================= 9 Translation
def translate_page():
    header(9, "English Translation", "Modern Tamil -> English", "LLM")
    txt = st.text_area("Tamil text", SS.get("final_tamil") or (SS.get("last") or {}).get("text", ""), height=140)
    doc, sc = corpus.match(txt) if txt.strip() else (None, 0)
    if doc and doc["translation_en"]:
        st.success(f"Published translation found ({doc['id']}, {sc:.0%} text overlap) - scholar translation, not LLM:")
        st.write(doc["translation_en"]); st.caption(doc["source"])
    elif doc: st.info(f"Text matches corpus inscription {doc['id']} ({doc['title']}), but it has no published English translation.")
    if not llm.available():
        st.warning("ANTHROPIC_API_KEY set pannunga (pip install anthropic) for machine translation. Key illama LLM translation run aagaadhu - naan fake translation kaattaaten.")
    if st.button("Translate") and txt.strip():
        try: SS["english"] = llm.translate_to_english(txt)
        except Exception as e: st.error(f"LLM error: {e}")
    if SS.get("english"): st.subheader("English (LLM-generated, not verified)"); st.write(SS["english"])


# ================================================================= 10 Historical analysis
def analysis_page():
    header(10, "Historical Analysis", "Extract temple / ruler / dynasty / dates and attach sources", "Gazetteer NER + RAG (+ LLM summary)")
    txt = st.text_area("Text to analyse", SS.get("final_tamil") or (SS.get("last") or {}).get("text", ""), height=120)
    use = st.checkbox("LLM summary from evidence only", value=False, disabled=not llm.available())
    if st.button("Analyse") and txt.strip():
        r = analysis.analyze(txt, use)
        doc, sc = corpus.match(txt)
        if doc: st.success(f"Corpus match: {doc['id']} - {doc['title']} ({sc:.0%} overlap). Place: {doc['place']}, ruler: {doc['ruler'] or 'not stated'}, year: {doc['regnal_year'] or doc['saka_year'] or 'not stated'}.")
        st.subheader("Entities"); st.write(r["entities"] or "Match illa (add names in knowledge/entities.json).")
        st.write({"dates": r["dates"], "regnal years": r["regnal_years"]})
        st.subheader("Evidence passages")
        for h in r["evidence"]: st.markdown(f"**{h['title']}** ({h['score']:.2f})\n\n{h['text']}\n\n*Source: {h['source']}*")
        if not r["evidence"]: st.info("Supporting source illa.")
        if r["summary"]: st.subheader("Summary (grounded)"); st.write(r["summary"])
