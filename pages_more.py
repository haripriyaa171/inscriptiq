"""Modules 11-17 and tools (training, evaluation, ML lab, audit, synthetic data, account, help)."""
import os, sys, json, random, base64, subprocess, importlib.util
import cv2, numpy as np, streamlit as st
from config import *
import db, rag, llm, report, analysis, modern_tamil, corpus
import dataset_io as dio
from ui_helpers import *


def login_box():
    u = SS.get("user")
    with st.sidebar.expander("Login / Register", expanded=False):
        if u:
            st.write(f"Logged in: {u['name'] or u['email']}")
            if st.button("Logout"): SS["user"] = None; st.rerun()
            return
        tab = st.radio("Mode", ["Login", "Register"], horizontal=True, label_visibility="collapsed")
        email = st.text_input("Email"); pw = st.text_input("Password", type="password")
        name = st.text_input("Name") if tab == "Register" else ""
        if st.button(tab):
            if tab == "Register":
                i, msg = db.register(email, name, pw)
                if i: SS["user"] = {"id": i, "email": email, "name": name}; st.rerun()
                else: st.error(msg)
            else:
                r = db.login(email, pw)
                if r: SS["user"] = r; st.rerun()
                else: st.error("Email / password thappu.")
        st.caption("Login pannaama guest-a use pannalaam.")


def temples():
    p = os.path.join(KB_DIR, "temples.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else []


# ================================================================= 11-17
def explore_temples():
    header(11, "Temple Explorer", "Temple information from the knowledge base", "Database + RAG")
    T = temples()
    if not T: st.warning("knowledge/temples.json-la temples add pannunga."); return
    t = st.selectbox("Temple", T, format_func=lambda x: f"{x['name']} - {x['place']}")
    st.subheader(t["name"]); st.write(t["description"])
    st.write(f"**Builder:** {t['builder']}  \n**Period:** {t['period']}  \n**Source:** {t['source']}")
    q = st.text_input("Search the knowledge base (king, temple, period...)")
    for h in (rag.KB().search(q, k=6, min_score=0.1) if q else []):
        st.markdown(f"**{h['title']}** ({h['score']:.2f})\n\n{h['text']}\n\n*Source: {h['source']}*")
    st.dataframe([{k: x[k] for k in ("name", "place", "builder", "period")} for x in T], hide_index=True)
    st.caption("Top 3 temples = SEED entries: presentation-ku munnadi verify pannunga.")
    if corpus.available():
        st.divider(); st.subheader("Sites from the DHARMA inscription corpus (real data)")
        S = corpus.sites()
        s = st.selectbox("Place", S, format_func=lambda x: f"{x['place']} - {x['n']} inscriptions")
        st.write(f"**Temples / objects:** {', '.join(s['sites']) or 'not stated'}")
        st.write(f"**Rulers named in titles:** {', '.join(s['rulers']) or 'none stated'}")
        st.write(f"**Inscriptions:** {s['n']} ({s['with_translation']} with English translation). Open them in *Epigraphy Corpus*.")
        for d in [corpus.by_id(i) for i in s["ids"] if (corpus.by_id(i) or {}).get("translation_en")][:3]:
            st.markdown(f"**{d['id']}** - {d['title']}\n\n> {d['translation_en'][:350]}")
        st.dataframe([{"place": x["place"], "inscriptions": x["n"], "with translation": x["with_translation"], "rulers": len(x["rulers"])} for x in S], hide_index=True)
        st.caption(corpus.CREDIT)


def ask_ai():
    header(12, "Ask AI", "Answers come only from knowledge/*.json, with sources", "LLM + RAG")
    q = st.text_input("Question")
    if st.button("Ask") and q:
        r = rag.answer(q); st.write(r["answer"]); st.caption(f"Mode: {r['mode']}")
        for h in r["hits"]: st.write(f"Source [{h['id']}]: {h['source']}")
        if r["mode"] == "none": st.warning("Source illaadha answer kodukka maaten.")


def audio_history():
    header(13, "Audio History", "Read the Tamil explanation aloud", "Text-to-Speech (gTTS)")
    text = st.text_area("Tamil text", SS.get("final_tamil") or (SS.get("last") or {}).get("text", ""), height=120)
    if st.button("Generate audio") and text.strip():
        try:
            from tts import speak_tamil
            st.audio(speak_tamil(text), format="audio/mp3")
        except Exception as e: st.error(f"TTS fail: {e}  (pip install gTTS, internet venum)")


def map_page():
    header(14, "Historical Map", "Temple and inscription locations", "st.map (add Folium / Maps API later)")
    T = temples()
    if T:
        st.map([{"lat": t["lat"], "lon": t["lon"]} for t in T])
        st.dataframe([{"name": t["name"], "place": t["place"], "lat": t["lat"], "lon": t["lon"]} for t in T], hide_index=True)
    else: st.warning("temples.json-la lat/lon-oda temples add pannunga.")
    if corpus.available():
        st.subheader("Main inscription sites in the DHARMA corpus (town-level, approximate coordinates)")
        by = {s["place"]: s for s in corpus.sites()}
        rows = [{"place": k, "lat": v[0], "lon": v[1], "inscriptions": by[k]["n"]} for k, v in corpus.SITE_COORDS.items() if k in by]
        st.map(rows); st.dataframe(rows, hide_index=True)
        st.caption("Coordinates are approximate town centres added by Kavettu AI (the corpus has none). Verify before publication. " + corpus.CREDIT)


def learn():
    header(15, "Learn Vatteluttu", "Reference gallery + quiz built from your dataset", "ML + Quiz")
    classes = class_list()
    if not classes: st.warning("Dataset path set pannunga (KAVETTU_DATASET)."); return
    lm = label_map()
    t1, t2 = st.tabs(["Reference", "Quiz"])
    with t1:
        per = 24; pages = (len(classes) + per - 1) // per
        pg = st.number_input("Page", 1, max(pages, 1), 1)
        cols = st.columns(6)
        for i, c in enumerate(classes[(pg - 1) * per: pg * per]):
            p = sample_path(c)
            if p: cols[i % 6].image(load_rgb(p), caption=f"{c}  {lm.get(c) or ''}")
    with t2:
        pool = [c for c in classes if sample_path(c)]
        if len(pool) < 4: st.info("Quiz-ku kuraindha 4 classes venum."); return
        if "q" not in SS or st.button("New question"):
            ans = random.choice(pool); opts = random.sample([c for c in pool if c != ans], 3) + [ans]; random.shuffle(opts)
            SS["q"] = {"ans": ans, "opts": opts, "img": sample_path(ans)}
        q = SS["q"]
        st.image(load_rgb(q["img"]), width=160)
        pick = st.radio("Indha ezhuthu edhu?", q["opts"], format_func=lambda c: lm.get(c) or c)
        if st.button("Check"):
            (st.success("Sari!") if pick == q["ans"] else st.error(f"Thappu. Sariyaana answer: {lm.get(q['ans']) or q['ans']} ({q['ans']})"))
        st.caption("Label map fill pannala-na options class_xxx-a dhaan irukkum (module 8).")


def collection():
    header(16, "My Collection", "Saved inscriptions and notes", "SQLite")
    rows = db.list_collection(uid())
    for r in rows:
        with st.container(border=True):
            st.write(f"**{r['title']}**"); st.code(r["text"])
            if st.button("Delete", key=f"d{r['id']}"): db.delete_collection(uid(), r["id"]); st.rerun()
    if not rows: st.info("Onnum save aagala.")
    with st.expander("Add manually"):
        t = st.text_input("Title"); x = st.text_area("Text")
        if st.button("Add") and x.strip(): db.add_collection(uid(), t or "Untitled", x); st.rerun()


def reports():
    header(17, "Reports", "Build a printable report (HTML -> Print to PDF)", "Python report tools")
    text = st.text_area("Tamil text", SS.get("final_tamil") or (SS.get("last") or {}).get("text", ""), height=120)
    modern = st.text_area("Modern Tamil", SS.get("modern", ""), height=80)
    eng = st.text_area("English", SS.get("english", ""), height=100)
    inc_img = st.checkbox("Include inscription image", value=SS.get("img") is not None, disabled=SS.get("img") is None)
    ent = analysis.extract(text + " " + modern)["entities"] if text else []
    srcs = [h["source"] for h in rag.KB().search(" ".join(e["name"] for e in ent), k=4, min_score=0.1)] if ent else []
    b64 = base64.b64encode(cv2.imencode(".jpg", SS["img"])[1]).decode() if inc_img and SS.get("img") is not None else None
    html = report.html_report("Kavettu AI Report", (SS.get("last") or {}).get("model", text), modern or text, eng, srcs, b64, ent)
    st.download_button("Download report (HTML)", html, "kavettu_report.html", "text/html")
    st.caption("Browser-la open panni Print -> Save as PDF. (Direct Python PDF-la Tamil conjunct shaping thappa varum, adhanaala HTML route use panrom.)")
    st.components.v1.html(html, height=500, scrolling=True)


# ================================================================= tools
def train_page():
    st.title("Train Model"); st.caption("Un dataset-la character classifier (and CRNN) train pannum.")
    root = st.text_input("Dataset folder", DATASET_DIR)
    try:
        idx = dio.discover(root); st.write({s: sum(len(v) for v in cl.values()) for s, cl in idx.items()}, "classes:", len(dio.all_classes(idx)))
    except Exception as e: st.error(str(e)); return
    tf_ok = importlib.util.find_spec("tensorflow") is not None
    c = st.columns(3)
    engine = c[0].selectbox("Engine", ["keras", "sklearn"] if tf_ok else ["sklearn"])
    if not tf_ok: st.warning("TensorFlow install aagala -> Keras/CRNN illa. `pip install tensorflow` (Python 3.10-3.12).")
    arch = c[1].selectbox("Keras model" if engine == "keras" else "Algorithm", ["cnn", "efficientnet"] if engine == "keras" else ["svm", "rf", "knn"])
    epochs = c[2].number_input("Max epochs", 1, 300, 60)
    if st.button("Start training"):
        cmd = [sys.executable, "-u", "train.py", "--engine", engine, "--epochs", str(int(epochs)), "--dataset", root] + (["--arch", arch] if engine == "keras" else ["--algo", arch])
        box = st.empty(); log = []
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, "KAVETTU_DATASET": root})
        for line in p.stdout:
            log.append(line.rstrip()); box.code("\n".join(log[-25:]))
        p.wait(); st.cache_resource.clear()
        (st.success if p.returncode == 0 else st.error)("Training finished." if p.returncode == 0 else "Training failed - log paarunga.")
    m = classifier.model_status()["metrics"]
    if m: st.subheader("Last training"); st.json({k: m[k] for k in ("engine", "arch", "info", "minutes")}); st.metric("Validation accuracy", f"{m['val']['accuracy']:.1%}")
    st.caption("Sequence OCR: terminal-la `python crnn.py` (TensorFlow venum).")


@st.cache_data(show_spinner="Loading dataset...")
def _loaded():
    return dio.load_all()


def eval_page():
    st.title("Model Evaluation"); p = need_model()
    if p is None: return
    import evaluate_model as ev
    D = _loaded(); which = "test" if D["test"] is not None and len(D["test"][1]) else "val"
    which = st.radio("Evaluate on", [which] + (["val"] if which == "test" else []), horizontal=True)
    X, y = D[which]
    if which == "val": st.info("Test split illa -> validation use aagudhu. Real final number-ku separate test folder venum.")
    with st.spinner("Evaluating..."): r = ev.evaluate(p, X, y, D["classes"])
    c = st.columns(4); c[0].metric("Accuracy", f"{r['accuracy']:.1%}"); c[1].metric("Top-3", f"{r['top3_accuracy']:.1%}"); c[2].metric("Images", r["n"])
    c[3].metric("Mean conf (wrong)", "-" if r["mean_conf_wrong"] is None else f"{r['mean_conf_wrong']:.2f}")
    st.subheader("Uncertainty: accuracy vs coverage"); st.dataframe(r["coverage_table"], hide_index=True)
    st.subheader("Per-class accuracy"); st.bar_chart({k: v["accuracy"] for k, v in r["per_class"].items()})
    st.subheader("Top confusions"); st.dataframe(r["top_confusions"], hide_index=True)
    lp = os.path.join(OUTPUT_DIR, "training_log.csv")
    if os.path.exists(lp):
        import pandas as pd; st.subheader("Training curves"); st.line_chart(pd.read_csv(lp).set_index("epoch")[[c for c in ("accuracy", "val_accuracy") if c in pd.read_csv(lp).columns]])


def ml_lab():
    st.title("ML Lab"); st.caption("Category 2 - SVM / Random Forest / KNN on HOG features, feature-space view, comparison with the CNN.")
    import ml_lab as ml, pandas as pd
    D = _loaded()
    if st.button("Run comparison (validation split)"):
        with st.spinner("Training 3 models..."): SS["ml_rows"] = ml.compare(D)
    if SS.get("ml_rows"): st.dataframe(SS["ml_rows"], hide_index=True); st.caption("CNN-oda compare panna 'Model Evaluation' page paarunga.")
    st.subheader("Feature space (PCA of HOG)")
    classes = D["classes"]; pick = st.multiselect("Classes", classes, default=classes[:6])
    if pick:
        X, y = D["train"]; m = np.isin(y, [classes.index(c) for c in pick])
        if m.sum() > 3:
            Z, yy = ml.pca_2d(X[m], y[m]); st.scatter_chart(pd.DataFrame({"pc1": Z[:, 0], "pc2": Z[:, 1], "class": [classes[i] for i in yy]}), x="pc1", y="pc2", color="class")


def tools_audit():
    import dataset_analyzer
    st.title("Dataset Audit"); root = st.text_input("Dataset folder", DATASET_DIR)
    if st.button("Run audit"):
        try:
            r = dataset_analyzer.analyze(root); st.json(r.get("summary", {})); st.json(r["splits"])
            for w in r["warnings"]: st.warning(w)
            st.bar_chart(r["classes"])
            if r["leakage_across_splits"]: st.dataframe(r["leakage_across_splits"][:50])
        except Exception as e: st.error(str(e))


def inscription_photos():
    st.title("Inscription Photos")
    st.caption("Real wall photos from your inscription folder. They have NO text labels, so they cannot measure accuracy; they are for the Scan demo, "
               "checking line segmentation, and cutting line crops you can label to build a real line dataset.")
    files = inscription_files()
    if not files:
        st.info(f"'{INSCRIPTION_DIR}' folder-la photos illa. Unga inscription photos-a project folder-la 'inscription' nu oru folder-la podunga (illa KAVETTU_INSCRIPTIONS set pannunga)."); return
    rows = []
    for f in files:
        im = dio.imread_unicode(f, cv2.IMREAD_COLOR)
        h, w = (im.shape[:2] if im is not None else (0, 0))
        rows.append({"file": os.path.basename(f), "width": w, "height": h, "note": "unreadable" if im is None else ("too small (<300 px)" if min(h, w) < 300 else "")})
    st.dataframe(rows, hide_index=True)
    small = sum(1 for r in rows if r["note"]); st.write(f"**{len(rows)}** photos, **{small}** unusable/too small for recognition.")
    f = st.selectbox("Photo", files, format_func=os.path.basename)
    im = dio.imread_unicode(f, cv2.IMREAD_COLOR)
    if im is None: st.error("Cannot read this file."); return
    st.image(rgb(im), caption=os.path.basename(f))
    c1, c2 = st.columns(2)
    if c1.button("Send to Scan / modules 2-4"): SS["img"] = im; SS["img_name"] = os.path.basename(f); st.success("Set aachu - Scan Inscription page-ku ponga.")
    if c2.button("Cut line crops for labelling"):
        import io, zipfile
        from segmentation import segment_paragraph
        from preprocess import to_gray
        seg = segment_paragraph(im); g = to_gray(im); buf = io.BytesIO(); stem = os.path.splitext(os.path.basename(f))[0]
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            csv_lines = ["image,labels"]
            for i, l in enumerate(seg["lines"]):
                crop = g[l["y0"]:l["y1"]]
                if crop.size == 0: continue
                name = f"{stem}_line{i + 1:02d}.png"; z.writestr(name, cv2.imencode(".png", crop)[1].tobytes()); csv_lines.append(f"{name},")
            z.writestr("labels.csv", "\n".join(csv_lines))
        st.success(f"{len(seg['lines'])} line crops. Fill the 'labels' column (class names separated by spaces, e.g. க கா) and send me a few.")
        st.download_button("Download crops (zip)", buf.getvalue(), f"{stem}_lines.zip", "application/zip")


def tools_synth():
    import tile_lines
    st.title("Synthetic Generator"); st.caption("Real glyph tiles-la irundhu training lines (CRNN-ku). Random sequences - real Tamil sentences illa.")
    n = st.number_input("Lines", 1, 5000, 50)
    if st.button("Generate"):
        D = _loaded(); b = tile_lines.bank(*D["train"], D["classes"]); out = tile_lines.export(b, int(n))
        st.success(f"{n} lines -> {out}")
        for i in range(3): st.image(os.path.join(out, "images", f"line_{i:05d}.png"))


def recog_history():
    st.title("Recognition History"); H = db.list_history(uid())
    if H: st.dataframe([{"file": h["fname"], "model": h["model_text"], "corrected": h["fixed_text"], "conf": round(h["conf"], 3)} for h in H])
    else: st.info("History illa.")


def profile():
    st.title("User Profile"); u = SS.get("user")
    if u: st.write(u); st.metric("Saved results", len(db.list_collection(u["id"])))
    else: st.info("Sidebar-la login / register pannunga.")


def about():
    st.title("About & Help")
    st.write("Kavettu AI: Vatteluttu inscription recognition -> Modern Tamil -> English -> evidence-based history.")
    st.subheader("Honest status")
    st.table([{"Item": a, "Status": b} for a, b in [
        ("Character recognition", "Trained on your isolated-glyph dataset; run Train Model, then check Model Evaluation (test split)"),
        ("Paragraph / line accuracy", "NOT validated on real inscriptions - collect verified lines and test"),
        ("Sequence OCR (CRNN)", "Code ready; trained on synthetic tile lines only; needs TensorFlow"),
        ("Inscription detection (YOLO/RT-DETR)", "Needs your annotated boxes; classical OpenCV works meanwhile"),
        ("Modern Tamil", "Only as correct as label_map.json (you fill it in module 8)"),
        ("English / LLM", "Needs ANTHROPIC_API_KEY; output not verified"),
        ("History / Ask AI", "knowledge/*.json: 3 seed temples + the real DHARMA corpus (375 inscriptions, every answer cites a file)"),
        ("Epigraphy corpus", "Real scholar-edited texts; no photographs, so it does not train the image model")]])
    st.caption(corpus.CREDIT)
