"""InscriptIQ screens (landing, login, dashboard, scan workflow, temples, Ask AI, profile ...).
Backend logic is reused from pages_core / pages_more / the model modules; this file is only the UI layer."""
import re, glob, html as _h
import cv2, numpy as np, streamlit as st
from config import *
import db, rag, llm, corpus, analysis, reconstruct, modern_tamil, enhancement, detection
import pages_core as C, pages_more as M, pages_corpus as P
from preprocess import to_gray, binarize
from segmentation import segment_paragraph, draw_boxes
from pipeline import recognize_paragraph
from ui_helpers import *
import theme, learn, scan
from theme import html, page_header, stepper, stat, card, icon, LOGO

DEV_MODE = os.environ.get("INSCRIPTIQ_DEV") == "1"      # developer tools only appear when the program is started with this set
esc = lambda s: _h.escape(str(s or ""))


# ------------------------------------------------------------------ navigation / state
def go(page):
    SS["page"] = page; SS["view"] = "app"; SS["devsel"] = ""


def user_name():
    u = SS.get("user")
    return (u.get("name") or u["email"].split("@")[0]).title() if u else "Guest"


def set_image(img, name, sig=None):
    """New image -> forget everything computed from the old one."""
    if SS.get("img_sig") == (sig or name): return
    for k in ("result", "_seg", "_stages", "_work", "excluded", "english", "modern", "last", "final_tamil", "_res_key", "_logged"): SS.pop(k, None)
    SS["img"], SS["img_name"], SS["img_sig"] = img, name, (sig or name)


def need_image():
    if SS.get("img") is None:
        st.info("Upload an inscription image first.")
        st.button("Go to Upload Inscription", on_click=go, args=("upload",), type="primary")
        return None
    return SS["img"]


def work_img():
    """Image used by the workflow: original, or CLAHE+denoise version if the user switched it on."""
    img = SS["img"]
    if not SS.get("use_enh"): return img
    k = (SS.get("img_sig"), "enh")
    if SS.get("_work", (None,))[0] != k: SS["_work"] = (k, enhancement.enhance_pipeline(img, 2.0, 5, 0.4)[0])
    return SS["_work"][1]


def get_seg():
    k = (SS.get("img_sig"), bool(SS.get("use_enh")), SS.get("det_thr", 0.2))
    if SS.get("_seg", (None,))[0] != k:
        with st.spinner("Finding letters..."): SS["_seg"] = (k, *scan.find_letters(work_img(), SS.get("det_thr", 0.2)))
    return SS["_seg"][1]


def new_scan():
    """Forget the current image and open a fresh uploader (the uploader key changes so the old file is dropped)."""
    for k in ("img", "img_name", "img_sig", "result", "_seg", "_stages", "_work", "excluded", "meaning", "last", "final_tamil", "_res_key", "_logged", "manual"): SS.pop(k, None)
    SS["up_n"] = SS.get("up_n", 0) + 1; go("upload")


def stepper(current):
    """Clickable progress steps: go back to any earlier step."""
    names = ["Upload", "Preprocess", "Lines", "Characters", "Recognize", "Translate"]; keys = list(FLOW)
    with st.container(key="stepper"):
        for col, (j, (k, n)) in zip(st.columns(6), enumerate(zip(keys, names))):
            col.button(f"{j + 1}. {n}", key="st_" + k, type="primary" if k == current else "secondary", disabled=(k != "upload" and SS.get("img") is None),
                       on_click=go, args=(k,), use_container_width=True)


def system_checks():
    """What the scan engine needs, and what is missing on THIS computer."""
    import importlib.util as iu
    has = lambda m: iu.find_spec(m) is not None
    mdl = predictor() is not None
    return [
        ("Letter classifier (CNN)", mdl, "OK" if mdl else ("model file found but not loaded: pip install tensorflow" if os.path.exists(KERAS_MODEL_PATH) else "no model yet: use Developer tools > Train Model")),
        ("Letter detector weights", os.path.exists(RFDETR_PATH), f"OK ({RFDETR_PATH})" if os.path.exists(RFDETR_PATH) else "put letter_detector_rfdetr.pth in the outputs folder"),
        ("Detector libraries", has("rfdetr") and has("torch"), "OK" if (has("rfdetr") and has("torch")) else "run: pip install torch rfdetr supervision"),
        ("English translation (LLM)", llm.available(), "OK" if llm.available() else "not set up")]


def status_panel():
    chk = system_checks(); core = chk[0][1] and chk[1][1] and chk[2][1]
    if not core:
        st.error("Wall photos-la letters-a kandupidikka letter detector venum. Adhu illaama real photos-la 1-2 letters mattum dhaan kidaikkum.")
    with st.expander("System check - scan engine ready-a?", expanded=not core):
        for n, ok, hint in chk: st.write(("✅ " if ok else "❌ ") + f"**{n}** - {hint}")


def nav_bar(back, nxt, nxt_label):
    a, _, b = st.columns([1, 4, 1.6])
    a.button("← Back", on_click=go, args=(back,), use_container_width=True) if back else None
    if nxt: b.button(nxt_label, on_click=go, args=(nxt,), type="primary", use_container_width=True)


# ------------------------------------------------------------------ landing + auth
def landing():
    theme.inject(theme.HIDE_SIDEBAR)
    with st.container(key="topnav"):
        c = st.columns([2.4, .8, .9, .8, 1.2, 1.3], vertical_alignment="center")
        with c[0]: html(f'<div class="topnav"><span class="logo">{LOGO.format(s=38)}{theme.BRAND}</span></div>')
        c[1].button("Home", key="n_home", type="tertiary", on_click=lambda: SS.update(view="landing"))
        c[2].button("Features", key="n_feat", type="tertiary", on_click=go, args=("upload",))
        c[3].button("History", key="n_hist", type="tertiary", on_click=go, args=("history",))
        c[4].button("About & Help", key="n_about", type="tertiary", on_click=go, args=("about",))
        c[5].button("Get Started", key="gs1", type="primary", on_click=lambda: SS.update(view="auth"), use_container_width=True)
    uri = theme.photo_uri()
    bg = (f'.st-key-hero{{background:linear-gradient(90deg,rgba(250,245,253,.97) 0%,rgba(250,245,253,.88) 40%,rgba(111,42,163,.25) 100%),'
          f'url("{uri}") right center/cover}}' if uri else '.st-key-hero{background:linear-gradient(120deg,#faf5fd,#d9bdf0)}')
    st.markdown(f"<style>{bg}</style>", unsafe_allow_html=True)
    with st.container(key="hero"):
        st.markdown(f"# {theme.BRAND}")
        st.markdown("## Translating Ancient Tamil Into Modern Tamil & English")
        st.write("An AI-powered solution to recognize Vatteluttu inscriptions and convert them into meaningful text.")
        st.button("Get Started", key="gs2", type="primary", on_click=lambda: SS.update(view="auth"))
    with st.container(key="hl"):      # each highlight opens the real feature (as guest if not logged in)
        for col, (lab, pg, ic) in zip(st.columns(3), [("AI Recognition", "upload", ":material/memory:"),
                                                      ("Tamil to English Translation", "translate", ":material/translate:"),
                                                      ("Historical Insights", "history", ":material/history_edu:")]):
            col.button(lab, icon=ic, key="hl_" + pg, on_click=go, args=(pg,), use_container_width=True)
    st.caption("Login is optional. Without it you use InscriptIQ as a guest, and your scans are not kept for you.")
    st.subheader("From a stone photo to a readable translation")
    cols = st.columns(4)
    for col, (t, d, pg) in zip(cols, [("Scan", "Upload a wall or stone photo; the image is cleaned, and lines and letters are cut out.", "upload"),
                                      ("Recognize", "Each Vatteluttu letter is predicted with a confidence score. Doubtful letters are flagged, never hidden.", "recognize"),
                                      ("Translate", "Letters are joined into words, converted to Modern Tamil and explained in English.", "translate"),
                                      ("Explore", "Temples, dynasties and a map, with every fact tied to a source.", "temples")]):
        with col:
            card(t, d); st.button(f"Open {t}", key="f_" + t, on_click=go, args=(pg,), use_container_width=True)
    st.subheader("Temples with inscriptions")
    T = M.temples()
    for col, t in zip(st.columns(max(len(T), 1)), T):
        with col:
            card(esc(t["name"]), f'{esc(t["place"])}<br><span class="chip">{esc(t["period"])}</span>')
            col.button("Explore More", key="lt_" + t["id"], on_click=lambda i=t["id"]: (go("temples"), SS.update(temple=i)), use_container_width=True)
    st.subheader("About")
    st.write("InscriptIQ reads Vatteluttu inscriptions with computer vision and a trained letter classifier. "
             "Results on real wall photos can be wrong, so uncertain letters are marked and you can correct them before translating.")


def auth_page():
    theme.inject(theme.HIDE_SIDEBAR)
    mode = SS.setdefault("auth_mode", "login"); reg = mode == "register"
    uri = theme.photo_uri()
    st.markdown("<style>.st-key-authart{background-image:linear-gradient(rgba(60,15,90,.72),rgba(44,11,63,.82))" + (f',url("{uri}")' if uri else "") + ";}</style>", unsafe_allow_html=True)
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        with st.container(key="authart"):
            html(f'<div class="tag">Discover the Past…<br>with {theme.BRAND}</div>')
    with right:
        with st.container(key="authcard"):
            html(f'<div class="authlogo">{LOGO.format(s=54)}<h2>{theme.BRAND}</h2><p>{"Create your account" if reg else "Login to continue your journey"}</p></div>')
            with st.form("authform", border=False):
                name = st.text_input("Name") if reg else ""
                email = st.text_input("Email address"); pw = st.text_input("Password", type="password")
                ok = st.form_submit_button("Register" if reg else "Login", type="primary", use_container_width=True)
            if ok:
                if reg:
                    i, msg = db.register(email, name, pw)
                    if i: SS["user"] = {"id": i, "email": email.strip().lower(), "name": name}; go("dashboard"); st.rerun()
                    else: st.error(msg)
                else:
                    r = db.login(email, pw)
                    if r: SS["user"] = r; go("dashboard"); st.rerun()
                    else: st.error("Email or password is wrong.")
            a, b = st.columns([2, 1])
            a.caption("Already have an account?" if reg else "Don't have an account?")
            b.button("Login" if reg else "Register", key="swap", on_click=lambda: SS.update(auth_mode="login" if reg else "register"))
            st.button("Continue as guest", use_container_width=True, on_click=go, args=("dashboard",))
            st.button("← Back to home", type="tertiary", on_click=lambda: SS.update(view="landing"))


# ------------------------------------------------------------------ dashboard
def dashboard():
    H = db.list_history(uid())
    good = sum(1 for h in H if h["conf"] >= CONF_THRESHOLD)
    chars = sum(len(re.sub(r"[\s\[\]?]", "", h["fixed_text"] or "")) for h in H)
    uri = theme.photo_uri()
    st.markdown("<style>.st-key-welcome{background-image:linear-gradient(90deg,#fff 45%,rgba(255,255,255,.55))" + (f',url("{uri}")' if uri else "") + "}</style>", unsafe_allow_html=True)
    with st.container(key="welcome"):
        st.markdown(f"# Welcome Back, {esc(user_name())}!"); st.caption("Explore the ancient heritage of Tamil")
    a, b, c = st.columns(3)
    with a: stat("Total scans", len(H), "upload")
    with b: stat("Successful recognitions", good, "check")
    with c: stat("Characters recognized", f"{chars:,}", "book")
    st.subheader("Quick actions")
    with st.container(key="qa"):
        q = st.columns(4)
        for col, (lab, pg, ic) in zip(q, [("Upload Inscription", "upload", ":material/upload:"), ("Explore Temples", "temples", ":material/temple_hindu:"),
                                          ("Ask AI", "ask", ":material/auto_awesome:"), ("View History", "recog_hist", ":material/history:")]):
            col.button(lab, icon=ic, key="qa_" + pg, on_click=go, args=(pg,), use_container_width=True)


def _ago(t):
    import time
    d = int(time.time() - t)
    return "just now" if d < 90 else f"{d // 60} min ago" if d < 3600 else f"{d // 3600} h ago" if d < 86400 else f"{d // 86400} d ago"


# ------------------------------------------------------------------ scan workflow
def upload_page():
    page_header("Scan Inscription", "Upload a clear image of the ancient inscription", "upload"); stepper("upload")
    a, b = st.columns(2, gap="large")
    with a:
        up = st.file_uploader("Drag & drop image here", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"], key=f"up_main_{SS.get('up_n', 0)}")
        if up is not None:
            im = decode_upload(up)
            if im is None: st.error("This file could not be read as an image.")
            else: set_image(im, up.name, (up.name, up.size))
        files = inscription_files()
        if files:
            with st.expander(f"Or use a sample photo ({len(files)})"):
                f = st.selectbox("Photo", files, format_func=os.path.basename)
                if st.button("Use this photo"):
                    im = dio.imread_unicode(f, cv2.IMREAD_COLOR)
                    if im is None: st.error("Could not read this photo.")
                    else: set_image(im, os.path.basename(f)); st.rerun()
    with b:
        st.markdown("**Preview**")
        if SS.get("img") is None: st.caption("Your image will appear here.")
        else:
            st.image(rgb(SS["img"]), caption=SS.get("img_name"), use_container_width=True)
            st.button("Start Recognition →", type="primary", on_click=go, args=("preprocess",), use_container_width=True)
            st.button("Choose a different photo", on_click=new_scan, use_container_width=True)


def preprocess_page():
    page_header("Image Preprocessing", "Enhance the image for better recognition", "sparkle"); stepper("preprocess")
    img = need_image()
    if img is None: return
    k = SS.get("img_sig")
    if SS.get("_stages", (None,))[0] != k:
        s = 1.0 if max(img.shape[:2]) <= 1400 else 1400 / max(img.shape[:2])
        sm = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
        g = to_gray(sm); dn = enhancement.denoise(g, 5); en = enhancement.clahe_color(dn, 2.0)
        SS["_stages"] = (k, [("Original", rgb(sm)), ("Grayscale", g), ("Noise removal", dn), ("Enhanced", en), ("Threshold", binarize(en))])
    for col, (name, im) in zip(st.columns(5), SS["_stages"][1]):
        col.image(im, caption=name, use_container_width=True)
    st.toggle("Use the enhanced image for the next steps", key="use_enh", help="Off = the original photo is used for segmentation and recognition.")
    nav_bar("upload", "lines", "Next: Line Segmentation →")


def line_page():
    page_header("Line Segmentation", "Detect and separate inscription lines", "sparkle"); stepper("lines")
    if need_image() is None: return
    img = work_img(); seg = get_seg(); raw = to_gray(img)
    vis = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for l in seg["lines"]: cv2.rectangle(vis, (0, l["y0"]), (vis.shape[1] - 1, l["y1"]), (220, 40, 40), max(2, vis.shape[1] // 400))
    a, b = st.columns([1.4, 1], gap="large")
    a.image(rgb(vis), caption="Original inscription", use_container_width=True)
    with b:
        st.markdown(f"**Detected lines: {len(seg['lines'])}**")
        for i, l in enumerate(seg["lines"], 1): st.image(raw[l["y0"]:l["y1"]], caption=f"Line {i}  ·  {len(l['chars'])} characters", use_container_width=True)
        if not seg["lines"]: st.warning("No lines found. Go back and switch on the enhanced image, or try a sharper photo.")
    nav_bar("preprocess", "chars", "Next: Character Segmentation →")


def char_page():
    page_header("Character Segmentation", "Review the letters that will be recognized", "sparkle"); stepper("chars")
    if need_image() is None: return
    img = work_img(); seg = get_seg()
    allc = [(li, ci, c) for li, l in enumerate(seg["lines"]) for ci, c in enumerate(l["chars"])]
    ex = SS.setdefault("excluded", set())
    a, b = st.columns([1.4, 1], gap="large")
    a.image(rgb(draw_boxes(img, seg)), caption="Character bounding boxes", use_container_width=True)
    with b:
        m1, m2 = st.columns(2); m1.metric("Characters", len(allc) - len(ex)); m2.metric("Lines", len(seg["lines"]))
        labels = {f"L{li + 1}-C{ci + 1}": (li, ci) for li, ci, _ in allc}
        pick = st.multiselect("Remove wrong crops (specks, cracks, half letters)", list(labels), default=[k for k, v in labels.items() if v in ex])
        SS["excluded"] = {labels[p] for p in pick}
        st.caption("Removed crops are skipped in the next step.")
    st.markdown("**Individual crops**")
    cols = st.columns(10)
    for n, (li, ci, c) in enumerate(allc[:80]):
        cols[n % 10].image(c["gray"], caption=f"L{li + 1}-C{ci + 1}", use_container_width=True)
    if len(allc) > 80: st.caption(f"Showing the first 80 of {len(allc)} crops.")
    nav_bar("lines", "recognize", "Next: Recognition →")


def _run(img, route, thr, cp, p, lm, ex, det_thr=0.2):
    if route.startswith("Character"): return recognize_paragraph(img, p, label_map=lm, conf_threshold=thr, exclude=ex)
    if route.startswith("Detector"):
        import letter_pipeline
        return letter_pipeline.recognize_with_detector(img, p, letter_pipeline.get_detector(), label_map=lm, conf_threshold=thr,
                                                       det_threshold=det_thr, tile=960 if max(img.shape[:2]) > 1200 else 0)
    seg = segment_paragraph(img); raw = to_gray(img)
    lines = build_result_from_crnn([cp.read(raw[l["y0"]:l["y1"]]) for l in seg["lines"]], lm, thr)
    return {"lines": lines, "vis": draw_boxes(img, seg), "bw": seg["bw"], "text": "", "n_uncertain": sum(i["uncertain"] for l in lines for i in l["items"]),
            "avg_conf": float(np.mean([l["avg_conf"] for l in lines])) if lines else 0.0}


def recognize_page():
    page_header("Character Recognition", "Recognize each character using AI", "chip"); stepper("recognize")
    if need_image() is None: return
    p = predictor(); cp = crnn_predictor()
    if p is None and cp is None: need_model(); return
    thr = CONF_THRESHOLD
    if DEV_MODE:
        with st.expander("Recognition settings"):
            thr = st.slider("Low-confidence threshold", 0.1, 0.95, CONF_THRESHOLD)
            SS["det_thr"] = st.slider("Letter detector sensitivity", 0.05, 0.8, 0.2, help="Lower finds more letters (and more false ones).")
    ex = SS.get("excluded", set()); key = (SS.get("img_sig"), bool(SS.get("use_enh")), thr, SS.get("det_thr", 0.2), tuple(sorted(ex)))
    if SS.get("_res_key") != key:
        with st.spinner("Recognizing..."):
            try:
                if p is not None: res = recognize_paragraph(work_img(), p, label_map(), thr, ex, seg=get_seg())       # same letters as the Lines / Characters steps
                else: res = _run(work_img(), "Sequence route (CRNN)", thr, cp, p, label_map(), ex)
            except Exception as e: st.error(f"Recognition failed: {e}"); return
        rc = reconstruct.from_result(res); res["text"] = "\n".join(rc["lines"])
        SS["result"], SS["_res_key"] = res, key
        SS["last"] = {"text": res["text"], "model": res["text"], "file": SS.get("img_name", "image"), "conf": res["avg_conf"]}
        SS.pop("meaning", None)
        if SS.get("_logged") != key[:2]: db.add_history(uid(), SS.get("img_name", "image"), res["text"], res["text"], res["avg_conf"], _thumb_jpeg(SS["img"])); SS["_logged"] = key[:2]
    res = SS["result"]
    n_found = sum(len(l["items"]) for l in res["lines"])
    if n_found <= 3 and min(SS["img"].shape[:2]) > 400:
        st.info(f"Only {n_found} letter(s) were found. For best results, upload a close-up photo of a single line of letters.")
    a, b = st.columns([1, 1.2], gap="large")
    a.image(rgb(res["vis"]), caption="Detected characters", use_container_width=True)
    with b:
        m = st.columns(3); m[0].metric("Average confidence", f"{res['avg_conf']:.1%}")
        m[1].metric("Characters", n_found); m[2].metric("Unclear", res["n_uncertain"])
        st.progress(min(max(res["avg_conf"], 0.0), 1.0))
        if res["n_uncertain"]: st.caption(f"{res['n_uncertain']} letter(s) are unclear and shown in [brackets]. You can correct them below.")
        fixed = st.text_area("Recognized text (edit to correct)", SS["last"]["text"], height=150)
        SS["last"]["text"] = fixed; SS["final_tamil"] = fixed
    rows = [{"Line": li + 1, "Letter": it["tamil"], "Confidence": it["conf"], "Check": "unclear" if it["uncertain"] else ""}
            for li, l in enumerate(res["lines"]) for it in l["items"]]
    with st.expander(f"Letter by letter ({len(rows)})"):
        st.dataframe(rows, hide_index=True, column_config={"Confidence": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.2f")})
    nav_bar("chars", "translate", "Next: Translation →")


def _alternatives():
    """Next-best guesses for the uncertain letters, so the LLM can choose between them."""
    res = SS.get("result"); out = []
    if not res: return ""
    for li, l in enumerate(res["lines"], 1):
        for n, it in enumerate(l["items"], 1):
            if it.get("uncertain"):
                alts = [(theme_label(c), q) for c, q in it.get("top3", [])]
                out.append(f"line {li} letter {n}: " + ", ".join(f"{a} ({q:.0%})" for a, q in alts))
    return "\n".join(out[:40])


def theme_label(c):
    try: return label_map().get(c) or c
    except Exception: return c


def _thumb_jpeg(img, side=900):
    try:
        import cv2
        h, w = img.shape[:2]; f = min(1.0, side / max(h, w))
        if f < 1: img = cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85]); return buf.tobytes() if ok else None
    except Exception: return None


def _report_html(title, raw, words, modern, eng, image_bytes=None):
    import base64, report
    b64 = base64.b64encode(image_bytes).decode() if image_bytes else None
    return report.html_report(title, raw, modern or "", eng or "", [], b64, None, words or "", auto_print=True)


def translate_page():
    page_header("LLM + RAG Translation", "Get the meaning and translation", "translate"); stepper("translate")
    if SS.get("result") is None:
        st.info("No scan yet. Type or paste Tamil text below to get its meaning, or scan an inscription first.")
        txt = st.text_area("Tamil text", SS.get("manual", ""), height=120, key="manual_ta"); SS["manual"] = txt
        st.button("Scan an inscription instead", on_click=go, args=("upload",))
        if not txt.strip(): return
    else: txt = SS["last"]["text"]
    M_ = SS.get("meaning")
    if txt.strip() and llm.available() and not (M_ and M_.get("for") == txt):      # meaning is made once per text, automatically
        try:
            with st.spinner("Reading the meaning..."): SS["meaning"] = {**llm.explain_inscription(txt, _alternatives()), "for": txt}
        except Exception as e:
            print("[InscriptIQ] meaning failed:", e); SS["meaning"] = {"for": txt, "failed": True}
        M_ = SS["meaning"]
    M_ = M_ if (M_ and M_.get("for") == txt) else {}
    doc, sc = corpus.match(txt) if txt.strip() else (None, 0)
    modern = M_.get("modern_tamil") or ""; eng = M_.get("english") or (doc and doc["translation_en"]) or ""
    if SS.get("result") is not None and (M_.get("words") or modern or eng) and SS.get("_saved_for") != (txt, modern, eng):
        db.set_translation(uid(), SS.get("img_name", "image"), M_.get("words") or txt, modern, eng, M_.get("words") or ""); SS["_saved_for"] = (txt, modern, eng)
    wait = ("The meaning could not be read just now. Press Refresh." if M_.get("failed") else "The meaning is not available right now.")
    a, b, c = st.columns(3, gap="medium")
    with a: card("Recognized Ancient Tamil", esc(txt).replace("\n", "<br>") + (f'<div style="font-size:.9rem;color:#7a6490;margin-top:.6rem">Final reading (pulli added, doubts resolved)</div><div style="font-size:1.3rem;color:#6a0f2c">{esc(M_["words"])}</div>' if M_.get("words") else ""), big=True)
    with b: card("Modern Tamil Meaning", esc(modern).replace("\n", "<br>") if modern else f'<span style="color:#7a6490;font-size:1rem">{wait}</span>', big=bool(modern))
    with c: card("English Translation", esc(eng) if eng else f'<span style="color:#7a6490">{wait}</span>')
    if doc and doc["translation_en"]: st.success(f"A published scholar translation exists for this text ({doc['id']}).")
    st.write("")
    t1, t2, t3, _ = st.columns([1.5, 1.7, 1.7, 1])
    if t1.button("Save to Collection", icon=":material/bookmark:", use_container_width=True):
        db.add_collection(uid(), SS.get("img_name", "Inscription"), txt, f"Modern Tamil: {modern}\nEnglish: {eng}")
        db.set_translation(uid(), SS.get("img_name", "image"), txt, modern, eng); st.success("Saved to My Collection.")
    if t2.button("Refresh meaning", icon=":material/refresh:", use_container_width=True): SS.pop("meaning", None); st.rerun()
    t3.button("Scan another", icon=":material/add_a_photo:", on_click=new_scan, use_container_width=True)
    if modern or eng:
        st.download_button("Download as PDF", _report_html(SS.get("img_name", "Inscription"), txt, M_.get("words", ""), modern, eng, _thumb_jpeg(SS["img"]) if SS.get("img") is not None else None),
                           file_name="inscription_report.html", mime="text/html", icon=":material/picture_as_pdf:", help="Opens the print window. Choose Save as PDF.")
    if M_.get("english"): st.caption("The meaning is machine-generated and may contain mistakes, especially when letters are unclear.")
    ex = analysis.extract(txt)
    if ex["entities"] or ex["dates"] or ex["regnal_years"]:
        st.subheader("Historical insights")
        html("".join(f'<span class="chip">{esc(e["name"])}</span>' for e in ex["entities"]) + "".join(f'<span class="chip">{esc(d)}</span>' for d in list(ex["dates"]) + list(ex["regnal_years"])))
    nav_bar("recognize", None, "")


# ------------------------------------------------------------------ explore / learn / account
def _temple_img(tid):
    import glob as g, base64
    f = (g.glob(os.path.join("assets", "temples", tid + ".*")) or [None])[0]
    if not f: return LOGO.format(s=64)
    return f'<img alt="" src="data:image/{f.rsplit(".", 1)[-1].replace("jpg", "jpeg")};base64,{base64.b64encode(open(f, "rb").read()).decode()}">'


_IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".jfif", ".bmp", ".avif")
_ALIASES = {"brihadisvara": ["brihad", "bragad", "big", "peruvudaiyar", "tanjore", "thanjavur", "thanjai"], "gangaikonda": ["gangai", "cholapuram", "kondacholapuram"],
            "airavatesvara": ["airavat", "airavadeswar", "darasuram", "dharasuram", "tarasuram"]}


def _temple_images():
    """Every picture under assets/ (any sub-folder, any upper/lower case extension), as (normalized file name, path)."""
    out = []
    for r, _, fs in os.walk(os.path.join(BASE_DIR, "assets")):
        for f in sorted(fs):
            if f.lower().endswith(_IMG_EXT): out.append((re.sub(r"[^a-z0-9]", "", f.lower().rsplit(".", 1)[0]), os.path.join(r, f)))
    return out


def _temple_photo(t):
    imgs = _temple_images(); T = M.temples()
    keys = {re.sub(r"[^a-z0-9]", "", w.lower()) for w in re.split(r"\W+", f"{t['name']} {t['place']} {t['id']}") if len(w) >= 3}
    keys.add(re.sub(r"[^a-z0-9]", "", t["id"].lower()))
    for stem, alist in _ALIASES.items():
        if any(stem[:6] in k for k in keys): keys |= set(alist)
    keys = {k for k in keys if k and k not in ("temple", "the")}
    for stem, path in imgs:
        if any(k in stem for k in keys): return path
    if imgs and len(imgs) == len(T):                       # same number of photos as temples, names did not match: use the order
        return sorted(p for _, p in imgs)[[x["id"] for x in T].index(t["id"])]
    return None


def temples_page():
    page_header("Explore Temples", "Tamil temples, their builders and their inscriptions", "temple")
    print("[InscriptIQ] temple photos found:", [os.path.basename(p) for _, p in _temple_images()])
    T = M.temples()
    if not T: st.warning("Add temples to knowledge/temples.json."); return
    sel = SS.get("temple"); t = next((x for x in T if x["id"] == sel), None) if sel else None
    if t:
        st.button("← All temples", on_click=lambda: SS.pop("temple", None))
        a, b = st.columns([1, 1.2], gap="large")
        with a:
            f = _temple_photo(t)
            if f: st.image(f, use_container_width=True)
            else: html(f'<div class="tcard"><div class="band" style="height:220px">{LOGO.format(s=90)}</div></div>')
        with b:
            st.subheader(t["name"]); st.write(t["description"])
            m = st.columns(3); m[0].metric("Builder", t["builder"]); m[1].metric("Period", t["period"]); m[2].metric("Place", t["place"])
            st.caption(f"Source: {t['source']}")
            if t.get("inscriptions"):
                st.markdown("**What the inscriptions here record**")
                for i in t["inscriptions"]:
                    with st.expander(f"{i['title']}  -  {i['ruler']}"): st.write(i["text"])
                st.caption(f"Summarised from [published descriptions]({t['inscriptions_source']}).")
            st.markdown("**History and inscriptions**")
            hits = rag.KB().search(t["name"].split()[0], k=4, min_score=0.1)
            for h in hits: st.markdown(f"{h['text']}  \n*Source: {h['source']}*")
            if not hits: st.caption("No further notes in the knowledge base yet.")
            site = None
            if corpus.available():
                site = next((s for s in corpus.sites() if t["place"].split()[0].lower()[:5] in s["place"].lower()), None)
                if site: st.markdown(f"**Inscriptions recorded at {site['place']}:** {site['n']}")
            st.button("Open History Explorer", on_click=_hist_open_place, args=((site or {}).get("place", ""),))
        return
    if True:
        for row in range(0, len(T), 3):
            for col, t in zip(st.columns(3, gap="medium"), T[row:row + 3]):
                with col:
                    f = _temple_photo(t)
                    if f: st.image(f, use_container_width=True)
                    band = "" if f else '<div class="band">' + LOGO.format(s=64) + "</div>"
                    html(f'<div class="tcard">{band}<div class="body"><h4>{esc(t["name"])}</h4>'
                         f'<div class="meta">{esc(t["place"])} · {esc(t["builder"])}</div><span class="chip">{esc(t["period"])}</span></div></div>')
                    col.button("Explore More", key="t_" + t["id"], on_click=lambda i=t["id"]: SS.update(temple=i), use_container_width=True)


def ask_page():
    page_header("Ask AI", "Ask anything about Tamil inscriptions, scripts, dynasties and temples", "sparkle")
    chat = SS.setdefault("chat", [])
    ideas = ["What is Vatteluttu?", "Who built the Brihadisvara Temple, and what do its inscriptions say?", "What are regnal years in inscriptions?",
             "Why does Vatteluttu have no pulli?"]
    q = None
    if not chat:
        for col, s in zip(st.columns(2), ideas):
            if col.button(s, use_container_width=True, key="idea_" + s): q = s
    for m in chat:
        with st.chat_message(m["role"]): st.write(m["text"]); m.get("src") and st.caption(m["src"])
    q = st.chat_input("Ask about inscriptions, scripts, dynasties or temples") or q
    if not q: return
    chat.append({"role": "user", "text": q})
    with st.chat_message("user"): st.write(q)
    with st.chat_message("assistant"):
        hits = rag.retrieve(q)
        if llm.available():
            try:
                hits, gen = rag.stream_answer(q, chat[:-1]); text = st.write_stream(gen)
            except Exception as e:
                print("[InscriptIQ] Ask AI failed:", e)
                text = "Sorry, I could not get an answer just now. Please check your internet connection and try again."; st.write(text)
        elif hits:
            text = "\n\n".join(h["text"] for h in hits); st.write(text)
        else:
            text = "The AI service is not available right now, so I can only show saved records, and none matched your question."; st.write(text)
    src = ("From the records: " + "; ".join(h["title"] for h in hits)) if hits else ""
    chat.append({"role": "assistant", "text": text, "src": src})
    st.rerun()


def map_page_ui():
    page_header("Historical Map", "Temples and inscription sites of Tamil Nadu", "temple")
    pts = [{"lat": t["lat"], "lon": t["lon"], "name": t["name"], "place": t["place"], "period": t["period"]} for t in M.temples() if t.get("lat")]
    if corpus.available():
        by = {s["place"]: s for s in corpus.sites()}
        pts += [{"lat": v[0], "lon": v[1], "name": k, "place": f"{by[k]['n']} inscriptions", "period": ""} for k, v in corpus.SITE_COORDS.items() if k in by]
    if not pts: st.info("No locations available."); return
    st.map([{"lat": q["lat"], "lon": q["lon"]} for q in pts], zoom=6, size=900)
    for row in range(0, len(pts), 3):
        for col, q in zip(st.columns(3), pts[row:row + 3]):
            with col: card(esc(q["name"]), f'{esc(q["place"])}<br><span class="chip">{esc(q["period"])}</span>' if q["period"] else esc(q["place"]))


def audio_page():
    page_header("Audio History", "Listen to the text read aloud", "sparkle")
    M_ = SS.get("meaning") or {}
    lang = st.radio("Language", ["Tamil", "English"], horizontal=True)
    default = (M_.get("modern_tamil") if lang == "Tamil" else M_.get("english")) or (SS.get("final_tamil") if lang == "Tamil" else "") or ""
    text = st.text_area("Text to read", default, height=140, key=f"aud_{lang}")
    if st.button("Listen", icon=":material/volume_up:", type="primary") and text.strip():
        try:
            from tts import speak_tamil
            st.audio(speak_tamil(text, lang="ta" if lang == "Tamil" else "en"), format="audio/mp3")
        except Exception: st.warning("Audio needs an internet connection.")


def _hist_open_place(place):
    SS["h_place"] = place; SS["h_q"] = ""; SS["h_ruler"] = ""; SS["h_only"] = True; SS["h_n"] = 20; SS.pop("hist_id", None); go("history")


def _hist_sites():
    """Real sites only: places with 3+ inscriptions (single bronzes/objects are searchable but not listed as places)."""
    return [s for s in corpus.sites() if s["n"] >= 3 and s["place"] != "(unknown)"]


def history_page():
    import unicodedata
    fold = corpus.fold
    page_header("History Explorer", "Read real inscriptions of Tamil Nadu, with their meaning", "history")
    if not corpus.available(): st.info("No inscription records are available."); return
    sel = SS.get("hist_id"); d = corpus.by_id(sel) if sel else None
    if d:                                                        # ---- detail view
        st.button("← Back to the list", on_click=lambda: SS.pop("hist_id", None))
        st.subheader(d["title"])
        meta = [d["place"] if d["place"] != d["title"] else "", d["ruler"], d["regnal_year"] and f"Regnal year {d['regnal_year']}",
                (d["script"] or "").title()]
        html("".join(f'<span class="chip">{esc(x)}</span>' for x in meta if x))
        if d["summary"]: st.markdown(f"**In short:** {d['summary']}")
        tabs = []
        if d["translation_en"]: tabs.append(("Meaning in English", d["translation_en"], "w"))
        tam = d["edition_tamil"]; auto = False
        if not tam and d["edition_latin"]:
            try:
                import translit; tam = translit.to_tamil(d["edition_latin"]); auto = True
            except Exception: tam = ""
        if tam: tabs.insert(0, ("Inscription text (Tamil script)" if not auto else "Inscription text (Tamil script, automatic)", tam, "t"))
        if d["edition_latin"]: tabs.append(("Roman letters", d["edition_latin"], "t"))
        if d["commentary"]: tabs.append(("Notes", d["commentary"], "w"))
        if not tabs: st.info("Only a short description is recorded for this inscription."); return
        for tab, (n, body, kind) in zip(st.tabs([t[0] for t in tabs]), tabs):
            with tab: st.text(body) if kind == "t" else st.write(body)
        if not d["translation_en"]: st.caption("An English translation has not been published for this inscription.")
        return
    # ---- list view
    sites = _hist_sites(); counts = {s["place"]: s["n"] for s in sites}
    places = [""] + [s["place"] for s in sites]
    if SS.get("h_place") and SS["h_place"] not in places: places.insert(1, SS["h_place"])
    R = corpus.rulers(); rulers = [""] + [r for r, ids in R.items() if len(ids) >= 3]
    SS.setdefault("h_only", True)
    c1, c2, c3 = st.columns([2, 2, 2])
    q = c1.text_input("Search", key="h_q", placeholder="e.g. Rājarāja, temple, gift, lamp")
    place = c2.selectbox("Place", places, key="h_place", format_func=lambda x: f"{x}  ({counts.get(x, '')})" if x else "All places")
    ruler = c3.selectbox("Ruler", rulers, key="h_ruler", format_func=lambda x: f"{x}  ({len(R[x])})" if x else "All rulers")
    only = st.toggle("Only inscriptions with an English translation", key="h_only")
    qf = fold(q)
    docs = []
    for x in corpus.load():
        if place and x["place"] != place: continue
        if ruler and x["ruler"] != ruler: continue
        if only and not x["translation_en"]: continue
        if qf and qf not in fold(" ".join([x["title"], x["place"], x["ruler"], x["summary"], x["edition_latin"], x["translation_en"]])): continue
        docs.append(x)
    docs.sort(key=lambda x: (not x["translation_en"], not x["summary"], x["title"]))
    st.caption(f"{len(docs)} inscriptions found")
    if not docs:
        st.info("Nothing matches. Try a shorter word, or choose \"All places\" and \"All rulers\".")
    n = SS.setdefault("h_n", 20)
    for x in docs[:n]:
        with st.container(border=True):
            a, b = st.columns([5, 1], vertical_alignment="center")
            a.markdown(f"**{x['title']}**")
            a.caption(" · ".join(v for v in (x["place"] if x["place"] != x["title"] else "", x["ruler"], (x["script"] or "").title()) if v))
            if x["summary"]: a.write(x["summary"][:220] + ("…" if len(x["summary"]) > 220 else ""))
            b.button("Read", key="h_" + x["id"], on_click=lambda i=x["id"]: SS.update(hist_id=i), use_container_width=True)
    if len(docs) > n: st.button(f"Show more ({len(docs) - n} left)", on_click=lambda: SS.update(h_n=n + 20))


def collection_page():
    page_header("My Collection", "Saved inscriptions and translations", "book")
    q = st.text_input("Search", placeholder="Search title or text", label_visibility="collapsed").lower()
    rows = [r for r in db.list_collection(uid()) if q in (r["title"] + r["text"] + (r["note"] or "")).lower()]
    for r in rows:
        with st.container(border=True):
            st.markdown(f"**{r['title']}**"); st.code(r["text"], language=None)
            if r["note"]: st.write(r["note"])
            st.button("Delete", key=f"d{r['id']}", on_click=lambda i=r["id"]: db.delete_collection(uid(), i))
    if not rows: st.info("Nothing saved yet. Save a translation from the Translation step.")
    with st.expander("Add manually"):
        t = st.text_input("Title"); x = st.text_area("Text")
        if st.button("Add") and x.strip(): db.add_collection(uid(), t or "Untitled", x); st.rerun()


def recog_history_page():
    page_header("Recognition History", "Everything you have scanned", "history")
    H = db.list_history(uid())
    if not H: st.info("No history yet."); return
    for h in H:
        with st.container(border=True):
            a, b = st.columns([5, 1])
            a.markdown(f"**{h['fname']}**  ·  {_ago(h['t'])}  ·  confidence {h['conf']:.0%}")
            b.button("Delete", key=f"h{h['id']}", on_click=lambda i=h["id"]: db.delete_history(uid(), i), use_container_width=True)
            final = h.get("words") or ""
            ic, tc = st.columns([1, 2], gap="large")
            if h.get("image"): ic.image(h["image"], use_container_width=True)
            with tc:
                if final: st.markdown("**Final reading**"); st.markdown(f"<div style='font-size:1.3rem;color:#6a0f2c'>{esc(final)}</div>", unsafe_allow_html=True)
                if h.get("modern"): st.markdown("**Modern Tamil**"); st.write(h["modern"])
                if h.get("english"): st.markdown("**English**"); st.write(h["english"])
                if not (final or h.get("modern") or h.get("english")):
                    st.caption("The meaning was not generated for this scan. Open it again and go to the Translate step.")
            with st.expander("Letters as recognized"): st.text(h["model_text"] or h["fixed_text"] or "-")
            if final or h.get("modern") or h.get("english"):
                st.download_button("Download as PDF", _report_html(h["fname"], h["model_text"] or "", final, h.get("modern"), h.get("english"), h.get("image")),
                                   file_name=f"{os.path.splitext(h['fname'])[0]}_report.html", mime="text/html", key=f"pdf{h['id']}",
                                   icon=":material/picture_as_pdf:", help="Opens the print window. Choose Save as PDF.")


def profile_page():
    page_header("User Profile", "Your account and activity", "history"); u = SS.get("user")
    if not u: st.info("You are using InscriptIQ as a guest. Register to keep your scans and collection."); st.button("Login / Register", on_click=lambda: SS.update(view="auth")); return
    a, b = st.columns([1, 3])
    a.markdown(f'<div class="avatar">{esc(user_name()[:1])}</div>', unsafe_allow_html=True)
    with b: st.markdown(f"### {user_name()}"); st.caption(u["email"])
    m = st.columns(2); m[0].metric("Total scans", len(db.list_history(u["id"]))); m[1].metric("Saved collections", len(db.list_collection(u["id"])))
    with st.expander("Edit profile"):
        n = st.text_input("Name", u.get("name") or "")
        if st.button("Save name"): db.update_name(u["id"], n); u["name"] = n; st.success("Updated."); st.rerun()
    with st.expander("Change password"):
        o = st.text_input("Current password", type="password"); w = st.text_input("New password", type="password")
        if st.button("Change password"): (lambda r: (st.success if r[0] else st.error)(r[1]))(db.change_password(u["id"], o, w))
    st.button("Logout", on_click=logout)


def about_page():
    page_header("About & Help", "What InscriptIQ does and how to use it", "book")
    st.write("InscriptIQ reads Vatteluttu inscriptions from photos and explains them in Modern Tamil and English.")
    st.subheader("How it works")
    for n, (t, d) in enumerate([("Upload", "Add a clear photo of the inscription."), ("Clean up", "The image is enhanced so the carved letters stand out."),
                               ("Find letters", "Lines and individual letters are separated."), ("Recognize", "Each letter is identified, and unclear ones are marked."),
                               ("Translate", "The letters become words, then Modern Tamil and English.")], 1):
        st.markdown(f"**{n}. {t}** - {d}")
    st.subheader("Frequently asked questions")
    for q, a in [("Which photos work best?", "Sharp, evenly lit close-ups of one line of letters."),
                 ("Why are some letters in [brackets]?", "They were unclear. Correct them in the Recognition step before translating."),
                 ("Is the English translation final?", "It is a machine-made first draft. A published scholar translation is shown when one exists."),
                 ("Where is my data stored?", "On your own computer, in a local file.")]:
        with st.expander(q): st.write(a)
    st.caption("InscriptIQ - Ancient Tamil inscriptions, made readable.")


def logout():
    SS.update(user=None, view="landing", page="dashboard")


# ------------------------------------------------------------------ app shell
NAV = [("dashboard", "Dashboard", "dashboard"), ("upload", "Upload Inscription", "upload"), ("temples", "Explore Temples", "temple_hindu"),
       ("ask", "Ask AI", "chat"), ("learn", "Learn Vatteluttu", "menu_book"), ("audio", "Audio History", "headphones"),
       ("collection", "My Collection", "bookmark"), ("history", "History Explorer", "history_edu"), ("recog_hist", "Recognition History", "history"),
       ("profile", "User Profile", "person"), ("about", "About & Help", "help")]
FLOW = {"upload": upload_page, "preprocess": preprocess_page, "lines": line_page, "chars": char_page, "recognize": recognize_page, "translate": translate_page}
PAGES = {"dashboard": dashboard, "temples": temples_page, "ask": ask_page, "collection": collection_page, "recog_hist": recog_history_page,
         "profile": profile_page, "about": about_page, "map": map_page_ui, "learn": learn.learn_page, "audio": audio_page, "history": history_page, **FLOW}
def system_check_page():
    st.title("System Check")
    for n, ok, hint in system_checks(): st.write(("✅ " if ok else "❌ ") + f"**{n}** - {hint}")


DEV = {"System Check": system_check_page, "Technology Stack": C.tech_stack, "Reports": M.reports, "Dataset Audit": M.tools_audit, "Inscription Photos": M.inscription_photos,
       "Train Model": M.train_page, "Model Evaluation": M.eval_page, "ML Lab": M.ml_lab, "Synthetic Generator": M.tools_synth}


def _dev():
    if SS.get("devsel"): SS["page"] = "dev"


def shell():
    theme.inject(); db.init(); page = SS.setdefault("page", "dashboard")
    active = "upload" if page in FLOW else page
    with st.sidebar:
        html(f'<div class="brand">{LOGO.format(s=60)}<div>{theme.BRAND}</div><small>Ancient Scripts. Modern Insights.</small></div><div class="brand-orn"><i></i></div>')
        for key, label, ic in NAV:
            st.button(label, key="nav_" + key, icon=f":material/{ic}:", type="primary" if key == active else "secondary", on_click=go, args=(key,), use_container_width=True)
        if DEV_MODE:
            with st.expander("Developer tools"):
                st.selectbox("Open", [""] + list(DEV), key="devsel", on_change=_dev, label_visibility="collapsed", format_func=lambda x: x or "Choose a tool…")
    _, r = st.columns([6, 1.5])
    with r.popover(f"{user_name()}", icon=":material/account_circle:", use_container_width=True):
        st.button("User Profile", key="pp", on_click=go, args=("profile",), use_container_width=True)
        st.button("Logout" if SS.get("user") else "Login / Register", key="lo", on_click=logout if SS.get("user") else (lambda: SS.update(view="auth")), use_container_width=True)
    if DEV_MODE and page == "dev" and SS.get("devsel"): DEV[SS["devsel"]]()
    else: PAGES.get(page, dashboard)()
