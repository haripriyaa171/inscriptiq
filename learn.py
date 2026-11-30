"""Learn Vatteluttu: letter cards -> open a letter -> watch the pen draw it -> trace / free-write on a canvas.

Clean glyph shapes come from (first found):
  1. assets/glyphs/<letter>.png        e.g. assets/glyphs/அ.png  (dark strokes on light/transparent background)
  2. assets/fonts/*.ttf|otf|woff2      a Vatteluttu font that maps the Tamil letter to its Vatteluttu shape
  3. fallback: a photo of the letter from your dataset (no pen animation, tracing guide only)
"""
import os, io, glob, re, json, base64, random
import cv2, numpy as np, streamlit as st
import streamlit.components.v1 as components
from config import *
from ui_helpers import *
import theme
from theme import html, page_header, icon

ASSETS = os.environ.get("INSCRIPTIQ_ASSETS", "assets")


def pretty(c):
    """class folder name -> label shown to people (decodes '#U0b85' escapes, 'எ_and_ஏ' -> 'எ / ஏ')."""
    c = re.sub(r"#U([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), c)
    return re.sub(r"\s*(?:_|\s)and(?:_|\s)\s*", " / ", c)


def _font_file():
    fs = [f for e in ("ttf", "otf", "woff2", "woff") for f in glob.glob(os.path.join(ASSETS, "fonts", f"*.{e}"))]
    return fs[0] if fs else None


def _b64(path):
    return base64.b64encode(open(path, "rb").read()).decode()


def _png_uri(a):
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", a)[1]).decode()


# ------------------------------------------------------------------ glyph source -> (alpha mask 0..255 | None, photo | None)
@st.cache_data(show_spinner=False)
def glyph_mask(label):
    """Dark strokes as a single-channel mask (255 = ink) at 320 px, or None."""
    f = os.path.join(ASSETS, "glyphs", f"{label}.png")
    if os.path.exists(f):
        im = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_UNCHANGED)
        if im is not None:
            if im.ndim == 3 and im.shape[2] == 4: a = im[:, :, 3] if im[:, :, 3].min() < 250 else 255 - cv2.cvtColor(im[:, :, :3], cv2.COLOR_BGR2GRAY)
            else: a = 255 - (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im)
            return _fit(a)
    ff = _font_file()
    if ff and ff.lower().endswith((".ttf", ".otf")):
        try:
            from PIL import Image, ImageDraw, ImageFont
            font = ImageFont.truetype(ff, 240); canvas = Image.new("L", (360, 360), 0)
            ImageDraw.Draw(canvas).text((180, 180), label.split(" / ")[0], font=font, fill=255, anchor="mm")
            return _fit(np.array(canvas))
        except Exception: pass
    return None


def _fit(a, size=320, pad=24):
    ys, xs = np.where(a > 90)
    if len(ys) == 0: return None
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; s = (size - 2 * pad) / max(a.shape)
    a = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA); out = np.zeros((size, size), np.uint8)
    y, x = (size - a.shape[0]) // 2, (size - a.shape[1]) // 2; out[y:y + a.shape[0], x:x + a.shape[1]] = a
    return out


@st.cache_data(show_spinner=False)
def photo_img(cls, size=200):
    """A photo of the carved letter from the dataset, contrast-normalised (RGB array) or None."""
    p = sample_path(cls)
    im = load_rgb(p) if p else None
    if im is None: return None
    g = cv2.createCLAHE(2.0, (4, 4)).apply(cv2.cvtColor(cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY))
    return cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)


def photo_uri(cls):
    """Same photo as a data-URI (only used as the faint tracing guide inside the drawing canvas)."""
    im = photo_img(cls)
    return "" if im is None else "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", cv2.cvtColor(im, cv2.COLOR_RGB2BGR))[1]).decode()


def thumb(cls, label, size=200):
    """Clean glyph if available (font / glyph image), otherwise the stone photo. RGB array or None."""
    m = glyph_mask(label)
    if m is not None:
        g = np.full((*m.shape, 3), 255, np.uint8); g[m > 100] = (16, 16, 16)
        return cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA)
    return photo_img(cls, size)


# ------------------------------------------------------------------ skeleton -> ordered pen path (approximate stroke order)
def _thin(b):
    """Zhang-Suen thinning (numpy)."""
    img = np.pad(b.astype(np.uint8), 1); ch = True
    while ch:
        ch = False
        for step in (0, 1):
            P = [np.roll(np.roll(img, d[0], 0), d[1], 1) for d in ((1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1))]  # p2..p9
            p2, p3, p4, p5, p6, p7, p8, p9 = P
            B = sum(P); A = sum(((P[i] == 0) & (P[(i + 1) % 8] == 1)).astype(np.uint8) for i in range(8))
            c1 = (p2 * p4 * p6 == 0) if step == 0 else (p2 * p4 * p8 == 0)
            c2 = (p4 * p6 * p8 == 0) if step == 0 else (p2 * p6 * p8 == 0)
            m = (img == 1) & (B >= 2) & (B <= 6) & (A == 1) & c1 & c2
            if m.any(): img[m] = 0; ch = True
    return img[1:-1, 1:-1]


def pen_path(mask):
    """Ordered polylines (0..1 coords) that a pen would follow. Order = start top-left, walk the line, jump when it ends.
    Approximate: real stroke order is not stored in the shape."""
    sk = _thin(mask > 100); pts = {tuple(p) for p in np.argwhere(sk)}
    if len(pts) < 5: return []
    nb = lambda p: [(p[0] + dy, p[1] + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy or dx) and (p[0] + dy, p[1] + dx) in pts]
    ends = [p for p in pts if len(nb(p)) == 1] or list(pts)
    cur = min(ends, key=lambda p: p[0] + p[1] * 0.6); seen = {cur}; stroke = [cur]; strokes = []
    while True:
        nxt = [q for q in nb(cur) if q not in seen]
        if nxt:
            cur = min(nxt, key=lambda q: abs(q[0] - cur[0]) + abs(q[1] - cur[1]) + (0 if len(nb(q)) < 3 else .5)); seen.add(cur); stroke.append(cur); continue
        strokes.append(stroke); rest = pts - seen
        if not rest: break
        cur = min(rest, key=lambda q: (q[0] - cur[0]) ** 2 + (q[1] - cur[1]) ** 2); seen.add(cur); stroke = [cur]
    S = mask.shape[0]
    return [[[round(p[1] / S, 4), round(p[0] / S, 4)] for p in s[::3] + s[-1:]] for s in strokes if len(s) > 4]


# ------------------------------------------------------------------ the practice canvas (pure HTML/JS, works offline)
def canvas_html(guide_uri, strokes, is_photo):
    cfg = json.dumps({"guide": guide_uri, "strokes": strokes, "photo": is_photo})
    return """
<div style="font-family:Inter,system-ui,sans-serif;color:#2d1840">
<div style="position:relative;width:min(100%,380px);aspect-ratio:1;margin:auto">
<canvas id="g" width="760" height="760" style="position:absolute;inset:0;width:100%;height:100%;border:1px solid #e6d3f4;border-radius:16px;background:#fff"></canvas>
<canvas id="a" width="760" height="760" style="position:absolute;inset:0;width:100%;height:100%;pointer-events:none"></canvas>
<canvas id="c" width="760" height="760" style="position:absolute;inset:0;width:100%;height:100%;touch-action:none;cursor:crosshair"></canvas></div>
<div style="display:flex;gap:8px;justify-content:center;margin-top:12px;flex-wrap:wrap">
<button id="w">Watch how to draw</button><button id="t">Hide guide</button><button id="x">Clear</button></div>
<p id="m" style="text-align:center;font-size:13px;color:#7a6490;margin:8px 0 0"></p></div>
<style>button{padding:8px 14px;border-radius:10px;border:1.5px solid #5b1a85;background:#fff;color:#5b1a85;font-weight:600;cursor:pointer}
button:first-child{background:#5b1a85;color:#fff}button:focus-visible{outline:3px solid #8b47c2}</style>
<script>
const C=__CFG__, S=760, g=document.getElementById('g').getContext('2d'), a=document.getElementById('a').getContext('2d'), cv=document.getElementById('c'), c=cv.getContext('2d');
const img=new Image(); let show=true, run=0;
function guide(){g.clearRect(0,0,S,S); if(!show||!C.guide) return; g.globalAlpha=C.photo?0.35:0.16; g.drawImage(img,0,0,S,S); g.globalAlpha=1;}
img.onload=guide; img.src=C.guide;
if(!C.strokes.length){document.getElementById('w').style.display='none'; document.getElementById('m').textContent=C.photo?'Showing a photo of the carved letter as a faint guide. Trace over it.':'';}
c.lineWidth=16; c.lineCap='round'; c.lineJoin='round'; c.strokeStyle='#1d1030'; let d=false,l=null;
function pos(e){const r=cv.getBoundingClientRect(); return [(e.clientX-r.left)*S/r.width,(e.clientY-r.top)*S/r.height];}
cv.onpointerdown=e=>{d=true;l=pos(e);cv.setPointerCapture(e.pointerId);c.beginPath();c.arc(l[0],l[1],8,0,7);c.fillStyle='#1d1030';c.fill();};
cv.onpointermove=e=>{if(!d)return;const p=pos(e);c.beginPath();c.moveTo(l[0],l[1]);c.lineTo(p[0],p[1]);c.stroke();l=p;};
cv.onpointerup=()=>{d=false;};
document.getElementById('x').onclick=()=>{c.clearRect(0,0,S,S);a.clearRect(0,0,S,S);run++;};
document.getElementById('t').onclick=e=>{show=!show;e.target.textContent=show?'Hide guide':'Show guide';guide();};
document.getElementById('w').onclick=()=>{const id=++run;a.clearRect(0,0,S,S);a.lineWidth=18;a.lineCap='round';a.lineJoin='round';a.strokeStyle='#6f2aa3';
 let si=0,pi=1;const P=C.strokes;document.getElementById('m').textContent='Follow the purple pen. The stroke order is approximate.';
 (function step(){if(id!==run||si>=P.length)return;for(let k=0;k<2;k++){const s=P[si];if(pi>=s.length){si++;pi=1;if(si>=P.length)return;continue;}
  a.beginPath();a.moveTo(s[pi-1][0]*S,s[pi-1][1]*S);a.lineTo(s[pi][0]*S,s[pi][1]*S);a.stroke();pi++;}requestAnimationFrame(step);})();};
</script>""".replace("__CFG__", cfg)


# ------------------------------------------------------------------ page
def _card(label, img):
    with st.container(border=True):
        html(f'<div style="font-family:Noto Sans Tamil,sans-serif;font-size:.95rem;color:#7a6490">{label}</div>')
        if img is not None: st.image(img, use_container_width=True)


def learn_page():
    classes = class_list()
    page_header("Learn Vatteluttu", "See each letter, watch it being drawn, then practise writing it", "book")
    if not classes: st.info("Add your letter dataset to learn from it."); return
    cur = SS.get("learn_cls")
    t1, t2 = st.tabs(["Letters", "Quiz"])
    with t1:
        (_detail if cur in classes else _grid)(classes, cur)
    with t2: _quiz(classes)


def _grid(classes, _):
    q = st.text_input("Search a letter", placeholder="Type a Tamil letter, e.g. அ", label_visibility="collapsed").strip()
    shown = [c for c in classes if not q or q in pretty(c)]
    per = 18; pages = max((len(shown) + per - 1) // per, 1)
    pg = st.session_state.get("learn_pg", 1)
    for row in range(0, len(shown[(pg - 1) * per: pg * per]), 6):
        chunk = shown[(pg - 1) * per + row: (pg - 1) * per + row + 6]
        for col, c in zip(st.columns(6, gap="small"), chunk):
            with col:
                _card(pretty(c), thumb(c, pretty(c)))
                col.button("Practise", key="lc_" + c, on_click=lambda x=c: SS.update(learn_cls=x), use_container_width=True)
    if pages > 1:
        a, b, c = st.columns([1, 2, 1])
        a.button("← Previous", disabled=pg <= 1, on_click=lambda: SS.update(learn_pg=pg - 1), use_container_width=True)
        b.markdown(f"<p style='text-align:center'>Page {pg} of {pages}</p>", unsafe_allow_html=True)
        c.button("Next →", disabled=pg >= pages, on_click=lambda: SS.update(learn_pg=pg + 1), use_container_width=True)


def _detail(classes, cur):
    label = pretty(cur); mask = glyph_mask(label)
    st.button("← All letters", on_click=lambda: SS.pop("learn_cls", None))
    a, b = st.columns([1, 1], gap="large")
    with a:
        if mask is not None:
            guide = _png_uri(np.dstack([np.full_like(mask, 29), np.full_like(mask, 16), np.full_like(mask, 48), mask])); strokes = pen_path(mask); photo = False
        else: guide = photo_uri(cur); strokes = []; photo = True
        components.html(canvas_html(guide, strokes, photo), height=520)
    with b:
        st.markdown(f"<div style='font-family:Noto Sans Tamil;font-size:5rem;line-height:1.1;color:#6a0f2c'>{label}</div>", unsafe_allow_html=True)
        st.write("**How to practise**")
        st.markdown("1. Press **Watch how to draw** and follow the pen.\n2. Trace over the faint letter with your mouse or finger.\n3. Press **Hide guide** and write it from memory.\n4. Compare with the letter, then press **Clear** and try again.")
        if st.button("Listen", icon=":material/volume_up:"):
            try:
                from tts import speak_tamil
                st.audio(speak_tamil(label.split(" / ")[0]), format="audio/mp3")
            except Exception: st.warning("Audio needs an internet connection.")
        p = photo_img(cur)
        if p is not None and mask is not None: st.caption("Carved on stone:"); st.image(p, width=130)
        i = classes.index(cur); n1, n2 = st.columns(2)
        n1.button("← Previous letter", disabled=i == 0, on_click=lambda: SS.update(learn_cls=classes[i - 1]), use_container_width=True)
        n2.button("Next letter →", disabled=i == len(classes) - 1, on_click=lambda: SS.update(learn_cls=classes[i + 1]), use_container_width=True)


def _quiz(classes):
    pool = [c for c in classes if thumb(c, pretty(c)) is not None]
    if len(pool) < 4: st.info("The quiz needs at least 4 letters."); return
    if "lq" not in SS: SS["lq"] = _new_q(pool)
    q = SS["lq"]
    a, b = st.columns([1, 2])
    a.image(thumb(q["ans"], pretty(q["ans"])), width=170)
    with b:
        pick = st.radio("Which letter is this?", q["opts"], format_func=pretty, index=None)
        c1, c2 = st.columns(2)
        if c1.button("Check", type="primary", use_container_width=True) and pick:
            (st.success if pick == q["ans"] else st.error)("Correct!" if pick == q["ans"] else f"Not quite. It is {pretty(q['ans'])}.")
        c2.button("New question", on_click=lambda: SS.update(lq=_new_q(pool)), use_container_width=True)


def _new_q(pool):
    ans = random.choice(pool); opts = random.sample([c for c in pool if pretty(c) != pretty(ans)], 3) + [ans]; random.shuffle(opts)
    return {"ans": ans, "opts": opts}
