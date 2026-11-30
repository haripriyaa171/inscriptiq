"""InscriptIQ look & feel: purple temple theme, logo, icons and small HTML components."""
import base64
import cv2
import streamlit as st

BRAND = "InscriptIQ"

LOGO = ('<svg viewBox="0 0 64 64" width="{s}" height="{s}" fill="none" stroke="currentColor" stroke-width="2.4" '
        'stroke-linejoin="round" stroke-linecap="round"><path d="M32 3v6M28 9h8l-1 6h-6zM25 15h14l2 7H23zM21 22h22l2 8H19z'
        'M17 30h30l2 9H15zM13 39h38l2 10H11zM8 49h48v10H8zM28 59v-7h8v7"/></svg>')

_I = {  # simple line icons (24x24)
    "upload": '<path d="M12 16V4M7 9l5-5 5 5M4 20h16"/>',
    "check": '<path d="M5 12l5 5L20 7"/>',
    "book": '<path d="M4 5a2 2 0 012-2h13v16H6a2 2 0 00-2 2zM4 19V5M9 7h6"/>',
    "chip": '<rect x="7" y="7" width="10" height="10" rx="1"/><path d="M10 3v4M14 3v4M10 17v4M14 17v4M3 10h4M3 14h4M17 10h4M17 14h4"/>',
    "translate": '<path d="M4 5h9M8 3v2M6 5c0 4 3 7 6 8M12 5c-1 4-4 7-8 9M14 21l4-10 4 10M15.5 18h5"/>',
    "history": '<path d="M12 8v5l3 2M3 12a9 9 0 109-9 9 9 0 00-6.4 2.6L3 8M3 3v5h5"/>',
    "sparkle": '<path d="M12 3l2 6 6 2-6 2-2 6-2-6-6-2 6-2z"/>',
    "temple": '<path d="M12 2v3M9 5h6l-1 4h-4zM7 9h10l1 5H6zM4 14h16v6H4zM10 20v-3h4v3"/>',
}


def icon(name, size=22):
    return (f'<svg viewBox="0 0 24 24" width="{size}" height="{size}" fill="none" stroke="currentColor" stroke-width="1.8" '
            f'stroke-linecap="round" stroke-linejoin="round">{_I[name]}</svg>')


def html(s):
    """Markdown treats indented / blank-line HTML as code, so flatten it."""
    st.markdown("".join(l.strip() for l in s.strip().splitlines()), unsafe_allow_html=True)


@st.cache_resource
def photo_uri():
    """A real inscription photo from the project's inscription/ folder as a small data-URI (hero / login background)."""
    try:
        from ui_helpers import inscription_files
        import dataset_io as dio
        files = inscription_files()
        f = next((x for x in files if "002" in x), files[0] if files else None)
        im = dio.imread_unicode(f, cv2.IMREAD_COLOR) if f else None
        if im is None: return ""
        s = 1100 / max(im.shape[:2]); im = cv2.resize(im, None, fx=min(s, 1), fy=min(s, 1), interpolation=cv2.INTER_AREA)
        return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 72])[1]).decode()
    except Exception:
        return ""


CSS = """
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,600;0,700;1,500&family=Inter:wght@400;500;600&family=Noto+Sans+Tamil:wght@400;600&display=swap');
:root{--p9:#2c0b3f;--p8:#44105f;--p7:#5b1a85;--p6:#6f2aa3;--p5:#8b47c2;--l2:#e6d3f4;--l1:#f3e8fb;--l0:#faf5fd;--maroon:#6a0f2c;--ink:#2d1840;--mut:#7a6490;--ok:#2e9d5b;--warn:#c9821b}
html,body,.stApp,[data-testid="stAppViewContainer"]{font-family:'Inter','Noto Sans Tamil',sans-serif;color:var(--ink)}
.stApp{background:linear-gradient(170deg,#f8f1fc 0%,#efe2f8 100%)}
#MainMenu,footer{visibility:hidden}
[data-testid="stHeader"]{background:transparent}
.block-container{padding-top:1.4rem;max-width:1240px}
h1,h2,h3{font-family:'Playfair Display','Noto Sans Tamil',serif;color:var(--maroon);letter-spacing:-.01em}
h1{font-weight:700}
.ta{font-family:'Noto Sans Tamil',sans-serif}
/* sidebar */
[data-testid="stSidebar"]{background:linear-gradient(180deg,#4b1468 0%,#2c0b3f 100%);border-right:0}
[data-testid="stSidebar"] *{color:#f1e3fb}
[data-testid="stSidebar"] .stButton>button{width:100%;justify-content:flex-start;text-align:left;background:transparent;border:0;border-radius:10px;padding:.5rem .8rem;font-weight:500;box-shadow:none}
[data-testid="stSidebar"] .stButton>button p{text-align:left}
[data-testid="stSidebar"] .stButton>button:hover{background:rgba(255,255,255,.09)}
[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]{background:rgba(255,255,255,.18);color:#fff;font-weight:600}
[data-testid="stSidebar"] [data-baseweb="select"]>div{background:rgba(255,255,255,.08);border-color:rgba(255,255,255,.2)}
[data-testid="stSidebar"] [data-testid="stExpander"]{border:1px solid rgba(255,255,255,.18);border-radius:10px;background:transparent}
.brand{display:flex;align-items:center;gap:.6rem;font-family:'Playfair Display',serif;font-weight:700;font-size:1.35rem;color:#fff;padding:.2rem .4rem 1rem}
.brand svg{color:#e8c9ff}
/* buttons */
.stButton>button,.stDownloadButton>button,[data-testid="stFormSubmitButton"]>button{border-radius:10px;font-weight:600;border:1.5px solid var(--p7);transition:background .15s,box-shadow .15s}
button[data-testid="stBaseButton-primary"],button[data-testid="stBaseButton-primaryFormSubmit"]{background:var(--p7);color:#fff;border-color:var(--p7)}
button[data-testid="stBaseButton-primary"]:hover,button[data-testid="stBaseButton-primaryFormSubmit"]:hover{background:var(--p8);border-color:var(--p8);box-shadow:0 4px 14px rgba(91,26,133,.35)}
button[data-testid="stBaseButton-secondary"]{background:#fff;color:var(--p7)}
button:focus-visible{outline:3px solid var(--p5)!important;outline-offset:2px}
/* cards */
.card{background:#fff;border:1px solid var(--l2);border-radius:16px;padding:1.1rem 1.25rem;box-shadow:0 6px 22px rgba(80,20,110,.08);height:100%}
.card h4{font-family:'Playfair Display',serif;color:var(--p8);margin:.1rem 0 .5rem;font-size:1.05rem}
.card .big{font-family:'Noto Sans Tamil',sans-serif;font-size:1.5rem;line-height:1.7;color:var(--ink);word-break:break-word}
.stat{display:flex;align-items:center;gap:.9rem;background:#fff;border:1px solid var(--l2);border-radius:16px;padding:1rem 1.2rem;box-shadow:0 6px 22px rgba(80,20,110,.08)}
.stat .ic{width:46px;height:46px;border-radius:12px;background:var(--l1);color:var(--p7);display:grid;place-items:center;flex:none}
.stat .lb{font-size:.85rem;color:var(--mut)}.stat .nv{font-size:1.9rem;font-weight:600;line-height:1.1}
.pagehead{display:flex;align-items:center;gap:1rem;margin:.2rem 0 1.1rem}
.pagehead .ic{width:48px;height:48px;border-radius:14px;background:var(--p7);color:#fff;display:grid;place-items:center;flex:none}
.pagehead h1{margin:0;font-size:1.9rem;line-height:1.15}.pagehead p{margin:.1rem 0 0;color:var(--mut)}
.steps{display:flex;gap:.4rem;flex-wrap:wrap;margin:0 0 1.1rem}
.steps span{padding:.28rem .8rem;border-radius:99px;background:#fff;border:1px solid var(--l2);font-size:.82rem;color:var(--mut)}
.steps span.on{background:var(--p7);border-color:var(--p7);color:#fff;font-weight:600}.steps span.done{background:var(--l1);color:var(--p7)}
.chip{display:inline-block;padding:.15rem .6rem;border-radius:99px;background:var(--l1);color:var(--p7);font-size:.8rem;margin:0 .3rem .3rem 0}
.tcard{background:#fff;border:1px solid var(--l2);border-radius:16px;overflow:hidden;box-shadow:0 6px 22px rgba(80,20,110,.08)}
.tcard .band{height:110px;background:linear-gradient(135deg,var(--p7),var(--p5));color:rgba(255,255,255,.85);display:grid;place-items:center}
.tcard .body{padding:.9rem 1.1rem 1rem}.tcard h4{margin:0 0 .2rem;font-family:'Playfair Display',serif;color:var(--maroon)}
.tcard .meta{font-size:.84rem;color:var(--mut)}
/* uploader */
[data-testid="stFileUploaderDropzone"]{background:var(--l0);border:2px dashed var(--p6);border-radius:16px;padding:2.2rem 1rem}
[data-testid="stFileUploaderDropzone"] button{border-color:var(--p7);color:var(--p7)}
[data-testid="stMetric"]{background:#fff;border:1px solid var(--l2);border-radius:14px;padding:.7rem 1rem}
[data-testid="stImage"] img{border-radius:12px}
[data-testid="stExpander"]{border-radius:12px}
.stTabs [aria-selected="true"]{color:var(--p7)}
/* landing + auth */
.topnav{display:flex;align-items:center;gap:2rem;padding:.2rem 0}
.topnav a{color:var(--ink);text-decoration:none;font-weight:500;padding-bottom:3px}.topnav a:hover{border-bottom:2px solid var(--p6)}
.topnav .logo{display:flex;align-items:center;gap:.55rem;font-family:'Playfair Display',serif;font-weight:700;font-size:1.4rem;color:var(--maroon)}.topnav .logo svg{color:var(--p7)}
.st-key-hero{border-radius:22px;padding:3rem 2.6rem 2.6rem;min-height:430px;border:1px solid var(--l2);box-shadow:0 10px 34px rgba(80,20,110,.14)}
.st-key-hero h1{font-size:clamp(2.6rem,6vw,4.4rem);margin:0 0 .4rem;color:var(--maroon)}
.st-key-hero h2{font-size:clamp(1.3rem,2.4vw,1.9rem);margin:0 0 1rem;color:var(--p8);max-width:20ch}
.st-key-hero p{max-width:34ch;color:var(--ink);font-size:1.02rem}
.hl{display:flex;justify-content:space-around;gap:1rem;flex-wrap:wrap;background:#fff;border:1px solid var(--l2);border-radius:16px;padding:1rem;margin-top:1rem;box-shadow:0 6px 22px rgba(80,20,110,.08)}
.hl div{display:flex;align-items:center;gap:.7rem;font-weight:500;color:var(--p8)}.hl svg{color:var(--p7)}
.sec{margin-top:2.6rem}
.st-key-authart{border-radius:22px;min-height:520px;display:flex;align-items:center;justify-content:center;text-align:center;background-size:cover;background-position:center;box-shadow:0 10px 34px rgba(80,20,110,.2)}
.st-key-authart .tag{font-family:'Playfair Display',serif;font-style:italic;font-size:clamp(1.8rem,3.4vw,2.6rem);color:#fff;line-height:1.3;text-shadow:0 2px 14px rgba(30,0,50,.5)}
.st-key-authcard{background:#fff;border:1px solid var(--l2);border-radius:22px;padding:2rem 2rem 1.4rem;box-shadow:0 10px 34px rgba(80,20,110,.16)}
.authlogo{text-align:center;color:var(--p7)}.authlogo h2{margin:.2rem 0 0;color:var(--maroon)}.authlogo p{color:var(--mut);margin:.1rem 0 1rem}
.st-key-qa .stButton>button{min-height:92px;flex-direction:column;background:#fff;border:1px solid var(--l2);box-shadow:0 6px 22px rgba(80,20,110,.08);color:var(--p8)}
.st-key-welcome{border-radius:18px;padding:1.4rem 1.6rem;border:1px solid var(--l2);box-shadow:0 6px 22px rgba(80,20,110,.08);background-size:cover;background-position:right center}
.st-key-welcome h1{margin:0;font-size:1.9rem}
.act{display:flex;justify-content:space-between;gap:1rem;padding:.6rem 0;border-bottom:1px solid var(--l1);font-size:.92rem}.act:last-child{border:0}.act small{color:var(--mut)}
.avatar{width:84px;height:84px;border-radius:50%;background:var(--p7);color:#fff;display:grid;place-items:center;font-size:2.2rem;font-family:'Playfair Display',serif}
.st-key-hl .stButton>button{min-height:84px;background:#fff;border:1px solid var(--l2);color:var(--p8);font-size:1.05rem;box-shadow:0 6px 22px rgba(80,20,110,.08)}
.st-key-hl{margin-top:1rem}
.st-key-topnav button[data-testid="stBaseButton-tertiary"]{color:var(--ink);font-weight:500}
.st-key-topnav button[data-testid="stBaseButton-tertiary"]:hover{color:var(--p7);background:var(--l1)}
/* always readable, even if the browser/OS is in dark mode */
:root{color-scheme:light}
[data-testid="stWidgetLabel"] p,[data-testid="stWidgetLabel"] label,[data-testid="stMetricLabel"] *,[data-testid="stMetricValue"] *,[data-testid="stRadio"] label p,[data-testid="stToggle"] p{color:var(--ink)!important}
[data-testid="stFileUploaderDropzone"] *{color:var(--ink)}
[data-testid="stTextArea"] textarea,[data-testid="stTextInput"] input,[data-baseweb="select"]>div{background:#fff!important;color:var(--ink)!important;border:1px solid var(--l2)!important}
.stAppDeployButton,[data-testid="stToolbarActions"]{display:none!important}
.tcard .band{height:150px;overflow:hidden}.tcard .band img{width:100%;height:100%;object-fit:cover}.tcard .body{min-height:132px}
.st-key-stepper{margin-bottom:.9rem}
.st-key-stepper .stButton>button{border-radius:99px;min-height:0;padding:.25rem .4rem;font-size:.8rem;font-weight:500}
.st-key-stepper button[data-testid="stBaseButton-secondary"]{border-color:var(--l2);color:var(--p7);background:var(--l1)}
.st-key-stepper button:disabled{opacity:.5}
/* mockup look: cream page, serif ink-purple titles, chevron steps, ornament divider */
.block-container{padding-bottom:9rem}
.pagehead h1{color:#2b1450}.pagehead p{font-family:'Playfair Display',serif;font-style:italic;font-size:1.05rem;color:#5b3a7a}
.pagehead .ic{background:linear-gradient(145deg,#6f2aa3,#44105f);box-shadow:0 8px 20px rgba(68,16,95,.3);width:56px;height:56px;border-radius:16px}
.orn{display:flex;align-items:center;gap:.6rem;margin:-.4rem 0 1.1rem;color:#6f2aa3}.orn:before,.orn:after{content:"";height:1px;flex:1;background:linear-gradient(90deg,transparent,#b99bd6,transparent)}
.orn i{width:9px;height:9px;border:1.5px solid #6f2aa3;transform:rotate(45deg)}
.brand{flex-direction:column;justify-content:center;text-align:center;gap:.1rem;padding:.4rem .4rem .2rem}
.brand svg{color:#f1e3fb}.brand small{display:block;font-family:'Playfair Display',serif;font-style:italic;font-weight:500;font-size:.82rem;color:#d9c3ee;margin-top:.15rem}
.brand-orn{display:flex;align-items:center;gap:.5rem;margin:.2rem .6rem 1rem;color:#bd9ad9}.brand-orn:before,.brand-orn:after{content:"";height:1px;flex:1;background:rgba(255,255,255,.25)}
.brand-orn i{width:7px;height:7px;border:1.3px solid #bd9ad9;transform:rotate(45deg)}
[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]{background:linear-gradient(90deg,#8b47c2,#6f2aa3);box-shadow:0 4px 14px rgba(0,0,0,.25)}
.st-key-stepper [data-testid="stHorizontalBlock"]{gap:0}
.st-key-stepper .stButton>button{border:0;min-height:50px;font-size:.92rem;font-weight:600;border-radius:0;
  clip-path:polygon(0 0,calc(100% - 16px) 0,100% 50%,calc(100% - 16px) 100%,0 100%,16px 50%);margin-left:-4px;padding-left:1.4rem}
.st-key-stepper [data-testid="stColumn"]:first-child .stButton>button{clip-path:polygon(0 0,calc(100% - 16px) 0,100% 50%,calc(100% - 16px) 100%,0 100%);border-radius:30px 0 0 30px;margin-left:0}
.st-key-stepper [data-testid="stColumn"]:last-child .stButton>button{clip-path:polygon(0 0,100% 0,100% 100%,0 100%,16px 50%);border-radius:0 30px 30px 0}
.st-key-stepper button[data-testid="stBaseButton-primary"]{background:linear-gradient(90deg,#44105f,#5b1a85);color:#fff;box-shadow:none}
.st-key-stepper button[data-testid="stBaseButton-secondary"]{background:#efe3f8;color:#5b1a85}
.stTabs [data-baseweb="tab-list"]{gap:.4rem}
.card,.stat,.tcard,[data-testid="stMetric"],[data-testid="stVerticalBlockBorderWrapper"]{background:rgba(255,255,255,.82);border-color:#eadcf3}
[data-testid="stFileUploaderDropzone"]{background:rgba(243,232,251,.75);border:2px dashed #6f2aa3;border-radius:22px;padding:2.6rem 1rem}
@media(max-width:760px){.st-key-hero{padding:1.6rem 1.2rem}.topnav{gap:1rem}}
@media(prefers-reduced-motion:reduce){*{transition:none!important}}
"""

HIDE_SIDEBAR = '[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],[data-testid="stSidebarCollapseButton"]{display:none!important}'


def _art_css():
    try: import ui_art; sky, side = ui_art.SKY, ui_art.SIDE
    except Exception: sky = side = ""
    css = ".stApp{background:%slinear-gradient(180deg,#fcede8 0%%,#f9e8f2 50%%,#f1e2f8 100%%)!important}" % (f"url({sky}) center bottom/100% auto no-repeat fixed," if sky else "")
    css += '[data-testid="stSidebar"]{background:%slinear-gradient(180deg,#4b1468 0%%,#2c0b3f 100%%)!important}[data-testid="stSidebar"]>div:first-child{background:transparent!important}' % (f"url({side}) center bottom/100% auto no-repeat," if side else "")
    css += ('[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.25rem}'
            '[data-testid="stSidebar"] .stButton>button{min-height:2.5rem;padding:.35rem .8rem}'
            '[data-testid="stSidebar"] .stButton>button>div{justify-content:flex-start;width:100%}'
            '[data-testid="stSidebar"] .stButton>button p{text-align:left}')
    return css


def inject(extra=""):
    st.markdown(f"<style>{CSS}{_art_css()}{extra}</style>", unsafe_allow_html=True)


def page_header(title, sub="", ic="upload"):
    html(f'<div class="pagehead"><div class="ic">{icon(ic, 24)}</div><div><h1>{title}</h1><p>{sub}</p></div></div><div class="orn"><i></i></div>')


def stepper(current):
    names = ["Upload", "Preprocess", "Lines", "Characters", "Recognize", "Translate"]
    keys = ["upload", "preprocess", "lines", "chars", "recognize", "translate"]
    i = keys.index(current)
    html('<div class="steps">' + "".join(
        f'<span class="{"on" if j == i else "done" if j < i else ""}">{j + 1}. {n}</span>' for j, n in enumerate(names)) + "</div>")


def stat(label, value, ic):
    html(f'<div class="stat"><div class="ic">{icon(ic, 24)}</div><div><div class="lb">{label}</div><div class="nv">{value}</div></div></div>')


def card(title, body, big=False):
    html(f'<div class="card"><h4>{title}</h4><div class="{"big" if big else ""}">{body}</div></div>')