"""SQLite storage: users, recognition history, collection."""
import sqlite3, hashlib, os, time
from config import OUTPUT_DIR
DB = os.path.join(OUTPUT_DIR, "kavettu.db")

def _c():
    c = sqlite3.connect(DB); c.row_factory = sqlite3.Row; return c

def init():
    with _c() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, email TEXT UNIQUE, name TEXT, salt BLOB, pw BLOB);
        CREATE TABLE IF NOT EXISTS history(id INTEGER PRIMARY KEY, uid INTEGER, t REAL, fname TEXT, model_text TEXT, fixed_text TEXT, conf REAL);
        CREATE TABLE IF NOT EXISTS collection(id INTEGER PRIMARY KEY, uid INTEGER, t REAL, title TEXT, text TEXT, note TEXT);""")
        for col, typ in (("modern", "TEXT"), ("english", "TEXT"), ("words", "TEXT"), ("image", "BLOB")):   # added later: migrate old databases
            try: c.execute(f"ALTER TABLE history ADD COLUMN {col} {typ}")
            except sqlite3.OperationalError: pass

def _hash(pw, salt): return hashlib.pbkdf2_hmac("sha256", pw.encode(), salt, 120000)

def register(email, name, pw):
    email = email.strip().lower()
    if "@" not in email or len(pw) < 6: return None, "Valid email and password (6+ chars) venum."
    salt = os.urandom(16)
    try:
        with _c() as c:
            cur = c.execute("INSERT INTO users(email,name,salt,pw) VALUES(?,?,?,?)", (email, name, salt, _hash(pw, salt)))
            return cur.lastrowid, "ok"
    except sqlite3.IntegrityError:
        return None, "Indha email already irukku."

def login(email, pw):
    with _c() as c:
        r = c.execute("SELECT * FROM users WHERE email=?", (email.strip().lower(),)).fetchone()
    if r and _hash(pw, r["salt"]) == r["pw"]: return dict(id=r["id"], email=r["email"], name=r["name"])
    return None

def add_history(uid, fname, model_text, fixed_text, conf, image=None):
    with _c() as c: c.execute("INSERT INTO history(uid,t,fname,model_text,fixed_text,conf,image) VALUES(?,?,?,?,?,?,?)", (uid, time.time(), fname, model_text, fixed_text, conf, image))
def list_history(uid):
    with _c() as c: return [dict(r) for r in c.execute("SELECT * FROM history WHERE uid=? ORDER BY t DESC", (uid,))]
def add_collection(uid, title, text, note=""):
    with _c() as c: c.execute("INSERT INTO collection(uid,t,title,text,note) VALUES(?,?,?,?,?)", (uid, time.time(), title, text, note))
def list_collection(uid):
    with _c() as c: return [dict(r) for r in c.execute("SELECT * FROM collection WHERE uid=? ORDER BY t DESC", (uid,))]
def delete_collection(uid, cid):
    with _c() as c: c.execute("DELETE FROM collection WHERE id=? AND uid=?", (cid, uid))

def set_translation(uid, fname, fixed, modern, english, words=""):
    """Attach the final texts to the most recent history row of this image."""
    with _c() as c:
        r = c.execute("SELECT id FROM history WHERE uid=? AND fname=? ORDER BY t DESC LIMIT 1", (uid, fname)).fetchone()
        if r: c.execute("UPDATE history SET fixed_text=?, modern=?, english=?, words=? WHERE id=?", (fixed, modern, english, words, r["id"]))
def delete_history(uid, hid):
    with _c() as c: c.execute("DELETE FROM history WHERE id=? AND uid=?", (hid, uid))
def update_name(uid, name):
    with _c() as c: c.execute("UPDATE users SET name=? WHERE id=?", (name, uid))
def change_password(uid, old, new):
    if len(new) < 6: return False, "New password must have 6+ characters."
    with _c() as c:
        r = c.execute("SELECT * FROM users WHERE id=?", (uid,)).fetchone()
        if not r or _hash(old, r["salt"]) != r["pw"]: return False, "Current password is wrong."
        salt = os.urandom(16); c.execute("UPDATE users SET salt=?, pw=? WHERE id=?", (salt, _hash(new, salt), uid))
    return True, "Password changed."
