import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["KAVETTU_OUT"] = tempfile.mkdtemp()
import db, rag
db.init()
uid, msg = db.register("a@b.com", "Test", "secret1"); assert uid, msg
assert db.login("a@b.com", "secret1") and not db.login("a@b.com", "bad")
assert db.register("a@b.com", "x", "secret1")[0] is None
db.add_collection(uid, "t", "அ கா"); assert len(db.list_collection(uid)) == 1
db.add_history(uid, "f.png", "அ[கி?]", "அகி", .8); assert db.list_history(uid)[0]["fixed_text"] == "அகி"
r = rag.answer("Who built Brihadisvara Temple?"); print(r["mode"], r["answer"][:80]); assert r["mode"] == "extractive"
r2 = rag.answer("zzzz qqqq"); print(r2["mode"]); assert r2["mode"] == "none"
print("ALL OK")

# ---- corpus (real DHARMA data) ----
import corpus, analysis, translit
assert corpus.available() and corpus.stats()["inscriptions"] > 300
d = corpus.by_id("D00008")
assert corpus.match(d["edition_latin"][60:230])[0]["id"] == "D00008"      # Latin text finds its inscription
assert corpus.match(d["edition_tamil"][40:200])[0]["id"] == "D00008"      # Tamil-script text too
assert corpus.match("completely unrelated words here")[0] is None
assert translit.to_tamil("tiru-naḷḷār-u-ṭaiyār") == "திருநள்ளாருடையார்"
assert any(e["name"].startswith("Rājarāja") for e in analysis.extract("rajaraja")["entities"])   # diacritic-insensitive
r = rag.answer("dance hall Tirunelvēli"); assert r["mode"] == "extractive" and "DHARMA" in r["hits"][0]["source"]
print("CORPUS OK")
