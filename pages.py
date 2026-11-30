"""Registry of ALL pages. app.py only calls login_box() and render(page)."""
import db
import pages_core as C
import pages_more as M
import pages_corpus as P

SECTIONS = {
    "Overview": {"Home": C.home, "Technology Stack": C.tech_stack},
    "Modules 1-17": {
        "1. Scan Inscription": C.scan, "2. Image Enhancement": C.enhancement_page, "3. Inscription Detection": C.detection_page,
        "4. Line Segmentation": C.line_page, "5. Character Recognition": C.char_page, "6. Sequence OCR": C.seq_page,
        "7. Paragraph Reconstruction": C.recon_page, "8. Modern Tamil Conversion": C.modern_page, "9. English Translation": C.translate_page,
        "10. Historical Analysis": C.analysis_page, "11. Temple Explorer": M.explore_temples, "12. Ask AI": M.ask_ai,
        "13. Audio History": M.audio_history, "14. Historical Map": M.map_page, "15. Learn Vatteluttu": M.learn,
        "16. My Collection": M.collection, "17. Reports": M.reports},
    "Corpus (DHARMA)": {"Epigraphy Corpus": P.corpus_page},
    "Training & Data": {"Dataset Audit": M.tools_audit, "Inscription Photos": M.inscription_photos, "Train Model": M.train_page, "Model Evaluation": M.eval_page,
                        "ML Lab": M.ml_lab, "Synthetic Generator": M.tools_synth},
    "Account & Help": {"Recognition History": M.recog_history, "User Profile": M.profile, "About & Help": M.about},
}
PAGES = {name: fn for sec in SECTIONS.values() for name, fn in sec.items()}
NAV = list(PAGES)
login_box = M.login_box


def render(page):
    db.init(); PAGES[page]()
