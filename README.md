# Kavettu AI - full app (17 module pages + DHARMA corpus + training)

## 0. NEW: real inscription corpus (knowledge/corpus.json)
375 scholar-edited Tamil Nadu inscriptions from the DHARMA project (tfa-tamilnadu-epigraphy, CC BY-SA 4.0) are built in.
    python build_corpus.py "C:\\path\\to\\tfa-tamilnadu-epigraphy-master"     # only to rebuild; corpus.json is already included
What it powers: page "Epigraphy Corpus"; real rulers/places in Historical Analysis; Ask AI answers cite DHARMA files;
Temple Explorer + Map list the real sites; Translation/Analysis pages show the scholar translation when your text matches a corpus inscription.
What it is NOT: it has no photos (cannot train the image model) and the Tamil-script lines are automatic transliteration of the Latin edition.
Credit required (CC BY-SA 4.0): see knowledge/CORPUS_LICENCE.txt - the app already shows it.


## 0b. Where your data goes (your layout is supported as-is)
    kavettu_ai\app.py ...
    kavettu_ai\dataset\அ\*.png, dataset\ஆ\..., dataset\எ and ஏ\...   <- glyph folders (folder name = label)
    kavettu_ai\inscription\*.jpg                                         <- wall photos (no labels)
Run `python dataset_analyzer.py` first: it lists merged folders, '- Copy' duplicates and near-duplicates across splits.

## 1. Setup
    pip install -r requirements.txt
    # dataset layout (any of these works, auto-detected):
    #   dataset/train/class_000/*.png  +  dataset/test/class_000/*.png   (+ optional dataset/val/)
    #   dataset/class_000/*.png                                          (flat -> split 70/15/15)
    set KAVETTU_DATASET=C:\path\to\dataset        (Linux/Mac: export KAVETTU_DATASET=/path/to/dataset)
    set ANTHROPIC_API_KEY=...                     (optional: English translation, grounded summaries)

## 2. Run order
    python dataset_analyzer.py        # counts, empty classes, duplicates, TRAIN/TEST LEAKAGE check
    python train.py                   # Keras CNN (needs tensorflow).  Saves outputs/char_classifier.keras
    python train.py --arch efficientnet     # transfer learning alternative
    python train.py --engine sklearn --algo svm   # no TensorFlow: HOG + SVM/RF/KNN
    python crnn.py                    # Module 6: sequence OCR (CRNN+BiLSTM+CTC, needs tensorflow)
    streamlit run app.py              # all pages; "Train Model" page can also launch train.py
    python tests/test_smoke.py        # code self-test (fake data, no TensorFlow / Streamlit needed)

Training is data-size friendly: images stay uint8 in memory, split happens BEFORE augmentation,
class weights handle imbalance, the test split is touched only for the final report.
No GPU? Use Google Colab: upload dataset zip + this folder, `pip install -r requirements.txt`, `python train.py`,
then download outputs/ (char_classifier.keras, classes.json) into your local outputs/ folder.

## 3. Pages (sidebar)
Overview: Home, Technology Stack (5 categories + pipeline diagram)
Modules: 1 Scan Inscription | 2 Image Enhancement | 3 Inscription Detection | 4 Line Segmentation |
5 Character Recognition | 6 Sequence OCR | 7 Paragraph Reconstruction | 8 Modern Tamil Conversion (+ Label Mapper) |
9 English Translation | 10 Historical Analysis | 11 Temple Explorer | 12 Ask AI | 13 Audio History |
14 Historical Map | 15 Learn Vatteluttu | 16 My Collection | 17 Reports
Training & Data: Dataset Audit, Train Model, Model Evaluation (test split, confusion, accuracy-vs-coverage), ML Lab, Synthetic Generator
Account & Help: Recognition History, User Profile, About & Help
The current image is shared between module pages: upload once, move through modules 2 -> 3 -> 4 -> 1.

## 4. What changed vs the previous version (and why)
* Your dataset images are colour PHOTOS of carved stone (textured, letterboxed to 64x64). The old pipeline
  binarised them (Otsu) before the CNN - that throws away most stroke information. Now the classifier trains on
  grayscale photo crops with per-image standardisation inside the model; paragraph segmentation crops the same kind
  of grayscale crops (segmentation still uses a binary mask internally, only for finding boxes).
* Nested/split datasets are discovered automatically (train/val/test, wrapper folders, empty class folders).
* label_map.json is now a 114-entry template (class_000..class_113, empty). Fill it in module 8 - only you know the letters.
* Old synthetic generator / binary evaluator moved to legacy/ (they assumed clean binary glyphs).

## 5. Honest status
* Executed in the build sandbox: dataset loading/audit, sklearn training route, predictor, segmentation, enhancement,
  detection (classical), reconstruction, label map, entity extraction, tile-line generator, all page functions (with a stub UI).
* NOT executed (no TensorFlow / Streamlit there): Keras CNN/EfficientNet training, CRNN training, the real Streamlit UI.
  Written against standard Keras/TensorFlow 2 APIs; if a version error appears, send me the traceback.
* Not validated: accuracy on real inscription paragraphs. Segmentation of textured stone is the weak point; CRNN trained on
  tiled glyph lines is only a starting point. Collect a few verified real lines and test.
* YOLO / RT-DETR detector needs your annotated boxes (classical OpenCV detector works meanwhile). TrOCR is not built.
* Knowledge base entries are SEED entries - verify before presenting.

## 6. Extra datasets (make_datasets.py)
    python make_datasets.py --lines 2000 --scenes 600 --out datasets     # uses YOUR full dataset's glyphs
Creates lines/ (CRNN, module 6) and detection/ (YOLO format, module 3, classes: inscription + line) with data.yaml.
Synthetic only: bootstrap + pipeline check. Real annotated lines/wall photos are still needed for real accuracy.
Detector: `yolo detect train data=datasets/detection/data.yaml model=yolov8n.pt imgsz=640 epochs=50`
-> copy best.pt to outputs/detector.pt (module 3 picks it up automatically).


## 7. NEW: RF-DETR letter detector + classifier (full pipeline)
    pip install torch rfdetr supervision
    copy letter_detector_rfdetr.pth -> outputs\letter_detector_rfdetr.pth        (or set KAVETTU_RFDETR=path)
    python rfdetr_detector.py                      # prints what is inside your checkpoint (classes, resolution, size)
    python train.py                                # classifier on dataset_clean (once)
    python letter_pipeline.py inscription\photo.jpg --thr 0.35 --tile 960
    streamlit run app.py                           # Scan page -> route "Detector route (RF-DETR + CNN)"; Detection page -> method rfdetr
Files: rfdetr_detector.py (loads weights, tiling, NMS), letter_pipeline.py (lines, spaces, classify, text),
tests/test_letter_pipeline.py (logic test with a fake detector). The RF-DETR loading itself was NOT run in the build
sandbox (no torch / rfdetr there): if it errors, run `python rfdetr_detector.py` and send me the output.
