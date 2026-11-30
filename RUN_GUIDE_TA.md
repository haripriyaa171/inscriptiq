# Kavettu AI – முழு pipeline: எப்படி ரன் பண்றது

Pipeline: **photo → RF-DETR எழுத்துக்களை கண்டுபிடிக்கும் → வரி + இடைவெளி பிரிக்கும் → CNN ஒவ்வொரு எழுத்தையும் சொல்லும் → text**

## 1. ஒரு முறை setup
```
cd kavettu_ai
pip install -r requirements.txt
```
- `dataset_clean/` folder-ஐ (முன்ன குடுத்த zip) இங்க வைங்க.
- `letter_detector_rfdetr.pth`-ஐ `outputs\` folder-குள்ள வைங்க.

## 2. Classifier train பண்ணுங்க (எழுத்தை அடையாளம் காண)
```
set KAVETTU_DATASET=dataset_clean
python dataset_analyzer.py
python train.py
```
(TensorFlow இல்லன்னா: `python train.py --engine sklearn --algo svm`)

## 3. Detector சரியா load ஆகுதான்னு பாருங்க
```
python rfdetr_detector.py
```
இது உங்க .pth-ல எத்தனை class, என்ன resolution, எந்த size (base/small…)ன்னு காட்டும்.

## 4. ஒரு படத்துக்கு ரன் பண்ணுங்க
```
python letter_pipeline.py inscription\photo.jpg
python letter_pipeline.py inscription\photo.jpg --thr 0.4 --tile 960
```
- `--thr` detector confidence (எழுத்து miss ஆகுதுன்னா குறைங்க, தப்பு box வருதுன்னா கூட்டுங்க)
- `--tile 960` பெரிய சுவர் photo-க்கு (சிறிய எழுத்துகள் தவறாம)
- `--conf` classifier-க்கு: இதுக்கு கீழ இருந்தா `[எழுத்து?]`ன்னு வரும்
- Output: text + `photo_result.jpg` (box போட்ட படம்)

## 5. App-ல
```
streamlit run app.py
```
Scan page → Recognition route → **Detector route (RF-DETR + CNN)**. Detection page → method **rfdetr**.

## Test (torch இல்லாமலே)
```
python tests/test_letter_pipeline.py
```

## நேர்மையா சொல்றேன்
- Pipeline logic-ஐ (NMS, வரி பிரிப்பு, இடைவெளி, classifier) போலி detector வச்சு test பண்ணேன், pass ஆச்சு.
- **RF-DETR load ஆகற பகுதியை நான் ரன் பண்ணல** (இங்க torch/rfdetr இல்ல). Error வந்தா `python rfdetr_detector.py` output-ஐ அனுப்புங்க.
- உங்க detector-ல என்னென்ன class இருக்குன்னு எனக்குத் தெரியாது. எழுத்து மட்டும்னா சரி. வேற class (word, line) இருந்தா `--keep <பெயர்>` போடுங்க.
- Detector + classifier சேர்ந்த final accuracy உண்மையான சுவர் photos-ல நீங்க தான் அளக்கணும். Classifier தனியா test acc SVM-ல 43% தான், CNN-ஐ ரன் பண்ணி பாருங்க.
