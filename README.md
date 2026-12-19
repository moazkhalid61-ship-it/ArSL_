# ArSL Assistant — مساعد لغة الإشارة العربية

## شكل فولدر Project
```
Project/
├── ArASL_Database_54K_Final/   (داتا الحروف)
├── 01/01/train , test          (داتا الكلمات)
├── KARSL-502_Labels.xlsx       (أسماء الكلمات)
├── config.py ... (ملفات المشروع)
└── web/                        (الموقع)
```

## ترتيب التشغيل
```
pip install -r requirements.txt
# كارت NVIDIA: ثبّت torch بنسخة CUDA من pytorch.org بدل الأمر اللي فوق

python train_letters.py        # يدرّب CNN للحروف  -> models/letters.pt
python extract_keypoints.py    # يستخرج نقاط الإيد والجسم من فريمات الكلمات (بيحمّل موديلات MediaPipe أول مرة)
python train_words.py          # يدرّب BiLSTM للكلمات -> models/words.pt
python export_web.py           # يطلّع web/models.js
python -m http.server -d web   # جرّب على http://localhost:8000
```
الكاميرا بتشتغل على localhost أو HTTPS بس.

## النشر على GitHub Pages
انقل محتوى فولدر `web/` (index.html و infer.js و models.js) لأول الريبو أو لفولدر `docs/`، وفعّل Pages من Settings.

## توزيع الفريق (7)
| # | المهمة | الملفات |
|---|---|---|
| 1 القائد | الواجهة والربط والنشر + Proposal والعرض | web/index.html, web/infer.js, README |
| 2 | داتا الحروف: تحميل، تقسيم، Augmentation، تحليل التوازن | letters_data.py |
| 3 | CNN الحروف: تدريب وتقييم و Confusion Matrix | model.py (LetterCNN), train_letters.py |
| 4 | Transfer Learning + تجارب Activations/Optimizers | يبني على LetterCNN (ملف جديد experiments.py) |
| 5 | داتا الكلمات: استخراج نقاط MediaPipe وتجهيز التسلسلات | extract_keypoints.py, features.py |
| 6 | موديل الكلمات BiLSTM/GRU: تدريب وتقييم ومقارنة | model.py (WordLSTM), train_words.py |
| 7 | التصدير للمتصفح + الاختبار والتقرير الفني | export_web.py, config.py |

## ملاحظات
- لو حرف في labels طلع غلط (مثلًا ya/yaa) عدّله في LETTERS داخل config.py.
- أي تغيير في features.py لازم يتعمل نفسه في frameFeatures داخل web/infer.js.
