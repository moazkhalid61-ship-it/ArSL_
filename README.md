# 🤟 ArSL Assistant — مساعد لغة الإشارة العربية

**تجربة المشروع مباشرة:** https://moazkhalid61-ship-it.github.io/ArSL_/

مشروع Deep Learning بيترجم لغة الإشارة العربية لنص مكتوب ومسموع، وبيشتغل بالكامل جوه المتصفح بدون سيرفر.

> **Arabic Sign Language recognition that runs entirely in the browser:** a CNN recognises the 32 Arabic letters from hand images, and a BiLSTM recognises 10 words from MediaPipe hand/pose keypoints. The UI supports Arabic and English with text-to-speech.

## المميزات

- **التعرف على الحروف (32 حرف):** CNN بياخد صورة اليد ويقول الحرف مع نسبة الثقة.
- **التعرف على الكلمات (10 كلمات):** بنستخرج نقاط اليد والجسم بـ MediaPipe من تسجيل ثانيتين، وموديل BiLSTM بيحدد الكلمة.
- **تكوين جملة:** إضافة الحروف والكلمات لجملة واحدة، ونطقها بصوت.
- **عربي / English:** زرار لتبديل لغة الواجهة، والحروف والكلمات بتتعرض باللغة المختارة.
- **بدون سيرفر:** الموديلات بتشتغل بـ JavaScript جوه المتصفح، فمفيش بيانات بتتبعت لأي مكان.

## طريقة الاستخدام

1. افتح الرابط وسمح للمتصفح بالوصول للكاميرا (لو عندك أكتر من كاميرا اختار من القايمة تحت الفيديو).
2. **الحروف:** اعمل إشارة الحرف قدام الكاميرا واضغط "التقاط وتعرّف"، أو فعّل "تعرّف مستمر" خلي الصورة على خلفية فاضية وخلي ظهر ايدك للخلفية.
3. **الكلمات:** اضغط "سجّل إشارة"، وقف بحيث يظهر جسمك العلوي ويداك، واعمل الإشارة خلال ثانيتين.
4. أضف النتيجة للجملة واضغط "انطق".

> أول تعرّف بياخد ثواني لأن موديلات MediaPipe بتتحمّل من الإنترنت.

## إزاي بيشتغل

| الوحدة | المدخل | المعمارية | الداتا |
|---|---|---|---|
| الحروف | صورة اليد 64×64 رمادي | CNN: 4 × (Conv2D + ReLU + MaxPool) ← Dense ← Dense | ArASL2018 (حوالي 54 ألف صورة، 32 حرف) |
| الكلمات | 30 فريم × 153 رقم (نقاط اليد والجسم) | BiLSTM (64 وحدة) ← Dense | KArSL: 10 كلمات |

- نقاط الجسم والإيدين بتتحسب نسبةً لموضع الأنف وعرض الكتفين، عشان النتيجة ماتتأثرش ببعد الشخص عن الكاميرا.
- التدريب بـ PyTorch، وبعدها الأوزان بتتصدّر لملف `models.js`، والاستنتاج بيتم بـ JavaScript صافي (`infer.js`). اتقارنت النتايج مع PyTorch وفرقها أقل من 0.0002.

## هيكل المشروع

```
├── index.html / infer.js / models.js   الموقع (الواجهة والاستنتاج والأوزان)
├── config.py                           المسارات والإعدادات وأسماء الحروف
├── model.py                            LetterCNN و WordLSTM
├── letters_data.py                     تحميل داتا الحروف والتقسيم والـ Augmentation
├── train_letters.py                    تدريب موديل الحروف
├── features.py                         استخراج الـ features من نقاط MediaPipe
├── extract_keypoints.py                تحويل فريمات الكلمات لنقاط
├── train_words.py                      تدريب موديل الكلمات
├── export_web.py                       تصدير الموديلين لـ models.js
├── experiments.py                      مقارنة Activations/Optimizers و Transfer Learning
└── requirements.txt
```

## إعادة التدريب (للمطورين)

الداتا مش مرفوعة على الريبو بسبب حجمها. نزّلها وحطها جنب الملفات:

- **الحروف:** ArASL2018 (فولدر لكل حرف) باسم `ArASL_Database_54K_Final/`
- **الكلمات:** KArSL، بالشكل `01/01/train` و `01/01/test`، مع ملف `KARSL-502_Labels.xlsx`

```bash
pip install -r requirements.txt
python train_letters.py        # -> models/letters.pt
python extract_keypoints.py    # -> models/words_data.npz
python train_words.py          # -> models/words.pt
python export_web.py           # -> models.js (حطه جنب index.html)
python experiments.py          # (اختياري) مقارنة Activations/Optimizers و Transfer Learning -> reports/
```

> لو عندك كارت NVIDIA ثبّت `torch` و`torchvision` من نفس المصدر (pytorch.org) بنسخة CUDA.

## النتايج

| الموديل | Test accuracy |
|---|---|
| الحروف (CNN) | _..._ |
| الكلمات (BiLSTM) | _..._ |

تجارب المقارنة (Activations × Optimizers، و Transfer Learning مقابل CNN من الصفر) موجودة في فولدر `reports/`.

## حدود المشروع

- داتا الكلمات فيها **10 كلمات** و**شخص واحد** في نفس البيئة، فالدقة على أشخاص أو خلفيات تانية ممكن تقل.
- الحروف متدرّبة على صور الداتا، وصورة الكاميرا الحية (إضاءة وخلفية وحجم اليد) ممكن تختلف عنها وتأثر على الدقة. أداة "الموديل بيشوف" في الواجهة بتساعد في ظبط القص.
- بيحتاج اتصال إنترنت لتحميل موديلات MediaPipe، وإذن الكاميرا، ومتصفح حديث (Chrome أو Edge).

## الفريق

| # | المهمة |
|---|---|
| 1 | قائد الفريق: الواجهة والربط والنشر |
| 2 | داتا الحروف |
| 3 | CNN الحروف |
| 4 | Transfer Learning وتجارب Activations/Optimizers |
| 5 | داتا الكلمات واستخراج النقاط |
| 6 | موديل الكلمات BiLSTM |
| 7 | التصدير للمتصفح والاختبار والتقرير |

## المصادر

- ArASL2018: Arabic Alphabets Sign Language Dataset.
- KArSL: Karsl Arabic Sign Language Dataset (King Saud University).
- MediaPipe Tasks (Hand Landmarker و Pose Landmarker) من Google.
