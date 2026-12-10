# العضو 5: الواجهة والربط والاختبار (خطوة بخطوة)

هذا الشغل مبني على آخر نسخة من المستودع:

- نموذج الصورة v2 حق العضو 2.
- نموذج الصوت v4 حق العضو 3.
- الـ backend حق العضو 4.

الأوامر كلها تنكتب في **PowerShell** من مجلد المشروع.

---

## 1) تشغيل الـ backend

**أول مرة (مرة وحدة بس):** دبل كليك على `scripts\SETUP_AI_DETECT.bat`. هو يثبّت كل شي:

- Python و Git و FFmpeg
- المشروع وأوزان النماذج
- المكتبات
- اختصار على سطح المكتب اسمه **AI-Detect backend**

وبعدها يشغّل الـ backend لحاله. الخطوات كاملة في `README.md`، تحت قسم **Run AI-Detect on your computer**.

**كل مرة:** دبل كليك على **AI-Detect backend** من سطح المكتب، وانتظري `Application startup complete`. وإذا تبينه يشتغل لحاله كل ما تفتحين الجهاز، شغّلي `scripts\AUTOSTART_ON.bat` مرة وحدة.

**يدوياً (للمطوّرين):**
```
$env:AI_AUDIO_VERSION = "v4"
$env:PYTHONPATH = "$PWD;$PWD\backend"
cd backend
python -m uvicorn app.main:app --port 8000
```

> **مهم:** لازم السطرين `AI_AUDIO_VERSION` و `PYTHONPATH`، نفس اللي في الـ Dockerfile والـ CI، و `start_backend.bat` يضبطهم لحاله. بدونهم الـ backend ما يشتغل، لأن نموذج الصوت v1 انتقل لمجلد `archive_v1`، ونموذج الصورة v2 يحتاج `data_pipeline`.

## 2) تركيب الإضافة

1. افتحي `chrome://extensions`.
2. فعّلي **Developer mode**.
3. اضغطي **Load unpacked**، واختاري مجلد `chrome_extension`.
4. إذا كانت فيه نسخة قديمة، احذفيها أول، أو اضغطي ↻.
5. ثبّتي الإضافة في الشريط 📌.

**الاستخدام:** افتحي أي صفحة فيها فيديو، واضغطي الأيقونة، وبعدها **Analyze**.

**الألوان:**

| الحكم | اللون |
|---|---|
| Likely Authentic | أخضر |
| Suspicious | برتقالي |
| Likely Fake | أحمر |

مؤشرات الوجه والصوت تستخدم **نفس عتبات الـ backend**:

| المؤشر | العتبات |
|---|---|
| الوجه (Face) | Low تحت 0.5، و High من 0.5 وفوق |
| الصوت (Voice) | Low تحت 0.364، و Medium من 0.364، و High من 0.769 |

## 3) الواجهة الثانية (Streamlit)
```
python -m pip install -r frontend\requirements.txt
streamlit run frontend\app.py
```
تفتح على http://localhost:8501. ترفعين ملف فيديو، وتطلع النتيجة.

## 4) الاختبارات (6 حالات العضو 4 + زمن الاستجابة)

خلّي الـ backend شغّال، وفي نافذة ثانية:
```
python -m pip install -r frontend\requirements-test.txt
python -m pytest frontend\tests -v
```
المطلوب: **24 passed**.

## 5) العرض (Demo)
```
.\scripts\start_demo.ps1 -DemoVideos "C:\...\demo_videos" -DemoPort 8091
```
يشغّل الـ backend، ويعرض فيديوهات الديمو على http://localhost:8091، ويسوي طلب تسخين. السيناريو في `docs/DEMO_SCRIPT.md`.

## 6) التقييم الكامل (240 فيديو)
```
.\scripts\run_full_check.ps1 -TestVideos "C:\...\test_videos_240" -Tag final
```
النتائج تنحفظ في `frontend\results\`: الدقة، و Precision، و Recall، و F1، و ROC-AUC، وزمن الاستجابة. وهذي الأرقام تروح للتقرير.

---

## ملاحظات للفريق

- **العضو 4:** الـ backend ما يشتغل إذا انشغّل بدون `AI_AUDIO_VERSION=v4`، لأن ملف `robust_audio_classifier_head.pth` انتقل إلى `member3_audio/archive_v1/`. الحل إما:
  - نخلي الافتراضي `v4` في `audio_model.py`، أو
  - نضيف الأمرين لـ `backend/README_MEMBER5.md`.
- **التقرير:** عتبات الحكم صارت لكل نموذج لحاله (الصورة 0.5، والصوت 0.364 و 0.769) بدل 0.5 و 0.7 في Algorithm 2. لازم يتعدّل النص.
