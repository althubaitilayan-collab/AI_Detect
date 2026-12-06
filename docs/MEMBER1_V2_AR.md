# العضو 1: تحديث الداتا v2 (خطوة بخطوة)

**الهدف:** نخلي النماذج تشتغل صح على فيديوهات الواقع (يوتيوب وتويتر وواتساب)، وعلى مقاطع الذكاء الاصطناعي. التحديث يسوي خمسة أشياء:

1. **فريمات أفضل:** يقص الوجه، وياخذ 16 فريم من الفيديو كامل.
2. **داتا أكثر:** فيديوهات إضافية من الداتا اللي عندك أصلاً، تقريباً أربع أضعاف التدريب.
3. **داتا جديدة ومختلفة:** من الإنترنت ومواقع التواصل، وأدوات توليد حديثة.
4. **نسخ "سوشال ميديا":** نفس المقاطع بعد ضغط زي يوتيوب وتويتر وواتساب، للفيديو والصوت.
5. **اختبار واقعي منفصل (`wild_test`):** ما ينلمس في التدريب أبداً، ونقيس عليه الدقة الحقيقية.

**قاعدة مهمة:** اختبار v1 (240 فيديو) **ما يتغير**، وكل الداتا الجديدة تروح للتدريب أو لـ `wild_test` بس. كذا تكون مقارنة v1 و v2 عادلة.

كل الأوامر من مجلد المشروع (`C:\AI_Detect_M1`) في PowerShell. ولتقصير الأوامر، عرّفي المسارين مرة وحدة في كل نافذة جديدة:
```
$D = "C:\ai-detector-data-pipeline (2)\ai-detector-data"
cd C:\AI_Detect_M1
```

---

## الجزء أ: الفيديو (للعضو 2)

### أ1) فريمات v2 الأساسية ✅ (سويتيه)
```
python -m data_pipeline.build_frames_v2 --manifest "$D\data\manifest.csv" --raw-root "$D\raw" --out data_v2
```

### أ2) فيديوهات إضافية من الداتا اللي عندك (بدون تنزيل، تقريباً 20 إلى 40 دقيقة)

ياخذ كل الفيديوهات اللي ما استخدمناها من FaceForensics++ و Celeb-DF و FakeAVCeleb:

- **بدون أي شخص موجود في الاختبار**، فما يصير تسريب.
- **نفس العدد** من الحقيقي والمزيف.
- **موزّعة** على كل الداتا سيت وكل أنواع التزييف.

```
python -m data_pipeline.add_videos raw --raw-root "$D\raw" --v1-manifest "$D\data\manifest.csv" --data data_v2
```

### أ3) نسخ "سوشال ميديا" لكل فيديوهات التدريب (بدون تنزيل، تقريباً 1 إلى 2 ساعة)

كل فيديو تدريب ينضغط مرة ثانية بإعدادات وحدة من هذي المنصات، وتطلع منه نسخة جديدة:

| المنصة | الدقة | ضغط x264 (CRF) |
|---|---|---|
| YouTube | 480p | 28 |
| X (تويتر) | 720p | 31 |
| WhatsApp | 360p | 35 |
| TikTok و Reels | 540p | 30 |

```
python -m data_pipeline.add_videos social --data data_v2
```
النسخ تروح **للتدريب بس**، وبنفس مجموعة الشخص.

### أ4) داتا جديدة من الإنترنت (تحتاج تنزيل، شوفي جدول المصادر تحت)

**WildDeepfake** (فيديوهات مزيفة منتشرة فعلاً على الإنترنت، وهي مجلدات صور):
```
python -m data_pipeline.add_videos folders --name wilddeepfake --real D:\datasets\wilddeepfake\real --fake D:\datasets\wilddeepfake\fake --data data_v2
```

**DFDC** من Meta (آلاف الممثلين، بإضاءة وأماكن متنوعة). جزء أو جزئين يكفي:
```
python -m data_pipeline.add_videos dfdc --src D:\datasets\dfdc --per-class 1500 --data data_v2
```

**أي داتا ثانية** فيها مجلد `real\` ومجلد `fake\`، مثل Deepfake-Eval-2024 إذا وافقوا على طلبك. ترتّبينها وتستخدمين نفس أمر `folders`.

**20% من كل داتا جديدة تنحجز تلقائياً كـ `wild_test`.** الحجز يكون بالمصدر أو الشخص كامل، فما ينقسم شخص بين التدريب والاختبار.

### أ5) مقاطع الذكاء الاصطناعي الكاملة (Sora و Runway و Pika وغيرها)

هذي غالباً **ما فيها وجه**، فتروح لمجلد لحالها (`data_aigen`) للنموذج الثالث، وبدون قص وجه. رتّبيها كذا:
```
D:\datasets\aigen\real\...                 (فيديوهات حقيقية متنوعة)
D:\datasets\aigen\fake\Sora\...
D:\datasets\aigen\fake\Runway\...
D:\datasets\aigen\fake\Pika\...
```
```
python -m data_pipeline.add_videos folders --name genvid --kind aigen --real D:\datasets\aigen\real --fake D:\datasets\aigen\fake --data data_aigen --no-face-crop --n-frames 8
```
أداة توليد كاملة تنحجز في `wild_test`. كذا نعرف إذا النموذج يكشف **أداة ما شافها** في التدريب.

### أ6) التحقق من الفيديو
```
python -m data_pipeline.verify_member1_v2 --data-v2 data_v2 --v1-manifest "$D\data\manifest.csv"
```
**المطلوب `0 failed`.** وهو يتأكد من هذي الأشياء:

- **ما فيه تسريب:** ولا شخص في train و test، ولا مصدر في train و wild_test.
- **اختبار v1 ما تغيّر.**
- **نسخ السوشال في التدريب بس.**

ويطبع لك جدول بعدد الفيديوهات من كل مصدر.

---

## الجزء ب: الصوت (للعضو 3)

كلها تطلع بنفس الشكل: `extra_audio\<الاسم>\{train,wild_test}\{real,fake}\<المتحدث>\*.wav`، بصيغة 16 kHz mono، ومعها `manifest.csv`.

ومقاطع التدريب ياخذ كل واحد منها نسخة إضافية بضغط منصة وحدة من هذي:

| المنصة | الضغط |
|---|---|
| WhatsApp | Opus 16k |
| YouTube و X | AAC 64k |
| ملفات MP3 | MP3 32k |
| الهاتف | 8 kHz |

### ب1) بدون تنزيل

**نسخ سوشال ميديا لأصوات v1 التدريبية** (نسختين لكل مقطع):
```
python -m data_pipeline.prepare_extra_audio v1 --data "$D\data" --out extra_audio\v1_social --codec-copies 2
```

**أصوات FakeAVCeleb اللي ما استُخدمت** (بدون أشخاص الاختبار):
```
python -m data_pipeline.prepare_extra_audio raw --raw-root "$D\raw" --v1-manifest "$D\data\manifest.csv" --out extra_audio\fakeavceleb_extra
```

### ب2) داتا جديدة (تحتاج تنزيل)

**In-the-Wild** (تسجيلات حقيقية ومزيفة لشخصيات معروفة، من الإنترنت):
```
python -m data_pipeline.prepare_extra_audio in_the_wild --src D:\datasets\release_in_the_wild --out extra_audio\in_the_wild
```

**FoR: Fake-or-Real.** استخدمي نسخة **for-rerecorded**، لأنها أصوات انعادت تسجيلها من سماعة لميكروفون، وهذا أقرب لمقاطع الجوال:
```
python -m data_pipeline.prepare_extra_audio for --src D:\datasets\for-rerecorded --out extra_audio\for_rerecorded
```
مجلد `testing` الأصلي حقها يصير `wild_test` تلقائياً.

**MLAAD** (أصوات مزيفة من عشرات أدوات TTS وبلغات كثيرة)، ومعها أصوات حقيقية من M-AILABS:
```
python -m data_pipeline.prepare_extra_audio folders --name mlaad --real D:\datasets\m-ailabs --fake D:\datasets\mlaad\fake --group-depth 2 --out extra_audio\mlaad
```

**ضوضاء وموسيقى (MUSAN)**، عشان العضو 3 يخلطها مع الأصوات وقت التدريب:
```
python -m data_pipeline.prepare_extra_audio noise --src D:\datasets\musan --out extra_audio\_noise
```

### ب3) التحقق من الصوت
```
python -m data_pipeline.verify_member1_v2 --extra-audio extra_audio
```

---

## مصادر الداتا الجديدة

كلها للبحث العلمي فقط. لا ترفعينها على GitHub ولا تنشرينها، وشاركيها مع الفريق على Drive خاص.

| الداتا | ليش مفيدة | الوصول |
|---|---|---|
| **WildDeepfake** | فيديوهات مزيفة منتشرة فعلاً على الإنترنت، مو مصنوعة في مختبر | طلب وصول من أصحابها ([البحث](https://arxiv.org/abs/2101.01456)) |
| **DFDC** (Meta) | أكبر داتا ديب فيك: آلاف الممثلين، وإضاءة وأماكن وجودة متنوعة | تنزيل من Kaggle بأجزاء ([الصفحة](https://ai.meta.com/datasets/dfdc/)). جزء أو جزئين يكفي |
| **Deepfake-Eval-2024** | مقاطع ديب فيك انتشرت فعلاً على مواقع التواصل في 2024 (فيديو وصوت) | طلب على Hugging Face ([الصفحة](https://huggingface.co/datasets/nuriachandra/Deepfake-Eval-2024)). الموافقة مو مضمونة، وإذا وافقوا الأفضل نخليها **اختبار** بس |
| **GenVidBench / GenVideo** | فيديوهات من أدوات توليد حديثة، مع فيديوهات حقيقية | من صفحات البحث ([GenVidBench](https://arxiv.org/abs/2501.11340)، [GenVideo](https://arxiv.org/abs/2405.19707)). جزء صغير يكفي |
| **In-the-Wild** (صوت) | أصوات حقيقية ومزيفة لشخصيات عامة، من الإنترنت | تنزيل مباشر ([الصفحة](https://deepfake-demo.aisec.fraunhofer.de/in_the_wild)) |
| **FoR: Fake-or-Real** (صوت) | فيها نسخة rerecorded، أقرب لتسجيلات الجوال | من جامعة York ([الصفحة](https://bil.eecs.yorku.ca/datasets/)) |
| **MLAAD** (صوت) | أصوات مولّدة بعشرات أدوات TTS الحديثة وبلغات كثيرة | Hugging Face، توافقين على الشروط ([الصفحة](https://huggingface.co/datasets/mueller91/MLAAD)) |
| **MUSAN** (ضوضاء) | ضوضاء وموسيقى حقيقية للخلط | تنزيل مباشر ([OpenSLR 17](https://www.openslr.org/17/)) |

---

## مصادر سريعة بدون انتظار موافقة

### فيديو

**1) أجزاء إضافية من FaceForensics++.** هذي الأسرع، لأن وصولك القديم يكفي، ونفس سكربت التنزيل اللي عندك (`download-FaceForensics.py`):

- **DeepFakeDetection (DFD)** من Google: ممثلين جدد في أماكن ومشاهد مختلفة، وفيها فيديوهات حقيقية ومزيفة.
- **FaceShifter:** طريقة تزييف أحدث وأصعب.

نزّليها داخل مجلد FaceForensics اللي في `raw` (من مجلد الداتا `$D`):
```
cd "$D"
python download-FaceForensics.py "$D\raw\FaceForensics" -d DeepFakeDetection_original -c c23 -t videos --server EU2
python download-FaceForensics.py "$D\raw\FaceForensics" -d DeepFakeDetection -c c23 -t videos --server EU2
python download-FaceForensics.py "$D\raw\FaceForensics" -d FaceShifter -c c23 -t videos --server EU2
```
بعدها **نفس أمر أ2** (`add_videos raw`) يلقاها لحاله ويضيفها، وما ياخذ أي شخص موجود في الاختبار.

**2) DFDC من Kaggle:** تحتاج حساب وتوافقين على الشروط، بس ما فيه انتظار. نزّلي جزء واحد، وأضيفيه بأمر `add_videos dfdc` (أ4).

**3) مقاطع ذكاء اصطناعي، VidProM** ([Hugging Face](https://huggingface.co/datasets/WenhaoWang/VidProM)): فيديوهات مولّدة بأدوات مثل Pika و VideoCraft2، ورخصتها CC BY-NC. نزّلي ملف أو ملفين بس، وحطيها في `aigen\fake\<الأداة>`، وكمّلي بأمر أ5.

### صوت

**4) ASVspoof 2021 DF** ([Zenodo](https://zenodo.org/record/4835108)): تنزيل مباشر. فيها أصوات مضغوطة (MP3 و M4A و OGG) زي اللي تنتشر على الإنترنت. نزّلي جزء واحد من الصوت، وملف المفاتيح (keys) من صفحة ASVspoof:
```
python -m data_pipeline.prepare_extra_audio asvspoof --src D:\datasets\ASVspoof2021_DF_eval --protocol D:\datasets\keys\DF\CM\trial_metadata.txt --limit-per-class 5000 --out extra_audio\asvspoof2021_df
```

**5) WaveFake** ([GitHub](https://github.com/rub-syssec/wavefake)): أصوات مزيفة من عدة مولّدات، والتنزيل من Zenodo. الأصوات الحقيقية حقها من LJSpeech، وهي تنزيل مباشر بعد:
```
python -m data_pipeline.prepare_extra_audio folders --name wavefake --real D:\datasets\LJSpeech-1.1\wavs --fake D:\datasets\wavefake --holdout 0 --out extra_audio\wavefake
```
`--holdout 0` معناها كلها للتدريب، لأن فيها متحدث حقيقي واحد بس. والاختبار الواقعي يجي من In-the-Wild.

**6) In-the-Wild و FoR و MUSAN:** نفس الأوامر اللي في الجزء ب.

---

## الترتيب المقترح

| # | الخطوة | يحتاج تنزيل؟ | الوقت التقريبي |
|---|---|---|---|
| 1 | أ2: فيديوهات إضافية من raw | لا | 20 إلى 40 دقيقة |
| 2 | ب1: صوت v1 سوشال + أصوات FakeAVCeleb الإضافية | لا | 10 إلى 30 دقيقة |
| 3 | أ3: نسخ سوشال للفيديو | لا | 1 إلى 2 ساعة |
| 4 | ب2: In-the-Wild و FoR | نعم | على حسب النت |
| 5 | أ4: WildDeepfake وجزء من DFDC | نعم، وفيه طلب | على حسب النت |
| 6 | ب2: MLAAD و MUSAN | نعم | على حسب النت |
| 7 | أ5: مقاطع الذكاء الاصطناعي | نعم | على حسب النت |

بعد كل خطوة شغّلي التحقق (أ6 أو ب3). كل الأوامر **تكمّل من مكانها** إذا انقطعت، وما تكرر شي خلص.

---

## التسليم

**1. اضغطي الملفات:**
```
Compress-Archive -Path data_v2 -DestinationPath data_v2.zip
Compress-Archive -Path extra_audio -DestinationPath extra_audio.zip
Compress-Archive -Path data_aigen -DestinationPath data_aigen.zip     (إذا سويتي أ5)
```

**2. ارفعيها على Drive** في `MyDrive/AI_Detect_v2/`، وشاركيها مع الفريق.

**3. ارفعي الكود على GitHub.** الداتا نفسها ما ترتفع، لأن `.gitignore` يمنعها:
```
git add data_pipeline docs README.md .gitignore
git commit -m "Member 1 v2: face crops, more data, social-media copies, real-world test sets"
git push -u origin member1-v2
```

**4. وش يستلم كل عضو:**

| لمين | الملف | وش فيه |
|---|---|---|
| العضو 2 | `data_v2.zip` | `frames\train` للتدريب، و `frames\test` نفس اختبار v1، و `frames\wild_test` اختبار واقعي. في `manifest.csv` فيه عمود `group` تستخدمه عشان تقسم الـ validation بالأشخاص، وعمود `source` يقول من وين جا كل فيديو |
| العضو 3 | `extra_audio.zip` | `<داتا>\train` للتدريب، و `<داتا>\wild_test` اختبار واقعي، و `_noise` للخلط. يقسم الـ validation بالمتحدث |
| النموذج الثالث | `data_aigen.zip` | 8 فريمات بدون قص، و `wild_test` فيه أداة توليد ما انشافت في التدريب |
| العضو 4 | (ملاحظة) | نموذج العضو 2 الجديد يحتاج نفس طريقة الفريمات في الـ backend: `data_pipeline.frames.sample_frames(path, 16, "spread", face_crop=True)` |
| العضو 5 | (ملاحظة) | يقيس الدقة على `test` (للمقارنة مع v1) وعلى `wild_test` (الدقة الواقعية) |

---

## للتقرير (القسم 5.2)

- **الفريمات:** 16 فريم موزعة على مدة الفيديو كاملة، والوجه مقصوص بكاشف YuNet (OpenCV Zoo، رخصة MIT).
- **الداتا:** توسعت بفيديوهات إضافية من نفس المصادر بدون أي شخص من الاختبار، وبمصادر جديدة من الإنترنت.
- **نسخ مضغوطة:** نسخ تحاكي إعادة الضغط في YouTube و X و WhatsApp و TikTok، للتدريب فقط.
- **الصوت:** أصوات حقيقية ومزيفة من الواقع (In-the-Wild و FoR)، ومن أدوات TTS حديثة (MLAAD)، مع نسخ مضغوطة: Opus و AAC و MP3 والهاتف.
- **التقسيم:** اختبار v1 ثابت. ومن كل داتا جديدة انحجزت 20% كاختبار واقعي (`wild_test`)، مقسومة بالمصدر أو الشخص، وما استُخدمت في التدريب.
- **الأرقام:** `added_videos_log.json` و `stats_v2.json` و `manifest.csv` فيها الأرقام للجداول.
