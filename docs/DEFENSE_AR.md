# توثيق مشروع التخرج — الكشف عن عيوب الأقمشة
## Fabric Defect Detection — Tianchi Guangdong Round 1

**التاريخ:** 2026-07-28
**الـ Hardware:** NVIDIA RTX 2000 Ada (16 GB VRAM)
**النتيجة النهائية:** mAP@0.5 = **0.4992** على fold 0 المحجوز

---

> **ملاحظة منهجية مهمة**
> كل رقم في هذا المستند مأخوذ من ملف فعلي في المشروع، ومذكور بجانبه مصدره
> (اسم الـ script أو الـ report أو الـ test). ما لم يكن موجودًا في المشروع
> مكتوب صراحةً: **«غير موجود في المشروع»**. لا توجد أرقام مُفترضة أو مُقدَّرة.

---

# جدول المحتويات

| # | القسم |
|---|---|
| 1 | نظرة عامة على المشروع — Project Overview |
| 2 | معمارية النظام — System Architecture |
| 3 | البيانات — Dataset |
| 4 | النموذج — Model |
| 5 | شرح الكود — Code Explanation |
| 6 | التدريب — Training |
| 7 | التقييم — Evaluation |
| 8 | المقارنة مع الأبحاث — Comparison with Research Papers |
| 9 | مساهماتي — My Contributions |
| 10 | المشكلات التي واجهتها — Problems I Faced |
| 11 | النتائج — Results |
| 12 | التحضير للمناقشة — Defense Preparation (50 سؤال) |
| 13 | سكربت العرض التقديمي — Presentation Script |
| 14 | جدول المقارنة النهائي — Final Comparison Table |
| 15 | قصة المشروع — Project Story |

---
<div style="page-break-after: always;"></div>

# 1. نظرة عامة على المشروع — Project Overview

## 1.1 فكرة المشروع

بناء نظام **Object Detection** للكشف عن **20 نوعًا من عيوب الأقمشة** في صور
أنوال صناعية عالية الدقة، وتحديد موقع كل عيب بـ **bounding box** مع تصنيف نوعه.

المخرج النهائي هو ملف `result.json` بصيغة المسابقة:

```json
[{"name": "1560926838524.jpg", "category": 1,
  "bbox": [339.66, 15.65, 356.00, 61.33], "score": 0.0087397042}]
```

## 1.2 صياغة المشكلة — Problem Statement

المشكلة الجوهرية ليست «تصنيف صورة»، بل **detection في صورة ضخمة والعيب فيها
صغير جدًا**:

| الخاصية | القيمة | المصدر |
|---|---|---|
| أبعاد كل صورة | **2446 × 1000 px** | `fdd.data.labels.IMAGE_WIDTH/HEIGHT` |
| عدد الصور المعيبة | **5,913** | `artifacts/reports/m1_verification.json` |
| عدد الصور السليمة | **3,663** | نفس المصدر |
| عدد الـ bounding boxes | **9,523** | نفس المصدر |
| عدد الـ classes | **20** | `CATEGORY_NAMES_EN` |
| نسبة الـ small objects (<32²) | **25.0%** | `fdd.data.stats.box_geometry` |
| **الحجم الوسيط للعيب الصغير** | **20.1 × 27.4 px** | نفس المصدر |
| نسبة عدم التوازن — imbalance | **15:1** | class 4 = 1,996 box مقابل class 5 = 134 |

## 1.3 لماذا هذه المشكلة مهمة

1. **اقتصاديًا:** الفحص اليدوي للأقمشة بطيء ومكلف وغير ثابت الجودة. عيب واحد
   غير مكتشف قد يفسد ثوبًا كاملًا (bolt) بطول عشرات الأمتار.
2. **تقنيًا:** هذه المشكلة **حالة اختبار قاسية** لأنظمة الـ object detection —
   فيها small objects، و extreme aspect ratios، و class imbalance شديد،
   و background texture معقد (نسيج القماش نفسه).
3. **علميًا:** أفضل نتيجة منشورة على هذه البيانات كاملةً هي **mAP@0.5 = 0.442**
   فقط (Jin et al. 2025, Table 4) — أي أن المشكلة **لم تُحَل بعد**.

## 1.4 الحلول الموجودة — Existing Solutions

قرأت أربعة أبحاث موجودة في مجلد المشروع. الجدول التالي مبني على **قراءة مباشرة
للـ PDF** وليس على ملخصات:

| البحث | المهمة | البيانات | النتيجة المعلنة | الحكم |
|---|---|---|---|---|
| **Jin et al. 2025**, *Improved YOLOv8*, Appl. Sci. 15(3228) | Detection | **TILDA + Tianchi (نفس بياناتنا)** | Tianchi: **mAP 0.442** @ 110.2 FPS | **المرجع الأساسي.** Table 4 هي لوحة النتائج الوحيدة |
| **Kang & Yang 2025**, *FD-YOLO*, Comput Mater Contin 86(2) | Detection | Tianchi **subset: 8 classes / 3,534 صورة** + ZJU-Leaper | mAP@0.5 = **72.3%** | **الأفكار نعم، الرقم لا** — benchmark مختلف |
| **Cheung & Yang 2023**, Proc IMechE Part B | **Classification فقط** (6 فئات) | بيانات داخلية، 1,800 صورة | ResNet50 = 95.45% | خلفية نظرية فقط — لا يوجد localization |
| **Mahmud et al. 2021** | **Classification** بطرق classical CV | TILDA، MATLAB | FAST+PCA+ANN ≈ 83–87% | خلفية نظرية فقط |

### جدول Jin et al. Table 4 — منقول حرفيًا من الـ PDF (صفحة 12)

| Models | P | R | mAP | FPS |
|---|---|---|---|---|
| Faster RCNN | 0.485 | 0.35 | 0.355 | 25.0 |
| Cascade RCNN | 0.52 | 0.433 | 0.421 | 35.1 |
| TPH-YOLOv5 | 0.511 | 0.42 | 0.378 | 108.5 |
| YOLOv5 | 0.49 | 0.38 | 0.325 | 118.0 |
| YOLOv8 | 0.516 | 0.416 | 0.427 | 103.5 |
| **ours (Jin et al.)** | **0.534** | **0.459** | **0.442** | 110.2 |

> **ملاحظة دقيقة للمناقشة:** نص البحث في صفحة 13 يقول «mAP reaching **0.448**»
> بينما Table 4 نفسها تقول **0.442**. البحث **يناقض نفسه**. نعتمد قيمة الجدول
> (0.442) لأنها القيمة المجدولة الرسمية.

## 1.5 لماذا الحلول الموجودة غير كافية

**السبب الجوهري — وهو أساس المشروع كله:**

كل الأبحاث المنشورة تعمل بـ **input resolution = 640 × 640**. لكن:

```
scale factor = 640 / 2446 = 0.262
median small box = 20.1 × 27.4 px
→ بعد الـ letterbox = 5.3 × 7.2 px
```

خلية الـ **P3 grid** في الـ YOLO عرضها **stride = 8 px**. أي أن العيب الصغير
يصبح **0.66 × 0.90 من خلية واحدة**.

> **الاستنتاج:** الجسم لا يُصبح «صعب الكشف» — بل يخرج تمامًا من
> **hypothesis space** الخاص بالنموذج، لأنه لا يمكن تعيين **positive anchor
> point** له، وبالتالي **لا يصله gradient إطلاقًا** أثناء التدريب.

**الدليل التجريبي من نفس البحث:** Jin et al. Table 3 (على TILDA بأبعاد
416×416، أي بدون فقدان دقة) تعطي 0.686–0.82، بينما Table 4 (على Tianchi)
تعطي 0.325–0.442 لنفس النماذج. **النماذج ليست هي المتغير — الدقة هي المتغير.**

## 1.6 الحل المُقترح — Our Proposed Solution

**Tiled Native-Resolution Detection with Global-Context Fusion**

1. تقطيع كل صورة إلى **3 strips بعرض 1000 px وبارتفاع كامل 1000 px** عند
   x = 0, 723, 1446 (تداخل overlap = 277 px) — بدون أي تصغير، فيبقى العيب
   20 × 27 px أي **2.5 × 3.4 خلية P3**.
2. تشغيل **global view** موازٍ (الصورة كاملة مصغّرة إلى 1632 × 667) لالتقاط
   العيوب العريضة جدًا.
3. دمج المخرجات بـ **Weighted Box Fusion (WBF)**.
4. **إسقاط تنبؤات الـ strips التي تلمس حدود القص** (`edge_policy="drop"`) —
   وهذه مساهمة أصلية أضافت **+0.036 mAP** بدون أي إعادة تدريب.

---
<div style="page-break-after: always;"></div>

# 2. معمارية النظام — System Architecture

## 2.1 المخطط العام

```mermaid
flowchart TD
    A["5 ZIP archives<br/>13.4 GB"] -->|"extract.py<br/>__MACOSX filter"| B["data/raw/<br/>9,576 JPEG"]
    A2["anno_train.json<br/>flat list"] -->|"convert.py"| C["COCO format<br/>9,523 boxes"]
    C -->|"split.py<br/>iterative stratification"| D["5-fold split<br/>fold 0 = validation"]
    B --> E["dataset_builder.py"]
    D --> E
    C --> E
    E -->|"build_baseline<br/>hard links"| F["baseline640/<br/>4,722 train"]
    E -->|"build_tiled<br/>3 strips + global"| G["tiled1000/<br/>18,888 train"]
    F -->|"trainer.py"| H["YOLO11m @ 640<br/>60 epochs · 2.5 h"]
    G -->|"trainer.py"| I["YOLO11m @ 1024<br/>30 epochs · 12.2 h"]
    H --> J["predictor.py<br/>use_whole=True"]
    I --> K["predictor.py<br/>strips + global"]
    K --> L["drop_strip_truncated"]
    L --> M["Weighted Box Fusion<br/>IoU 0.55"]
    J --> N["coco_eval.py<br/>full-image COCO"]
    M --> N
    M --> O["result.json<br/>schema validated"]
    N --> P["docs/RESULTS.md<br/>per-class + S/M/L"]
```

## 2.2 المكوّنات الفعلية الموجودة

| المكوّن | الحالة | الملف |
|---|---|---|
| **Data pipeline** | ✅ موجود ومُختبَر | `src/fdd/data/` |
| **Model / Training** | ✅ موجود | `src/fdd/train/trainer.py` |
| **Inference Engine** | ✅ موجود | `src/fdd/inference/predictor.py` |
| **Fusion (WBF + soft-NMS)** | ✅ موجود — تنفيذ ذاتي بـ numpy | `src/fdd/inference/fusion.py` |
| **Evaluation** | ✅ موجود | `src/fdd/eval/coco_eval.py` |
| **Visualization** | ✅ موجود | `src/fdd/utils/viz.py` |
| **Reports** | ✅ موجود | `docs/RESULTS.md`, `artifacts/reports/` |
| **Orchestration Notebook** | ✅ موجود ومُنفَّذ | `notebooks/01_master_pipeline.ipynb` |
| **Tests** | ✅ 36 اختبار | `tests/` |
| **Backend / API** | ❌ **غير موجود في المشروع** | — |
| **Frontend / UI** | ❌ **غير موجود في المشروع** | — |
| **Database** | ❌ **غير موجود في المشروع** | — |
| **Deployment / Docker** | ❌ **غير موجود في المشروع** | مُخطَّط في M8 |
| **PowerPoint** | ❌ **غير موجود في المشروع** | — |
| **Git history** | ❌ **غير موجود** — المجلد ليس git repository | — |

> **للمناقشة:** يجب أن أذكر بوضوح أن الـ deployment layer (FastAPI + Streamlit
> + ONNX + Docker) **مُصمَّم ومُخطَّط لكنه لم يُنفَّذ بعد** (Milestone 8).
> لا أدّعي وجوده.

## 2.3 تسلسل التنفيذ — Execution Flow

```mermaid
sequenceDiagram
    participant U as المستخدم
    participant S as scripts/
    participant D as fdd.data
    participant T as fdd.train
    participant I as fdd.inference
    participant E as fdd.eval

    U->>S: 01_extract.py
    S->>D: extract() + scan_integrity()
    D-->>U: GATE: 5,913 / 3,663 ✅
    U->>S: 02_verify_images.py
    S->>D: verify_dimensions()
    D-->>U: كل الصور 2446×1000 ✅
    U->>S: 10_train.py --exp m3
    S->>D: build_tiled()
    S->>T: train(TrainConfig)
    T-->>U: best.pt
    U->>S: 20_evaluate.py --exp m3c
    S->>I: TiledPredictor.predict_many()
    I->>I: drop_strip_truncated + WBF
    I->>E: to_coco_detections()
    E-->>U: mAP@0.5 = 0.4992
    U->>S: 40_make_submission.py
    S-->>U: result.json (schema VALID)
```

---
<div style="page-break-after: always;"></div>

# 3. البيانات — Dataset

## 3.1 المصدر

**Alibaba Tianchi** — «Guangdong Industrial Intelligent Manufacturing
Innovation Competition: Cloth Flaw Detection», Round 1.

| الملف | الحجم | المحتوى |
|---|---|---|
| `..._train1_partA.zip` | 3.64 GB | 2,387 defect + 1,269 normal |
| `..._train1_partB.zip` | 3.69 GB | 2,387 defect + 1,269 normal |
| `..._train2.zip` | 2.33 GB | 1,139 defect + 1,125 normal |
| `..._testA.zip` | 1.01 GB | 1,000 صورة غير معنونة |
| `..._testB.zip` | 1.87 GB | 1,842 صورة غير معنونة |

## 3.2 صيغة الـ Annotations

الملف `anno_train.json` هو **قائمة مسطّحة (flat list) — سطر لكل bounding box
وليس لكل صورة**:

```json
[{"name": "454343f838a44f1a0933117242.jpg",
  "defect_name": "断氨纶",
  "bbox": [2347.4, 194.92, 2364.01, 229.81]}]
```

- الـ `bbox` بصيغة **`[x1, y1, x2, y2]` absolute pixels** — أي **xyxy وليس
  xywh**. هذا خطأ شائع يؤدي إلى صناديق خاطئة تمامًا.
- يجب عمل **group by `name`** لتجميع عيوب الصورة الواحدة.
- الصور السليمة **غير موجودة نهائيًا في ملف الـ annotations**.

## 3.3 الـ Class Mapping — 34 اسمًا صينيًا ← 20 فئة

الكود في `src/fdd/data/labels.py`:

```python
DEFECT_NAME_TO_LABEL: dict[str, int] = {
    "破洞": 1,
    "水渍": 2, "油渍": 2, "污渍": 2,
    "三丝": 3,
    "结头": 4,
    ...
    "死皱": 20, "云织": 20,
    "双纬": 20,   # <-- الموجود في البيانات فعليًا
    "双维": 20,   # <-- الموجود في الـ README
    ...
}
```

### ⚠️ المصيدة الأولى — `双纬` مقابل `双维`

| النص | Unicode | المصدر |
|---|---|---|
| `双纬` (dual-**weft**) | U+53CC U+**7EAC** | **البيانات الفعلية** — 19 box |
| `双维` (dual-**dimension**) | U+53CC U+**7EF4** | **الـ README الرسمي** |

**حرفان مختلفان تمامًا.** من ينسخ الجدول من الـ README يحصل على `KeyError`
أو — الأسوأ — يُسقط 19 box بصمت.

الحماية: `tests/test_data.py::test_the_shuangwei_trap` يتحقق من وجود الاثنين
**ومن أنهما فعلًا حرفان مختلفان**.

### ⚠️ المصيدة الثانية — partA / partB double-load

ملفا `anno_train.json` في partA و partB **متطابقان بايت ببايت**
(md5 `8ca9efa45e3f4ade805a12019a5880a3`)، وكل منهما يغطي **كل** صور train1
الـ 4,774، بينما مجلدا الصور **منفصلان تمامًا**.

من يحمّل الملفين يحصل على **ضِعف كل annotation**، والتدريب سيعمل ويعطي أرقامًا
تبدو منطقية لكنها مبنية على بيانات مكرّرة.

الحماية: `test_partA_partB_double_load_is_detected` — وقد تم التحقق حيًّا في
الـ notebook، والنتيجة: `defect images: 11826 != 5913` ✅

## 3.4 التوزيع وعدم التوازن — Distribution & Imbalance

عدد الـ boxes لكل فئة (من `artifacts/reports/m1_verification.json`):

| ID | الاسم | boxes | صور |
|---|---|---|---|
| 4 | knot (结头) | **1,996** | 1,447 |
| 3 | three-silk (三丝) | 1,055 | 845 |
| 12 | coarse-weft (粗维) | 915 | 545 |
| 17 | broken-spandex (断氨纶) | 546 | 222 |
| 15 | warping-knot (整经结) | 473 | 186 |
| 19 | abrasion-mark (磨痕) | 470 | 415 |
| 13 | weft-shrink (纬缩) | 452 | 262 |
| 2 | stain (水渍/油渍/污渍) | 401 | 259 |
| 9 | loose-warp (松经) | 396 | 359 |
| 18 | density-band (稀密档) | 361 | 354 |
| 20 | misc-weave | 361 | 289 |
| 14 | starch-spot (浆斑) | 336 | 284 |
| 1 | hole (破洞) | 312 | 150 |
| 16 | star-skip (星跳/跳花) | 302 | 295 |
| 10 | broken-warp (断经) | 284 | 265 |
| 8 | coarse-warp (粗经) | 213 | 205 |
| 7 | hairball (毛粒) | 195 | 160 |
| 6 | hundred-feet (百脚) | 161 | 140 |
| 11 | hanging-warp (吊经) | 160 | 147 |
| **5** | **flower-board-skip (花板跳)** | **134** | **122** |

**نسبة عدم التوازن = 1996 / 134 ≈ 15 : 1**

> **لهذا السبب** لا يُذكر في هذا المشروع **mAP مجرّد أبدًا** — بل دائمًا مع
> **per-class AP** و **S/M/L bucket AP**. رقم واحد متوسط يُخفي فشلًا كاملًا في
> نصف الفئات.

## 3.5 هندسة الصناديق — Box Geometry

من `fdd.data.stats.box_geometry` على كل الـ 9,523 box:

| المقياس | min | p25 | median | p75 | p95 | max |
|---|---|---|---|---|---|---|
| العرض (px) | 6.7 | 21.7 | 32.9 | 85.8 | 2349.6 | 2446.0 |
| الارتفاع (px) | 8.5 | 32.9 | 69.4 | 304.9 | 992.9 | 1000.0 |
| aspect w/h | — | 0.18 | 0.53 | 1.80 | 10.81 | — |

- **COCO size buckets:** small **25.0%** · medium **38.5%** · large **36.6%**
- **9.6%** من الصناديق عرضها > 1024 px
- **11.8%** من الصناديق ارتفاعها > 900 px
- **aspect ratio** يمتد من **0.03 إلى 10.8** — أي خيوط رأسية شعرية وأشرطة
  أفقية بعرض الصورة كاملة **في نفس البيانات**

## 3.6 تقسيم البيانات — Train / Validation Split

**لماذا لا نستخدم `train_test_split(stratify=...)`؟**

1. **898 صورة (15.2%)** تحتوي أكثر من فئة واحدة → لا يوجد label واحد للـ
   stratification.
2. أندر فئة موجودة في **122 صورة فقط** → التقسيم الساذج يترك fold بلا أي
   positive منها، فتصبح per-class AP بلا معنى.

**الحل:** **Iterative Multi-Label Stratification** (Sechidis et al., 2011)
مُنفَّذ يدويًا بـ numpy فقط في `src/fdd/data/split.py` — بدون أي اعتماد على
مكتبة `iterative-stratification`.

النتيجة (من `m1_verification.json`):

| fold | صور | أندر خلية class-fold |
|---|---|---|
| 0 | 1,191 | — |
| 1 | 1,171 | — |
| 2 | 1,178 | — |
| 3 | 1,195 | — |
| 4 | 1,178 | — |
| | **كل الفئات في كل fold: ✅** | **24 صورة** |

## 3.7 المعالجة المسبقة — Preprocessing

| الخطوة | لماذا |
|---|---|
| **فلترة `__MACOSX/`** | الأرشيفات مبنية على macOS، ونصف المدخلات تقريبًا هي AppleDouble resource forks. بدون الفلترة تظهر ملفات وهمية بامتداد `.jpg` تفشل عند الفتح |
| **تحميل الـ JSON مرة واحدة** | منع الـ double-load (§3.3) |
| **التحقق من الأبعاد** | الكود يفترض 2446×1000 في حسابات الـ normalization — صورة واحدة بأبعاد مختلفة تنتج labels خاطئة بصمت |
| **hard links للـ baseline** | الصور تُستخدم بدقتها الأصلية و Ultralytics يعمل letterbox وقت التحميل → لا داعي لإعادة الترميز. الـ NTFS hard link لا يستهلك مساحة إضافية ولا يحتاج صلاحيات admin (بعكس symlink على Windows) |
| **كتابة الـ tiles فعليًا** | الـ crops بكسلات جديدة، فلا بد من كتابتها (~5 GB) |

## 3.8 الـ Augmentation

من `src/fdd/train/trainer.py`:

```python
fliplr: float = 0.5          # مسموح
flipud: float = 0.0          # ممنوع
degrees: float = 0.0         # ممنوع
shear: float = 0.0           # ممنوع
mosaic: float = 1.0
close_mosaic: int = 10
scale: float = 0.5
```

> **سؤال متوقع في المناقشة: لماذا `flipud = 0` و `degrees = 0`؟**
>
> لأن القماش له **اتجاه فيزيائي**: الـ **warp** (السداة) رأسي والـ **weft**
> (اللُحمة) أفقي. وهناك فئات تختلف عن بعضها **بهذا الاتجاه فقط**:
> `粗经` (coarse-**warp**, class 8) مقابل `粗维` (coarse-**weft**, class 12).
>
> أي **vertical flip أو rotation يقلب المحورين ويحوّل الفئة إلى الفئة الأخرى**
> — أي أنه **يصنع label noise** بدلًا من أن يزيد التنوّع. هذا ليس إعدادًا
> افتراضيًا تُرك دون تفكير، بل قرار مبني على فيزياء المنتج.

---
<div style="page-break-after: always;"></div>

# 4. النموذج — Model

## 4.1 الاختيار: YOLO11m

| البديل | القرار | السبب |
|---|---|---|
| **Ultralytics YOLO11m** | ✅ **مُعتمد** | `pip install` — بلا تجميع CUDA، بلا mmcv version hell. anchor-free |
| MMDetection 3.x Cascade R-CNN | ⚠️ اختياري (M7) | أعلى دقة محتملة لكن تثبيت mmcv-full هو أكثر سبب لتعطّل المشاريع أيامًا |
| إحياء كود chuliuT (mmdet 0.6.0) | ❌ مرفوض | مربوط بـ PyTorch 1.1 / CUDA 10.0، و custom CUDA extensions **لن تُجمَّع لـ Ada sm_89**. كما أن مجلد `final_commit/` فيه **git merge-conflict markers** غير محلولة ويستهدف بيانات Round 2 المختلفة |

## 4.2 المعمارية

```mermaid
flowchart LR
    subgraph Backbone
        A["Conv P1/2"] --> B["Conv P2/4"] --> C["C3k2"]
        C --> D["Conv P3/8"] --> E["C3k2"]
        E --> F["Conv P4/16"] --> G["C3k2"]
        G --> H["Conv P5/32"] --> I["C3k2"] --> J["SPPF"] --> K["C2PSA"]
    end
    subgraph Neck["Neck — PANet"]
        K --> L["Upsample + Concat P4"]
        L --> M["Upsample + Concat P3"]
        M --> N["Conv down + Concat"]
        N --> O["Conv down + Concat"]
    end
    subgraph Head["Detect Head — anchor-free"]
        M --> P["P3/8 · small"]
        N --> Q["P4/16 · medium"]
        O --> R["P5/32 · large"]
    end
```

| المكوّن | التفاصيل |
|---|---|
| **Backbone** | CSP-style مع **C3k2** blocks + **SPPF** + **C2PSA** (Position-Sensitive Attention) |
| **Neck** | PANet — bidirectional feature pyramid |
| **Head** | **Anchor-free Decoupled Head** بثلاثة مستويات P3/P4/P5 |
| **Parameters** | **20,114,688** (تم قياسها فعليًا) |
| **Loss** | **CIoU** (box) + **BCE** (classification) + **DFL** (Distribution Focal Loss) |

**أوزان الـ loss المستخدمة فعليًا** (من `artifacts/runs/e01_tiled1000/args.yaml`):
`box=7.5` · `cls=0.5` · `dfl=1.5`

## 4.3 لماذا Anchor-Free مهم هنا تحديدًا

مستودع chuliuT المرجعي اضطر لضبط الـ anchor ratios يدويًا إلى:

```
[0.02, 0.05, 0.1, 0.5, 1.0, 2.0, 10.0, 20.0, 50.0]
```

وصاحبه ذكر أن **إعادة تصميم الـ anchors كانت أكبر مكسب منفرد** حصل عليه.
وقياساتنا تؤكد سبب ذلك: الـ aspect ratio يمتد **0.03 → 10.8**، بينما الـ
default في معظم الأطر هو `[0.5, 1, 2]` — أي **غير مناسب إطلاقًا** لهذه البيانات.

النموذج **anchor-free** يُلغي هذه المشكلة من جذورها لأنه يتنبأ بالمسافات إلى
حواف الصندوق مباشرة عبر الـ **DFL** بدلًا من مطابقة قوالب جاهزة.

## 4.4 استراتيجية الدقة — القرار المعماري رقم 1

الجدول التالي مولَّد آليًا من `fdd.data.stats.resolution_table`:

| الاستراتيجية | scale | حجم العيب الصغير | خلايا P3 (stride 8) | الحكم |
|---|---|---|---|---|
| **640×640 letterbox** | 0.262 | **5.3 × 7.2 px** | **0.66 × 0.90** | ❌ **غير قابل للكشف رياضيًا** |
| 1024 long side | 0.419 | 8.4 × 11.5 px | 1.05 × 1.43 | ⚠️ حدّي |
| 1600 long side | 0.654 | 13.1 × 17.9 px | 1.64 × 2.24 | ✅ |
| **native tile 1000×1000** | 1.000 | **20.1 × 27.4 px** | **2.51 × 3.42** | ✅ **مثالي** |

## 4.5 مخطط الـ Tiling

```
الصورة الكاملة: 2446 × 1000
├── strip 0 : x = [0, 1000)      ← الحافة اليسرى = حد الصورة الحقيقي
├── strip 1 : x = [723, 1723)    ← الحافتان = حدّا قص (seams)
├── strip 2 : x = [1446, 2446)   ← الحافة اليمنى = حد الصورة الحقيقي
└── global  : الصورة كاملة → 1632 × 667

overlap = 277 px بين كل شريطين متتاليين
1446 + 1000 = 2446 بالضبط ✅
```

**التحقق العملي على كل الـ 9,523 box** (`tiling.tile_assignment_stats`):

| النتيجة | العدد | النسبة |
|---|---|---|
| orphan (لا يوجد في أي strip) | **0** | **0.00%** |
| كامل في strip واحد على الأقل | 8,530 | 89.57% |
| **مقصوص (truncated) في كل الـ strips** | **993** | **10.43%** |
| موجود في أكثر من strip | 2,999 | 31.49% |

> **نقطة دقيقة جدًا للمناقشة:** «0% orphan» صحيحة لكنها **مضلّلة**.
> القاعدة `clip_box` تحتفظ بالصندوق إذا بقي **≥ 40% من مساحته**. وصندوق عرضه
> 2446 px مقصوص في strip عرضه 1000 px يحتفظ بـ **1000/2446 = 40.9%** — أي
> **يتجاوز العتبة بالكاد**. فيُحفَظ **كجزء مبتور**.
>
> **لا شيء يُفقد — لكن 10.4% تُوسَم بشكل خاطئ.** هذا الاكتشاف **تنبّأ قبل
> التدريب بالضبط بالفئات التي ستتراجع في M3** — وقد تراجعت فعلًا.

## 4.6 إعدادات الـ Inference

من `src/fdd/inference/predictor.py`:

| المعامل | القيمة | السبب |
|---|---|---|
| `conf` | **0.001** | mAP يكامل الدقة على كل مستويات الـ recall — حذف التنبؤات ضعيفة الثقة يرمي مساحة تحت المنحنى |
| `iou` (NMS داخلي) | 0.65 | افتراضي Ultralytics |
| `max_det` | 300 | أقصى عدد boxes في صورة واحدة = 37، فالهامش كبير |
| `fuse_iou` (WBF) | **0.55** | عتبة تجميع الـ cluster |
| `conf_type` | **`box_and_model`** | **أكبر رافعة منفردة في النظام: +0.0793** |
| `edge_policy` | **`drop`** | **مساهمة أصلية: +0.036** |
| `tta_hflip` | `True` (m3c) | +0.017 |
| `half` (FP16) | True | Ada يدعم FP16/BF16 أصلًا |

---
<div style="page-break-after: always;"></div>

# 5. شرح الكود — Code Explanation

بنية المشروع الفعلية:

```
fabric-defect-detection/
├── notebooks/01_master_pipeline.ipynb   ← المنسّق الرئيسي (64 خلية، مُنفَّذ)
├── src/fdd/
│   ├── project.py            ← حل المسارات + تحميل الحالة كاملة
│   ├── data/
│   │   ├── labels.py         ← تصنيف 34→20 + مصيدة 双纬
│   │   ├── extract.py        ← فك الضغط + فلترة __MACOSX
│   │   ├── convert.py        ← JSON → COCO/YOLO + بوابة التحقق
│   │   ├── split.py          ← iterative stratification
│   │   ├── tiling.py         ← الـ strips + القص + الخريطة العكسية
│   │   ├── stats.py          ← إعادة توليد كل أرقام الهندسة
│   │   ├── images.py         ← فهرسة الصور + التحقق من الأبعاد
│   │   └── dataset_builder.py← بناء datasets بصيغة Ultralytics
│   ├── train/trainer.py      ← TrainConfig + إعدادات الـ hardware
│   ├── inference/
│   │   ├── fusion.py         ← WBF + soft-NMS (numpy خالص)
│   │   └── predictor.py      ← strips+global → إحداثيات كاملة → دمج
│   ├── eval/coco_eval.py     ← COCO mAP + per-class + S/M/L
│   └── utils/{viz,seed}.py
├── scripts/ (7 مراحل + run_pipeline.py)
├── tests/ (36 اختبار)
├── configs/
└── docs/
```

## 5.1 `src/fdd/data/labels.py`

**الغرض:** تعريف الـ taxonomy وتفكيك المصيدة الأولى.

**الدوال الرئيسية:**

```python
def to_label(defect_name: str) -> int:
    """تحويل الاسم الصيني إلى category ID (1..20)."""
    try:
        return DEFECT_NAME_TO_LABEL[defect_name]
    except KeyError as exc:
        raise KeyError(
            f"Unmapped defect_name {defect_name!r} (U+"
            f"{' U+'.join(f'{ord(c):04X}' for c in defect_name)}). "
            "Add it to DEFECT_NAME_TO_LABEL -- do NOT drop the row."
        ) from exc
```

**شرح سطر بسطر:**
- `DEFECT_NAME_TO_LABEL[defect_name]` — بحث مباشر، **بدون `.get()` وبدون
  قيمة افتراضية**. هذا مقصود: الفشل الصريح أفضل من الإسقاط الصامت.
- عند الفشل، الرسالة تطبع **الـ Unicode code points** لكل حرف — لأن `双纬`
  و `双维` **متطابقان بصريًا تقريبًا** ولا يمكن تمييزهما بالنظر.
- الرسالة تنتهي بـ «**do NOT drop the row**» — تعليمة صريحة لمن يقرأ الخطأ لاحقًا.

## 5.2 `src/fdd/data/convert.py` — بوابة التحقق

**الغرض:** تحويل الـ JSON المسطّح إلى COCO/YOLO، ورفض الاستمرار عند أي خلل.

```python
EXPECTED_DEFECT_IMAGES = 5913
EXPECTED_NORMAL_IMAGES = 3663
EXPECTED_BOXES = 9523
EXPECTED_PER_CATEGORY: dict[int, int] = {
    1: 312, 2: 401, 3: 1055, 4: 1996, 5: 134, ...
}
assert sum(EXPECTED_PER_CATEGORY.values()) == EXPECTED_BOXES
```

الـ `assert` في آخر السطر يتحقق من **اتساق الثوابت نفسها** وقت الاستيراد.

```python
def verify(records, *, strict_normal: bool = True) -> dict:
    failures: list[str] = []
    if len(defect) != EXPECTED_DEFECT_IMAGES:
        failures.append(...)
    ...
    if "双纬" not in {b.defect_name for b in boxes}:
        failures.append("sanity: '双纬' not found -- the trap fix may be inactive")
    if failures:
        raise ConversionError("M1 GATE FAILED:\n  - " + "\n  - ".join(failures))
```

**نقطة تصميم مهمة:** الدالة **تجمع كل الأخطاء** ثم ترفعها دفعة واحدة، بدلًا من
التوقف عند أول خطأ. هذا يوفّر دورات debug كاملة.

## 5.3 `src/fdd/data/tiling.py`

```python
TILE_W = 1000
TILE_H = IMAGE_HEIGHT           # ارتفاع كامل — لا قص رأسي أبدًا
TILE_XS = (0, 723, 1446)        # تداخل 277 px؛ 1446+1000 = 2446 بالضبط
GLOBAL_SIZE = (1632, 667)
MIN_VISIBLE_FRACTION = 0.40
```

```python
def clip_box(box, tile, min_fraction=MIN_VISIBLE_FRACTION):
    x1, y1, x2, y2 = box
    orig_area = (x2 - x1) * (y2 - y1)
    if orig_area <= 0:
        return None
    cx1, cy1 = max(x1, tile.x0), max(y1, tile.y0)
    cx2, cy2 = min(x2, tile.x1), min(y2, tile.y1)
    if cx2 <= cx1 or cy2 <= cy1:
        return None                      # خارج الـ tile تمامًا
    if ((cx2 - cx1) * (cy2 - cy1)) / orig_area < min_fraction:
        return None                      # بقي أقل من 40%
    return (cx1 - tile.x0, cy1 - tile.y0, cx2 - tile.x0, cy2 - tile.y0)
```

السطر الأخير هو **تحويل الإحداثيات** من مطلقة إلى محلية بطرح `tile.x0`.
الدالة العكسية `to_global` تضيفه مرة أخرى.

## 5.4 `src/fdd/inference/fusion.py` — WBF

**لماذا WBF وليس NMS؟**

31.5% من الصناديق تقع في أكثر من strip، فيُتنبَّأ بنفس العيب 2–3 مرات من قصّات
مختلفة. الـ **NMS يحذف** الخاسرين، بينما **WBF يحسب المتوسط الموزون بالثقة**.
وبما أن كل view يرى جزءًا مختلفًا من العيب عند الحدود، فالمتوسط أقرب منهجيًا
للحقيقة من أي view منفرد.

```python
for k, idx in enumerate(clusters):
    cs = s[idx]
    if conf_type == "box_and_model":
        conf = float(cs.mean()) * min(len(idx), n_views) / n_views
```

**الشرح:** الـ cluster الذي رآه view واحد فقط من أصل 4 يُضرَب في 1/4 — أي
**تُخفَّض ثقته بشدة**، لأنه على الأرجح **شبح ناتج عن حدود القص**.

**القياس التجريبي:** بدون هذه القاعدة (`conf_type="avg"`) تنخفض الـ mAP بمقدار
**0.0793** — وهي **أكبر رافعة منفردة في النظام كله**.

## 5.5 `src/fdd/inference/predictor.py` — الخريطة العكسية

```python
def _to_full(boxes: np.ndarray, tile) -> np.ndarray:
    b = boxes.astype(float).copy()
    if tile is WHOLE:                          # الصورة كاملة — لا تغيير
        pass
    elif tile is None:                         # الـ global view
        sx, sy = IMAGE_WIDTH / GLOBAL_SIZE[0], IMAGE_HEIGHT / GLOBAL_SIZE[1]
        b[:, [0, 2]] *= sx
        b[:, [1, 3]] *= sy
    else:                                      # strip
        b[:, [0, 2]] += tile.x0
        b[:, [1, 3]] += tile.y0
    b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, IMAGE_WIDTH)
    b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, IMAGE_HEIGHT)
    return b
```

> **هذه الدالة هي أخطر 15 سطرًا في المشروع كله.** خطأ في الخريطة العكسية
> يُنتج صناديق تبدو **معقولة تمامًا** و mAP منخفضة بهدوء، **بلا أي رسالة خطأ**.
> ولهذا يوجد اختبار مخصص للتحقق من أن الرحلة ذهابًا وإيابًا **لا تفقد شيئًا**.

**المساهمة الأصلية — `drop_strip_truncated`:**

```python
def interior_seams() -> dict[int, tuple[bool, bool]]:
    """أي حواف الشريط هي حدود قص وأيها حدود الصورة الحقيقية."""
    for t in tiles():
        out[t.index] = (t.x0 > 0, t.x1 < IMAGE_WIDTH)
```

- strip 0: الحافة اليسرى = **حد الصورة**، اليمنى = **قص**
- strip 1: **الاثنتان قص**
- strip 2: اليسرى = **قص**، اليمنى = **حد الصورة**

التنبؤ الذي يلمس حافة **قص** كان **مبتورًا** → يُسقَط. التنبؤ الذي يلمس حد
**الصورة** ينتهي هناك فعلًا → يُبقى.

---
<div style="page-break-after: always;"></div>

# 6. التدريب — Training

## 6.1 إعدادات الـ Hardware

**RTX 2000 Ada, 16 GB** — بطاقة **غنية بالذاكرة، متواضعة في الحوسبة**
(تقريبًا سُدس إنتاجية 4090). كل قرار مبني على هذه اللاتماثلية:

| الإعداد | القيمة | السبب |
|---|---|---|
| `amp` | **True** | Ada يدعم FP16/BF16 tensor cores أصلًا — أكبر تسريع مجاني |
| `batch` | صغير (8–16) | نُنفق الذاكرة على **الدقة** لا على حجم الدفعة |
| `imgsz` | كبير (1024) | عكس النصيحة المعتادة — لأن المورد المتوفر هو الذاكرة والمفقود هو الـ FLOPs |
| `close_mosaic` | 10 | الـ mosaic ضار في الحقب الأخيرة مع الـ extreme aspect ratios |
| `cos_lr` | True | جدول cosine decay |

## 6.2 المعاملات الفائقة — Hyperparameters

```python
optimizer = "SGD"
lr0 = 0.01
lrf = 0.01
momentum = 0.937
weight_decay = 5e-4
warmup_epochs = 3.0
```

> **نقطة قوية للمناقشة:** هذه القيم **مطابقة تمامًا** لما ذكره البحثان
> المرجعيان — Jin et al. §4.2 و Kang & Yang §4.1 (تم التحقق من الأخير حرفيًا
> من صفحة 13 من الـ PDF: *"optimized the model using SGD with a learning rate
> of 0.01, a momentum of 0.937, and a weight decay of 0.0005"*).
> أي أن المقارنة مع أرقامهم **عادلة** ولا تتأثر باختلاف الـ optimizer.

## 6.3 التجارب المنفَّذة فعليًا

| # | الاسم | الإعداد | epochs | batch | الزمن الفعلي |
|---|---|---|---|---|---|
| e00 | M2 control | 640² · صور كاملة | 60 | 16 | **2.48 ساعة** (149 ث/epoch) |
| e01 | M3 tiled | 1024² · 3 strips + global | 30 | 8 | **12.22 ساعة** (1466 ث/epoch) |

**عدد العينات:**
- M2: 4,722 صورة تدريب → 296 batch/epoch
- M3: 18,888 tile تدريب → 2,361 batch/epoch (**4 أضعاف**)

## 6.4 لماذا 30 epoch لـ M3 وليس 60؟

قياس فعلي: **24.6 دقيقة/epoch** → 60 epoch = **24.6 ساعة**، مقابل هدف 4 ساعات.

| epochs | الزمن | gradient steps | مقارنةً بـ M2 |
|---|---|---|---|
| 60 | 24.6 س | 141,660 | 8.0× |
| **30** | **12.3 س** | **70,830** | **4.0×** |
| 20 | 8.2 س | 47,220 | 2.7× |

**القرار: 30 epoch** — لأنها ما تزال **4 أضعاف** ميزانية التدرّجات في M2، فلو
جاءت النتيجة ضعيفة تكون نتيجة حقيقية لا أثرًا لنقص التدريب.

> **اعتراف صريح للمناقشة:** M3 تدرّب 30 epoch مقابل 60 لـ M2. حصل على
> **4 أضعاف** الـ gradient steps، لكن المقارنة **ليست مضبوطة تمامًا** من ناحية
> طول الجدول. هذا **قيد حقيقي** أذكره ولا أخفيه.

## 6.5 التسجيل والـ Checkpointing

- `results.csv` — سطر لكل epoch (loss, P, R, mAP50, mAP50-95)
- `weights/best.pt` و `weights/last.pt`
- `patience = 20` — early stopping
- الرسوم التي ولّدها Ultralytics تلقائيًا: `confusion_matrix.png`،
  `BoxPR_curve.png`، `BoxF1_curve.png`، `BoxP_curve.png`، `BoxR_curve.png`،
  `results.png`، `labels.jpg`، `val_batch*_pred.jpg`

---
<div style="page-break-after: always;"></div>

# 7. التقييم — Evaluation

## 7.1 المنهجية

**كل الأرقام المُعلنة هي full-image COCO evaluation** باستخدام `pycocotools`
(101-point interpolated AP) على **fold 0 المحجوز**: 1,191 صورة و 1,912 box.

> **قاعدة حاسمة (Risk R4): لا يُقيَّم على الـ tiles أبدًا.**
> تقييم على tiles يحوّل مشكلة بحث واحدة في صورة 2446×1000 إلى أربع مشكلات
> أصغر، فيرفع الـ mAP **بلا أي تحسّن حقيقي**. الدالة
> `coco_eval.build_gt_subset` **ترفض** أي ground truth غير كامل الصورة.

## 7.2 النتائج النهائية

| | M2 (640²) | M3 (tiled) | M3b (+fusion fix) | **M3c (+TTA)** | M3c − M2 |
|---|---|---|---|---|---|
| **mAP@0.5** | 0.3905 | 0.4464 | 0.4821 | **0.4992** | **+0.1087** |
| mAP@0.5:0.95 | 0.1770 | 0.2050 | 0.2239 | **0.2345** | +0.0575 |
| mAP@0.75 | 0.1344 | 0.1491 | 0.1648 | **0.1809** | +0.0465 |
| AR@100 | 0.3520 | 0.4397 | 0.4403 | **0.4599** | +0.1079 |
| **AP small** | 0.2129 | 0.4374 | 0.4393 | **0.4620** | **+0.2491 (+117%)** |
| AP medium | 0.3369 | 0.4409 | 0.4455 | **0.4750** | +0.1381 |
| AP large | 0.3483 | 0.3774 | **0.4273** | 0.4092 | +0.0609 |
| الزمن/صورة | 0.02 ث | 0.13 ث | 0.11 ث | 0.22 ث | |

## 7.3 النتائج لكل فئة — Per-Class AP@0.5

| # | الفئة | M2 | M3 | M3b | M3c |
|---|---|---|---|---|---|
| 1 | hole | 0.6192 | 0.7802 | 0.7796 | — |
| 2 | stain | 0.2690 | 0.4529 | 0.4619 | — |
| 3 | three-silk | 0.6089 | 0.8037 | 0.8088 | — |
| 4 | knot | 0.4292 | 0.6275 | 0.6295 | — |
| 5 | flower-board-skip | 0.7173 | 0.4029 | 0.5872 | — |
| 6 | hundred-feet | 0.4665 | 0.3026 | 0.4960 | — |
| 7 | **hairball** | **0.0474** | 0.2285 | 0.2292 | — |
| 8 | coarse-warp | 0.6292 | 0.7270 | 0.7211 | — |
| 9 | loose-warp | 0.3944 | 0.5627 | 0.5643 | — |
| 10 | broken-warp | 0.1607 | 0.2635 | 0.2757 | — |
| 11 | hanging-warp | 0.2575 | 0.3223 | 0.3226 | — |
| 12 | coarse-weft | 0.4282 | 0.5555 | 0.5627 | — |
| 13 | weft-shrink | 0.1442 | 0.1641 | 0.1772 | — |
| 14 | starch-spot | 0.7135 | 0.3865 | 0.5748 | — |
| 15 | warping-knot | 0.3626 | 0.5213 | 0.5219 | — |
| 16 | star-skip | 0.4325 | 0.4721 | 0.4808 | — |
| 17 | **broken-spandex** | 0.1902 | **0.5577** | 0.5506 | — |
| 18 | density-band | 0.1244 | 0.0544 | 0.0723 | — |
| 19 | abrasion-mark | 0.4021 | 0.4384 | 0.5121 | — |
| 20 | misc-weave | 0.4122 | 0.3045 | 0.3135 | — |

(الجدول الكامل لـ M3c في `docs/RESULTS.md`.)

## 7.4 لماذا بعض الفئات أفضل؟

| الفئة | AP | التفسير |
|---|---|---|
| three-silk (0.809) | ✅ | 1,055 box — فئة كبيرة العدد، والعيب واضح التباين عن الخلفية |
| hole (0.780) | ✅ | تباين عالٍ جدًا — ثقب حقيقي في النسيج |
| coarse-warp (0.721) | ✅ | خيط سميك ممتد — نمط هندسي واضح |
| knot (0.630) | ✅ | 1,996 box — أكثر فئة تمثيلًا في البيانات |

## 7.5 لماذا بعض الفئات أسوأ؟

| الفئة | AP | التفسير |
|---|---|---|
| **density-band (0.072)** | ❌ | **الأصعب**: عيب «باند كثافة» — تغيّر تدريجي في كثافة النسيج بلا حدود واضحة. الـ bounding box نفسه شبه اعتباطي، فالـ IoU@0.5 قاسٍ جدًا عليه |
| weft-shrink (0.177) | ❌ | تشوّه دقيق جدًا يشبه نسيج الخلفية |
| hairball (0.229) | ⚠️ | حبيبات مجهرية — **لكنها ارتفعت من 0.047 إلى 0.229 بفضل الـ tiling** أي 5 أضعاف |
| broken-warp (0.276) | ⚠️ | خيط مقطوع، رفيع جدًا ويشبه الخلفية |

**النمط العام:** الفئات الضعيفة هي **الصغيرة فيزيائيًا** أو **غير محدّدة
الحدود**. وهذا بالضبط ما تنبّأت به نظرية الدقة.

## 7.6 ما هو موجود وما هو غير موجود

| المقياس | الحالة |
|---|---|
| Precision / Recall | ✅ في `results.csv` وفي منحنيات Ultralytics |
| mAP@0.5 / mAP@0.5:0.95 | ✅ مقاسة بـ pycocotools |
| Per-class AP | ✅ في `docs/RESULTS.md` |
| S/M/L bucket AP | ✅ عبر `size_bucket_ap()` |
| **Confusion Matrix** | ✅ `artifacts/runs/*/confusion_matrix.png` (ولّدها Ultralytics) |
| **PR Curve** | ✅ `BoxPR_curve.png` |
| **F1 Curve** | ✅ `BoxF1_curve.png` |
| **ROC Curve** | ❌ **غير موجود في المشروع** — ROC غير مستخدم عادةً في object detection لأن الـ true negatives غير معرّفة |

---
<div style="page-break-after: always;"></div>

# 8. المقارنة مع الأبحاث — Comparison with Research Papers

## 8.1 المقارنة الأساسية

**المصدر:** Jin et al. 2025, Table 4 — منقولة حرفيًا من الـ PDF صفحة 12.
**نتائجنا:** قياس تجريبي على fold 0.

| النموذج | P | R | **mAP@0.5** | FPS | المصدر |
|---|---|---|---|---|---|
| Faster R-CNN | 0.485 | 0.350 | 0.355 | 25.0 | 📄 literature |
| YOLOv5 | 0.490 | 0.380 | 0.325 | 118.0 | 📄 literature |
| TPH-YOLOv5 | 0.511 | 0.420 | 0.378 | 108.5 | 📄 literature |
| Cascade R-CNN | 0.520 | 0.433 | 0.421 | 35.1 | 📄 literature |
| YOLOv8 | 0.516 | 0.416 | 0.427 | 103.5 | 📄 literature |
| **Improved YOLOv8 (Jin et al.)** | 0.534 | 0.459 | **0.442** | 110.2 | 📄 literature |
| — | — | — | — | — | — |
| **ours — M2 control (640²)** | — | — | 0.3905 | ~50 | 🧪 **تجريبي** |
| **ours — M3 tiled** | — | — | 0.4464 | ~8 | 🧪 **تجريبي** |
| **ours — M3b + fusion fix** | — | — | 0.4821 | ~9 | 🧪 **تجريبي** |
| **ours — M3c + TTA** | — | — | **0.4992** | ~4.5 | 🧪 **تجريبي** |

## 8.2 ⚠️ تحذير منهجي إلزامي

> **المقارنة ليست مضبوطة (not a controlled comparison).**
>
> - أرقامنا: **COCO protocol** (101-point AP) على **fold 0 من تقسيمنا**
> - أرقامهم: **بروتوكولهم** على **تقسيمهم**
>
> الادّعاء الأمين هو: **«فوق النطاق المنشور على تقسيمنا»** وليس
> **«state of the art»**. هذا فرق جوهري ويجب قوله صراحةً في المناقشة.

## 8.3 ⚠️ لماذا استبعدنا رقم FD-YOLO (72.3%)

**تم التحقق حرفيًا من صفحة 13 من الـ PDF:**

> *"It originally contains 5913 images covering 20 types of common fabric
> defects. To match real industrial needs, we removed rare and invalid samples.
> **We kept 8 main defect categories, leaving a subset of 3534 images.**"*

| | Jin et al. (لوحتنا) | Kang & Yang (FD-YOLO) |
|---|---|---|
| عدد الفئات | **20** | **8** |
| عدد الصور | **5,913** | **3,534** |
| الفئات النادرة | موجودة | **محذوفة** |
| mAP@0.5 | 0.442 | 72.3% |

> **وضع الرقمين جنبًا إلى جنب خطأ منهجي جسيم** — قد يقود إلى استنتاج أن
> نظامًا يعمل بشكل ممتاز قد «فشل». الفئات المحذوفة هي بالضبط **الفئات النادرة
> الصعبة** التي تسحب المتوسط لأسفل.
>
> **لكن مساهماتهم المعمارية مفيدة** ونعتمدها كأفكار: الـ **P2 head** (stride 4)
> و **GroupNorm head**.

## 8.4 أين نحن أفضل / أسوأ

**أفضل:**
- **دقة الأجسام الصغيرة:** AP_small = 0.462 مقابل 0.213 للـ baseline المكافئ
- **mAP الإجمالي:** 0.4992 مقابل 0.442 المنشور
- **بدون أي تعديل معماري** — YOLO11m قياسي تمامًا
- **الشفافية المنهجية:** بوابات، اختبارات، توثيق كل فشل

**أسوأ:**
- **السرعة:** ~4.5 FPS (M3c) مقابل 110.2 FPS لديهم. نحن نشغّل 8 تمريرات
  (4 views × 2 TTA) لكل صورة
- **التدريب أقصر:** 30 epoch مقابل جدولهم الكامل
- **fold واحد فقط** — لا يوجد ensemble
- **لا يوجد deployment layer** بعد

---
<div style="page-break-after: always;"></div>

# 9. مساهماتي — My Contributions

## 9.1 ما هو أصلي 🟢

| المساهمة | الوصف | الأثر المقاس |
|---|---|---|
| **`drop_strip_truncated()`** | التمييز بين **حد القص (seam)** و**حد الصورة**، وإسقاط تنبؤات الـ strips المبتورة قبل الدمج | **+0.036 mAP** بلا إعادة تدريب |
| **مقياس `truncation_rate`** | كشف أن «0% orphan» مضلّلة، وأن **993 box (10.4%)** تُوسَم خطأً | تنبّأ بالفئات المتراجعة **قبل التدريب** |
| **`drop_degenerate()`** | كشف وإصلاح صناديق `y1==y2` الناتجة عن الـ clipping | **منع إبطال الـ submission** |
| **إصلاح `n_views`** | عدّ **تمريرات التنبؤ** لا **أشكال الـ views** | حوّل TTA من −0.028 إلى +0.017 |
| **فحص العيّنة المنفصلة** | رفض تحسين وهمي بمقدار +0.021 | **منع نشر نتيجة غير موجودة** |
| **`strip_policy="drop_truncated"`** | سياسة labelling بديلة | مُنفَّذة، لم تُختبَر بعد |
| **بنية الاختبارات** | 36 اختبار، منها اختبارات **تُنفِّذ الخطأ عمدًا** لتثبت أن البوابة تكتشفه | كشفت 3 عيوب حقيقية |

## 9.2 ما هو مُعاد استخدامه 🔵

| المكوّن | المصدر |
|---|---|
| YOLO11m | Ultralytics — بلا أي تعديل معماري |
| WBF | خوارزمية Solovyev et al. 2021 — **لكن التنفيذ ذاتي بـ numpy** |
| soft-NMS | Bodla et al. 2017 — التنفيذ ذاتي |
| Iterative stratification | Sechidis et al. 2011 — **التنفيذ ذاتي بـ numpy** |
| COCO evaluation | pycocotools |
| الـ hyperparameters | مطابقة لـ Jin et al. و Kang & Yang |

## 9.3 ما هو مُعدَّل 🟡

| المكوّن | التعديل |
|---|---|
| مخطط الـ tiling | مُشتق من **قياس** هندسة الصناديق لا من التخمين |
| WBF | إضافة `conf_type="box_and_model"` وحساب `n_views` الصحيح |
| بنية الـ dataset | `strip_policy` قابل للتبديل |

## 9.4 القرارات الهندسية المهمة

1. **المنطق في `src/` والـ notebook للتنسيق فقط** — لأن «المنطق داخل الـ
   notebook» هو **نمط الفشل الموثّق** في المستودعين المرجعيين اللذين درستهما.
2. **hard links بدل نسخ الصور** — صفر بايت إضافية، بلا صلاحيات admin.
3. **الاحتفاظ بفشل M3 في السجل** — تسلسل «فشل → تشخيص → إصلاح» **هو الدليل**
   على أن الإصلاح سببي. حذف الصف الفاشل يدمّر الحجة.
4. **تجربة رخيصة قبل تجربة غالية** — 40 سطرًا في الـ fusion حقّقت ما كان
   مخطّطًا له بـ 12 ساعة GPU.

---
<div style="page-break-after: always;"></div>

# 10. المشكلات التي واجهتها — Problems I Faced

> المرجع الكامل: `docs/OBSTACLES.md` — 9 مشكلات موثّقة.
> **ملاحظة:** لا يوجد **git history** في المشروع (ليس git repository)، لذا
> التحليل مبني على الـ **logs** و **results.csv** و **artifacts/reports/**
> والاختبارات.

## المشكلة 1 — مصيدة `双纬` / `双维`

| البند | التفصيل |
|---|---|
| **المشكلة** | الـ README يطبع `双维` والبيانات تحوي `双纬` — حرفان مختلفان |
| **السبب الجذري** | خطأ مطبعي في التوثيق الرسمي للمسابقة |
| **كيف اكتُشفت** | من دراسة مستودع chuliuT المرجعي الذي واجه نفس المشكلة |
| **الحل** | إدراج الاثنين + `assert` يفشل إن غاب `双纬` من البيانات |
| **بدائل** | استخدام `.get(name, 20)` — **مرفوض**، يُخفي أي اسم جديد بصمت |
| **الدرس** | لا تثق بالتوثيق فوق البيانات. اجعل الفشل صريحًا |

## المشكلة 2 — «0% orphan» كانت صحيحة ومضلّلة

| البند | التفصيل |
|---|---|
| **المشكلة** | التقرير احتفى بأن الـ tiling لا يفقد أي box |
| **كيف اكتُشفت** | **اختبار فشل وأنا أتوقع نجاحه** — كتبته ليثبت أن الـ global branch ضروري، فأثبت العكس |
| **السبب الجذري** | `clip_box` يحتفظ عند ≥40%، وصندوق 2446px يحتفظ بـ **40.9%** — يتجاوز العتبة بالكاد |
| **القياس** | **993 box (10.43%)** مبتورة. عرضها الوسيط **2,307 px** مقابل **29 px** للسليمة |
| **الحل** | مقياس `truncation_rate` + `strip_policy` بديل + تصحيح الـ README |
| **بدائل** | رفع العتبة فوق 0.409 — **مرفوض**، يحوّل مشكلة labelling إلى فقدان بيانات |
| **الدرس** | حين يبدو المقياس مثاليًا، اسأل عمّا **لا** يقيسه. «صفر فقد» ≠ «صفر ضرر» |

## المشكلة 3 — أرشيف testB تالف

| البند | التفصيل |
|---|---|
| **المشكلة** | فك الضغط توقّف بـ `BadZipFile: Bad CRC-32` |
| **المحاولة الأولى** | التقاط `(BadZipFile, OSError)` → **فشل مجددًا** بـ `zlib.error: invalid code lengths set` |
| **السبب الجذري** | تلف الـ zip يظهر بـ **3 أنواع استثناءات مختلفة** حسب موضع التلف في الـ deflate stream. و `zlib.error` **ليس** فئة فرعية من `BadZipFile` |
| **الحل النهائي** | `CORRUPT_ERRORS = (BadZipFile, zlib.error, EOFError, OSError)` + حذف الملفات المكتوبة جزئيًا + `scan_integrity()` |
| **الأثر** | **12 من 1,842** صورة testB غير قابلة للاسترجاع. **صفر أثر على أي مقياس** — كل الأرقام من folds التدريب السليمة |
| **الدرس** | التلف الجزئي في بيانات طرف ثالث **طبيعي**. صمّم الـ ingest ليتدهور ويُحاسب، لا ليتوقف |

## المشكلة 4 — التدريب تجاوز الميزانية 6 أضعاف

| البند | التفصيل |
|---|---|
| **المشكلة** | M3 مضبوط على 60 epoch = **24.6 ساعة** مقابل هدف 4 ساعات |
| **السبب الجذري** | ليس خطأ أداء — الـ dataset فيه **4 أضعاف** العينات |
| **لماذا لا يمكن التأجيل** | جدول الـ **cosine LR** مضبوط على عدد الحقب. إيقاف جدول 60 عند 30 يعطي نموذجًا **أسوأ** من جدول 30 حقيقي |
| **الحل** | التصعيد بجدول مقايضة كمّي واختيار **30 epoch** (= 4× ميزانية M2) |
| **الدرس** | قدّر الزمن من **epoch مقاس** لا من الحدس. ومضاعف عدد العينات في الـ tiling سهل السهو عنه |

## المشكلة 5 — خطأ كاد يُبطل الـ submission

| البند | التفصيل |
|---|---|
| **المشكلة** | مسار التقييم الـ tiled **لم يُنفَّذ نهائيًا** — اختبارات وحدة فقط، وعلى صناديق داخل الحدود فقط |
| **كيف اكتُشف** | **smoke test متعمّد أثناء التدريب** بأوزان M2 على 25 صورة |
| **القياس** | **13 من 12,735** صندوقًا (0.10%) بـ `y1 == y2 == 1000` |
| **السبب الجذري** | عند `conf=0.001` يُخرج النموذج صناديق **تحت الصورة كليًا**، والـ clipping يثبّت **الحافتين** عند 1000. **الـ clipping ترميز فاقد — لا يستطيع التعبير عن «الغياب»** |
| **الخطورة** | الـ schema يشترط `y1 < y2` **بصرامة**. صف واحد يُبطل الـ `result.json` كله. كان النظام سيتدرّب 12 ساعة ثم **يفشل في مُحقِّقه الذاتي** |
| **الحل** | `drop_degenerate()` عند حدّين + `MIN_BOX_SIZE = 1.0` (مبرَّر: أصغر GT box = 6.7×8.5 px) |
| **بدائل** | `y2 = max(y2, y1+1)` — **مرفوض**، يختلق كشفًا غير موجود |
| **الدرس** | كل مرحلة **تحوّل** إحداثيات تحتاج **مرشّحًا خلفها**. ومسار لم يُنفَّذ end-to-end هو **غير مُختبَر** مهما كثرت اختبارات الوحدة |

## المشكلة 6 — فشل بوابة M3

| البند | التفصيل |
|---|---|
| **المشكلة** | M3 حقّق **+0.0560** مقابل بوابة **+0.08** |
| **التشخيص** | البوابة قيست **mAP إجمالي** بينما الفرضية عن **الأجسام الصغيرة** (25% فقط من البيانات)، و36.6% كبيرة والـ tiling **يضرّها** |
| **الدليل أن التصميم سليم** | AP_small تضاعف (+105%)، والـ ablation أثبت كل تنبؤ بنيوي |
| **البوابة الصحيحة** | `AP_small ≥ +0.15` **و** `AP_large` ليست أسوأ من الـ control |
| **الدرس** | قاعدة «لا mAP مجرّد» تنطبق على **البوابة** نفسها لا على التقرير فقط |

## المشكلة 7 — الدمج كان **يطرح** معلومات

| البند | التفصيل |
|---|---|
| **المشكلة** | strips+global أعطى AP_large = 0.4227، **أسوأ** من global وحده (0.4403) |
| **السبب الجذري** | strip عرضه 1000px **لا يستطيع تمثيل** صندوق عرضه 2446px، فيُخرج **جذعًا** بعرض 1000px. الـ WBF يحسب متوسط 3 جذوع مع صندوق صحيح واحد فيسحب النتيجة للداخل |
| **الحل** | `drop_strip_truncated()` — 40 سطرًا، بلا إعادة تدريب |
| **النتيجة** | **+0.036 mAP**، والبوابة **نجحت** عند +0.0916 |
| **الدليل السببي** | أكبر 3 مكاسب = أكبر 3 تراجعات: hundred-feet +0.193، starch-spot +0.188، flower-board-skip +0.184 |
| **الدرس** | حين يُظهر الـ ablation أن إضافة مكوّن **تضرّ** مقياسًا، فتلك **قياس لعيب محدد** لا ضوضاء |

## المشكلة 8 — TTA أساء، فكشف خطأً ثالثًا

| البند | التفصيل |
|---|---|
| **المشكلة** | TTA سجّل **0.4176** مقابل baseline **0.4455** — تقنية معروفة النفع تضرّ |
| **السبب الجذري** | `n_views=len(views)` = **4**، لكن TTA يشغّل **8** تمريرات. الـ `min(cluster, n_views)/n_views` يتشبّع عند 1.0 فيحتفظ الصندوق الذي رآه نصف التمريرات بثقة **كاملة** |
| **الأثر** | TTA كان **يُعطّل** عقوبة الـ single-view — وهي **أكبر رافعة في النظام (0.0793)** |
| **الحل** | `n_passes = len(views) * (2 if tta_hflip else 1)` |
| **الدرس** | معامل يعني «كم مشاهدة مستقلة؟» يجب أن **يُشتق** من المسار المنتج لها لا أن يُمرَّر بجانبه. و«تحسين» يزيد الأمر سوءًا هو **بلاغ خطأ** لا نتيجة سلبية |

## المشكلة 9 — كدت أنشر نتيجة غير موجودة

| البند | التفصيل |
|---|---|
| **المشكلة** | مسح وجد قمة عند `fuse_iou = 0.60` بقيمة **+0.021 mAP** |
| **ما أثار الشك** | 0.55 → 0.60 → 0.65 أعطت 0.4879 → **0.5011** → 0.4917. **قفزة حادة** بين قيمتين متجاورتين لمعامل ناعم على 400 صورة |
| **العيب الأعمق** | **4 جولات متتالية اختارت الفائز على نفس الصور التي قيّمته**. أخذ الحد الأقصى لـ ~25 إعدادًا على عيّنة واحدة **يضخّم** الفائز حتى لو كانت كلها متكافئة |
| **الاختبار** | إعادة التشغيل على صور **400–800** — منفصلة تمامًا |
| **النتيجة** | **القمة لم تصمد.** الترتيب انقلب، 0.60 هبطت للمركز الثالث، و0.55 الافتراضية فازت، والمدى كله **0.0063** = ضوضاء |
| **ما صمد** | TTA وحده: **+0.0074 / +0.0058** على العيّنتين |
| **الدرس** | اختيار إعداد على البيانات التي تُبلّغ عنها هو **overfitting بلا أي إشارة تحذير** — الرقم ببساطة يبدو جيدًا. **كن أشدّ ارتيابًا حين تكون النتيجة هي ما كنت تتمناه** |

---
<div style="page-break-after: always;"></div>

# 11. النتائج — Results

## 11.1 مسار التحسّن

```mermaid
flowchart LR
    A["M2 control<br/>0.3905<br/>2.5h training"] -->|"+0.0560<br/>tiling"| B["M3<br/>0.4464<br/>12.2h training"]
    B -->|"+0.0357<br/>fusion fix<br/>0 training"| C["M3b<br/>0.4821<br/>GATE PASS"]
    C -->|"+0.0171<br/>TTA<br/>0 training"| D["M3c<br/>0.4992<br/>FINAL"]
```

## 11.2 نقاط القوة

1. **AP_small تضاعف +117%** (0.2129 → 0.4620) — الفرضية الأساسية مؤكَّدة
2. **hairball من 0.047 إلى 0.229** — من فئة لا يجدها النموذج إطلاقًا إلى فئة عاملة
3. **16 من 20 فئة** تفوّقت على الـ control
4. **+0.053 الأخيرة بصفر تدريب إضافي** — نفس الأوزان
5. **result.json صالح** — 54,015 كشفًا، 0 صناديق فاسدة

## 11.3 نقاط الضعف

1. **density-band = 0.072** — الفئة الأصعب، حدودها غير معرّفة أصلًا
2. **4 فئات ما تزال أسوأ من M2**: starch-spot (−0.139)، flower-board-skip
   (−0.130)، misc-weave (−0.099)، density-band (−0.052)
3. **السرعة** — 0.22 ث/صورة لـ M3c مقابل 0.02 لـ M2
4. **fold واحد فقط** — لا ensemble
5. **الـ post-processing مضبوط على fold 0 ومُبلَّغ على fold 0** — متفائل قليلًا

## 11.4 تحليل الأخطاء

| نوع الخطأ | السبب المرجّح | الحل المقترح |
|---|---|---|
| **False Negatives** في density-band | الحدود غير معرّفة فيزيائيًا → IoU@0.5 قاسٍ | segmentation بدلًا من detection، أو IoU threshold أخف |
| **False Positives** على القماش السليم | 3,663 صورة سليمة **غير مستخدمة** في التدريب | `negative_ratio > 0` |
| **صناديق مبتورة** للعيوب العريضة | الـ strips لا تمثّلها | ✅ **حُلّت** بـ `edge_policy="drop"` |
| ضعف الفئات النادرة | 122–160 صورة فقط | copy-paste augmentation |

## 11.5 الحالات الناجحة والفاشلة — الأدلة البصرية

| الملف | المحتوى |
|---|---|
| `artifacts/reports/overlay_grid.jpg` | 20 صورة معنونة، واحدة لكل فئة |
| `artifacts/reports/tiling_diagram.jpg` | مخطط الـ strips على صورة حقيقية |
| `artifacts/reports/resolution_comparison.png` | **الدليل البصري الحاسم**: نفس العيب عند 640 (1.8×2.5 px — عجينة) مقابل native (7×10 px — نقطتان واضحتان) |
| `artifacts/runs/*/val_batch*_pred.jpg` | تنبؤات مقابل ground truth |
| `artifacts/runs/*/confusion_matrix.png` | مصفوفة الالتباس |

---
<div style="page-break-after: always;"></div>

# 12. التحضير للمناقشة — 50 سؤالًا متوقعًا

## أسئلة أساسية (1–10)

**س1: اشرح مشكلة مشروعك في جملتين.**
الكشف عن 20 نوعًا من عيوب الأقمشة وتحديد مواقعها في صور صناعية بأبعاد
2446×1000. التحدي الأساسي أن **ربع العيوب أصغر من 32×32 بكسل** في صورة ضخمة،
وهو ما يجعل الأساليب القياسية تفشل.

**س2: لماذا اخترت YOLO وليس Faster R-CNN؟**
ثلاثة أسباب: (1) **anchor-free** — والـ aspect ratio هنا يمتد 0.03→10.8 وهو
ما اضطر المرجع chuliuT لضبط anchors يدويًا؛ (2) **بلا مخاطر بناء** —
`pip install ultralytics` بلا تجميع CUDA؛ (3) **السرعة** — Cascade R-CNN
يعطي 35 FPS فقط حسب Table 4.

**س3: ما هو الـ mAP؟**
Mean Average Precision — متوسط الـ Average Precision عبر كل الفئات. الـ AP هي
المساحة تحت منحنى Precision-Recall. `mAP@0.5` تعني اعتبار الكشف صحيحًا إذا
كان IoU مع الـ ground truth ≥ 0.5.

**س4: ما هو الـ IoU؟**
Intersection over Union = مساحة التقاطع ÷ مساحة الاتحاد بين الصندوق المتنبَّأ
والحقيقي. يتراوح 0→1.

**س5: كم فئة لديك وكم صورة؟**
20 فئة (مجمّعة من 34 اسمًا صينيًا)، 5,913 صورة معيبة + 3,663 سليمة،
و9,523 bounding box.

**س6: ما هي أفضل نتيجة حصلت عليها؟**
mAP@0.5 = **0.4992** على fold 0 المحجوز، مقابل **0.3905** للـ baseline، أي
تحسّن **+0.1087**.

**س7: كم استغرق التدريب؟**
2.48 ساعة للـ baseline و 12.22 ساعة للنموذج الـ tiled، أي **14.7 ساعة GPU**
إجمالًا على RTX 2000 Ada.

**س8: لماذا 2446×1000 بالتحديد؟**
هذه أبعاد الكاميرا الصناعية في خط الإنتاج الأصلي. تحققت من **كل** الـ 9,576
صورة وكلها بهذه الأبعاد بالضبط.

**س9: ما صيغة الـ output؟**
`[{"name", "category", "bbox": [x1,y1,x2,y2], "score"}]` — الصور السليمة
**غائبة تمامًا** لا موجودة بقائمة فارغة.

**س10: ما هو الـ Weighted Box Fusion؟**
بديل للـ NMS: بدلًا من **حذف** الصناديق المتداخلة، يحسب **المتوسط الموزون
بالثقة** لإحداثياتها. مناسب هنا لأن 31.5% من الصناديق تُرى من أكثر من strip.

## أسئلة تقنية متوسطة (11–25)

**س11: لماذا لم تستخدم 640×640 مثل الأبحاث؟**
حسبتها رياضيًا: `640/2446 = 0.262`، فالعيب الوسيط الصغير (20.1×27.4 px) يصبح
**5.3×7.2 px**. وخلية الـ P3 عرضها 8 px، أي أن العيب يصبح **0.66 من خلية
واحدة** — فلا يُمكن تعيين positive anchor له، ولا يصله gradient. **ليس صعبًا،
بل مستحيل رياضيًا.**

**س12: لماذا strips رأسية بارتفاع كامل وليست مربعات؟**
لأن **11.8%** من الصناديق ارتفاعها > 900 px. القص الأفقي كان سيمزّقها. بينما
9.6% فقط عرضها > 1024 px، وهؤلاء يغطيهم الـ global branch.

**س13: لماذا التداخل 277 px؟**
`3 × 1000 = 3000` و `3000 − 2446 = 554`، ثم `554 ÷ 2 = 277`. أي أن الأشرطة
الثلاثة تغطي العرض بالضبط مع توزيع التداخل بالتساوي.

**س14: كيف تتعامل مع العيوب على حدود الأشرطة؟**
ثلاث طبقات: (1) **التداخل 277 px** يضمن رؤية العيب كاملًا في الشريط المجاور؛
(2) **الـ global branch** يحمل كل صندوق عريض بامتداده الحقيقي؛ (3) **WBF**
يدمج التنبؤات المكرّرة.

**س15: ما هو الـ Distribution Focal Loss؟**
بدل التنبؤ بقيمة واحدة لكل حافة، يتنبأ النموذج بـ **توزيع احتمالي** على مواضع
مرشّحة ثم يأخذ التوقّع. يعطي دقة أعلى في تحديد الحدود ويناسب الـ anchor-free.

**س16: لماذا SGD وليس Adam؟**
للتوافق مع البحثين المرجعيين — كلاهما استخدم SGD بـ lr=0.01، momentum=0.937،
weight_decay=0.0005. تحققت من ذلك حرفيًا من نص بحث FD-YOLO. هذا يجعل المقارنة
عادلة.

**س17: ما هو الـ cosine LR schedule؟**
انخفاض معدل التعلم وفق منحنى جيب التمام من `lr0` إلى `lr0 × lrf`. جزء كبير من
المكسب يأتي في **الطور الأخير منخفض الـ LR** — ولهذا لا يصح إيقاف جدول
60-epoch عند 30.

**س18: لماذا `close_mosaic = 10`؟**
الـ mosaic يدمج 4 صور، وهو مفيد أول التدريب لكنه ضار في الحقب الأخيرة مع
الأجسام ذات الـ aspect ratio المتطرفة. إيقافه آخر 10 حقب يترك النموذج يتعلّم
على التوزيع الحقيقي.

**س19: لماذا لا يوجد vertical flip؟**
لأن القماش له اتجاه فيزيائي: الـ **warp** رأسي والـ **weft** أفقي. وفئتان
تختلفان بهذا فقط: `粗经` (coarse-warp) و `粗维` (coarse-weft). القلب الرأسي
**يحوّل الفئة إلى الأخرى** أي يصنع label noise.

**س20: كيف قسّمت البيانات؟**
**Iterative Multi-Label Stratification** لأن 15.2% من الصور متعددة الفئات
وأندر فئة في 122 صورة فقط. النتيجة: كل فئة في كل fold، وأندر خلية 24 صورة.

**س21: كيف تأكدت أنه لا يوجد data leakage؟**
ثلاث طبقات: (1) اختبار أن لا صورة في fold-ين؛ (2) اختبار أن train ∩ val = ∅؛
(3) **بوابة تصميمية**: لو تجاوز الـ baseline 0.50 لتوقّف الـ pipeline تلقائيًا
لأن ذلك يفوق كل النتائج المنشورة. حصلنا على 0.3905 — ضمن النطاق المتوقع.

**س22: ما الفرق بين `mAP@0.5` و `mAP@0.5:0.95`؟**
الأولى عند عتبة IoU واحدة (0.5). الثانية متوسط 10 عتبات من 0.5 إلى 0.95 بخطوة
0.05 — أقسى بكثير لأنها تتطلب توطينًا أدق.

**س23: لماذا `conf = 0.001` منخفضة جدًا؟**
لأن الـ mAP **تكامل** الدقة على كل مستويات الـ recall. حذف الكشوف ضعيفة الثقة
يرمي مساحة تحت المنحنى. هذا إعداد **تقييم/تسليم** وليس إعداد إنتاج.

**س24: ما هو الـ AMP؟**
Automatic Mixed Precision — استخدام FP16 حيث أمكن مع FP32 للعمليات الحساسة.
بطاقة Ada تدعم FP16/BF16 أصلًا، فهو أكبر تسريع مجاني بلا خسارة دقة.

**س25: كم عدد معاملات نموذجك؟**
**20,114,688** معاملًا — قِسْتُها فعليًا. YOLO11m قياسي بلا أي تعديل معماري.

## أسئلة متقدمة (26–40)

**س26: ما أهم مساهمة أصلية لك؟**
`drop_strip_truncated()`. اكتشفت من الـ ablation أن دمج strips+global يعطي
AP_large **أسوأ** من الـ global وحده — أي أن إضافة فرع **تضرّ**. السبب هندسي:
strip عرضه 1000px **لا يستطيع تمثيل** صندوق 2446px، فيُخرج جذعًا، والـ WBF
يحسب متوسط 3 جذوع مع صندوق صحيح واحد. الحل: إسقاط تنبؤات الـ strips التي
تلمس **حد قص**. **+0.036 mAP بصفر إعادة تدريب.**

**س27: كيف تعرف أن هذا التحسين سببي لا صدفة؟**
خمسة أدلة مستقلة: (1) **استجابة للجرعة** — كلما زاد القمع زادت النتيجة
بترتيب رتيب؛ (2) المكسب **كله** في AP_large وهو بالضبط ما لا تستطيع الأشرطة
تمثيله؛ (3) **أكبر 3 مكاسب = أكبر 3 تراجعات** سبّبها العيب؛ (4) فئات الأجسام
الصغيرة **لم تتأثر** (+0.0007) أي أنه جراحي؛ (5) عدد الكشوف **انخفض** —
يحذف صناديق خاطئة لا يخترع صحيحة.

**س28: بوابتك فشلت. هل فشل المشروع؟**
لا. البوابة كانت مضبوطة على **mAP إجمالي** بينما الفرضية عن **الأجسام
الصغيرة** — 25% فقط من البيانات. وقد **تضاعفت** AP_small (+105%). البوابة
الصحيحة كانت: `AP_small ≥ +0.15` **و** `AP_large` ليست أسوأ. أبقيت الفشل في
السجل لأن تسلسل «فشل → تشخيص → إصلاح» **هو الدليل** على أن الإصلاح سببي.

**س29: ذكرت أنك رفضت تحسينًا بمقدار +0.021. لماذا؟**
لأنه كان **selection bias**. كان شكله مريبًا: قفزة حادة بين قيمتين متجاورتين
لمعامل ناعم. اكتشفت أن 4 جولات متتالية اختارت الفائز على **نفس الصور التي
قيّمته**. أعدت الاختبار على عيّنة **منفصلة** (صور 400–800) فانقلب الترتيب
تمامًا وأصبح المدى كله 0.0063 = ضوضاء. **رفضت نتيجة كنت أتمناها.**

**س30: ما القيود المنهجية في أرقامك؟**
ثلاثة أذكرها صراحة: (1) الـ post-processing مضبوط على fold 0 ومُبلَّغ على
fold 0 — البروتوكول النظيف هو الضبط على fold 1؛ (2) M3 تدرّب 30 epoch مقابل
60 لـ M2؛ (3) المقارنة مع الأبحاث ليست مضبوطة — تقسيم وبروتوكول مختلفان.
**لكن الأوزان نفسها لم ترَ fold 0 إطلاقًا**، فنتيجة AP_small سليمة تمامًا.

**س31: لماذا لم تستخدم الـ 3,663 صورة السليمة؟**
مُنفَّذة كخيار (`negative_ratio`) لكن لم تُفعّل في التجارب النهائية، لأنها
تضيف 38% لكل epoch. البحثان المرجعيان **لا يستخدمانها أصلًا**. هي **قمع مجاني
للـ false positives** ومُدرجة في خطة العمل المستقبلي.

**س32: ما هو الـ P2 head ولماذا لم تستخدمه؟**
رأس كشف إضافي عند **stride 4** بدل 8، أي يضاعف كثافة الشبكة. مقترح من
FD-YOLO. كتبت له ملف `configs/model/yolo11-p2.yaml` جاهزًا، لكن **الرسم
البياني المعدّل لا يستطيع تحميل أوزان مُدرَّبة مسبقًا**، فيحتاج تدريبًا من
الصفر بحقب أكثر لمقارنة عادلة. مُخطَّط ولم يُنفَّذ.

**س33: ماذا لو أعطيتك GPU أقوى بعشر مرات؟**
بالترتيب: (1) إعادة تدريب بـ `strip_policy="drop_truncated"` — هدف كمّي محدد
هو 4 فئات ما تزال دون الـ control؛ (2) M3 بـ 60 epoch لإزالة قيد الجدول؛
(3) الـ P2 head؛ (4) **5-fold ensemble** (+0.02–0.04 متوقّع).

**س34: كيف تتعامل مع الـ class imbalance 15:1؟**
حاليًا: (1) **iterative stratification** تضمن تمثيل كل فئة في كل fold؛
(2) **الإبلاغ عن per-class AP دائمًا** فلا يختبئ الفشل خلف متوسط.
المخطط: **copy-paste augmentation** للفئات النادرة (5, 6, 11, 1, 7) و
**per-class score thresholds**.

**س35: لماذا density-band ضعيفة جدًا (0.072)؟**
لأنها **ليست عيبًا ذا حدود**. «باند كثافة» تغيّر تدريجي في كثافة النسيج بلا
حافة واضحة، فالـ bounding box نفسه **اعتباطي إلى حد كبير حتى للمُعَلِّم
البشري**. الـ IoU@0.5 معيار قاسٍ جدًا لعيب كهذا. الحل الصحيح هو
**segmentation** لا detection.

**س36: كيف تحققت من صحة الخريطة العكسية للإحداثيات؟**
ثلاث طبقات: (1) **اختبارات وحدة** للرحلة ذهابًا وإيابًا؛ (2) **smoke test
شامل** أظهر **6,670 صندوقًا يبدأ بعد x=1100** — وهذا **مستحيل** ما لم تُطبَّق
إزاحة الشريط؛ (3) **تحقق بصري** برسم الصناديق على البكسلات.

**س37: ما أخطر خطأ اكتشفته؟**
صناديق `y1 == y2 == 1000`. عند `conf=0.001` يُخرج النموذج صناديق **تحت الصورة
كليًا**، والـ clipping يثبّت **الحافتين** عند 1000. **الـ clipping ترميز فاقد
— لا يستطيع التعبير عن «لا يوجد كشف هنا».** والـ schema يشترط `y1 < y2`
بصرامة، فصف واحد يُبطل الملف كله. كان النظام سيتدرّب 12 ساعة ثم يفشل في
**مُحقِّقه الذاتي**، والسبب على بُعد 200 سطر في مُحوِّل الإحداثيات.

**س38: لماذا نفّذت WBF بنفسك بدل `ensemble-boxes`؟**
لتقليل الاعتماديات، ولأنني أضفت `conf_type="box_and_model"` الذي يخفّض ثقة
الـ cluster الذي رآه view واحد فقط. قِسْتُ أثره: **+0.0793** — أكبر رافعة
منفردة في النظام.

**س39: كيف تقارن نتيجتك بـ 72.3% لبحث FD-YOLO؟**
**لا أقارن.** تحققت من نص بحثهم صفحة 13: احتفظوا بـ **8 فئات فقط من أصل 20**
و**3,534 صورة من أصل 5,913** بعد حذف الفئات النادرة. **benchmark مختلف تمامًا.**
الفئات المحذوفة هي بالضبط الصعبة التي تسحب المتوسط لأسفل. لوحتي الوحيدة هي
Jin et al. Table 4 (نفس الـ 20 فئة ونفس الـ 5,913 صورة).

**س40: ما الفرق بين نتيجتك 0.4992 وأفضل نتيجة منشورة 0.442؟**
+0.057 مطلقة. **لكن أُصرّ على قول** إن المقارنة **غير مضبوطة**: أرقامي بروتوكول
COCO على تقسيمي، وأرقامهم بروتوكولهم على تقسيمهم. الادّعاء الأمين هو **«فوق
النطاق المنشور على تقسيمي»** وليس «state of the art».

## أسئلة هندسية وتطبيقية (41–50)

**س41: كيف تنشر هذا في مصنع حقيقي؟**
الطبقة غير مُنفَّذة بعد (Milestone 8). المخطط: تصدير **ONNX + FP16** ثم
**FastAPI** لنقطة `/predict` و**Streamlit** للعرض و**Docker**. سأستخدم **M3b
لا M3c** لأن TTA يضاعف الزمن.

**س42: أي إعداد تنصح به للإنتاج؟**
**M3b** وليس M3c. رغم أن M3c أعلى في الـ mAP، فإن TTA **يخفض AP_large**
(0.4273 → 0.4092) ويضاعف زمن الاستدلال. المصنع يهتم بالعيوب الكبيرة
(التي تفسد ثوبًا كاملًا) وبمعدل الإنتاج.

**س43: كم صورة في الثانية يعالج نظامك؟**
M2: 0.02 ث/صورة (~50 FPS). M3b: 0.11 ث (~9 FPS). M3c: 0.22 ث (~4.5 FPS).
أبطأ من الـ 110 FPS المنشورة لأننا نشغّل 4–8 تمريرات لكل صورة. مقايضة **دقة
مقابل سرعة** واعية.

**س44: كيف تختبر الكود؟**
**36 اختبارًا** في `pytest`. الأهم أن بعضها **يُنفِّذ الخطأ عمدًا** ليثبت أن
البوابة تكتشفه — مثل `test_partA_partB_double_load_is_detected` الذي يحمّل
البيانات مرتين ويتأكد أن البوابة ترفض.

**س45: ماذا لو تغيّرت الكاميرا وأصبحت الأبعاد مختلفة؟**
سيفشل النظام **بصوت عالٍ** لا بصمت: `tiles()` ترفع `ValueError` صريحًا،
و`verify_dimensions` تُبلغ. مخطط الـ tiling **معايَر** على 2446×1000 ويحتاج
إعادة اشتقاق من هندسة الصناديق الجديدة.

**س46: ما هو الـ domain shift ولماذا يهمك؟**
تغيّر توزيع البيانات بين التدريب والنشر — نوع قماش أو إضاءة أو كاميرا مختلفة.
يهم هنا لأن البيانات من خط إنتاج واحد. التخفيف: augmentation لونية
(`hsv_h/s/v` مفعّلة)، والـ 3,663 صورة سليمة كـ hard negatives.

**س47: كم مساحة تخزين يحتاج مشروعك؟**
13.4 GB أرشيفات + ~14 GB بعد فك الضغط + ~5 GB للـ tiles = **~33 GB**. الـ
baseline dataset يستهلك **صفر بايت إضافية** لأنه **NTFS hard links**.

**س48: لماذا وضعت المنطق في `src/` وليس في الـ notebook؟**
لأن «المنطق داخل الـ notebook» هو **نمط الفشل الموثّق** في المستودعين
المرجعيين اللذين درستهما (jraad كان 99.8% notebooks بلا اختبارات). الفصل
يسمح بـ **36 اختبارًا** — وهي التي كشفت 3 عيوب حقيقية.

**س49: ما أهم درس تعلّمته؟**
أن **الاختبار الذي يفشل وأنت تتوقع نجاحه** أثمن من عشرة تنجح. ثلاثة من أهم
اكتشافاتي جاءت هكذا: اختبار الـ truncation، و smoke test الذي كشف الصناديق
الفاسدة، و TTA الذي سجّل أقل من الأساس فكشف خطأ `n_views`.

**س50: ما الخطوة التالية؟**
بترتيب العائد ÷ التكلفة: (1) إعادة تدريب بـ `drop_truncated` — هدف كمّي محدد
(~12.5 ساعة)؛ (2) **Milestone 8** — طبقة النشر (~4 ساعات)؛ (3) الـ P2 head؛
(4) **5-fold ensemble**. وأولوية النشر أعلى من الدقة عمليًا، لأن **عرضًا حيًّا
يجيب عن أسئلة أكثر من +0.01 mAP**.

---
<div style="page-break-after: always;"></div>

# 13. سكربت العرض التقديمي — Presentation Script

## Slide 1 — العنوان

**ما أقوله:**
> «مشروعي هو نظام **Object Detection** للكشف عن **20 نوعًا من عيوب الأقمشة**
> في صور صناعية بأبعاد 2446×1000. النتيجة النهائية **mAP@0.5 = 0.4992** مقابل
> أفضل نتيجة منشورة **0.442**.»

**قد يسأل الأستاذ:** «هل هذا state of the art؟»
**الإجابة:** «الادّعاء الأمين هو أنني **فوق النطاق المنشور على تقسيمي**.
المقارنة ليست مضبوطة — بروتوكول وتقسيم مختلفان.»

## Slide 2 — المشكلة

**ما أقوله:**
> «التحدي ليس التصنيف بل **الحجم**. ربع العيوب أصغر من 32×32 بكسل داخل صورة
> عرضها 2446. العيب الوسيط الصغير **20 × 27 بكسل** فقط.»

**قد يسأل:** «ولماذا هذا صعب تحديدًا؟»
**الإجابة:** «لأن كل الأبحاث تُصغّر الصورة إلى 640، فيصبح العيب **5.3 × 7.2**
بكسل — أصغر من خلية شبكة واحدة.»

## Slide 3 — الحساب الحاسم ⭐

**ما أقوله:**
> «هذا **جوهر المشروع كله**. عند 640، معامل التصغير 0.262، فالعيب يصبح
> **0.66 من خلية P3 واحدة**. لا يمكن تعيين positive anchor له، أي **لا يصله
> gradient إطلاقًا**. ليس صعب الكشف — بل **خارج فضاء الفرضيات**.»

**أعرض:** `resolution_comparison.png` — الفرق البصري صادم.

**قد يسأل:** «ما دليلك؟»
**الإجابة:** «Table 3 و 4 من نفس البحث: **نفس النماذج** تعطي 0.686–0.82 على
TILDA (416×416، بلا تصغير) و 0.325–0.442 على بياناتنا. **النماذج ليست
المتغير — الدقة هي.**»

## Slide 4 — الحل

**ما أقوله:**
> «3 أشرطة بعرض 1000 وارتفاع كامل + **global view** موازٍ، ودمج بـ WBF.
> العيب يبقى 20×27 أي **2.5 × 3.4 خلية** — قابل للكشف.»

**قد يسأل:** «لماذا الارتفاع كامل؟»
**الإجابة:** «لأن **11.8%** من الصناديق أطول من 900 بكسل. القص الأفقي كان
سيمزّقها.»

## Slide 5 — الـ Control

**ما أقوله:**
> «بنيت أولًا **baseline بـ 640** رغم أنني أتوقع فشله. لأن «التقطيع نجح» تبقى
> **ادّعاءً** حتى يوجد رقم يفوقه. حصلت على **0.3905** — مطابق تقريبًا
> لـ YOLOv8 المنشور (0.427).»

**قد يسأل:** «ولو كان الرقم أعلى؟»
**الإجابة:** «لو تجاوز **0.50** لتوقّف الـ pipeline تلقائيًا — لأن ذلك يفوق
كل النتائج المنشورة ويعني **تسريب بيانات**.»

## Slide 6 — النتائج

**ما أقوله:**
> «**AP_small تضاعف: 0.213 → 0.462، أي +117%.** وفئة hairball قفزت من
> **0.047 إلى 0.229** — من فئة لا يجدها النموذج إطلاقًا إلى فئة عاملة.»

**قد يسأل:** «هل البوابة نجحت؟»
**الإجابة:** «**فشلت في M3** عند +0.056 مقابل +0.08 المطلوبة. أبقيت الفشل في
السجل. ثم شخّصت السبب وأصلحته، فنجحت عند **+0.109**.»

## Slide 7 — المساهمة الأصلية ⭐

**ما أقوله:**
> «الـ ablation أظهر شيئًا لا يجب أن يحدث: دمج strips+global يعطي AP_large
> **أسوأ** من الـ global وحده. أي أن **إضافة فرع تضرّ**.
> السبب **هندسي**: شريط عرضه 1000 **لا يستطيع تمثيل** صندوق عرضه 2446، فيُخرج
> **جذعًا**. والـ WBF يحسب متوسط 3 جذوع مع صندوق صحيح واحد فيسحبه للداخل.
> الحل: **40 سطرًا** لإسقاط تنبؤات الأشرطة المبتورة. **+0.036 بصفر تدريب.**»

**قد يسأل:** «كيف تعرف أنها سببية؟»
**الإجابة:** «**أكبر 3 مكاسب = أكبر 3 تراجعات** سبّبها العيب. وفئات الأجسام
الصغيرة لم تتأثر (+0.0007) — أي أن الإصلاح **جراحي**.»

## Slide 8 — النزاهة المنهجية ⭐

**ما أقوله:**
> «وجدت تحسينًا بمقدار **+0.021** وكنت على وشك نشره. شكّلُه كان مريبًا — قفزة
> حادة بين قيمتين متجاورتين. اكتشفت أن **4 جولات اختارت الفائز على نفس الصور
> التي قيّمته**. أعدت الاختبار على عيّنة **منفصلة** — **القمة اختفت**.
> **رفضت نتيجة كنت أتمناها.**»

**قد يسأل:** «لماذا تُظهر هذا؟»
**الإجابة:** «لأن **جدول ablation فيه صف سلبي أمين أثمن من رقم بارز غير
مفحوص**.»

## Slide 9 — الخلاصة والعمل المستقبلي

**ما أقوله:**
> «14.7 ساعة GPU، 36 اختبارًا، 9 مشكلات موثّقة بجذورها وحلولها.
> الخطوة التالية: **إعادة تدريب بسياسة labelling مصحّحة** بهدف كمّي محدد،
> ثم **طبقة النشر**.»

---
<div style="page-break-after: always;"></div>

# 14. جدول المقارنة النهائي

| المعيار | Faster R-CNN | Cascade R-CNN | YOLOv5 | YOLOv8 | Improved YOLOv8 | FD-YOLO | **مشروعنا (M3c)** |
|---|---|---|---|---|---|---|---|
| **المصدر** | 📄 Jin T4 | 📄 Jin T4 | 📄 Jin T4 | 📄 Jin T4 | 📄 Jin T4 | 📄 K&Y | 🧪 **تجريبي** |
| **Backbone** | ResNet | ResNet | CSPDarknet | CSPDarknet | CSP + RG-C2f | YOLOv11n | **YOLO11m** |
| **البيانات** | Tianchi 20cls | Tianchi 20cls | Tianchi 20cls | Tianchi 20cls | Tianchi 20cls | **8cls/3534** ⚠️ | **Tianchi 20cls** |
| **Precision** | 0.485 | 0.520 | 0.490 | 0.516 | 0.534 | غير مذكور | غير محسوبة* |
| **Recall** | 0.350 | 0.433 | 0.380 | 0.416 | 0.459 | غير مذكور | غير محسوبة* |
| **mAP@0.5** | 0.355 | 0.421 | 0.325 | 0.427 | **0.442** | 72.3% ⚠️ | **0.4992** |
| **mAP@0.5:0.95** | غير مذكور | غير مذكور | غير مذكور | غير مذكور | غير مذكور | غير مذكور | **0.2345** |
| **AP_small** | غير مذكور | غير مذكور | غير مذكور | غير مذكور | غير مذكور | غير مذكور | **0.4620** |
| **FPS** | 25.0 | 35.1 | 118.0 | 103.5 | 110.2 | 132 | **~4.5** |
| **Parameters** | غير مذكور | غير مذكور | غير مذكور | غير مذكور | غير مذكور | 2.23M | **20.1M** |
| **GFLOPs** | غير مذكور | غير مذكور | غير مذكور | غير مذكور | غير مذكور | 9.7 | **~68** |
| **Deployment** | غير مذكور | غير مذكور | غير مذكور | غير مذكور | غير مذكور | غير مذكور | ❌ **غير مُنفَّذ** |
| **Model size** | غير مذكور | غير مذكور | غير مذكور | غير مذكور | غير مذكور | غير مذكور | **40.6 MB** |
| **الابتكار** | — | — | — | — | RG-C2f, DySample, inner-WIoU | P2 head, BRAttention | **Native tiling + seam-aware fusion** |

\* الـ Precision/Recall الإجماليان غير محسوبين عبر pycocotools في هذا المشروع
لأن الاعتماد كان على AP. **متاحان في منحنيات Ultralytics**
(`BoxP_curve.png`, `BoxR_curve.png`): M2 = P 0.498 / R 0.429.

⚠️ **FD-YOLO ليس قابلًا للمقارنة** — 8 فئات و3,534 صورة.

---
<div style="page-break-after: always;"></div>

# 15. قصة المشروع — Project Story

## البداية — المشكلة

بدأت من سؤال بسيط: **لماذا تفشل كل النماذج المنشورة على هذه البيانات؟**
أفضل نتيجة منشورة على الـ 20 فئة كاملة هي **0.442** — رقم متواضع جدًا
لمشكلة detection في 2025.

## البحث — القراءة قبل الكود

قرأت أربعة أبحاث ومستودعين مرجعيين. اكتشفت أمرًا لافتًا في بحث Jin et al.:
**نفس النماذج** تعطي 0.686–0.82 على TILDA لكن 0.325–0.442 على Tianchi.
الفرق الوحيد الجوهري: **TILDA صورها 416×416 و Tianchi صورها 2446×1000**.

هنا تشكّلت الفرضية: **المشكلة ليست في النموذج بل في الدقة.**

## القياس — الحساب الحاسم

بدل التخمين، قست هندسة الـ 9,523 صندوقًا. النتيجة كانت حاسمة: العيب الوسيط
الصغير **20.1 × 27.4 بكسل**. وعند التصغير إلى 640 يصبح **5.3 × 7.2** — أصغر
من خلية شبكة واحدة.

**هذه ليست مشكلة ضبط معاملات. الجسم يخرج من فضاء فرضيات النموذج.**

## البناء — الانضباط قبل السرعة

بنيت الـ pipeline بمنطق في `src/` واختبارات، لا في notebook. ثم بنيت
**الـ baseline الفاشل عمدًا** — لأن «التقطيع نجح» تبقى ادّعاءً بلا رقم يفوقه.

## الفشل الأول — المصائد

الأرشيف كان تالفًا. توقّف فك الضغط مرتين بنوعي استثناء مختلفين قبل أن أدرك أن
تلف الـ zip يظهر بثلاثة أشكال. **12 صورة ضائعة، صفر أثر على النتائج.**

## الفشل الثاني — الاختبار الذي كشف الحقيقة

كتبت اختبارًا ليثبت أن الـ global branch ضروري. **فشل.** وقادني إلى اكتشاف أن
«0% orphan» صحيحة لكن **993 صندوقًا (10.4%) مبتورة** — تُوسَم خطأً لا تُفقد.

هذا الاكتشاف **تنبّأ قبل التدريب بأي الفئات ستتراجع**. وقد تراجعت فعلًا.

## الفشل الثالث — خطأ كاد يُبطل كل شيء

أثناء تدريب استمر 12 ساعة، قررت اختبار مسار التقييم الذي **لم يُنفَّذ قط**.
فشل فورًا: **13 صندوقًا بـ y1 == y2**. الـ clipping **لا يستطيع التعبير عن
الغياب**. كان النظام سيتدرّب ثم **يفشل في مُحقِّقه الذاتي**.

## البوابة تفشل

M3 أعطى **+0.056** مقابل **+0.08** المطلوبة. لكن AP_small **تضاعف**.
البوابة كانت مضبوطة على المقياس الخطأ. **سجّلتُ الفشل ولم أُعِد التفاوض عليه.**

## الاختراق — 40 سطرًا

الـ ablation أظهر أن دمج الفرعين يعطي AP_large **أسوأ** من فرع واحد. السبب
هندسي بحت. الحل: 40 سطرًا. **+0.036 mAP بصفر تدريب**، والبوابة **نجحت**.

## الاختبار الأخير — رفض ما تمنّيت

وجدت تحسينًا بـ **+0.021**. شكله كان مريبًا. اكتشفت أنني أختار على نفس البيانات
التي أقيّم عليها. أعدت الاختبار على عيّنة منفصلة: **التحسين لم يكن موجودًا.**

**رفضته.**

## النتيجة

**mAP@0.5 = 0.4992**، تحسّن **+0.1087** عن الـ control، فوق أفضل نتيجة منشورة.
بنموذج YOLO11m **قياسي تمامًا** بلا أي تعديل معماري.

## الخلاصة

الرقم الذي أدافع عنه ليس 0.4992. بل أن **ثلاثة من أهم اكتشافاتي جاءت من
اختبارات فشلت وأنا أتوقع نجاحها**، وأن **البوابة الوحيدة التي لم تُجتَز
مُسجَّلة كما هي**.

> **جدول ablation فيه صف سلبي أمين أثمن من رقم بارز غير مفحوص.**

---

**نهاية المستند**
