# MedAI: model evaluation report (21 Dec 2026)

## Update, 22 Dec 2026: new fracture and kidney models (v5)

The fracture and kidney models were retrained on images from several hospitals and replaced. The brain model did not change. **Sections 1 to 5 describe the models before this change**, so for fracture and kidney use this table.

Scores are balanced accuracy (the average of the per-class hit rates) of the int8 files the site runs, through `tools/evaluation/v5_site_files.py`. "Old" is the previous live model on the same images.

| Model | Image source | Used in v5 training? | n | Old | **New** |
|---|---|---|---|---|---|
| Fracture | FracAtlas | yes, other image groups | 901 | 64.8% | **82.4%** |
| Fracture | GRAZPEDWRI-DX (children, wrist) | yes, other patients | 690 | 68.8% | **90.1%** |
| Fracture | Multi-Region (the old training source) | yes, other image groups | 417 | 99.6% | **98.0%** |
| Fracture | **KAUH (children), never seen** | **no** | 1,211 | 50.9% | **70.6%** |
| Kidney | Yildirim (stone or normal) | yes, held-out part | 364 | 47.9% | **95.0%** |
| Kidney | KiTS19 (tumour or normal) | yes, other patients | 221 | 34.5% | **71.6%** |
| Kidney | Iraq | yes, other image groups | 352 | 44.6% | **97.2%** |
| Kidney | Dhaka (the old training source) | yes, other image groups | 971 | 100% | **94.9%** |

How to read this:
- **The honest number for a new hospital is the KAUH row, about 71%.** The other rows come from hospitals the model has seen, with test patients or image groups kept out of training.
- **No kidney source was left unseen**, so the kidney score at a new hospital is unknown.
- KiTS19: 60.8% of the tumours are found (the old model found none). About 4 in 10 are still missed. The test part has only about 42 patients.
- The old models score higher on their own training source partly because they were trained on it with a per-image split.
- FracAtlas is no longer an unseen source, because part of it is now in training.
- Confidence: the kidney model learned T = 2.02 and production applies it. On KiTS19 the calibration error (ECE) falls from 0.166 to 0.079. Fracture learned T = 0.82, which production raises to 1.
- The kidney file in the repository stores the tested weights as signed numbers (`tools/evaluation/signed_weights.py`), because the original file gave nonsense on Intel CPUs with AMX. The predictions are the same: on an emulated older CPU, 10 of 10 images gave the same class, with scores within 0.02.
- FracAtlas, Multi-Region, Dhaka and Iraq have no patient IDs. They were split by look-alike image groups, so a patient could still be on both sides.

This report answers the question an examiner will ask: **"How do you know your accuracy?"**

Everything below was run on the **exact deployed pipeline**:
- int8 ONNX models
- grayscale preprocessing
- fracture test-time augmentation
- the input check

That is 6,970 images, none of them used in training. Scripts: `tools/evaluation/`. Per-image predictions: `docs/evaluation_predictions.json`. Full numbers: `docs/evaluation_raw_output.md`.

## 1. The short answer for the viva

| Model | Same-source test set | **Completely different dataset (external)** |
|---|---|---|
| Fracture X-ray | **98.8%** accuracy (n=500, 95% CI 97.4–99.4), AUC 0.998 | **64.8%** accuracy on FracAtlas (n=4,024, CI 63.3–66.2), AUC 0.67 |
| Brain MRI | 95.9% (training notebook test split) | Tumour vs no-tumour (n=253): **77.5%**, AUC 0.93. Specificity 100%, sensitivity 63% |
| Kidney CT | 99.9% (training notebook, per-image split) | Stone vs normal on a different CT dataset (n=1,799): **fails**. Every normal kidney was called "Stone" (specificity 0%). |

**What this means.** The models learned their training datasets very well. On images from other hospitals and machines they are much weaker. This is called *domain shift*, and it is the most common failure of medical AI. Showing it openly is a strength in a viva, not a weakness.

## 2. Is 99.9% fake?

It is not fake: on that test split the model really gets 99.9% right. But it is **optimistic**, for three reasons:
1. **Per-image split.** The kidney dataset has many slices from the same patient. They were split randomly, so near-identical slices of one patient can be in both training and test. The model partly "remembers the patient".
2. **One source.** All images come from one hospital and one scanner setting, so the test is easy.
3. **External test.** On a different kidney CT dataset (coronal views, different hospital) the same model fails (section 1).

How to write it in the report:
> "The kidney model reached 99.9% on a per-image test split of the CT-Kidney dataset. Because slices of the same patient can appear in both splits, this figure is likely optimistic. On an external kidney-stone CT dataset the model did not generalise (all normal kidneys predicted as stone). A patient-level split and multi-source training are needed before the figure can be trusted."

Talha's intuition is right: a realistic number for these models on *new* data is somewhere in the 60–85% range. 99.9% is valid only for that one dataset.

## 3. Old vs new: what we fixed and the proof

**Wrong images.** Same 980 held-out images, before vs after the input check (`tools/evaluation/old_vs_new_gate.py`, `docs/scan_check_report.md`):

| Uploaded image → analyzer | Before: result shown | After: result shown |
|---|---|---|
| Chest X-ray → Fracture | 100% (e.g. "Fractured 98%") | 2.5% (with caution), 97.5% rejected |
| Eye photo → Brain | 100% | 0% |
| Mammogram → Kidney | 100% | 0% |
| Brain MRI → Fracture | 100% | 0% |
| Bone X-ray → Kidney | 100% | 0% |
| Correct scan → its own analyzer | 100% | 96.6% (fracture), 100% (brain), 100% (kidney) |

**Other fixes.**
- **Fake PDF reports:** before, possible. After, the PDF always uses the saved result.
- **Emergency message "seene mein shadeed dard hai":** before, "Self care". After, "Emergency" + 1122.
- **Admin login:** before, anyone could forge an admin token. After, a separate signed admin token.

## 4. Detailed results

### Fracture X-ray
- **Internal test** (multi-region fracture dataset test split, 500 images)
  - Sensitivity 98.3% (234/238), specificity 99.2% (260/262), AUC 0.998.
  - Confusion matrix (true Fractured / Not): `[[234, 4], [2, 260]]`.
- **External: FracAtlas** (4,024 images, different hospitals, many shoulder/hip/leg films)
  - Sensitivity 59.7% (428/717), specificity 65.9% (2,179/3,307), balanced accuracy 62.8%, AUC 0.67.
  - Confusion matrix: `[[428, 289], [1128, 2179]]`.
  - The input check rejects 5.6% of these, and accuracy on the rest is 66.8%.

### Brain MRI
- **Sartaj "Testing" folder** (394 images). This is a *related* source: the training set combines Figshare + Sartaj + Br35H.
  - Accuracy 81.7%.
  - Glioma sensitivity is only 39%: 39 were called meningioma and 22 "no tumour". The Sartaj glioma test images are known to have label noise, so part of this is the dataset. Meningioma 100%, no tumour 99%, pituitary 86.5%.
  - Confusion matrix: `[[39, 39, 22, 0], [0, 115, 0, 0], [1, 0, 104, 0], [0, 10, 0, 64]]`.
- **External: "Brain MRI images for brain tumour detection"** (253 images, yes/no).
  - Every healthy brain was called healthy (specificity 100%), but 37% of tumours were missed. AUC 0.93, so the score ranks images well but the cut-off is too strict for tumours from this source.

### Kidney CT
- **External: kidney-stone CT dataset** (Yıldırım et al., 1,799 coronal images).
  - Stones were found 94.8% of the time, but all 1,009 normal kidneys were also called "Stone". AUC 0.71.
  - The model has not learned what a stone looks like in general, only in its training dataset.

## 5. Confidence (calibration)

| | Fracture internal | FracAtlas | Brain (Sartaj) | Kidney external |
|---|---|---|---|---|
| Mean confidence shown (T = 1, deployed) | 92.5% | 78.4% | 92.8% | 90.3% |
| Actual accuracy | 98.8% | 64.8% | 81.7% | 41.6% |
| ECE, T = 1 | 0.063 | 0.136 | 0.113 | 0.487 |
| ECE, learned T | 0.009 | 0.237 | 0.158 | 0.558 |

The learned temperatures (T < 1) look perfect on the training source but make the model **more overconfident on new data**. Decision: **keep `CALIBRATION_MODE=floor` (T = 1)** in production. Do not switch to "learned". The site already shows confidence as "model confidence", not as a probability of being right.

## 6. AI Health Assistant: which LLM is better?

This compares *chat models*. It is separate from the image models above. Groq, Gemini and OpenRouter cannot check X-rays.

- **Test:** `assistant_benchmark.py` has 40 hand-labelled patient messages in English and Roman Urdu: 12 emergencies, 16 see-a-doctor, 12 self-care.
- **What is scored for each model:**
  - urgency accuracy
  - **emergency recall** (the safety number)
  - correct scan suggestion
  - errors
  - speed
- **How to run it:** Admin → "AI models" → Run comparison, once the keys are set.

Live run on 22 Dec 2026 (admin panel, production backend):

| Method | Urgency accuracy | Emergency recall (12 cases) | Scan suggestion | Failed calls | Avg time |
|---|---|---|---|---|---|
| Keyword rules only (no AI) | 50.0% | 41.7% (5/12) | — | 0 | — |
| Groq `openai/gpt-oss-20b` | 42.5%* | 75.0% | 45.0%* | 21/40 (rate limit 429) | 0.2 s |
| Groq `llama-3.3-70b-versatile` | — | — | — | 40/40 (model no longer offered) | — |
| **Gemini `gemini-2.5-flash`** | **85.0%** | **100% (12/12)** | **97.5%** | 0 | 2.0 s |
| Website badge = max(keywords, Gemini) | 85.0% | 100% | — | 0 | — |

\* Groq's free tier rate-limited half of the requests, so its row mostly measures the limit, not the model. The benchmark now waits and retries on rate limits, and skips models the key can't use. Re-run it after the next redeploy for a clean Groq number.

**What the numbers say**
- Gemini never missed an emergency. Its 6 mistakes were all "too careful": a see-a-doctor case called an emergency, for example a deformed wrist or a first seizure. For a screening tool, that is the safer kind of mistake.
- Keyword rules alone are not safe enough. They missed 7 of 12 emergencies.
- Decision: the urgency badge now asks **Gemini first** (`LLM_TRIAGE_PROVIDER`, default `gemini`), with Groq as fallback. The chat reply itself still uses `LLM_PROVIDER` (Groq by default), with Gemini as fallback.

## 7. What would improve the numbers (future work)
1. **Train on more than one source.** Add FracAtlas to fracture training, and use several kidney CT datasets with a patient-level split. This needs the Kaggle retraining notebook (GPU).
2. **Report external validation** as the main number, and the internal number second.
3. Per-model decision thresholds chosen on an external validation set. For example, brain needs a lower "tumour" threshold to miss fewer tumours.
4. Get a radiologist to review a sample of the heatmaps.
