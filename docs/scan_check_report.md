# Input check before analysis: results

Each analyzer first checks that the upload looks like its own scan type. It uses the
analyzer's own ResNet50 features plus a small logistic-regression head (`scan_check.py`).
If the check fails, no result is produced and the user is told what the image looks like.

- Rules: P(own type) ≥ 0.5 → result; 0.1–0.5 → result with a caution banner; < 0.1 → rejected.
- Training: ~1,650 images. Held-out test: ~980 different images, 7 classes, from public datasets (see `tools/scan_check/README.md`).
- The test was run through the real backend code path (`tools/scan_check/e2e.py`), with the int8 ONNX models used in production.

## Held-out results

| Analyzer | Correct scan: result shown | Correct scan: rejected | Chest X-ray rejected | Other wrong scans rejected |
|---|---|---|---|---|
| Fracture (bone X-ray) | 96.6% (93.6% clean + 3.0% with caution) | 3.4% | 97.5% (2.5% caution) | brain/kidney/fundus/skin 100%, mammogram 98% |
| Brain MRI | 100% | 0% | 100% | bone 98.7%, kidney/fundus/skin 100%, mammogram 99% |
| Kidney CT | 100% | 0% | 99.4% | bone/fundus/mammo/skin 100%, brain 96% |

The demo images on the site (`test-*.png`) all pass on their own analyzer. Every demo image of a different type is rejected: chest, eye, breast and skin images on all three analyzers, and each demo scan on the other two analyzers.

## Known limits (for the report)

- The 3.4% of bone X-rays that are rejected are almost all shoulder/upper-arm films where the chest fills the picture (FracAtlas). The model sees them as chest X-rays.
- The check only knows the 7 image types above. Something very different (for example a grayscale document scan) is not guaranteed to be rejected, although the colour/noise guard still runs first.
- The test sets are public datasets, so the numbers can differ on images from other hospitals or phones.
