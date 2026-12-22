# Input check before analysis: results

Each analyzer first checks that the upload looks like its own scan type. It uses the
analyzer's own ResNet50 features plus a small logistic-regression head (`scan_check.py`).
If the check fails, no result is produced and the user is told what the image looks like.

- Rules: P(own type) ≥ 0.5 → result. Between the reject line and 0.5 → result with a caution banner. Below the reject line → rejected. The reject line is 0.1 for fracture and 0.3 for brain/kidney.
- Training: ~1,650 images. Held-out test: ~980 different images, 7 classes, from public datasets (see `tools/scan_check/README.md`).
- Fracture and kidney were refitted for the v5 models (22 Dec 2026) with 450 and 550 extra correct scans from the hospitals in v5 training. Source: `tools/evaluation/v5_site_files.py`, with the int8 models and the backend's preprocessing. The colour/noise guard that runs first is not part of these numbers.
- Brain is unchanged. It was tested through the real backend code path (`tools/scan_check/e2e.py`).

## Held-out results

| Analyzer | Correct scan: result shown | Correct scan: rejected | Chest X-ray rejected | Other wrong scans rejected |
|---|---|---|---|---|
| Fracture (bone X-ray) | 99.7% (99.0% clean + 0.7% with caution) | 0.3% | 99.4% (0.6% caution) | 100% |
| Brain MRI | 100% | 0% | 100% | bone 98.7%, kidney/fundus/skin 100%, mammogram 99% |
| Kidney CT | 100% | 0% | 98.1% (1.9% pass) | bone 99.7%, brain 98%, fundus/mammogram/skin 100% |

## Correct scans, hospital by hospital

The test images of the v5 models, all of the correct type. The last column shows the same check fitted without that hospital, which is the best guess for a new one.

| Analyzer | Source | n | Rejected | Rejected if this hospital was not used for the check |
|---|---|---|---|---|
| Fracture | FracAtlas | 901 | 0.1% | 0.9% (and 19.3% with caution) |
| Fracture | GRAZPEDWRI-DX | 690 | 0% | 0% |
| Fracture | Multi-Region | 417 | 0.2% | 0.2% |
| Fracture | KAUH (never used in training) | 1,211 | 0.1% | 0.1% |
| Kidney | Dhaka | 971 | 1.9% | 4.5% |
| Kidney | Iraq | 352 | 0% | 1.1% |
| Kidney | Yildirim | 364 | 0% | 0.3% |
| Kidney | KiTS19 | 221 | 0% | **96.8%** |

The demo images on the site (`test-*.png`) all pass on their own analyzer. The chest, eye and skin demo images are rejected on all three analyzers, and so is each demo scan on the other two. The breast demo image is rejected on brain and kidney, but on fracture it gets a result with the caution banner (it scores 0.42).

The brain row was measured with a 0.1 reject line. Brain now uses 0.3. Its correct scans all scored at least 0.5, so the stricter line rejects at least as many wrong scans and no correct scans in this test. Fracture and kidney were measured with the lines in use.

## Known limits (for the report)

- **A kidney CT from a hospital with a very different scan style can be rejected even though it is correct.** Without KiTS19 images in the fit, 97% of the KiTS19 scans were rejected.
- 3 of 160 chest X-rays pass the kidney check.
- The check only knows the 7 image types above. Something very different (for example a grayscale document scan) is not guaranteed to be rejected, although the colour/noise guard still runs first.
- The test sets are public datasets, so the numbers can differ on images from other hospitals or phones.
