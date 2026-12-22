# scan_check training

Rebuilds `scan_check.npz`, the "is this the right kind of scan?" check (see `scan_check.py`).

**Fracture and kidney** in the current file were fitted on Kaggle by `tools/evaluation/v5_site_files.py`: the same images and recipe as below, plus up to 150 v5 validation images per hospital as extra correct scans, and `C` chosen by cross-validation on training images. The steps below rebuilt **brain**, and would overwrite the other two with a fit that rejects most KiTS19 kidney scans.

1. Clone the public source repos below with `git clone --filter=blob:none --no-checkout`, then sparse-checkout the files listed in `selected_images.json` into `~/gatedata/<owner>_<repo>/`.
2. `python extract.py fracture|brain|kidney`: pooled last-conv features from the deployed int8 ONNX models.
3. `python train.py`: a 7-class logistic regression per analyzer, printed with held-out results.
4. `python e2e.py`: runs the real backend code path (`gate.run_gate` + `scan_check.check`) on the held-out images.

| class | source (GitHub) |
|---|---|
| bone X-ray | prateek-kalwar-95/Bone-Fracture-Multi-Region-X-ray (train + test); marvY-O/FracAtlas (test only, unseen source) |
| brain MRI | SartajBhuvaji/Brain-Tumor-Classification-DataSet (Training → train, Testing → test) |
| kidney CT | aaronzeinali/kidneyCT |
| chest X-ray | ieee8023/covid-chestxray-dataset |
| eye fundus | lgiancaUTH/HEI-MED |
| mammogram | mathewjose47/mias-dataset |
| skin photo | Tirth27/Skin-Cancer-Classification-using-Deep-Learning |
