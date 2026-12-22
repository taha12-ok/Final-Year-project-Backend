---
title: MedAI Screening Backend
emoji: 🏥
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8000
pinned: false
---

# MedAI Screening Backend (FastAPI)

AI medical screening API — fracture (X-ray), brain tumor (MRI), kidney disease (CT).
Screening aid for a university Final Year Project — **not** a medical device and **not** a diagnosis.

Frontend: https://github.com/taha12-ok/Final-Year-project-Frontend
Live site: https://final-year-project-medai.vercel.app

## Architecture

- **Hosting:** Back4App Containers (Docker, `Dockerfile.free`, 256 MB RAM)
- **Models:** 3 × ResNet50 trained in PyTorch on Kaggle, exported to ONNX and int8-quantized; served with `onnxruntime` on CPU (`onnx_engine.py`). The PyTorch path in `main.py` is only a dev fallback (`ENGINE=torch`, needs `requirements.txt`); `fracture_model.pth` and `kidney_model.pth` still hold the weights from before v5, so its results differ from the live ones.
- **Database:** Neon Postgres via SQLAlchemy (`database.py`)
- **Assistant:** Groq API (server-side key) with keyword-based emergency triage that does not depend on the LLM
- **Maps:** OpenStreetMap Overpass / Nominatim / OSRM

## What the pipeline does

1. Upload validation (≤ 10 MB, must decode as an image)
2. Modality gate: colour/noise rules + a small CNN (`scan_type_classifier.py`); wrong-modality uploads get a **warning**, obvious non-scans are rejected
3. Preprocessing identical to training: grayscale → 3 channels → 384 × 384 (fracture) or 224 × 224 (brain, kidney) → ImageNet normalisation
4. ResNet50 ONNX inference (fracture uses 3-view TTA)
5. Confidence: softmax; below 60% the result is flagged "inconclusive". **Temperature:** production uses T = max(1, learned). Kidney has T = 2.02; fracture and brain learned T < 1, so theirs is the raw softmax — see `calibration.py` (`CALIBRATION_MODE`)
6. CAM heatmap (Class Activation Mapping — equivalent to Grad-CAM for ResNet, coarse: 12×12 for fracture, 7×7 for brain and kidney)
7. PDF report built from the **saved** analysis (the client cannot change the finding)

## Privacy — what is stored

The backend stores: account (name, email, age, gender, bcrypt password hash); per analysis a 256 px thumbnail, the heatmap, result/confidence and patient name/age/gender; assistant chats and remembered facts; medicines and reminder logs; an activity log. Assistant messages are sent to Groq. Users can delete single scans (`DELETE /profile/analyses/{id}`), all scans (`DELETE /profile/analyses`), memories, chats, and their whole account (`POST /auth/delete-account`).

## Configuration

All secrets come from environment variables — see `.env.example`. The app **refuses to start** without a strong `JWT_SECRET`, and the admin panel stays disabled unless `ADMIN_USERNAME` / `ADMIN_PASSWORD` are set.

## Tests

```bash
pip install -r requirements-free.txt -r requirements-dev.txt
pytest
```

## Known limitations

- Failed-login counters and the rate limiter live in memory (reset on restart, single worker only)
- Accuracy depends on the hospital the scan comes from, see `docs/MODEL_EVALUATION_REPORT.md`. On a hospital it never saw in training, the fracture model reaches about 71% balanced accuracy (KAUH)
- The kidney model has no test on a hospital it never saw: all four sources were also used in training (with other patients or image groups)
- No clinical validation
