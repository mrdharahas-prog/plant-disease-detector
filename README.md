# Plant Disease Detection and Remedy Recommendation

B.Tech final-year capstone (KKR & KSR Institute of Technology and Sciences, JNTUK R23).

A FastAPI + ONNX Runtime web application backed by a **38-class PlantVillage MobileNetV2** classifier covering **14 crops** (Apple, Bell pepper, Blueberry, Cherry, Corn/maize, Grape, Orange, Peach, Potato, Raspberry, Soybean, Squash, Strawberry, and Tomato), complete with organic, chemical, and prevention recommendations and optional occlusion sensitivity heatmaps.

## Current Model Metrics
From [classification_report.txt](reports/metrics/classification_report.txt) and [history.csv](reports/metrics/history.csv) (54,284 PlantVillage images: 37,998 train / 8,143 val / 8,143 test):
- **Test accuracy:** 99.62% (`8,143` images)
- **Macro F1:** 0.9950 (weighted F1: 0.9962)
- **Peak validation accuracy:** 99.53% (epoch 14)

See [curves.png](reports/figures/curves.png) and [confusion_matrix.png](reports/figures/confusion_matrix.png).

## Project Structure
```text
├── api/index.py                           # Vercel Python serverless entrypoint
├── backend/knowledge_base/remedies.json   # 38-class organic/chemical/prevention guide
├── configs/config.yaml                    # Central config (seed, paths, image size, splits)
├── data/splits/kaggle_splits.csv          # Split manifest from the Kaggle training run
├── Demo/                                  # 19 sample tomato leaf images (10 classes)
├── models/
│   ├── checkpoints/best_model.pt          # PyTorch checkpoint (git-ignored)
│   └── exported/                          # model.onnx + classes.json (tracked for deploy)
├── public/
│   ├── index.html                         # Offline-ready web UI (served by Vercel CDN & FastAPI)
│   └── demo/                              # 6 quick-test sample leaf images
├── reports/
│   ├── figures/                           # curves.png, confusion_matrix.png
│   └── metrics/                           # classification_report.txt, history.csv
├── scripts/check_env.py                   # Python / CUDA / package verification
├── src/ml/
│   ├── data/                              # validate_dataset, split_dataset, dataset
│   ├── models/mobilenet.py                # MobileNetV2 builder
│   ├── training/train.py                  # Training loop with AMP
│   ├── evaluation/evaluate.py             # Test metrics & confusion matrix
│   └── explain/export_onnx.py             # ONNX export + parity check
├── tests/                                 # Automated API & knowledge-base tests
├── vercel.json                            # Vercel routing & serverless bundle config
└── webapp/
    ├── app.py                             # FastAPI + ONNX Runtime (CPU) server
    └── requirements.txt                   # Lightweight inference-only dependencies
```

## Setup

```powershell
cd D:\Projects\plant-disease-detection
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# 1) CUDA PyTorch (only needed for training) -- https://pytorch.org/get-started/locally/
# 2) Everything else (full ML + dev dependencies)
pip install -r requirements-ml.txt
python scripts/check_env.py
```

For inference only, install `pip install -r requirements.txt`.

## Training the Real-World Multi-Part Model on Kaggle

To detect real-world field photos of **leaves, stems, roots/tubers, fruits**, and reject **soil/background** (`other_or_soil`):

1. Upload [notebooks/train_realworld_multipart_kaggle.ipynb](notebooks/train_realworld_multipart_kaggle.ipynb) to Kaggle (`File → Import Notebook`) and enable a GPU accelerator (**T4** or **P100**).
2. Attach Kaggle datasets (`+ Add Input`):
   - `abdallahalidev/plantvillage-dataset` (`color/` baseline, capped at 600/class)
   - **PlantDoc** (real-world field leaves)
   - **Tomato Fruit Diseases** (blossom-end rot, anthracnose, healthy)
   - **Potato Crop Disease & Health Dataset** (`dry_rot`, `violet_root_rot`, `common_scab`, `gangrene`)
   - **Soil Types / Multiclass Soil Image Dataset** (mapped to `other_or_soil` gate class)
3. Click **Run All** — the notebook trains a multi-head `EfficientNet-B0` (`logits` + `part_logits`) with real-world Albumentations, two-stage fine-tuning, AMP, and sqrt class balancing.
4. Download `multipart_model_bundle.zip`, copy `model.onnx`, `classes.json`, `part_classes.json`, and `model_meta.json` into `models/exported/`, and push to GitHub. `webapp/app.py` **auto-detects** the 2-output ONNX model and switches from the HSV filter to the learned plant-part gate.

## Deploy on Vercel

1. Push this repository to GitHub (`mrdharahas-prog/plant-disease-detector`).
2. In the [Vercel Dashboard](https://vercel.com/new), import the repository.
3. Keep default settings (Vercel reads `vercel.json`, `api/index.py`, `public/`, and root `requirements.txt`).
4. Click **Deploy** — the UI is served from Vercel's CDN and `/health`, `/classes`, `/predict` run on FastAPI + ONNX Runtime.

## Run the Web App

```powershell
python webapp/app.py
```
Open `http://127.0.0.1:8000`.

### Endpoints
- `GET /` — Web UI
- `GET /health` — Model status, class count, supported crops, batching mode
- `GET /classes` — List of all 38 supported classes
- `POST /predict?explain=true` — Upload a leaf image (`file` multipart field) and receive prediction, top-3 guesses, remedy guidance, and optional occlusion heatmap (`explain=false` skips the heatmap for faster responses)

## Dataset & Training Pipeline

1. Place datasets as `data/raw/<source>/<class_name>/<image files>` (PlantVillage **color** variant only).
2. `python -m src.ml.data.validate_dataset`
3. `python -m src.ml.data.split_dataset`
4. `python -m src.ml.data.dataset` (sanity check → `reports/figures/sample_batch.png`)
5. `python -m src.ml.training.train --epochs 15`
6. `python -m src.ml.evaluation.evaluate`
7. `python -m src.ml.explain.export_onnx`

## Tests & Linting

```powershell
python -m pytest tests/ -v
ruff check src webapp tests
```

## Disclaimer
Remedy suggestions are educational guidance for a B.Tech capstone project. Always verify chemical treatments, dosages, and pre-harvest waiting periods with the local product label and a qualified agriculture officer. The model was trained on PlantVillage lab-background images, so accuracy on cluttered field photos may be lower.
