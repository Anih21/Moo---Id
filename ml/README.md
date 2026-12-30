# MooID Custom Model — Google Colab Training & Deployment

This folder contains everything needed to collect public cattle/buffalo datasets across all **20 MooID breeds**, train a calibrated multi-view classifier on a **free Google Colab GPU**, inspect honest accuracy metrics, and connect the trained model to the MooID backend.

## Files
- [`train_mooid_colab.ipynb`](train_mooid_colab.ipynb) — End-to-end Google Colab notebook (data collection, deduplication, bovine auto-crop, two-stage `timm` transfer learning, temperature scaling, confusion matrix, ONNX export).
- [`inference_server.py`](inference_server.py) — FastAPI + ONNX Runtime inference server (4-view ensemble with 2× test-time augmentation).
- [`requirements.txt`](requirements.txt) — Python dependencies for local inference.

## Step 1: Run on Google Colab
1. Open [Google Colab](https://colab.research.google.com/) and upload `ml/train_mooid_colab.ipynb`.
2. Switch runtime to GPU: **Runtime → Change runtime type → Hardware accelerator: `T4 GPU`**.
3. *(Recommended)* Open the **Secrets** panel (key icon in Colab's left sidebar) and add:
   - `KAGGLE_USERNAME` — your Kaggle username
   - `KAGGLE_KEY` — your Kaggle API key (from Kaggle → Account → Create New Token)
   This lets Cell 3 download [`lukex9442/indian-bovine-breeds`](https://www.kaggle.com/datasets/lukex9442/indian-bovine-breeds) automatically (covers 14/20 breeds). Even without Kaggle, Cell 4 fetches all 20 breeds via the official Wikimedia Commons API.
4. *(Optional)* Put any extra farm photos into Google Drive at `/MyDrive/mooid_extra/<BreedName>/`.
5. Run **Runtime → Run all**.

## Step 2: Check Real Accuracy
Cell 9 prints held-out test metrics on **real, deduplicated, never-seen images** (any starter augmented HF dataset is strictly restricted to the training split):
- Top-1 Accuracy & Top-3 Accuracy
- Macro-F1 & per-breed Precision / Recall / F1
- Expected Calibration Error (ECE) before & after temperature scaling
- Confusion Matrix (`confusion_matrix.png`) & Training Curves (`training_curves.png`)

## Step 3: Deploy Locally with MooID
1. Unzip the downloaded `mooid_bundle.zip` into `ml/model_bundle/` so it contains:
   - `mooid_model.onnx`
   - `labels.json`
   - `calibration.json`
2. Install Python dependencies and start the inference server:
   ```powershell
   pip install -r ml/requirements.txt
   uvicorn ml.inference_server:app --host 127.0.0.1 --port 8000
   ```
3. In `backend/.env`, enable hybrid or local mode:
   ```env
   MODEL_BACKEND=hybrid
   LOCAL_MODEL_URL=http://127.0.0.1:8000
   LOCAL_MIN_CONFIDENCE=55
   ```
4. Start `node backend/server.js` as usual. MooID will query your custom trained ONNX model first and (in `hybrid` mode) fall back to `gemini-2.5-flash` only when calibrated confidence is below `LOCAL_MIN_CONFIDENCE`.
