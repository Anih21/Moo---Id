"""
MooID Local Inference Server (FastAPI + ONNX Runtime)

Loads the exported Colab bundle from ./model_bundle/:
  - mooid_model.onnx
  - labels.json
  - calibration.json

Run:
  pip install -r ml/requirements.txt
  uvicorn ml.inference_server:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
from pathlib import Path
from typing import List

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

BUNDLE_DIR = Path(os.environ.get("MOOID_MODEL_DIR", Path(__file__).parent / "model_bundle"))
ONNX_PATH = BUNDLE_DIR / "mooid_model.onnx"
LABELS_PATH = BUNDLE_DIR / "labels.json"
CALIB_PATH = BUNDLE_DIR / "calibration.json"

VIEW_LABELS = ["Front View", "Back View", "Left Side", "Right Side"]
DATA_URL_RE = re.compile(r"^data:image/[\w+.-]+;base64,(.+)$")

app = FastAPI(title="MooID Custom Model Inference Server", version="1.0.0")

state = {
    "session": None,
    "labels": None,
    "calibration": None,
    "ready": False,
    "error": None,
}


def load_bundle() -> None:
    try:
        if not ONNX_PATH.exists() or not LABELS_PATH.exists():
            state["ready"] = False
            state["error"] = (
                f"Model bundle not found in {BUNDLE_DIR}. "
                "Run ml/train_mooid_colab.ipynb on Google Colab and unzip mooid_bundle.zip there."
            )
            return

        labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
        calibration = (
            json.loads(CALIB_PATH.read_text(encoding="utf-8"))
            if CALIB_PATH.exists()
            else {"temperature": 1.0}
        )
        session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
        state["session"] = session
        state["labels"] = labels
        state["calibration"] = calibration
        state["ready"] = True
        state["error"] = None
    except Exception as exc:  # pragma: no cover
        state["ready"] = False
        state["error"] = str(exc)


@app.on_event("startup")
def _startup() -> None:
    load_bundle()


def decode_data_url(data_url: str) -> Image.Image:
    match = DATA_URL_RE.match(data_url.strip())
    b64 = match.group(1) if match else data_url.strip()
    raw = base64.b64decode(b64)
    img = Image.open(io.BytesIO(raw))
    return ImageOps.exif_transpose(img).convert("RGB")


def preprocess(img: Image.Image, img_size: int, mean: List[float], std: List[float]) -> np.ndarray:
    # Resize shortest side slightly larger then center-crop (matches validation transforms)
    resize_target = int(img_size * 1.12)
    w, h = img.size
    if w < h:
        new_w, new_h = resize_target, int(round(h * resize_target / w))
    else:
        new_w, new_h = int(round(w * resize_target / h)), resize_target
    img = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
    left = (new_w - img_size) // 2
    top = (new_h - img_size) // 2
    img = img.crop((left, top, left + img_size, top + img_size))

    arr = np.asarray(img, dtype=np.float32) / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean_arr) / std_arr
    return np.transpose(arr, (2, 0, 1))


def softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = logits / max(temperature, 1e-3)
    scaled = scaled - np.max(scaled, axis=-1, keepdims=True)
    exps = np.exp(scaled)
    return exps / np.sum(exps, axis=-1, keepdims=True)


class PredictRequest(BaseModel):
    images: List[str] = Field(..., min_length=1, max_length=4)


@app.get("/health")
def health():
    return {
        "status": "ok" if state["ready"] else "not_ready",
        "ready": state["ready"],
        "bundleDir": str(BUNDLE_DIR),
        "modelName": state["labels"]["model_name"] if state["labels"] else None,
        "breedsSupported": state["labels"]["num_classes"] if state["labels"] else 0,
        "calibration": state["calibration"],
        "error": state["error"],
    }


@app.post("/predict")
def predict(req: PredictRequest):
    if not state["ready"]:
        raise HTTPException(status_code=503, detail=state["error"] or "Model not loaded.")

    labels = state["labels"]
    calib = state["calibration"]
    session = state["session"]

    img_size = int(labels["img_size"])
    mean = labels["mean"]
    std = labels["std"]
    breeds = labels["breeds"]
    temperature = float(calib.get("temperature", 1.0))

    # Build batch with 2x TTA (original + horizontal flip) for each supplied view
    tensors = []
    for raw_img in req.images:
        try:
            pil_img = decode_data_url(raw_img)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image payload: {exc}")
        x = preprocess(pil_img, img_size, mean, std)
        tensors.append(x)
        tensors.append(x[:, :, ::-1].copy())

    batch = np.stack(tensors, axis=0).astype(np.float32)
    input_name = session.get_inputs()[0].name
    logits = session.run(None, {input_name: batch})[0]
    probs_all = softmax(logits, temperature)

    # Average original + flip per view, then average across views
    per_view_probs = probs_all.reshape(len(req.images), 2, len(breeds)).mean(axis=1)
    avg_probs = per_view_probs.mean(axis=0)

    top_idx = np.argsort(avg_probs)[::-1]
    best_i = int(top_idx[0])
    best_breed = breeds[best_i]
    best_conf = round(float(avg_probs[best_i]) * 100.0, 1)

    top3 = [
        {"breedName": breeds[int(i)], "confidence": round(float(avg_probs[int(i)]) * 100.0, 1)}
        for i in top_idx[:3]
    ]

    per_view = []
    for v_i in range(len(req.images)):
        vp = per_view_probs[v_i]
        vi_best = int(np.argmax(vp))
        view_name = VIEW_LABELS[v_i] if v_i < len(VIEW_LABELS) else f"View {v_i + 1}"
        per_view.append(
            {
                "view": view_name,
                "breedName": breeds[vi_best],
                "confidence": round(float(vp[vi_best]) * 100.0, 1),
            }
        )

    agree = sum(1 for pv in per_view if pv["breedName"] == best_breed)
    reasoning = (
        f"Custom trained model ({labels['model_name']}) consensus: "
        f"{agree}/{len(per_view)} views predicted {best_breed} "
        f"(calibrated probability {best_conf:.1f}%, temperature T={temperature:.2f})."
    )

    return {
        "breedName": best_breed,
        "confidence": int(round(best_conf)),
        "confidenceFloat": best_conf,
        "top3": top3,
        "perView": per_view,
        "reasoning": reasoning,
        "model": f"custom-onnx:{labels['model_name']}",
        "calibrated": True,
    }
