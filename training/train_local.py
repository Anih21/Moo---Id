"""
MooID — Local Indian Cattle & Buffalo Breed Classifier Trainer
Cleans obvious non-cattle outliers using ImageNet MobileNetV2, trains a 26-breed
Indian MobileNetV2 classifier in tf_keras (Keras 2), evaluates validation metrics,
and exports directly to frontend/model/ for in-browser TensorFlow.js inference.

Usage:
  python training/train_local.py
  python training/train_local.py --epochs-head 15 --epochs-ft 5
"""

import argparse
import json
import shutil
import sys
import types
from pathlib import Path

import numpy as np

# Compatibility shims so tensorflowjs 4.22 imports cleanly on Python 3.13 + NumPy 2.x
if not hasattr(np, "object"):
    np.object = object  # type: ignore[attr-defined]
if not hasattr(np, "bool"):
    np.bool = bool  # type: ignore[attr-defined]


class _DummyMod(types.ModuleType):
    def __getattr__(self, name):
        return lambda *a, **k: None


for _m in (
    "tensorflowjs.converters.tf_saved_model_conversion_v2",
    "tensorflowjs.converters.jax_conversion",
    "tensorflow_decision_forests",
    "tensorflow_hub",
    "ydf",
    "jax",
):
    sys.modules.setdefault(_m, _DummyMod(_m))

import tensorflow as tf
import tf_keras
import tensorflowjs as tfjs
from PIL import Image
from sklearn.metrics import classification_report

IMG_SIZE = 224
BAD_IMAGENET_LABELS = {
    "lion", "tiger", "leopard", "cheetah", "jaguar", "cougar", "lynx",
    "web_site", "book_jacket", "menu", "comic_book", "envelope", "scoreboard",
    "screen", "monitor", "television", "laptop", "packet", "carton",
    "jigsaw_puzzle", "crossword_puzzle", "street_sign", "traffic_light",
}
BOVINE_IMAGENET_LABELS = {
    "ox", "water_buffalo", "bison", "oxcart", "ram", "bighorn", "ibex",
    "hartebeest", "impala", "gazelle", "Arabian_camel", "hog",
}


def load_breed_order(study_path: Path) -> list[dict]:
    study = json.loads(study_path.read_text(encoding="utf-8"))
    return study


def clean_non_cattle_outliers(dataset_dir: Path, study: list[dict], quarantine_dir: Path) -> int:
    """Move obvious non-bovine outlier images (e.g. lions, screenshots, signs) to quarantine."""
    print("Running ImageNet outlier check across dataset...")
    classifier = tf_keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=True, weights="imagenet"
    )
    decode = tf_keras.applications.mobilenet_v2.decode_predictions
    quarantine_dir.mkdir(parents=True, exist_ok=True)

    removed = 0
    for rec in study:
        folder = dataset_dir / rec["folder"]
        imgs = sorted(folder.glob("*.jpg"))
        if len(imgs) <= 12:
            continue

        batch_arr = []
        valid_paths = []
        for p in imgs:
            try:
                with Image.open(p) as im:
                    arr = np.asarray(im.convert("RGB").resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32)
                batch_arr.append((arr / 127.5) - 1.0)
                valid_paths.append(p)
            except Exception:
                p.unlink(missing_ok=True)
                removed += 1

        if not batch_arr:
            continue

        preds = classifier.predict(np.stack(batch_arr, axis=0), batch_size=32, verbose=0)
        decoded = decode(preds, top=10)
        kept = len(valid_paths)
        for p, top10 in zip(valid_paths, decoded):
            if kept <= 12:
                break
            top1_label, top1_score = top10[0][1], float(top10[0][2])
            bovine_score = sum(float(score) for _, lbl, score in top10 if lbl in BOVINE_IMAGENET_LABELS)
            if top1_label in BAD_IMAGENET_LABELS and top1_score > 0.25 and bovine_score < 0.05:
                dest = quarantine_dir / rec["folder"]
                dest.mkdir(parents=True, exist_ok=True)
                shutil.move(str(p), str(dest / p.name))
                kept -= 1
                removed += 1
                print(f"  [cleaned] {rec['folder']}/{p.name} (imagenet={top1_label}:{top1_score:.2f})")

    print(f"Outlier cleanup complete. Quarantined/removed {removed} images.")
    return removed


def load_arrays(dataset_dir: Path, study: list[dict], val_fraction: float = 0.2, seed: int = 42):
    """Stratified train/val split so every Indian breed appears in both training and validation."""
    rng = np.random.default_rng(seed)
    x_train, y_train, x_val, y_val = [], [], [], []

    for rec in study:
        idx = int(rec["class_index"])
        folder = dataset_dir / rec["folder"]
        paths = sorted(folder.glob("*.jpg"))
        if not paths:
            raise RuntimeError(f"No images found for breed {rec['breed']} in {folder}")

        perm = rng.permutation(len(paths))
        n_val = max(2, int(round(len(paths) * val_fraction)))
        val_set = set(perm[:n_val].tolist())

        for i, p in enumerate(paths):
            with Image.open(p) as im:
                arr = np.asarray(im.convert("RGB").resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32)
            arr = (arr / 127.5) - 1.0
            if i in val_set:
                x_val.append(arr)
                y_val.append(idx)
            else:
                x_train.append(arr)
                y_train.append(idx)

    return (
        np.stack(x_train, axis=0),
        np.array(y_train, dtype=np.int32),
        np.stack(x_val, axis=0),
        np.array(y_val, dtype=np.int32),
    )


def augment_batch(images: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Fast numpy augmentation (horizontal flip, random crop/zoom, brightness/contrast jitter)."""
    out = images.copy()
    n = out.shape[0]
    for i in range(n):
        if rng.random() < 0.5:
            out[i] = out[i, :, ::-1, :]
        if rng.random() < 0.7:
            # Random zoom/crop between 82% and 100%
            scale = rng.uniform(0.82, 1.0)
            crop = int(IMG_SIZE * scale)
            top = int(rng.integers(0, IMG_SIZE - crop + 1))
            left = int(rng.integers(0, IMG_SIZE - crop + 1))
            patch = out[i, top : top + crop, left : left + crop, :]
            out[i] = tf.image.resize(patch, (IMG_SIZE, IMG_SIZE)).numpy()
        # Mild brightness & contrast jitter in [-1, 1] space
        alpha = rng.uniform(0.88, 1.12)
        beta = rng.uniform(-0.10, 0.10)
        out[i] = np.clip(out[i] * alpha + beta, -1.0, 1.0)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MooID Indian breed classifier locally.")
    parser.add_argument("--data-dir", type=str, default="training", help="Training root folder")
    parser.add_argument("--export-dir", type=str, default="frontend/model", help="TFJS export directory")
    parser.add_argument("--epochs-head", type=int, default=18, help="Epochs for frozen-backbone head")
    parser.add_argument("--epochs-ft", type=int, default=6, help="Epochs for top-layer fine-tuning")
    parser.add_argument("--skip-clean", action="store_true", help="Skip ImageNet outlier cleaning")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    dataset_dir = data_dir / "dataset"
    study = load_breed_order(data_dir / "breed_study.json")
    breed_names = [r["breed"] for r in study]
    num_classes = len(breed_names)
    print(f"Loaded {num_classes} Indian breeds from {data_dir / 'breed_study.json'}")

    if not args.skip_clean:
        clean_non_cattle_outliers(dataset_dir, study, data_dir / "quarantine")

    x_train, y_train, x_val, y_val = load_arrays(dataset_dir, study, val_fraction=0.2, seed=42)
    print(f"Dataset split -> Train: {len(x_train)} images, Val: {len(x_val)} images across {num_classes} breeds")

    # Build clean tf_keras (Keras 2) MobileNetV2 model for native TF.js export
    base_model = tf_keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights="imagenet"
    )
    base_model.trainable = False

    inputs = tf_keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base_model(inputs, training=False)
    x = tf_keras.layers.GlobalAveragePooling2D()(x)
    x = tf_keras.layers.Dropout(0.45)(x)
    outputs = tf_keras.layers.Dense(
        num_classes,
        activation="softmax",
        kernel_regularizer=tf_keras.regularizers.l2(1e-4),
    )(x)
    model = tf_keras.Model(inputs, outputs)

    # Stage 1: Fast augmented feature extraction + classification head training
    print("\nStage 1: Extracting augmented MobileNetV2 features & training classifier head...")
    rng = np.random.default_rng(42)
    feat_extractor = tf_keras.Model(inputs, model.layers[-3].output)  # GlobalAveragePooling2D output
    feat_train_list = [feat_extractor.predict(x_train, batch_size=32, verbose=0)]
    y_feat_list = [y_train]
    for aug_idx in range(4):
        aug_x = augment_batch(x_train, rng)
        feat_train_list.append(feat_extractor.predict(aug_x, batch_size=32, verbose=0))
        y_feat_list.append(y_train)
        print(f"  Augmented pass {aug_idx + 1}/4 extracted")

    f_train = np.concatenate(feat_train_list, axis=0)
    fy_train = np.concatenate(y_feat_list, axis=0)
    f_val = feat_extractor.predict(x_val, batch_size=32, verbose=0)

    head_in = tf_keras.Input(shape=(f_train.shape[1],))
    hx = tf_keras.layers.Dropout(0.45)(head_in)
    head_out = tf_keras.layers.Dense(
        num_classes,
        activation="softmax",
        kernel_regularizer=tf_keras.regularizers.l2(1e-4),
    )(hx)
    head_model = tf_keras.Model(head_in, head_out)
    head_model.compile(
        optimizer=tf_keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    head_model.fit(
        f_train,
        fy_train,
        validation_data=(f_val, y_val),
        batch_size=64,
        epochs=args.epochs_head,
        callbacks=[tf_keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)],
        verbose=2,
    )
    # Copy trained head weights into full model
    model.layers[-1].set_weights(head_model.layers[-1].get_weights())

    val_loss_1, val_acc_1 = head_model.evaluate(f_val, y_val, batch_size=64, verbose=0)
    print(f"Stage 1 Validation Accuracy: {val_acc_1 * 100:.2f}%")

    # Stage 2: Fine-tune top 35 layers of MobileNetV2 end-to-end
    if args.epochs_ft > 0:
        print(f"\nStage 2: Fine-tuning top layers of MobileNetV2 ({args.epochs_ft} epochs)...")
        base_model.trainable = True
        for layer in base_model.layers[:-35]:
            layer.trainable = False
        # Keep BatchNorm layers in inference mode for stability on small batches
        for layer in base_model.layers:
            if isinstance(layer, tf_keras.layers.BatchNormalization):
                layer.trainable = False

        model.compile(
            optimizer=tf_keras.optimizers.Adam(2e-5),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        best_weights = model.get_weights()
        best_acc = val_acc_1
        for epoch in range(1, args.epochs_ft + 1):
            aug_epoch_x = augment_batch(x_train, rng)
            perm = rng.permutation(len(aug_epoch_x))
            model.fit(
                aug_epoch_x[perm],
                y_train[perm],
                validation_data=(x_val, y_val),
                batch_size=32,
                epochs=1,
                verbose=2,
            )
            _, cur_acc = model.evaluate(x_val, y_val, batch_size=32, verbose=0)
            if cur_acc >= best_acc:
                best_acc = cur_acc
                best_weights = model.get_weights()
            print(f"  Epoch {epoch}/{args.epochs_ft} val_acc={cur_acc * 100:.2f}% (best={best_acc * 100:.2f}%)")

        model.set_weights(best_weights)

    val_loss, val_acc = model.evaluate(x_val, y_val, batch_size=32, verbose=0)
    print(f"\nFinal Validation Accuracy: {val_acc * 100:.2f}%")

    preds = model.predict(x_val, batch_size=32, verbose=0)
    y_pred = np.argmax(preds, axis=1)
    print("\nClassification Report:")
    print(classification_report(y_val, y_pred, labels=list(range(num_classes)), target_names=breed_names, zero_division=0))

    # Save Keras backup and export TensorFlow.js model
    h5_path = data_dir / "mooid_indian_breeds.h5"
    model.save(h5_path)
    print(f"Saved Keras backup to {h5_path}")

    export_dir = Path(args.export_dir)
    if export_dir.exists():
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    tfjs.converters.save_keras_model(model, str(export_dir))

    # Strip training-only regularizers (e.g., Keras 2.22 'L2') so @tensorflow/tfjs loadLayersModel loads cleanly
    mj_path = export_dir / "model.json"
    mj = json.loads(mj_path.read_text(encoding="utf-8"))

    def _strip_reg(obj):
        if isinstance(obj, dict):
            for k in ("kernel_regularizer", "bias_regularizer", "activity_regularizer"):
                if k in obj:
                    obj[k] = None
            for v in obj.values():
                _strip_reg(v)
        elif isinstance(obj, list):
            for item in obj:
                _strip_reg(item)

    _strip_reg(mj.get("modelTopology", {}))
    mj_path.write_text(json.dumps(mj), encoding="utf-8")
    metadata = {
        "inputSize": IMG_SIZE,
        "breeds": breed_names,
        "valAccuracy": round(float(val_acc) * 100, 2),
        "trainImages": int(len(x_train)),
        "valImages": int(len(x_val)),
    }
    (export_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Exported TensorFlow.js model to {export_dir}: {[p.name for p in export_dir.iterdir()]}")


if __name__ == "__main__":
    main()
