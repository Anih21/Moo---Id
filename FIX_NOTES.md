# MooID v2 — Findings & Fix Notes (Camera, Clarity & Khillari vs Kankrej)

## 1. Camera / Upload Source Chooser (`frontend/index.html`, `frontend/styles.css`)
- **Problem:** Clicking an upload box bypassed choice because `<input type="file" capture="environment">` sat transparently over the whole card at `z-index: 2`, opening the folder picker on desktop or forcing camera directly on mobile.
- **Fix:** Hidden file input (`display: none`, no `capture` attribute) + **Source Chooser Modal** (`Upload Image from Device` vs `Capture Live with Camera`) + **Live Camera Modal** (`getUserMedia`, front/back camera switch, capture, retake, use photo, permission/HTTPS fallback, clean track teardown).

## 2. Removed Size/Resolution Limits — Added Real Clarity Checks
- **Problem:** Rejected photos > 10 MB, < 800×600 px, or outside JPG/PNG/WEBP.
- **Fix:** Accepts **any file size** and **any resolution** in any browser-decodable image format. Large originals are normalized internally up to `1600px` max side on a canvas (never rejected). Validation checks **actual visual clarity** instead:
  - Exposure / lighting (too dark / washed out)
  - Contrast (obstructed / flat frame)
  - Focus sharpness (scale-independent Variance of Laplacian)
  - Bovine visibility via COCO-SSD (`score > 0.45`, safe offline fallback)

## 3. Root Cause of Khillari → Kankrej Misclassification
Auditing `frontend/model/metadata.json` and `training/breed_study.json` on `origin/main` revealed why this happened:
- **Overall validation accuracy was only `47.65%`** (`672` train / `170` val images across 26 Indian breeds).
- **`Khillari` had only `24` images** (~19 train) vs **`Kankrej` with `35`** (~28 train) — biasing the classifier toward Kankrej on grey horned draught bulls.
- **No cross-breed negative-keyword filtering** during web scraping, allowing mislabeled photos from look-alike breeds to poison rare classes.
- **Small `224×224` `MobileNetV2` input** blurs the fine horn/ear/forehead differences between Khillari and Kankrej.
- **No class weights, no TTA, no temperature scaling, no top-3 candidates, no uncertainty warning.**

### Key ICAR-NBAGR Differentiators (Khillari vs Kankrej)
| Trait | Khillari | Kankrej |
|---|---|---|
| Horns | Long, pointed, **bow-shaped**, close at root, curving back then sharply up | Massive, thick, **lyre-shaped**, skin extending onto base |
| Ears | **Small, sharp, pointed**, held sideways | **Large, broad, pendulous (drooping)** |
| Forehead | **Long & narrow** with sharp central groove | **Broad & slightly dished** |
| Body | Compact, lean, tight-skinned draught frame | Massive, heavy, deep-chested dual-purpose frame |

### How to Retrain v2 & Replace the Live Model
1. Open `training/MooID_Train_Colab.ipynb` on [Google Colab](https://colab.research.google.com/) with a **T4 GPU**.
2. Add `KAGGLE_USERNAME` and `KAGGLE_KEY` in **Colab Secrets** (pulls `lukex9442/indian-bovine-breeds` covering 20+ of the 26 breeds including Khillari & Kankrej).
3. Run all cells — Cell 8 prints the upgraded **2× TTA Top-1/Top-3 Accuracy, Macro-F1, Temperature `T`, Confusion Matrix, and explicit `Khillari → Kankrej` error count**.
4. Unzip `mooid_tfjs_v2_model.zip` directly into `frontend/model/` (replacing `model.json`, shards, and `metadata.json`).
