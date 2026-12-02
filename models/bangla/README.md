---
language:
- bn
license: other
license_name: proprietary-restricted
tags:
- ocr
- paddleocr
- pp-ocrv6
- bangla-ocr
- nid-ocr
- document-ai
- onnx
metrics:
- accuracy
- cer
extra_gated_prompt: "This repository contains the fine-tuned PP-OCRv6 Bengali NID model. Access is strictly restricted. Please specify your name, affiliation/organization, and intended research/commercial use case to request access."
extra_gated_fields:
  Full Name: text
  Affiliation / Organization: text
  Intended Use Case: text
---

# Bengali PP-OCRv6 Fine-Tuned (Bangladesh NID & Document OCR)

> **⚠️ Restricted Access (Gated):** Access to the model weights in this repository is strictly restricted and requires manual approval by the author. To request access, please fill out the form above.

This repository hosts the fine-tuned **PP-OCRv6** small recognition model optimized specifically for Bengali document text strips, with special focus on **Bangladesh National ID (NID) cards**, dot-matrix pin printer scripts, and laminate card artifacts.

Paired with the **Kona Lexicon Snapper (103k tokens)**, this model is the **#1 overall benchmark champion**, outperforming Visual-Language models (PaddleOCR-VL), Vision Transformers (PARSeq), and Commercial Cloud APIs (Google Vision OCR).

---

## 📊 Benchmark Results (Real 157 Bangladesh NID Cards)

Evaluated across **471 field strips (Name, Father, Mother)** from 157 real cards:

| Rank | Model Pipeline & Variant | All 157 Cards (471 Strips) | Held-Out Test (84 Strips) | CER (%) | Latency (GPU / CPU) | Model Size |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 🥇 | **Classic PP-OCRv6 Fine-Tuned + Kona Snap** | **446 / 471 (94.69%)** | **78 / 84 (92.86%)** | **1.10%** | **1.02 ms / 11.1 ms** | **12 MB** |
| 🥈 | **PaddleOCR-VL (LoRA) + Kona Snap** | 438 / 471 (92.99%) | 77 / 84 (91.67%) | 3.99% | 1,851 ms / *OOM* | ~4.5 GB |
| 🥉 | **PaddleOCR-VL (LoRA) Raw (No Snap)** | 432 / 471 (91.72%) | 76 / 84 (90.48%) | 4.01% | 1,850 ms / *OOM* | ~4.5 GB |
| 4 | **Deep PARSeq (ViT) + Kona Snap** | 424 / 471 (90.02%) | 73 / 84 (86.90%) | 2.14% | ~4.5 ms / 35.0 ms | 94 MB |
| 5 | **Fine-Tuned Tesseract (`ben_v2mix`) + Kona Snap** | 422 / 471 (89.60%) | 77 / 84 (91.67%) | 5.01% | *Unsupported* / 74.0 ms | 30 MB |
| 6 | **Classic PP-OCRv6 Fine-Tuned Raw (No Snap)** | 417 / 471 (88.54%) | 62 / 84 (73.81%) | 1.61% | 1.00 ms / 11.0 ms | 12 MB |
| 7 | **Google Vision OCR + Kona Snap** | 408 / 471 (86.62%) | 78 / 84 (92.86%) | 8.46% | 1,684 ms (Network) | Cloud API |
| 8 | **Fine-Tuned Tesseract (`ben_v2mix`) Raw** | 403 / 471 (85.56%) | 74 / 84 (88.10%) | 5.08% | *Unsupported* / 74.0 ms | 30 MB |
| 9 | **Deep PARSeq (ViT) Raw (No Snap)** | 401 / 471 (85.14%) | 64 / 84 (76.19%) | 2.29% | ~4.5 ms / 35.0 ms | 94 MB |
| 10 | **Google Vision OCR Commercial API Raw** | 401 / 471 (85.14%) | 75 / 84 (89.29%) | 8.58% | 1,684 ms (Network) | Cloud API |

---

## 🚀 Key Advantages Over Other Models

1. **Ultra-Fast Latency:** **1.02 ms per field strip** on standard GPU (975 TPS) and **11.1 ms on CPU** — over **1,800x faster** than Visual-Language Models (PaddleOCR-VL).
2. **Tiny Footprint:** Only **12 MB** (ONNX), making it embeddable on mobile (Android/iOS), edge devices, and serverless lambdas.
3. **No Language Model Hallucinations:** CTC decoding guarantees frame-by-frame visual alignment without autoregressive hallucination on rare personal names.
4. **Cost Efficiency:** Over **1,000x cheaper** to operate in production compared to GPU LLMs or external cloud APIs.

---

## 📦 Provided Artifacts

* `model.onnx`: Standalone ONNX runtime model (11.6 MB).
* `inference.pdiparams` & `inference.json`: Native Paddle Inference files.
* `best_accuracy.pdparams`: Full training checkpoint (56.3 MB) for further fine-tuning.
* `bengali_chars.txt`: The 175-symbol character dictionary.
* `kona_bn_wordlist.txt` & `.tsv`: 103,349 curated Bangladesh NID vocabulary tokens.
* `kona_spell_corrector.py`: Microsecond SymSpell lexicon snapper.

---

## 💻 Quickstart (ONNX Runtime Python)

```python
import cv2
import numpy as np
import onnxruntime as ort
from kona_spell_corrector import KonaSpellCorrector

# 1. Load Character Dict
with open("bengali_chars.txt", "r", encoding="utf-8") as f:
    chars = [line.strip() for line in f if line.strip()]
chars = ["blank"] + chars

# 2. Load ONNX Session & Corrector
session = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
corrector = KonaSpellCorrector(dict_path="kona_bn_wordlist_decorated.tsv")

# 3. Preprocess Image Strip (height 48, variable width)
img = cv2.imread("sample_crop.png")
h, w, _ = img.shape
target_h = 48
target_w = int(w * (target_h / h))
resized = cv2.resize(img, (target_w, target_h))
norm = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
tensor = np.transpose(norm, (2, 0, 1))[np.newaxis, ...]

# 4. Inference
logits = session.run(None, {session.get_inputs()[0].name: tensor})[0]
preds = np.argmax(logits, axis=-1)[0]

# 5. CTC Greedy Decode
raw_chars = []
prev = 0
for idx in preds:
    if idx != 0 and idx != prev:
        raw_chars.append(chars[idx])
    prev = idx
raw_text = "".join(raw_chars)

# 6. Kona Lexicon Snapping
final_text, snaps = corrector.correct_line(raw_text)
print("Recognized Text:", final_text)
```

---

## 🔒 License & Access Policy

This model is released under a **Proprietary-Restricted** research license. Commercial usage, redistribution, or unauthorized deployment requires explicit written permission from the author.