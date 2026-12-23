# CrossVQA Interactive Demo (`DEMO/`)

Interactive web application and FastAPI inference service for **CrossVQA: Cross-Domain Knowledge Transfer from Document Images (`DocVQA`) to Natural Scene Images (`TextVQA`)**, built on `HuggingFaceTB/SmolVLM-500M-Base` and **19 registered configurations** (standard PEFT LoRA adapters + Dual-LoRA routed adapters) hosted on Hugging Face Hub (`gamusa/crossvqa-checkpoints`, namespaces `ebs64_v2` and `ebs64_v2_b3_2ep`).

> **Locked-In Thesis Scope:** `Z0`, `B1–B6` (`B6`, `B6_soft`), `B3_2ep` (2-epoch Joint), `M1` (`M1`, `M1_hard`), and Few-Shot `B1`/`B4` (`1%–25%`) are **locked in and executable live**. `M2`, `M3`, `Given-OCR`, and `InfoNCE` remain **Future Work (unverified prototypes in `TRAIN/src`)**.

See [ARCHITECTURE.md](ARCHITECTURE.md) for system diagrams, single-backbone PEFT hot-swapping, and full REST contracts.

---

## 1. Available Models (`models_registry.yaml`)

| Model Key | Description | Held-Out `NEW_test` (Doc ANLS / Text Acc / HM) |
| :--- | :--- | :---: |
| **`Z0`** | Frozen Zero-Shot (`SmolVLM-500M-Base`, adapters disabled) | `0.84%` / `24.08%` / `1.62%` |
| **`B1`** | Target-Only LoRA (`100%` TextVQA, 2 ep) | `43.09%` / `54.68%` / `48.20%` |
| **`B2`** | Source-Only LoRA (`100%` DocVQA, 2 ep) | `67.69%` / `39.77%` / `50.10%` |
| **`B3`** | Joint Multi-Domain LoRA (`50/50` Interleaved, 1 ep / `1,105` steps) | `63.25%` / `52.84%` / `57.58%` |
| **`B3_2ep`** | Joint Multi-Domain LoRA (`ebs64_v2_b3_2ep`, 2 ep / `2,212` steps, Upper Bound) | `71.73%` / `59.18%` / `64.85%` |
| **`B4`** | Sequential Transfer (`Doc -> Text`, 2+2 ep, best continual TextVQA) | `56.04%` / `58.96%` / `57.46%` |
| **`B5`** | Reverse Sequential (`Text -> Doc`, 2+2 ep, best sequential DocVQA) | `71.36%` / `48.14%` / `57.49%` |
| **`B6`** | Independent Dual-LoRA (`B2`+`B1`) + Hard Router (`argmax`, 200 mb / 50 opt) | `63.55%` / `52.90%` / `57.74%` |
| **`B6_soft`** | Independent Dual-LoRA (`B2`+`B1`) + Soft Router Control (`Softmax`) | `63.69%` / `52.86%` / `57.77%` |
| **`M1`** | Proposed Dual-LoRA + Soft Router (`B2` warm-start + `1:4` Anchor, best Continual HM) | `66.50%` / `56.43%` / `61.05%` |
| **`M1_hard`** | Ablation on `M1` Checkpoint with Hard `argmax` Routing | `63.47%` / `56.30%` / `59.67%` |
| **`B1_pct_{01,05,10,25}`** | Few-Shot `B1` across `1%`, `5%`, `10%`, `25%` TextVQA | Text `44.59% -> 52.83%` |
| **`B4_pct_{01,05,10,25}`** | Few-Shot `B4` across `1%`, `5%`, `10%`, `25%` TextVQA | HM `50.13% -> 52.10%` |

*(All TextVQA scores use Official `EvalAIAnswerProcessor` + 10-way Leave-One-Out consensus.)*

---

## 2. Prerequisites & Hugging Face Repository Privacy

Models are fetched lazily from `gamusa/crossvqa-checkpoints` (`~36.58 MB` per standard LoRA adapter; `~33.72 MB` per Dual-LoRA + Router bundle for `B6`/`M1`) and cached under `DEMO/.cache/checkpoints/` (with the base backbone cached in Hugging Face Hub's local cache).

At startup — and whenever you click **Refresh Hub Status** in Gradio or query `GET /v1/hub-status` — the app checks repository visibility (`public` vs `private`) and validates `HF_TOKEN`:

- **Public repo + valid `HF_TOKEN`:** `OK` status.
- **Public repo + missing/invalid `HF_TOKEN`:** `WARNING` status (downloads still work publicly via anonymous fallback).
- **Private repo + valid permitted `HF_TOKEN`:** `OK` status.
- **Private repo + missing, invalid, or unpermitted `HF_TOKEN`:** `ERROR` (`Unable to fetch file. Reason:"..."`, HTTP `503` on uncached REST requests).

### Providing `HF_TOKEN`
- **Local:** Put `HF_TOKEN=hf_...` inside `.env` at the repository root (or export it in your shell).
- **Docker:** Pass via `.env` or `docker compose` environment (`HF_TOKEN`).
- **Hugging Face Spaces:** Add `HF_TOKEN` under **Space Settings -> Variables and secrets**.
- **In-Browser Fallback (Gradio):** Paste a token into *Optional Runtime HF_TOKEN Override* and click **Refresh Hub Status**.

---

## 3. Local Installation (Dedicated Conda Environment)

> **Recommended:** Use the dedicated `crossvqa-demo` Conda environment (`Python 3.12`) with `PYTHONNOUSERSITE=1` so Windows user-site packages never collide with Conda.

### Option A — Create from `DEMO/environment.yml`

```powershell
# Windows PowerShell (set PYTHONNOUSERSITE=1 first so user-site packages do not leak into Conda)
$env:PYTHONNOUSERSITE = "1"
conda env create -f DEMO/environment.yml
conda activate crossvqa-demo

# Windows NVIDIA GPU (recommended): default PyPI `torch` on Windows is CPU-only (`+cpu`).
# Install the CUDA PyTorch wheel inside `crossvqa-demo`:
pip install --upgrade --force-reinstall torch --index-url https://download.pytorch.org/whl/cu126
```

*(To update an existing env: `$env:PYTHONNOUSERSITE="1"; conda env update -f DEMO/environment.yml --prune`.)*

### Option B — Manual Conda + Pip Setup (Python 3.12 or 3.13.5)

```bash
conda create -n crossvqa-demo python=3.12 -y
conda activate crossvqa-demo
conda env config vars set PYTHONNOUSERSITE=1
conda deactivate && conda activate crossvqa-demo
pip install -r DEMO/requirements.txt
# On Windows/Linux with NVIDIA GPU, install CUDA PyTorch wheel if needed:
# pip install --upgrade --force-reinstall torch --index-url https://download.pytorch.org/whl/cu126
```

---

## 4. Running Locally (Gradio UI & FastAPI REST)

### A. Gradio Web App (`DEMO/app.py`)

```bash
conda activate crossvqa-demo
python DEMO/app.py
# Open http://127.0.0.1:7860
```

Features:
- **Live Download & Load Progress:** First run downloads `SmolVLM-500M-Base` (`~1 GB`) and the selected adapter (`~36.6 MB`) with live Gradio progress tracking, or click **Preload Backbone + Default (`B4`)** in the header first.
- **Cross-Tab Image Retention & Last-5 History:** Uploaded/selected images persist across Tabs 1–3, with a **Recently Accessed Images (Last 5)** strip above the tabs.
- **Live Ground-Truth Scoring Note:** Entering optional ground-truth answers computes `ANLS` and Official `EvalAIAnswerProcessor` + 10-way Leave-One-Out `VQA-Accuracy`. If fewer than 10 references are entered, references are padded/normalized against standard 3-consensus scaling (supply `gt | gt | gt` for `100%` exact-match calibration). For Dual-LoRA models (`B6`, `B6_soft`, `M1`, `M1_hard`), both `/v1/predict` and the Gradio UI also surface live `[w_doc, w_scene]` router weights.

### B. FastAPI REST Server (`DEMO/serve_api.py`)

```bash
# REST API only (Swagger UI at http://127.0.0.1:8000/docs)
python DEMO/serve_api.py --host 127.0.0.1 --port 8000 --preload B4

# Unified Server: Gradio UI at "/" + FastAPI REST at "/v1/*" and "/docs"
python DEMO/serve_api.py --host 127.0.0.1 --port 8000 --preload B4 --mount-gradio
```

> **Windows Troubleshooting (`Internal Server Error` / Excluded Ports):**
> - If Gradio raises `AttributeError: ... HTTP_422_UNPROCESSABLE_CONTENT` (shown in the browser as `Unexpected token 'I', "Internal S"... is not valid JSON`), Python is importing an older `starlette`/`fastapi` from `AppData\Roaming\Python\...`. Launch with **`python -s`** (or `$env:PYTHONNOUSERSITE = "1"`).
> - If port `7860` or `8000` fails with `Cannot find empty port` / `WinError 10013` (reserved by Windows Hyper-V/WSL), pass an unreserved port such as **`--port 8501`** or **`--port 9000`**.

Example `curl` calls:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/v1/models?group=main
curl -X POST http://127.0.0.1:8000/v1/predict \
  -F "image=@sample.png" \
  -F "question=What is the invoice total?" \
  -F "model_key=B4"
curl -X POST http://127.0.0.1:8000/v1/compare \
  -F "image=@sample.png" \
  -F "question=What is the invoice total?" \
  -F "model_keys=Z0,B1,B2,B4,B6,M1"
```

### Runtime Flags & Environment Variables

| Env Variable | Default | Purpose |
| :--- | :--- | :--- |
| `HF_TOKEN` | *(unset / from `.env`)* | Hugging Face read token for private checkpoint repo |
| `CROSSVQA_DEVICE` | `auto` | `cuda` if GPU available else `cpu` |
| `CROSSVQA_LONGEST_EDGE` | `1536` | SmolVLM image edge budget (`1536` matches training; `1024` speeds up CPU) |
| `CROSSVQA_PRELOAD_MODELS` | `""` | Comma-separated adapters to load at boot (e.g. `B4,B3`) |
| `CROSSVQA_DEFAULT_MODEL` | `B4` | Default selected model in Tab 1 & `/v1/predict` |
| `CROSSVQA_MOUNT_GRADIO` | `0` | Set to `1` to mount Gradio at `/` in `serve_api:app` |
| `CROSSVQA_CORS_ORIGINS` | `*` | Comma-separated allowed CORS origins for FastAPI |

---

## 5. Docker & Cloud Deployment

### A. Docker / Docker Compose (FastAPI + Mounted Gradio)

From the repository root:

```bash
# Build & run unified container on http://localhost:8000 (Gradio at "/", API at "/v1/*", Swagger at "/docs")
docker compose -f DEMO/deploy/docker-compose.yml up --build

# Or build directly with CUDA support:
docker build -f DEMO/deploy/Dockerfile \
  --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126 \
  -t crossvqa-demo:cuda .
```

Persistent Docker volumes preserve downloaded Hugging Face weights (`crossvqa_hf_cache`) and LoRA / Dual-LoRA checkpoint bundles (`crossvqa_adapter_cache`) across restarts.

### B. Hugging Face Spaces (One-Command Export Bundle)

Generate a self-contained Space directory ready to push to a Gradio Space:

```bash
python DEMO/deploy/export_hf_space.py --output DEMO/.cache/hf_space_bundle
```

Push the contents of `DEMO/.cache/hf_space_bundle/` to your Hugging Face Space repository, and add `HF_TOKEN` under **Space Settings -> Variables and secrets** if `gamusa/crossvqa-checkpoints` is private.

### C. Google Colab (Free T4 / L4 GPU Share Link)

```python
!git clone https://github.com/<your-org>/<your-repo>.git
%cd <your-repo>
!pip install -q -r DEMO/requirements.txt

import os
from google.colab import userdata
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")  # optional once repo is public

# Gradio public share link:
!python DEMO/app.py --host 0.0.0.0 --port 7860 --share --preload B4
```

---

## 6. Optional Curated Examples (`DEMO/assets/examples/`)

`DEMO/assets/examples/` is intentionally **empty by default**. You can upload images directly in the UI, drop `*.png`/`*.jpg`/`*.webp` files into `DEMO/assets/examples/`, or stream official `test` samples:

```bash
python DEMO/scripts/fetch_examples.py --per-domain 3 --split test
```

---

## 7. Verification & Automated Tests

Run the full offline test suite (unit, registry/Hub privacy, UI smoke, FastAPI `TestClient`, and Space export bundle):

```bash
pytest DEMO/tests -v
```
