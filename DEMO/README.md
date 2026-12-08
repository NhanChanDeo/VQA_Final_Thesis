# CrossVQA Interactive Demo (`DEMO/`)

Interactive web application and FastAPI inference service for **CrossVQA: Cross-Domain Knowledge Transfer from Document Images (`DocVQA`) to Natural Scene Images (`TextVQA`)**, built on `HuggingFaceTB/SmolVLM-500M-Base` and 13 PEFT LoRA checkpoints hosted on Hugging Face Hub (`gamusa/crossvqa-checkpoints`, namespace `ebs64_v2`).

See [ARCHITECTURE.md](ARCHITECTURE.md) for system diagrams, single-backbone PEFT hot-swapping, and full REST contracts.

---

## 1. Available Models (`models_registry.yaml`)

| Model Key | Description | Held-Out `NEW_test` (Doc ANLS / Text Acc / HM) |
| :--- | :--- | :---: |
| **`Z0`** | Frozen Zero-Shot (`SmolVLM-500M-Base`, adapters disabled) | `0.84%` / `22.63%` / `1.62%` |
| **`B1`** | Target-Only LoRA (`100%` TextVQA) | `43.09%` / `54.78%` / `48.24%` |
| **`B2`** | Source-Only LoRA (`100%` DocVQA) | `67.69%` / `39.55%` / `49.93%` |
| **`B3`** | Joint Multi-Domain LoRA (`50/50` Interleaved) | `63.25%` / `52.76%` / `57.53%` |
| **`B4`** | Sequential Transfer (`Doc -> Text`, best TextVQA & HM) | `56.04%` / `59.16%` / `57.56%` |
| **`B5`** | Reverse Sequential (`Text -> Doc`, best DocVQA) | `71.36%` / `47.82%` / `57.27%` |
| **`B1_pct_{01,05,10,25}`** | Few-Shot `B1` across `1%`, `5%`, `10%`, `25%` TextVQA | Text `44.30% -> 52.88%` |
| **`B4_pct_{01,05,10,25}`** | Few-Shot `B4` across `1%`, `5%`, `10%`, `25%` TextVQA | HM `50.01% -> 52.11%` |

---

## 2. Prerequisites & Hugging Face Repository Privacy

Models are fetched lazily from `gamusa/crossvqa-checkpoints` (`~36.58 MB` per adapter) and cached under `DEMO/.cache/checkpoints/` (with the base backbone cached in Hugging Face Hub's local cache).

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
- **Live Ground-Truth Scoring Note:** Entering optional ground-truth answers computes `ANLS` and `VQA-Accuracy` (`min(matches / 3.0, 1.0)`). Under TextVQA's 10-annotator formula, a single manually entered ground-truth string scores `33.3%` VQA-Accuracy on exact match (repeat or supply `gt | gt | gt` for `100%`).

### B. FastAPI REST Server (`DEMO/serve_api.py`)

```bash
# REST API only (Swagger UI at http://127.0.0.1:8000/docs)
python DEMO/serve_api.py --host 127.0.0.1 --port 8000 --preload B4

# Unified Server: Gradio UI at "/" + FastAPI REST at "/v1/*" and "/docs"
python DEMO/serve_api.py --host 127.0.0.1 --port 8000 --preload B4 --mount-gradio
```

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
  -F "model_keys=Z0,B1,B2,B4,B3"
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

Persistent Docker volumes preserve downloaded Hugging Face weights (`crossvqa_hf_cache`) and `36.58 MB` adapters (`crossvqa_adapter_cache`) across restarts.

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
