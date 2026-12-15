# CrossVQA Demo — System Architecture

> **Implemented Scope (Locked-In `Z0, B1–B6, B3_2ep, M1`):** Interactive **Gradio UI** (`DEMO/app.py`) + **FastAPI REST API** (`DEMO/serve_api.py`, `DEMO/api/`) backed by `HuggingFaceTB/SmolVLM-500M-Base` and **19 registered configurations** (`11` main: `Z0`, `B1–B5`, `B3_2ep`, `B6`, `B6_soft`, `M1`, `M1_hard` + `8` few-shot `B1`/`B4` `1%–25%`) served from `gamusa/crossvqa-checkpoints` (`alt_three_splits/{ebs64_v2,ebs64_v2_b3_2ep}/smolvlm_500m`).  
> **Future Work (`Trains/Eval` Unverified Prototypes):** `M2` (RBF MMD / InfoNCE projector alignment), `M3` (Curriculum homography), and `Track B` (`Given-OCR`) remain unverified prototypes in `TRAIN/src/` and are excluded from live DEMO deployment.

---

## 1. Design Goals & Key Decisions

1. **Single-Backbone PEFT Adapter Hot-Swapping & Isolated Dual-LoRA Inference:**
   - All `14` standard LoRA checkpoints (`B1–B5`, `B3_2ep`, Few-Shot `B1`/`B4` `1%–25%`, `~36.58 MB` each on HF Hub) share one frozen `HuggingFaceTB/SmolVLM-500M-Base` PEFT backbone (`_base_model`), hot-swapping adapters dynamically via `PeftModel.from_pretrained` / `load_adapter` / `set_adapter`.
   - `Z0` (frozen zero-shot) uses `disable_adapter()` so no duplicate PEFT backbone is needed for zero-shot evaluation.
   - All `4` Dual-LoRA configurations (`B6`, `B6_soft`, `M1`, `M1_hard`; `~33.72 MB` per bundle containing `adapter_doc.safetensors`, `adapter_scene.safetensors`, and `router.pt`) run live via `DualLoRAModel` (`TRAIN/src/adapters.py`) wrapped around an isolated lazy `_dual_backbone` (preventing in-place PEFT mutations on `_base_model` from interfering with `DualLoRALinear` projections).
   - Paired variants share cached bundles (`cache_key="B6"` for `B6`/`B6_soft`; `cache_key="M1"` for `M1`/`M1_hard`), toggle `hard_routing` (`argmax` vs. `Softmax(z/tau)`), and surface live `[w_doc, w_scene]` router probabilities in Gradio UI and REST JSON responses.
   - A `threading.Lock()` guards adapter switching, Dual-LoRA loading, and `generate()` across both Gradio and FastAPI (`run_in_threadpool`) requests.
2. **Runtime Repository Privacy & Credential Status Checker:**
   - `gamusa/crossvqa-checkpoints` may transition between `private` and `public` visibility.
   - `check_checkpoint_repo_status()` (`DEMO/core/registry.py`) runs an unauthenticated `repo_info(..., token=False)` probe followed by `whoami` / authenticated `repo_info` verification:
     - **Public + valid `HF_TOKEN`:** `OK` (authenticated downloads)
     - **Public + missing or invalid `HF_TOKEN`:** `WARNING` (automatically falls back to `token=False` unauthenticated downloads)
     - **Private + valid permitted `HF_TOKEN`:** `OK` (authenticated downloads)
     - **Private + missing, invalid, or unpermitted `HF_TOKEN`:** `ERROR` (`Unable to fetch file. Reason:"<specific reason>"`)
   - Surfaced both in the Gradio header banner (with **Refresh Hub Status** + masked runtime `HF_TOKEN` override) and via `GET /health` / `GET /v1/hub-status`.
3. **Separated Initialization Timing & Live Progress:**
   - `InferenceResult` tracks one-time download/load latency (`load_ms`) separately from pure inference latency (`latency_ms`).
   - Gradio handlers wire `gr.Progress(track_tqdm=True)` and phase callbacks across Hub downloads (`~1 GB` base model + `~36.6 MB` adapters) and device loading, plus a **Preload Backbone + Default (`B4`)** button.
4. **Cross-Tab Image Retention & MRU History (`DEMO/app.py`, `DEMO/ui/theme.py`):**
   - Per-session `gr.State` synchronizes the active image automatically across `1. Interactive VQA`, `2. Cross-Domain Arena`, and `3. Few-Shot Scaling` on tab selection.
   - A 5-slot MRU `gr.Gallery` (**Recently Accessed Images**) deduplicates images by SHA-256 pixel/size fingerprint and lets users reload any recent image into all 3 tabs with one click.
5. **Strict Training–Inference Parity & Relative-Path Portability:**
   - `DEMO/core/preprocessor.py` matches `TRAIN/src/collator.py` Track A verbatim (`<image>\nQuestion: {q}\nAnswer:`, EXIF transpose, `longest_edge=1536`, left padding, greedy `do_sample=False`).
   - `resolve_project_root()` and `resolve_rel_path()` (`DEMO/core/settings.py`) work identically inside the monorepo, Docker containers, or standalone exported Hugging Face Spaces.

---

## 2. System Diagram

```mermaid
flowchart TB
    subgraph Clients["Clients (Local, Docker & Cloud)"]
        Browser["Browser UI (Gradio / HF Spaces / Colab)"]
        RestClient["REST / Swagger Client (/v1/*, /docs)"]
    end

    subgraph Presentation["Unified Presentation Layer (DEMO/)"]
        Gradio["Gradio App (DEMO/app.py & DEMO/ui/)<br>1. Interactive VQA | 2. Cross-Domain Arena |<br>3. Few-Shot Scaling | 4. Thesis Benchmark Dashboard<br>+ Cross-Tab Sync & Last-5 Recent Images"]
        FastAPI["FastAPI Service (DEMO/api/ & DEMO/serve_api.py)<br>GET /health | GET /v1/hub-status | GET /v1/models |<br>POST /v1/preload | POST /v1/predict | POST /v1/compare | GET /v1/benchmark"]
    end

    subgraph Core["Shared Inference Core (DEMO/core/)"]
        Settings["settings.py<br>(USE_TF=0, .env, Relative Paths, CUDA/CPU Dtype)"]
        Registry["registry.py<br>(models_registry.yaml, Hub Privacy Checker, Local Cache)"]
        Preproc["preprocessor.py<br>(EXIF RGB, longest_edge=1536, Track A Prompt)"]
        Engine["engine.py<br>(CrossVQAEngine: Thread Lock + 1x Backbone + PEFT Hot-Swap)"]
        Metrics["metrics_bridge.py<br>(Live ANLS / VQA-Acc + Benchmark JSON Loader)"]
    end

    subgraph Storage["Local & Hugging Face Hub Storage"]
        HFBase["HF Hub: HuggingFaceTB/SmolVLM-500M-Base"]
        HFCkpt["HF Hub: gamusa/crossvqa-checkpoints<br>(alt_three_splits/ebs64_v2/smolvlm_500m/...)"]
        Cache["DEMO/.cache/checkpoints/ (gitignored)"]
        Bench["CROSSVQA_RESULTS_TO_DATE.json &<br>EVALUATION/ALT_THREE_SPLITS/figures/test/"]
    end

    Browser --> Gradio
    RestClient --> FastAPI
    FastAPI -. optional mount at / .-> Gradio
    Gradio --> Engine
    FastAPI --> Engine
    Gradio --> Metrics
    FastAPI --> Metrics

    Engine --> Settings
    Engine --> Registry
    Engine --> Preproc
    Engine --> Metrics
    Registry <--> Cache
    Registry -. lazy pull .-> HFCkpt
    Engine -. 1x load .-> HFBase
    Metrics -. reads .-> Bench
```

---

## 3. Repository Structure

```text
DEMO/
├── README.md                       # Installation, Local Conda/CUDA, FastAPI, Docker, & Cloud Guide
├── ARCHITECTURE.md                 # System architecture & API contract (this file)
├── environment.yml                 # Dedicated Conda environment (`crossvqa-demo`, Python 3.12)
├── requirements.txt                # Runtime & API dependencies (Gradio, FastAPI, Uvicorn, PEFT, PyTorch)
├── app.py                          # Gradio entrypoint (local CLI + HF Spaces `demo` export)
├── serve_api.py                    # FastAPI / Uvicorn entrypoint (REST-only or `--mount-gradio`)
│
├── configs/
│   └── models_registry.yaml        # Declarative catalog of 19 models (Z0, B1-B6, B3_2ep, M1, Few-Shot)
│
├── core/
│   ├── settings.py                 # Relative root resolution, .env reader, CPU/CUDA dtype selection
│   ├── registry.py                 # Hub privacy/token checker + lazy PEFT & Dual-LoRA adapter caching
│   ├── preprocessor.py             # Track A prompt & image preparation
│   ├── engine.py                   # Single-backbone PEFT + Dual-LoRA (VisualSoftDomainRouter) engine
│   └── metrics_bridge.py           # EvalAI/LOO VQA-Acc + ANLS scorer & Cluster-CI benchmark loader
│
├── ui/
│   ├── theme.py                    # Soft theme, CSS, Hub banner renderer, & 5-image MRU helpers
│   ├── tab_single_vqa.py           # Tab 1: Single-model VQA + optional GT live scoring
│   ├── tab_arena.py                # Tab 2: Multi-model comparison (Transfer Gain & Forgetting)
│   ├── tab_few_shot.py             # Tab 3: Few-shot B1 vs B4 scaling (1%–100%)
│   └── tab_benchmarks.py           # Tab 4: Zero-compute held-out test tables & 7 figures
│
├── api/
│   ├── schemas.py                  # Pydantic v2 request/response contracts
│   ├── routes.py                   # REST handlers (/health, /v1/*) using threadpool offloading
│   └── main.py                     # FastAPI app factory, lifespan warmup, CORS, optional Gradio mount
│
├── deploy/
│   ├── Dockerfile                  # Production container (FastAPI + optional mounted Gradio at `/`)
│   ├── docker-compose.yml          # One-command container stack with persistent HF cache volumes
│   └── export_hf_space.py          # Packages standalone HF Space bundle
│
├── scripts/
│   └── fetch_examples.py           # Optional CLI to populate DEMO/assets/examples/ from HF Hub
│
├── assets/
│   └── examples/                   # Empty by default (.gitkeep); accepts user images or manifest.json
│
└── tests/
    ├── test_registry.py            # Catalog, relative paths, & all Hub public/private/token states
    ├── test_engine_mock.py         # Prompt/metric parity & single-backbone hot-swap tests
    ├── test_ui_smoke.py            # Benchmark JSON/figures, MRU history, & Gradio Blocks smoke test
    └── test_api.py                 # FastAPI TestClient & HF Space export bundle tests
```

---

## 4. FastAPI REST Contract (`DEMO/api/`)

| Method & Path | Request | Response / Behavior |
| :--- | :--- | :--- |
| `GET /health` | Optional `?refresh_hub=true` | `HealthResponse` (device, dtype, loaded/cached adapters, `hub_status`) |
| `GET /v1/hub-status` | Optional `?refresh=true` | `HubStatusResponse` (`OK` / `WARNING` / `ERROR`, visibility, without exposing `HF_TOKEN`) |
| `GET /v1/models` | Optional `?group=main\|few_shot` | `ModelListResponse` (19 models + cached status + held-out `test` metrics) |
| `POST /v1/preload` | JSON `{"model_keys": ["B4", "M1"]}` | Preloads backbone + specified adapters/Dual-LoRA bundles (`503` on `HubAccessError`) |
| `POST /v1/predict` | Multipart (`image`, `question`, `model_key`, `max_new_tokens`, `ground_truths`) | `PredictResponse` (`answer`, `latency_ms`, `load_ms`, `tokens_per_sec`, `router_weights`, `live_metrics`) |
| `POST /v1/compare` | Multipart (`image`, `question`, `model_keys`, `max_new_tokens`, `ground_truths`) | `CompareResponse` (sequential results including `[w_doc, w_scene]` router weights, isolating per-model errors) |
| `GET /v1/benchmark` | — | `BenchmarkResponse` (`zero_shot_domain_gap` & `evaluation` from `CROSSVQA_RESULTS_TO_DATE.json`) |
