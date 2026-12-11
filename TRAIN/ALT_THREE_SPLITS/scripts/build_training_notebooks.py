"""
Compiles all 6 Google Colab GPU training notebooks under TRAIN/ALT_THREE_SPLITS/notebooks/:
- 00_Z0_ZeroShot_and_DomainGap.ipynb
- 01_B1_B2_SingleDomain_LoRA.ipynb
- 02_B3_Joint_MultiDomain_LoRA.ipynb
- 03_B4_B5_Sequential_Transfer.ipynb
- 04_M1_M3_CrossVQA_Proposed.ipynb
- 05_FewShot_Scaling_Matrix.ipynb

Each notebook features:
1. Fail-fast GPU/disk checks, Xet high-performance transfers, uv/cached installs, TF32, & git identity setup
2. Non-blocking upfront HF_TOKEN / GH_TOKEN secret resolution + Google Drive backup mount
3. Split-aware, idempotent NVMe snapshot of three-splits Parquet shards to /content/data/
4. Exception-safe CLI execution with stage wall-clock timing & peak CUDA memory reporting
5. Unattended Google Drive + GitHub lightweight run-log sync (never committing model weights)
6. Compute-economy summary + safe 300s delayed auto-disconnect (with interactive Cancel / Disconnect Now controls)

Usage:
    python TRAIN/ALT_THREE_SPLITS/scripts/build_training_notebooks.py
"""

import json
from pathlib import Path
from typing import Dict, List

OUT_DIR = Path("TRAIN/ALT_THREE_SPLITS/notebooks")
REPO_URL = "https://github.com/NhanChanDeo/VQA_Final_Thesis.git"


def _md_cell(text: str) -> Dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.rstrip("\n").splitlines()],
    }


def _code_cell(code: str) -> Dict:
    lines = code.rstrip("\n").splitlines()
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in lines[:-1]] + ([lines[-1]] if lines else []),
    }


_BOOTSTRAP_TEMPLATE = """# ==============================================================================
# 1. COLAB SETUP, FAIL-FAST GUARDS, REPO SYNC & FAST DEPS
# ==============================================================================
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.pop("HF_HUB_ENABLE_HF_TRANSFER", None)
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTHONUNBUFFERED"] = "1"

REQUIRE_GPU = True          # Set False only for intentional CPU smoke tests
MIN_FREE_DISK_GB = 25.0     # Safety floor for dataset shards + model weights
STAGE_TIMINGS = {}
_t0 = time.perf_counter()

import torch
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    sm_major = torch.cuda.get_device_capability(0)[0]
    if sm_major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"GPU: {props.name} | VRAM: {vram_gb:.1f} GB | bf16: {torch.cuda.is_bf16_supported()} | TF32: {sm_major >= 8}")
else:
    msg = "No CUDA GPU detected. Switch Colab runtime to L4, A100, G4, or T4 (or set REQUIRE_GPU = False)."
    if REQUIRE_GPU:
        raise RuntimeError(msg)
    print("WARNING:", msg)

_disk_probe = Path("/content") if Path("/content").exists() else Path.cwd()
_free_gb = shutil.disk_usage(_disk_probe).free / (1024 ** 3)
print(f"Free disk at {_disk_probe}: {_free_gb:.1f} GB")
if _free_gb < MIN_FREE_DISK_GB:
    raise RuntimeError(f"Insufficient free disk ({_free_gb:.1f} GB < {MIN_FREE_DISK_GB:.1f} GB required).")

def run_streamed(cmd):
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    for line in proc.stdout:
        print(line, end="", flush=True)
    ret = proc.wait()
    if ret != 0:
        raise subprocess.CalledProcessError(ret, cmd)

if not Path("TRAIN/src").exists():
    if Path("VQA_Final_Thesis/TRAIN/src").exists():
        os.chdir("VQA_Final_Thesis")
    else:
        subprocess.run(["git", "clone", "__REPO_URL__"], check=True)
        os.chdir("VQA_Final_Thesis")

subprocess.run(["git", "pull", "origin", "main"], check=True)
print("Working directory:", Path.cwd())

for _k, _v in [("user.name", "Colab Runner"), ("user.email", "colab-runner@users.noreply.github.com")]:
    _chk = subprocess.run(["git", "config", "--get", _k], capture_output=True, text=True)
    if _chk.returncode != 0 or not _chk.stdout.strip():
        subprocess.run(["git", "config", _k, _v], check=True)

_sentinel_dir = Path("/content") if Path("/content").exists() else Path("/tmp")
_deps_sentinel = _sentinel_dir / ".crossvqa_deps___DEPS_TAG__"
_pkgs = [
    "transformers>=4.49.0", "peft", "bitsandbytes", "accelerate",
    "datasets", "polars", "pyyaml", "safetensors", "huggingface_hub>=0.32.0",
    "hf_xet", "scikit-learn", "qwen-vl-utils",__EXTRA_PKGS__
]
if not _deps_sentinel.exists():
    _uv = shutil.which("uv")
    if _uv:
        subprocess.run([_uv, "pip", "install", "--system", "--quiet", *_pkgs], check=True)
    else:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *_pkgs], check=True)
    _deps_sentinel.write_text("ok", encoding="utf-8")
else:
    print("Dependencies already verified in this runtime; skipping install.")

STAGE_TIMINGS["prep_sec"] = round(time.perf_counter() - _t0, 2)
print(f"Bootstrap completed in {STAGE_TIMINGS['prep_sec']:.1f}s")
"""


def _make_bootstrap_cell(needs_umap: bool = False) -> str:
    extra_pkgs = ' "umap-learn",' if needs_umap else ""
    deps_tag = "umap" if needs_umap else "base"
    return (
        _BOOTSTRAP_TEMPLATE
        .replace("__REPO_URL__", REPO_URL)
        .replace("__EXTRA_PKGS__", extra_pkgs)
        .replace("__DEPS_TAG__", deps_tag)
    )


CELL_AUTH_AND_DRIVE = """# ==============================================================================
# 2. NON-BLOCKING SECRET LOADING & GOOGLE DRIVE CHECKPOINT BACKUP
# ==============================================================================
import os
import time
from getpass import getpass
from pathlib import Path
from huggingface_hub import HfApi

_t0 = time.perf_counter()
PROMPT_FOR_GH_TOKEN = False  # Set True only if GH_TOKEN isn't in Colab Secrets and you want a prompt

# 2A. Interactive masked HF WRITE token (never stored in notebook source/outputs)
HF_TOKEN = os.environ.get("HF_TOKEN") or None
GH_TOKEN = os.environ.get("GH_TOKEN") or None
try:
    from google.colab import userdata
    HF_TOKEN = HF_TOKEN or userdata.get("HF_TOKEN")
    try:
        GH_TOKEN = GH_TOKEN or userdata.get("GH_TOKEN")
    except Exception:
        pass
except Exception:
    pass

if not HF_TOKEN:
    print("Enter your Hugging Face WRITE Token (input is masked and never saved):")
    HF_TOKEN = getpass("HF Write Token: ").strip()

if not GH_TOKEN and PROMPT_FOR_GH_TOKEN:
    GH_TOKEN = getpass("GitHub PAT (masked, optional — press Enter to skip): ").strip() or None

os.environ["HF_TOKEN"] = HF_TOKEN
if GH_TOKEN:
    os.environ["GH_TOKEN"] = GH_TOKEN
assert HF_TOKEN, "HF_TOKEN is required to save/restore private checkpoints."

api = HfApi(token=HF_TOKEN)
user_info = api.whoami()
print(f"Authenticated Hugging Face account: {user_info['name']} | GH_TOKEN loaded: {bool(GH_TOKEN)}")

# 2B. Mount Google Drive for dual-redundant checkpoint backup
GDRIVE_BACKUP_DIR = None
try:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
    drive_ckpt_root = Path("/content/drive/MyDrive/CrossVQA_Checkpoints/ALT_THREE_SPLITS")
    drive_ckpt_root.mkdir(parents=True, exist_ok=True)
    GDRIVE_BACKUP_DIR = str(drive_ckpt_root)
    print(f"Google Drive backup active: {GDRIVE_BACKUP_DIR}")
except Exception as e:
    print(f"Google Drive mount skipped ({e}); continuing with private HF Hub checkpoints only.")

STAGE_TIMINGS["auth_sec"] = round(time.perf_counter() - _t0, 2)
"""

_SNAPSHOT_TEMPLATE = """# ==============================================================================
# 3. SPLIT-AWARE, IDEMPOTENT NVMe SNAPSHOT OF `three-splits` SHARDS
# ==============================================================================
import time
from pathlib import Path
from huggingface_hub import snapshot_download

_t0 = time.perf_counter()
LOCAL_DATA_DIR = Path("/content/data")
LOCAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
FORCE_RESYNC = False

_ALLOW_PATTERNS = __ALLOW_PATTERNS__
_REQUIRED_PREFIXES = __REQUIRED_PREFIXES__

for ds_name, repo_id in [
    ("docvqa", "gamusa/docvqa-canonical"),
    ("textvqa", "gamusa/textvqa-canonical"),
]:
    target = LOCAL_DATA_DIR / ds_name
    data_dir = target / "data"
    cached_ok = (
        not FORCE_RESYNC
        and data_dir.exists()
        and all(any(data_dir.glob(f"{pfx}*.parquet")) for pfx in _REQUIRED_PREFIXES)
    )
    if cached_ok:
        print(f"Cached on NVMe ({ds_name}): skipping download.")
        continue
    print(f"Syncing {repo_id}@three-splits ({_ALLOW_PATTERNS}) -> {target} ...")
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        revision="three-splits",
        allow_patterns=_ALLOW_PATTERNS,
        local_dir=str(target),
        max_workers=8,
        token=os.environ.get("HF_TOKEN"),
    )

STAGE_TIMINGS["snapshot_sec"] = round(time.perf_counter() - _t0, 2)
print(f"Snapshot ready on ephemeral NVMe scratch ({STAGE_TIMINGS['snapshot_sec']:.1f}s).")
"""


def _make_snapshot_cell(include_train: bool = True, include_test: bool = False) -> str:
    prefixes = []
    if include_train:
        prefixes.append("train-")
    prefixes.append("validation-")
    if include_test:
        prefixes.append("test-")
    patterns = [f"data/{p}*.parquet" for p in prefixes]
    return (
        _SNAPSHOT_TEMPLATE
        .replace("__ALLOW_PATTERNS__", json.dumps(patterns))
        .replace("__REQUIRED_PREFIXES__", json.dumps(prefixes))
    )


CELL_SYNC_LOGS = """# ==============================================================================
# 5. INSPECT RESULTS & UNATTENDED SYNC (DRIVE + OPTIONAL GITHUB)
# ==============================================================================
import os
import shutil
import subprocess
import time
from pathlib import Path

_t0 = time.perf_counter()

# Preview generated metrics/run cards & display UMAP plot if present
for p in sorted(Path("TRAIN/ALT_THREE_SPLITS/runs").rglob("*.json")):
    if p.name in ("val_metrics.json", "domain_gap_metrics.json"):
        print("===", p, "===")
        print(p.read_text(encoding="utf-8")[:1000])

try:
    from IPython.display import Image as IPyImage, display
    for img_p in sorted(Path("TRAIN/ALT_THREE_SPLITS/runs").rglob("umap_domain_gap.png")):
        print("===", img_p, "===")
        display(IPyImage(filename=str(img_p)))
except Exception:
    pass

# Resolve Google Drive backup dir safely (even if Cell 5 is run independently)
_gdrive_dir = globals().get("GDRIVE_BACKUP_DIR")
if not _gdrive_dir and Path("/content/drive/MyDrive").exists():
    _default_drive = Path("/content/drive/MyDrive/CrossVQA_Checkpoints/ALT_THREE_SPLITS")
    _default_drive.mkdir(parents=True, exist_ok=True)
    _gdrive_dir = str(_default_drive)

# Mirror lightweight logs/plots to Google Drive if mounted
if _gdrive_dir:
    drive_runs = Path(_gdrive_dir) / "runs_logs"
    drive_runs.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        "TRAIN/ALT_THREE_SPLITS/runs",
        drive_runs,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("checkpoints", "*.safetensors", "*.pt", "*.pth", "*.bin", "*.ckpt"),
    )
    print(f"Mirrored lightweight run logs to {drive_runs} (checkpoints excluded)")

# Optional unattended GitHub push for lightweight JSON/YAML/PNG run artifacts
PUSH_LOGS_TO_GITHUB = True  # Set True when ready to commit logs from Colab
if PUSH_LOGS_TO_GITHUB:
    status = subprocess.run(
        ["git", "status", "--porcelain", "TRAIN/ALT_THREE_SPLITS/runs/"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    if status:
        subprocess.run(["git", "add", "TRAIN/ALT_THREE_SPLITS/runs/"], check=True)
        subprocess.run(["git", "commit", "-m", "chore(runs): sync Colab training metrics and logs"], check=False)

    gh_token = os.environ.get("GH_TOKEN")
    if gh_token:
        remote_url = f"https://{gh_token}@github.com/NhanChanDeo/VQA_Final_Thesis.git"
        subprocess.run(["git", "fetch", remote_url, "main"], check=True)
        ahead = int(subprocess.run(
            ["git", "rev-list", "--count", "FETCH_HEAD..HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip() or "0")
        if ahead > 0:
            subprocess.run(["git", "rebase", "--autostash", "FETCH_HEAD"], check=True)
            subprocess.run(["git", "push", remote_url, "HEAD:main"], check=True)
            print("Synced lightweight logs to origin/main.")
        else:
            print("No new run artifacts to push.")
    elif status:
        print("GH_TOKEN not set in environment/Colab Secrets; skipped git push (committed locally).")
    else:
        print("No new run artifacts to commit.")

STAGE_TIMINGS = globals().get("STAGE_TIMINGS", {})
STAGE_TIMINGS["sync_sec"] = round(time.perf_counter() - _t0, 2)
"""

_TRAIN_SYNC_SHARED_TAIL = """# 5C. Resolve Google Drive backup dir safely (even if Cell 5 is run independently)
_gdrive_dir = globals().get("GDRIVE_BACKUP_DIR")
if not _gdrive_dir and Path("/content/drive/MyDrive").exists():
    _default_drive = Path("/content/drive/MyDrive/CrossVQA_Checkpoints/ALT_THREE_SPLITS")
    _default_drive.mkdir(parents=True, exist_ok=True)
    _gdrive_dir = str(_default_drive)

# Mirror lightweight logs/plots to Google Drive (excluding heavy checkpoints/)
if _gdrive_dir:
    drive_runs = Path(_gdrive_dir) / "runs_logs"
    drive_runs.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        "TRAIN/ALT_THREE_SPLITS/runs",
        drive_runs,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("checkpoints", "*.safetensors", "*.pt", "*.pth", "*.bin", "*.ckpt"),
    )
    print(f"Mirrored lightweight run logs to {drive_runs} (checkpoints excluded)")

# 5D. Optional unattended GitHub push for lightweight JSON/YAML/JSONL/PNG run artifacts
PUSH_LOGS_TO_GITHUB = True  # Set True when ready to commit logs from Colab
if PUSH_LOGS_TO_GITHUB:
    status = subprocess.run(
        ["git", "status", "--porcelain", "TRAIN/ALT_THREE_SPLITS/runs/"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    if status:
        subprocess.run(["git", "add", "TRAIN/ALT_THREE_SPLITS/runs/"], check=True)
        subprocess.run(
            ["git", "commit", "-m", _commit_msg],
            check=False,
        )

    gh_token = os.environ.get("GH_TOKEN")
    if gh_token:
        remote_url = f"https://{gh_token}@github.com/NhanChanDeo/VQA_Final_Thesis.git"
        subprocess.run(["git", "fetch", remote_url, "main"], check=True)
        ahead = int(subprocess.run(
            ["git", "rev-list", "--count", "FETCH_HEAD..HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip() or "0")
        if ahead > 0:
            subprocess.run(["git", "rebase", "--autostash", "FETCH_HEAD"], check=True)
            subprocess.run(["git", "push", remote_url, "HEAD:main"], check=True)
            print("Synced lightweight logs to origin/main.")
        else:
            print("No new run artifacts to push.")
    elif status:
        print("GH_TOKEN not set in environment/Colab Secrets; skipped git push (committed locally).")
    else:
        print("No new run artifacts to commit.")

STAGE_TIMINGS = globals().get("STAGE_TIMINGS", {})
STAGE_TIMINGS["sync_sec"] = round(time.perf_counter() - _t0, 2)
"""


def _make_train_inspect_sync_cell(default_exp: str = "B1") -> str:
    head = """# ==============================================================================
# 5. INSPECT __EXP_TITLE__ RESULTS & UNATTENDED SYNC (DRIVE + OPTIONAL GITHUB)
# ==============================================================================
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
import yaml

_t0 = time.perf_counter()

_exp = globals().get("EXP", "__DEFAULT_EXP__")
if "RUN_QUEUE" in globals() and globals().get("RUN_QUEUE"):
    _exp = globals()["RUN_QUEUE"][-1]
_model = globals().get("MODEL_KEY", "smolvlm_500m")
_seed = int(globals().get("SEED", 42))
_ocr_tag = "_ocr" if globals().get("INCLUDE_OCR", False) else ""
_align_type = globals().get("ALIGN_TYPE", "mmd")
_align_tag = f"_{_align_type}" if (_exp in ("M2", "M3") and _align_type == "infonce") else ""
_folder_map = {
    "B1": "B1_target_only",
    "B2": "B2_source_only",
    "B3": "B3_joint",
    "B4": "B4_seq_doc2text",
    "B5": "B5_seq_text2doc",
    "B6": "B6_ind_dual_hard",
    "M1": "M1_dual_lora",
    "M2": "M2_dual_lora_align",
    "M3": "M3_curriculum",
}
_exp_folder = _folder_map[_exp] + _align_tag + _ocr_tag

_cfg = yaml.safe_load(Path("TRAIN/ALT_THREE_SPLITS/configs/baselines_B1_B5.yaml").read_text(encoding="utf-8"))
_ns = (_cfg.get("checkpoints", {}).get("checkpoint_namespace") or "").strip().strip("/")
_base_dir = Path(_cfg["runs_root"]) / _model / _ns if _ns else Path(_cfg["runs_root"]) / _model
run_dir = _base_dir / _exp_folder / f"seed_{_seed}"
_commit_msg = f"chore(runs): sync {_exp} ({_model}, seed {_seed}) training logs"
print(f"Inspecting run directory: {run_dir}")

# 5A. Training log summary & inline loss curve
train_log_p = run_dir / "train_log.jsonl"
if train_log_p.exists():
    rows = [json.loads(line) for line in train_log_p.read_text(encoding="utf-8").splitlines() if line.strip()]
    if rows:
        last = rows[-1]
        print(
            f"train_log.jsonl: {len(rows)} steps logged | "
            f"latest epoch={last.get('epoch')} step={last.get('opt_step')} "
            f"loss={last.get('loss_total', float('nan')):.4f} "
            f"lr={last.get('lr', 0.0):.2e} mem={last.get('gpu_mem_gb', 0.0):.2f} GB"
        )
        try:
            import matplotlib.pyplot as plt

            xs = [r.get("opt_step", i + 1) for i, r in enumerate(rows)]
            ys = [r.get("loss_total", float("nan")) for r in rows]
            fig, ax = plt.subplots(figsize=(8, 3.2))
            ax.plot(xs, ys, linewidth=0.9, alpha=0.45 if len(rows) >= 25 else 0.9, label="loss_total")
            if len(rows) >= 25:
                ma = [sum(ys[max(0, i - 24):i + 1]) / len(ys[max(0, i - 24):i + 1]) for i in range(len(ys))]
                ax.plot(xs, ma, linewidth=1.8, label="loss_total (25-step MA)")
            ax.set_title(f"{_exp} ({_model}, seed={_seed}) Training Loss")
            ax.set_xlabel("Optimizer Step")
            ax.set_ylabel("Loss")
            ax.grid(True, alpha=0.3)
            ax.legend()
            plt.tight_layout()
            plt.show()
        except Exception:
            pass
else:
    print("train_log.jsonl not found yet.")

# 5B. Validation metrics (with Delta vs Z0, TG vs B1, FR vs B2) & run card
def _load_val(path_p: Path):
    if not path_p.exists():
        return None
    raw = json.loads(path_p.read_text(encoding="utf-8"))
    return raw.get("splits", {}).get("validation", raw)

val_p = run_dir / "val_metrics.json"
cur_val = _load_val(val_p)
if cur_val is not None:
    print("=== val_metrics.json ===")
    print(json.dumps(cur_val, indent=2))
    z0_val = _load_val(Path(_cfg["runs_root"]) / _model / f"Z0{_ocr_tag}" / "val_metrics.json")
    if z0_val is not None:
        print("=== Delta vs Z0 (validation) ===")
        for k in ("docvqa_anls", "textvqa_vqa_accuracy", "harmonic_mean"):
            if k in cur_val and k in z0_val:
                print(f"  {k}: {cur_val[k]:.4f} (Z0: {z0_val[k]:.4f}, delta: {cur_val[k] - z0_val[k]:+.4f})")
    b1_val = _load_val(_base_dir / f"B1_target_only{_ocr_tag}" / f"seed_{_seed}" / "val_metrics.json")
    if _exp != "B1" and b1_val is not None and "textvqa_vqa_accuracy" in cur_val and "textvqa_vqa_accuracy" in b1_val:
        tg = cur_val["textvqa_vqa_accuracy"] - b1_val["textvqa_vqa_accuracy"]
        print(f"  TG vs B1 (textvqa_vqa_accuracy): {tg:+.4f} ({cur_val['textvqa_vqa_accuracy']:.4f} vs {b1_val['textvqa_vqa_accuracy']:.4f})")
    b2_val = _load_val(_base_dir / f"B2_source_only{_ocr_tag}" / f"seed_{_seed}" / "val_metrics.json")
    if _exp != "B2" and b2_val is not None and "docvqa_anls" in cur_val and "docvqa_anls" in b2_val:
        fr = b2_val["docvqa_anls"] - cur_val["docvqa_anls"]
        print(f"  FR vs B2 (docvqa_anls): {fr:+.4f} ({b2_val['docvqa_anls']:.4f} -> {cur_val['docvqa_anls']:.4f}; positive = forgetting)")
else:
    print("val_metrics.json not found yet (run may have paused before epoch-end eval).")

card_p = run_dir / "run_card.yaml"
if card_p.exists():
    print("=== run_card.yaml ===")
    print(card_p.read_text(encoding="utf-8")[:1500])

ckpt_dir = run_dir / "checkpoints"
if ckpt_dir.exists():
    ckpts = sorted(p.name for p in ckpt_dir.iterdir() if p.is_dir())
    print(f"Local checkpoints in {ckpt_dir}: {ckpts}")

"""
    return head.replace("__DEFAULT_EXP__", default_exp).replace("__EXP_TITLE__", default_exp) + _TRAIN_SYNC_SHARED_TAIL


def _make_fewshot_inspect_sync_cell() -> str:
    head = """# ==============================================================================
# 5. INSPECT FEW-SHOT SCALING MATRIX & UNATTENDED SYNC (DRIVE + OPTIONAL GITHUB)
# ==============================================================================
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
import yaml

_t0 = time.perf_counter()

_model = globals().get("MODEL_KEY", "smolvlm_500m")
_seed = int(globals().get("SEED", 42))
_fractions = list(globals().get("FRACTIONS", [1, 5, 10, 25]))
_methods = list(globals().get("METHODS", ["B1", "B4"]))
_cfg = yaml.safe_load(Path("TRAIN/ALT_THREE_SPLITS/configs/baselines_B1_B5.yaml").read_text(encoding="utf-8"))
_ns = (_cfg.get("checkpoints", {}).get("checkpoint_namespace") or "").strip().strip("/")
_base_dir = Path(_cfg["runs_root"]) / _model / _ns if _ns else Path(_cfg["runs_root"]) / _model
_commit_msg = f"chore(runs): sync few-shot matrix ({_model}, seed {_seed}) training logs"

# 5A. Inspect completed few-shot runs & build validation scaling curve
_rows = []
for _pct in _fractions:
    for _m in _methods:
        _rdir = _base_dir / "few_shot" / f"{_m}_pct_{int(_pct):02d}" / f"seed_{_seed}"
        _vp = _rdir / "val_metrics.json"
        if _vp.exists():
            _vd = json.loads(_vp.read_text(encoding="utf-8"))
            _vd = _vd.get("splits", {}).get("validation", _vd)
            _rows.append((_m, int(_pct), _vd))
            print(
                f"{_m} ({_pct:>2}%): docvqa_anls={_vd.get('docvqa_anls', 0.0):.4f} | "
                f"textvqa_acc={_vd.get('textvqa_vqa_accuracy', 0.0):.4f} | "
                f"hm={_vd.get('harmonic_mean', 0.0):.4f}"
            )
        else:
            print(f"{_m} ({_pct:>2}%): val_metrics.json not found yet.")

if _rows:
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        for _m in _methods:
            _pts = sorted([(p, d.get("textvqa_vqa_accuracy", 0.0)) for m, p, d in _rows if m == _m])
            if _pts:
                ax.plot([p[0] for p in _pts], [100.0 * p[1] for p in _pts], marker="o", linewidth=1.8, label=_m)
        ax.set_xscale("log")
        ax.set_xticks(_fractions)
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.set_title(f"Few-Shot Target Adaptation ({_model}, seed={_seed}, validation)")
        ax.set_xlabel("TextVQA Target Fraction (%)")
        ax.set_ylabel("TextVQA VQA-Accuracy (%)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        plt.tight_layout()
        plt.show()
    except Exception:
        pass

"""
    return head + _TRAIN_SYNC_SHARED_TAIL


def _make_sync_cell_for_spec(spec: Dict) -> str:
    fname = spec["filename"]
    if fname.startswith("00_Z0"):
        return CELL_SYNC_LOGS
    if fname.startswith("05_FewShot"):
        return _make_fewshot_inspect_sync_cell()
    if fname.startswith("02_B3"):
        return _make_train_inspect_sync_cell("B3")
    if fname.startswith("03_B5"):
        return _make_train_inspect_sync_cell("B5")
    if fname.startswith("03_B4"):
        return _make_train_inspect_sync_cell("B4")
    if fname.startswith("04_M1"):
        return _make_train_inspect_sync_cell("M1")
    return _make_train_inspect_sync_cell("B1")

CELL_AUTO_DISCONNECT = """# ==============================================================================
# 6. COMPUTE ECONOMY SUMMARY & SAFE DELAYED AUTO-DISCONNECT (300s)
# ==============================================================================
import time

AUTO_DISCONNECT = True            # Automatically release Colab GPU after delay
DISCONNECT_DELAY_SEC = 300        # 5-minute grace window before runtime.unassign()
REQUIRE_EXPLICIT_CONFIRM = True  # True -> manual y/N prompt (blocks unattended runs!)

_prep = STAGE_TIMINGS.get("prep_sec", 0.0) + STAGE_TIMINGS.get("auth_sec", 0.0) + STAGE_TIMINGS.get("snapshot_sec", 0.0)
_train = STAGE_TIMINGS.get("train_sec", 0.0)
_sync = STAGE_TIMINGS.get("sync_sec", 0.0)
_total = max(_prep + _train + _sync, 1e-6)
print(
    f"Compute Summary -> Prep/Snapshot: {_prep:.1f}s | Train/Eval: {_train:.1f}s ({100.0 * _train / _total:.1f}%) "
    f"| Sync: {_sync:.1f}s | Total: {_total:.1f}s | Run Succeeded: {globals().get('RUN_SUCCEEDED', True)}"
)

def _flush_drive_and_unassign():
    try:
        from google.colab import drive
        if Path("/content/drive/MyDrive").exists():
            drive.flush_and_unmount()
            print("Flushed Google Drive buffers.")
    except Exception:
        pass
    try:
        from google.colab import runtime
        print("Disconnecting and unassigning Colab runtime now...")
        runtime.unassign()
    except ImportError:
        print("Not running in Google Colab runtime; skipping runtime.unassign().")

if REQUIRE_EXPLICIT_CONFIRM:
    ans = input("Disconnect Colab runtime now? [y/N]: ").strip().lower()
    if ans in ("y", "yes"):
        _flush_drive_and_unassign()
    else:
        print("Keeping runtime alive.")
elif AUTO_DISCONNECT:
    _state = {"cancelled": False, "now": False}
    try:
        import ipywidgets as widgets
        from IPython.display import display

        _status = widgets.HTML(value=f"<b>Auto-disconnecting in {DISCONNECT_DELAY_SEC}s...</b>")
        _btn_cancel = widgets.Button(description="Cancel Auto-Disconnect", button_style="warning")
        _btn_now = widgets.Button(description="Disconnect Now", button_style="danger")

        def _on_cancel(_):
            _state["cancelled"] = True
            _status.value = "<b>Auto-disconnect cancelled; keeping runtime alive.</b>"

        def _on_now(_):
            _state["now"] = True
            _status.value = "<b>Disconnecting immediately...</b>"

        _btn_cancel.on_click(_on_cancel)
        _btn_now.on_click(_on_now)
        display(widgets.HBox([_btn_cancel, _btn_now, _status]))

        for _rem in range(DISCONNECT_DELAY_SEC, 0, -1):
            if _state["cancelled"] or _state["now"]:
                break
            _status.value = f"<b>Auto-disconnecting in {_rem}s...</b> (click Cancel to keep VM)"
            time.sleep(1)
    except Exception:
        print(f"Auto-disconnecting in {DISCONNECT_DELAY_SEC}s (interrupt cell to cancel)...")
        time.sleep(DISCONNECT_DELAY_SEC)

    if not _state["cancelled"]:
        _flush_drive_and_unassign()
else:
    print("AUTO_DISCONNECT=False; runtime left active.")
"""

NOTEBOOK_SPECS: List[Dict] = [
    {
        "filename": "00_Z0_ZeroShot_and_DomainGap.ipynb",
        "needs_umap": True,
        "include_train_shards": False,
        "include_test_shards": False,
        "title": "# 00 — Z0 Zero-Shot Benchmark & Phase A8/A9 Domain Gap Diagnostics (`SmolVLM-500M` on `NEW_validation`)\n\n"
                 "Evaluates the frozen primary backbone (`HuggingFaceTB/SmolVLM-500M-Base`) strictly on `NEW_validation` "
                 "(no pretraining contamination/purity inference), generates deduplicated 2D UMAP projections (A8), "
                 "and computes balanced RKHS MMD & 5-fold Proxy $\\mathcal{A}$-distance (A9). Supports fast domain-gap-only runs.",
        "run_code": """# ==============================================================================
# 4. RUN Z0 ZERO-SHOT + PHASE A8 UMAP + PHASE A9 MMD / PROXY A-DISTANCE
# ==============================================================================
import sys
import shutil
import time
import traceback
from pathlib import Path
import torch

MODEL_KEY = "smolvlm_500m"            # Strictly SmolVLM-500M-Base on NEW_validation
HARDWARE_PROFILE = "auto"             # Options: "auto", "l4_24gb", "a100_40gb", "g4_96gb", "t4_16gb"

# Execution Mode:
#   - "val_and_domain_gap" (Default): Zero-shot VQA strictly on NEW_validation + Phase A8/A9 Domain Gap
#   - "domain_gap_only"   (Fastest):  Skips VQA text generation & LLM layers; runs UMAP + MMD + Proxy-A on NEW_validation
RUN_MODE = "val_and_domain_gap"

DOMAIN_GAP_SAMPLES = 794              # Balanced unique image_ids/domain on NEW_validation (794 = max DocVQA unique pages)
MAX_EVAL_SAMPLES = None               # None = evaluate all NEW_validation queries (3,141 DocVQA / 2,860 TextVQA)

if RUN_MODE == "domain_gap_only":
    EVAL_SPLITS = []
else:
    EVAL_SPLITS = ["validation"]

cmd = [
    sys.executable, "TRAIN/ALT_THREE_SPLITS/scripts/run_z0_domain_gap.py",
    "--model", MODEL_KEY,
    "--hardware_profile", HARDWARE_PROFILE,
    "--domain_gap_split", "validation",
    "--domain_gap_samples", str(DOMAIN_GAP_SAMPLES),
    "--local_data_dir", str(LOCAL_DATA_DIR),
]
if RUN_MODE == "domain_gap_only":
    cmd.append("--domain_gap_only")
else:
    cmd.extend(["--eval_splits", *EVAL_SPLITS])
if MAX_EVAL_SAMPLES is not None:
    cmd.extend(["--max_eval_samples", str(MAX_EVAL_SAMPLES)])

print("Running:", " ".join(cmd))
_t0 = time.perf_counter()
RUN_SUCCEEDED = False
try:
    run_streamed(cmd)
    RUN_SUCCEEDED = True
except Exception as exc:
    print(f"ERROR during Z0 execution: {exc}")
    traceback.print_exc()
finally:
    STAGE_TIMINGS["train_sec"] = round(time.perf_counter() - _t0, 2)
    if torch.cuda.is_available():
        print(f"Peak CUDA memory: {torch.cuda.max_memory_allocated() / (1024 ** 3):.2f} GB")
    print(f"Stage elapsed: {STAGE_TIMINGS['train_sec']:.1f}s | Success: {RUN_SUCCEEDED}")
""",
    },
    {
        "filename": "01_B1_B2_SingleDomain_LoRA.ipynb",
        "needs_umap": False,
        "include_train_shards": True,
        "include_test_shards": False,
        "title": "# 01 — Single-Domain LoRA Baselines (`B1` Target-Only & `B2` Source-Only)\n\n"
                 "Trains `B1` (TextVQA-only) and `B2` (DocVQA-only), syncing checkpoints to private HF Hub (`gamusa/crossvqa-checkpoints`) and personal Google Drive.",
        "run_code": """# ==============================================================================
# 4. RUN B1 (TEXTVQA-ONLY) OR B2 (DOCVQA-ONLY) BASELINE
# ==============================================================================
import sys
import shutil
import time
import traceback
from pathlib import Path
import torch

EXP = "B1"                       # "B1" (TextVQA) or "B2" (DocVQA)
MODEL_KEY = "smolvlm_500m"       # Primary: "smolvlm_500m" | Scale 2B: "smolvlm_base" | Cross-Arch: "qwen2_vl_2b"
HARDWARE_PROFILE = "auto"        # Options: "auto", "l4_24gb", "a100_40gb", "g4_96gb", "t4_16gb"
SEED = 42                        # Seeds: 42, 123, 999
INCLUDE_OCR = False              # False = Track A (OCR-free primary); True = Track B ablation
SAVE_EVERY_STEPS = 64           # Mid-epoch checkpoint frequency (resilience against Colab disconnects)
MAX_TRAIN_STEPS = None           # Set e.g. 20 for smoke test
MAX_EVAL_SAMPLES = None

cmd = [
    sys.executable, "TRAIN/ALT_THREE_SPLITS/scripts/run_baseline.py",
    "--exp", EXP,
    "--model", MODEL_KEY,
    "--seed", str(SEED),
    "--hardware_profile", HARDWARE_PROFILE,
    "--local_data_dir", str(LOCAL_DATA_DIR),
    "--hf_ckpt_repo", "gamusa/crossvqa-checkpoints",
    "--save_every_steps", str(SAVE_EVERY_STEPS),
    "--resume_from_hub",
]
if GDRIVE_BACKUP_DIR:
    cmd.extend(["--gdrive_backup_dir", GDRIVE_BACKUP_DIR])
if INCLUDE_OCR:
    cmd.append("--include_ocr")
if MAX_TRAIN_STEPS is not None:
    cmd.extend(["--max_train_steps", str(MAX_TRAIN_STEPS)])
if MAX_EVAL_SAMPLES is not None:
    cmd.extend(["--max_eval_samples", str(MAX_EVAL_SAMPLES)])

_t0 = time.perf_counter()
RUN_SUCCEEDED = False
try:
    run_streamed(cmd)
    RUN_SUCCEEDED = True
except Exception as exc:
    print(f"ERROR during {EXP} execution: {exc}")
    traceback.print_exc()
finally:
    STAGE_TIMINGS["train_sec"] = round(time.perf_counter() - _t0, 2)
    if torch.cuda.is_available():
        print(f"Peak CUDA memory: {torch.cuda.max_memory_allocated() / (1024 ** 3):.2f} GB")
    print(f"Stage elapsed: {STAGE_TIMINGS['train_sec']:.1f}s | Success: {RUN_SUCCEEDED}")
""",
    },
    {
        "filename": "02_B3_Joint_MultiDomain_LoRA.ipynb",
        "needs_umap": False,
        "include_train_shards": True,
        "include_test_shards": False,
        "title": "# 02 — Naive Joint Training Baseline (`B3`: DocVQA + TextVQA)\n\n"
                 "Interleaves DocVQA and TextVQA streams 50/50 with a single shared LoRA adapter to measure negative transfer.",
        "run_code": """# ==============================================================================
# 4. RUN B3 (JOINT DOCVQA + TEXTVQA) BASELINE
# ==============================================================================
import sys
import shutil
import time
import traceback
from pathlib import Path
import torch

MODEL_KEY = "smolvlm_500m"       # Primary: "smolvlm_500m" | Scale 2B: "smolvlm_base" | Cross-Arch: "qwen2_vl_2b"
HARDWARE_PROFILE = "auto"        # Options: "auto", "l4_24gb", "a100_40gb", "g4_96gb", "t4_16gb"
SEED = 42
EPOCHS = 1                       # 1 interleaved epoch (~70.8k samples, ~1,106 opt steps) matches 2-ep single-domain budget
SAVE_EVERY_STEPS = 64
MAX_TRAIN_STEPS = None
MAX_EVAL_SAMPLES = None

cmd = [
    sys.executable, "TRAIN/ALT_THREE_SPLITS/scripts/run_baseline.py",
    "--exp", "B3",
    "--model", MODEL_KEY,
    "--seed", str(SEED),
    "--epochs", str(EPOCHS),
    "--hardware_profile", HARDWARE_PROFILE,
    "--local_data_dir", str(LOCAL_DATA_DIR),
    "--hf_ckpt_repo", "gamusa/crossvqa-checkpoints",
    "--save_every_steps", str(SAVE_EVERY_STEPS),
    "--resume_from_hub",
]
if GDRIVE_BACKUP_DIR:
    cmd.extend(["--gdrive_backup_dir", GDRIVE_BACKUP_DIR])
if MAX_TRAIN_STEPS is not None:
    cmd.extend(["--max_train_steps", str(MAX_TRAIN_STEPS)])
if MAX_EVAL_SAMPLES is not None:
    cmd.extend(["--max_eval_samples", str(MAX_EVAL_SAMPLES)])

_t0 = time.perf_counter()
RUN_SUCCEEDED = False
try:
    run_streamed(cmd)
    RUN_SUCCEEDED = True
except Exception as exc:
    print(f"ERROR during B3 execution: {exc}")
    traceback.print_exc()
finally:
    STAGE_TIMINGS["train_sec"] = round(time.perf_counter() - _t0, 2)
    if torch.cuda.is_available():
        print(f"Peak CUDA memory: {torch.cuda.max_memory_allocated() / (1024 ** 3):.2f} GB")
    print(f"Stage elapsed: {STAGE_TIMINGS['train_sec']:.1f}s | Success: {RUN_SUCCEEDED}")
""",
    },
    {
        "filename": "03_B4_B5_Sequential_Transfer.ipynb",
        "needs_umap": False,
        "include_train_shards": True,
        "include_test_shards": False,
        "title": "# 03 — Sequential Transfer Baselines (`B4`: Doc→Text & `B5`: Text→Doc)\n\n"
                 "Automatically restores Stage-1 checkpoints (`B2` for `B4`, `B1` for `B5`) from private HF Hub or Google Drive and runs Stage-2 fine-tuning to measure catastrophic forgetting.",
        "run_code": """# ==============================================================================
# 4. RUN B4 (DOC -> TEXT) OR B5 (TEXT -> DOC) SEQUENTIAL TRANSFER
# ==============================================================================
import sys
import shutil
import time
import traceback
from pathlib import Path
import torch

EXP = "B4"                       # "B4" (Doc->Text) or "B5" (Text->Doc)
MODEL_KEY = "smolvlm_500m"       # Primary: "smolvlm_500m" | Scale 2B: "smolvlm_base" | Cross-Arch: "qwen2_vl_2b"
HARDWARE_PROFILE = "auto"        # Options: "auto", "l4_24gb", "a100_40gb", "g4_96gb", "t4_16gb"
SEED = 42
SAVE_EVERY_STEPS = 64
MAX_TRAIN_STEPS = None
MAX_EVAL_SAMPLES = None

cmd = [
    sys.executable, "TRAIN/ALT_THREE_SPLITS/scripts/run_baseline.py",
    "--exp", EXP,
    "--model", MODEL_KEY,
    "--seed", str(SEED),
    "--hardware_profile", HARDWARE_PROFILE,
    "--local_data_dir", str(LOCAL_DATA_DIR),
    "--hf_ckpt_repo", "gamusa/crossvqa-checkpoints",
    "--save_every_steps", str(SAVE_EVERY_STEPS),
    "--resume_from_hub",
]
if GDRIVE_BACKUP_DIR:
    cmd.extend(["--gdrive_backup_dir", GDRIVE_BACKUP_DIR])
if MAX_TRAIN_STEPS is not None:
    cmd.extend(["--max_train_steps", str(MAX_TRAIN_STEPS)])
if MAX_EVAL_SAMPLES is not None:
    cmd.extend(["--max_eval_samples", str(MAX_EVAL_SAMPLES)])

_t0 = time.perf_counter()
RUN_SUCCEEDED = False
try:
    run_streamed(cmd)
    RUN_SUCCEEDED = True
except Exception as exc:
    print(f"ERROR during {EXP} execution: {exc}")
    traceback.print_exc()
finally:
    STAGE_TIMINGS["train_sec"] = round(time.perf_counter() - _t0, 2)
    if torch.cuda.is_available():
        print(f"Peak CUDA memory: {torch.cuda.max_memory_allocated() / (1024 ** 3):.2f} GB")
    print(f"Stage elapsed: {STAGE_TIMINGS['train_sec']:.1f}s | Success: {RUN_SUCCEEDED}")
""",
    },
    {
        "filename": "04_M1_M3_CrossVQA_Proposed.ipynb",
        "needs_umap": False,
        "include_train_shards": True,
        "include_test_shards": True,
        "title": "# 04 — CrossVQA Independent Dual-LoRA Hard Router (`B6`) & Proposed Dual-LoRA + Soft Router (`M1`)\n\n"
                 "Prioritized thesis pipeline: trains `B6` (independent `B2` Doc + `B1` Scene LoRAs + Hard Router) and `M1` "
                 "(Dual Domain-Specific LoRA + Soft Router initialized from `B2` with 1:4 Doc anchor replay), then evaluates "
                 "`B6`, `B6_soft`, `M1`, and `M1_hard` on `NEW_validation` and held-out `NEW_test`. (`M2`/`M3` prototypes omitted from GPU run queue per final scope.)",
        "run_code": """# ==============================================================================
# 4. RUN B6 (HARD ROUTER) & M1 (PROPOSED DUAL-LORA + SOFT ROUTER) + EVAL
# ==============================================================================
import sys
import shutil
import time
import traceback
from pathlib import Path
import torch

RUN_QUEUE = ["B6", "M1"]         # Prioritized order: B6 (~40m L4) -> M1 (~8-10h L4 / ~4-5h A100)
EXP = RUN_QUEUE[-1]              # Track primary target for downstream inspection cell
MODEL_KEY = "smolvlm_500m"
HARDWARE_PROFILE = "auto"        # Options: "auto", "l4_24gb", "a100_40gb", "g4_96gb", "t4_16gb"
SEED = 42
ALIGN_TYPE = "none"
INCLUDE_OCR = False
SKIP_STAGE1_IF_CACHED = True     # Initializes A_doc (and warm-starts M1 A_scene) directly from B2_source_only/best
EVAL_AFTER_TRAIN = True          # Evaluates B6, B6_soft, M1, M1_hard on NEW_test & routing ablations on NEW_validation
SAVE_EVERY_STEPS = 64
MAX_TRAIN_STEPS = None
MAX_EVAL_SAMPLES = None

_t0 = time.perf_counter()
RUN_SUCCEEDED = False
try:
    for _cur_exp in RUN_QUEUE:
        EXP = _cur_exp
        cmd = [
            sys.executable, "TRAIN/ALT_THREE_SPLITS/scripts/run_crossvqa.py",
            "--exp", _cur_exp,
            "--model", MODEL_KEY,
            "--seed", str(SEED),
            "--align_type", ALIGN_TYPE,
            "--hardware_profile", HARDWARE_PROFILE,
            "--local_data_dir", str(LOCAL_DATA_DIR),
            "--hf_ckpt_repo", "gamusa/crossvqa-checkpoints",
            "--save_every_steps", str(SAVE_EVERY_STEPS),
            "--resume_from_hub",
        ]
        if SKIP_STAGE1_IF_CACHED:
            cmd.append("--skip_stage1")
        if GDRIVE_BACKUP_DIR:
            cmd.extend(["--gdrive_backup_dir", GDRIVE_BACKUP_DIR])
        if INCLUDE_OCR:
            cmd.append("--include_ocr")
        if MAX_TRAIN_STEPS is not None:
            cmd.extend(["--max_train_steps", str(MAX_TRAIN_STEPS)])
        if MAX_EVAL_SAMPLES is not None:
            cmd.extend(["--max_eval_samples", str(MAX_EVAL_SAMPLES)])
        print(f"\\n>>> Executing {_cur_exp} ({MODEL_KEY}, seed={SEED})...")
        run_streamed(cmd)

    if EVAL_AFTER_TRAIN:
        eval_test_cmd = [
            sys.executable, "TRAIN/ALT_THREE_SPLITS/scripts/eval_test_checkpoints.py",
            "--model", MODEL_KEY,
            "--seed", str(SEED),
            "--exps", "B6", "B6_soft", "M1", "M1_hard",
            "--eval_split", "test",
            "--hardware_profile", HARDWARE_PROFILE,
            "--local_data_dir", str(LOCAL_DATA_DIR),
            "--hf_ckpt_repo", "gamusa/crossvqa-checkpoints",
            "--skip_missing",
        ]
        if GDRIVE_BACKUP_DIR:
            eval_test_cmd.extend(["--gdrive_backup_dir", GDRIVE_BACKUP_DIR])
        if MAX_EVAL_SAMPLES is not None:
            eval_test_cmd.extend(["--max_eval_samples", str(MAX_EVAL_SAMPLES)])
        print("\\n>>> Running NEW_test Evaluation (B6, B6_soft, M1, M1_hard)...")
        run_streamed(eval_test_cmd)

        eval_val_ablation_cmd = [
            sys.executable, "TRAIN/ALT_THREE_SPLITS/scripts/eval_test_checkpoints.py",
            "--model", MODEL_KEY,
            "--seed", str(SEED),
            "--exps", "B6_soft", "M1_hard",
            "--eval_split", "validation",
            "--hardware_profile", HARDWARE_PROFILE,
            "--local_data_dir", str(LOCAL_DATA_DIR),
            "--hf_ckpt_repo", "gamusa/crossvqa-checkpoints",
            "--skip_missing",
        ]
        if GDRIVE_BACKUP_DIR:
            eval_val_ablation_cmd.extend(["--gdrive_backup_dir", GDRIVE_BACKUP_DIR])
        if MAX_EVAL_SAMPLES is not None:
            eval_val_ablation_cmd.extend(["--max_eval_samples", str(MAX_EVAL_SAMPLES)])
        print("\\n>>> Running NEW_validation Routing Ablation Evaluation (B6_soft, M1_hard)...")
        run_streamed(eval_val_ablation_cmd)

    RUN_SUCCEEDED = True
except Exception as exc:
    print(f"ERROR during {EXP} execution: {exc}")
    traceback.print_exc()
finally:
    STAGE_TIMINGS["train_sec"] = round(time.perf_counter() - _t0, 2)
    if torch.cuda.is_available():
        print(f"Peak CUDA memory: {torch.cuda.max_memory_allocated() / (1024 ** 3):.2f} GB")
    print(f"Stage elapsed: {STAGE_TIMINGS['train_sec']:.1f}s | Success: {RUN_SUCCEEDED}")
""",
    },
    {
        "filename": "05_FewShot_Scaling_Matrix.ipynb",
        "needs_umap": False,
        "include_train_shards": True,
        "include_test_shards": False,
        "title": "# 05 — Few-Shot Target Scaling Matrix (`1%`, `5%`, `10%`, `25%` TextVQA — Hypothesis H4)\n\n"
                 "Evaluates `B1` and `B4` across nested `image_id`-grouped stratified TextVQA subsets (`M2` deferred to Future Work in 2-week plan).",
        "run_code": """# ==============================================================================
# 4. RUN FEW-SHOT SCALING MATRIX (1%, 5%, 10%, 25%)
# ==============================================================================
import sys
import shutil
import time
import traceback
from pathlib import Path
import torch

MODEL_KEY = "smolvlm_500m"       # Primary full-matrix backbone for Hypothesis H4
HARDWARE_PROFILE = "auto"        # Options: "auto", "l4_24gb", "a100_40gb", "g4_96gb", "t4_16gb"
SEED = 42
FRACTIONS = [1, 5, 10, 25]
METHODS = ["B1", "B4"]           # Add "M2" only if executing deferred Dual-LoRA prototype
SAVE_EVERY_STEPS = 64
MAX_TRAIN_STEPS = None
MAX_EVAL_SAMPLES = None

_t0 = time.perf_counter()
RUN_SUCCEEDED = False
try:
    for pct in FRACTIONS:
        for method in METHODS:
            script = "run_crossvqa.py" if method.startswith("M") else "run_baseline.py"
            cmd = [
                sys.executable, f"TRAIN/ALT_THREE_SPLITS/scripts/{script}",
                "--exp", method,
                "--model", MODEL_KEY,
                "--seed", str(SEED),
                "--few_shot_pct", str(pct),
                "--hardware_profile", HARDWARE_PROFILE,
                "--local_data_dir", str(LOCAL_DATA_DIR),
                "--hf_ckpt_repo", "gamusa/crossvqa-checkpoints",
                "--save_every_steps", str(SAVE_EVERY_STEPS),
                "--resume_from_hub",
            ]
            if method == "M2":
                cmd.append("--skip_stage1")
            if GDRIVE_BACKUP_DIR:
                cmd.extend(["--gdrive_backup_dir", GDRIVE_BACKUP_DIR])
            if MAX_TRAIN_STEPS is not None:
                cmd.extend(["--max_train_steps", str(MAX_TRAIN_STEPS)])
            if MAX_EVAL_SAMPLES is not None:
                cmd.extend(["--max_eval_samples", str(MAX_EVAL_SAMPLES)])
            print(f"\\n>>> Running {method} at {pct}% target TextVQA...")
            run_streamed(cmd)
            if GDRIVE_BACKUP_DIR:
                _drive_runs = Path(GDRIVE_BACKUP_DIR) / "runs_logs"
                _drive_runs.mkdir(parents=True, exist_ok=True)
                shutil.copytree(
                    "TRAIN/ALT_THREE_SPLITS/runs",
                    _drive_runs,
                    dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("checkpoints", "*.safetensors", "*.pt", "*.pth", "*.bin", "*.ckpt"),
                )
    RUN_SUCCEEDED = True
except Exception as exc:
    print(f"ERROR during few-shot matrix execution: {exc}")
    traceback.print_exc()
finally:
    STAGE_TIMINGS["train_sec"] = round(time.perf_counter() - _t0, 2)
    if torch.cuda.is_available():
        print(f"Peak CUDA memory: {torch.cuda.max_memory_allocated() / (1024 ** 3):.2f} GB")
    print(f"Stage elapsed: {STAGE_TIMINGS['train_sec']:.1f}s | Success: {RUN_SUCCEEDED}")
""",
    },
]


def build_notebook(spec: Dict) -> Dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.10.0"},
            "accelerator": "GPU",
        },
        "cells": [
            _md_cell(spec["title"]),
            _code_cell(_make_bootstrap_cell(needs_umap=bool(spec.get("needs_umap", False)))),
            _code_cell(CELL_AUTH_AND_DRIVE),
            _code_cell(
                _make_snapshot_cell(
                    include_train=bool(spec.get("include_train_shards", True)),
                    include_test=bool(spec.get("include_test_shards", False)),
                )
            ),
            _code_cell(spec["run_code"]),
            _code_cell(_make_sync_cell_for_spec(spec)),
            _code_cell(CELL_AUTO_DISCONNECT),
        ],
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for spec in NOTEBOOK_SPECS:
        nb_path = OUT_DIR / spec["filename"]
        nb_obj = build_notebook(spec)
        nb_path.write_text(json.dumps(nb_obj, indent=2), encoding="utf-8")
        print(f"Generated {nb_path}")


if __name__ == "__main__":
    main()
