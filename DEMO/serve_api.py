"""
CrossVQA Phase 2 FastAPI / Uvicorn launcher (standalone REST or unified FastAPI + Gradio).

Usage:
    python DEMO/serve_api.py
    python DEMO/serve_api.py --host 0.0.0.0 --port 8000 --preload B4 --mount-gradio
    uvicorn DEMO.serve_api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional, Sequence

_THIS_FILE = Path(__file__).resolve()
_DEMO_DIR = _THIS_FILE.parent
_CANDIDATE_ROOT = _DEMO_DIR.parent if (_DEMO_DIR.parent / "DEMO" / "configs").is_dir() else _DEMO_DIR
if str(_CANDIDATE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CANDIDATE_ROOT))

from DEMO.core.settings import DemoSettings, ensure_safe_hf_env  # noqa: E402

ensure_safe_hf_env()

import uvicorn  # noqa: E402
from DEMO.api.main import create_app  # noqa: E402


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the CrossVQA Phase 2 FastAPI server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (use 0.0.0.0 inside Docker/Cloud).")
    parser.add_argument("--port", type=int, default=8000, help="Server port.")
    parser.add_argument("--device", default=None, help="Device override ('cpu', 'cuda', or 'auto').")
    parser.add_argument("--longest-edge", type=int, default=None, help="SmolVLM longest_edge override.")
    parser.add_argument("--preload", nargs="*", default=None, help="Adapter keys to preload on startup (e.g. B4 B3).")
    parser.add_argument(
        "--mount-gradio",
        action="store_true",
        help="Mount the Gradio UI at '/' alongside FastAPI '/v1/*' and '/docs'.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    settings = DemoSettings.from_env(
        device_override=args.device,
        longest_edge_override=args.longest_edge,
        preload_override=args.preload,
    )
    app_instance = create_app(
        settings=settings,
        preload_models=settings.preload_models,
        mount_gradio=args.mount_gradio,
    )
    uvicorn.run(app_instance, host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
elif __name__ in ("serve_api", "DEMO.serve_api") and os.environ.get("CROSSVQA_ASGI_AUTOAPP", "1") == "1":
    # Allows `uvicorn serve_api:app` (Docker) or `uvicorn DEMO.serve_api:app` (monorepo)
    app = create_app()
