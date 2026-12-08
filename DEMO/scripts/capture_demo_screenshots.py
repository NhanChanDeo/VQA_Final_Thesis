"""
Deterministic Playwright screenshot capture for the CrossVQA unified Gradio + FastAPI demo.

Prerequisites:
  - Running server at --base-url (e.g., `python DEMO/serve_api.py --host 127.0.0.1 --port 8000 --preload B4 --mount-gradio`)
  - Playwright + Chromium or Edge installed (`playwright` in active Python env)

Usage:
  python DEMO/scripts/capture_demo_screenshots.py --base-url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence

_THIS_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parents[2]


def _wait_for_server_ready(base_url: str, timeout_s: float = 90.0) -> None:
    health_url = base_url.rstrip("/") + "/health"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=3) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError(f"Server at {health_url} did not become ready within {timeout_s}s.")


def _wait_for_active_images_loaded(tabpanel, timeout_ms: int = 15000) -> None:
    tabpanel.locator("img").first.wait_for(state="visible", timeout=timeout_ms)
    deadline = time.time() + (timeout_ms / 1000.0)
    while time.time() < deadline:
        all_ok = tabpanel.evaluate(
            """(el) => {
                const imgs = Array.from(el.querySelectorAll('img'));
                return imgs.length > 0 && imgs.every(i => i.complete && i.naturalWidth > 0);
            }"""
        )
        if all_ok:
            return
        time.sleep(0.25)


def capture_all_screenshots(
    base_url: str,
    doc_img: Path,
    scene_img: Path,
    out_dir: Path,
    question: str,
    ground_truths: str,
) -> Dict[str, str]:
    from playwright.sync_api import sync_playwright

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, str] = {}

    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(headless=True)
        except Exception:
            browser = p.chromium.launch(headless=True, channel="msedge")

        context = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=2)
        page = context.new_page()
        page.set_default_timeout(120000)

        # 0. Wait for server & Hub status banner
        _wait_for_server_ready(base_url, timeout_s=90.0)
        page.goto(base_url.rstrip("/") + "/", wait_until="domcontentloaded")
        page.get_by_text("gamusa/crossvqa-checkpoints").first.wait_for(state="visible", timeout=60000)
        page.get_by_text("Loaded in memory").first.wait_for(state="visible", timeout=60000)

        # 1. Tab 1 — Interactive VQA (upload DocVQA then TextVQA so Last-5 Recent strip shows 2 items)
        tab1 = page.get_by_role("tabpanel")
        file_input = tab1.locator("input[type='file']").first
        file_input.set_input_files(str(doc_img))
        time.sleep(1.5)
        # Clear/replace with scene_img so both appear in Recent Images
        clear_btn = tab1.locator("button[aria-label='Clear'], button[title='Clear']").first
        if clear_btn.count() > 0:
            clear_btn.click()
            time.sleep(0.5)
        tab1.locator("input[type='file']").first.set_input_files(str(scene_img))
        time.sleep(1.5)

        tab1.get_by_label("Question").fill(question)
        tab1.get_by_role("button", name="Advanced Inference & Scoring Options").click()
        tab1.get_by_label("Optional Ground-Truth Answers (separate multiple answers with '|')").fill(ground_truths)
        tab1.get_by_role("button", name="Run VQA Inference").click()
        tab1.get_by_text("Inference Latency:").wait_for(state="visible", timeout=120000)
        time.sleep(0.8)

        p_tab1 = out_dir / "tab1_single_vqa.png"
        page.screenshot(path=str(p_tab1), full_page=True)
        saved["tab1"] = p_tab1.relative_to(_PROJECT_ROOT).as_posix()

        # 2. Tab 2 — Cross-Domain Arena (image retained automatically across tabs)
        page.get_by_role("tab", name="2. Cross-Domain Arena").click()
        time.sleep(1.0)
        tab2 = page.get_by_role("tabpanel")
        _wait_for_active_images_loaded(tab2)
        tab2.get_by_label("Question").fill(question)
        tab2.get_by_label("Optional Ground-Truth Answers (separate with '|')").fill(ground_truths)
        tab2.get_by_role("button", name="Run Side-by-Side Comparison").click()
        tab2.get_by_text("Completed 5 runs").wait_for(state="visible", timeout=180000)
        time.sleep(0.8)

        p_tab2 = out_dir / "tab2_arena.png"
        page.screenshot(path=str(p_tab2), full_page=True)
        saved["tab2"] = p_tab2.relative_to(_PROJECT_ROOT).as_posix()

        # 3. Tab 3 — Few-Shot Scaling (B1 vs B4 across 1%, 5%, 10%, 25%, 100%)
        page.get_by_role("tab", name="3. Few-Shot Scaling").click()
        time.sleep(1.0)
        tab3 = page.get_by_role("tabpanel")
        _wait_for_active_images_loaded(tab3)
        tab3.get_by_label("Question").fill(question)
        tab3.get_by_label("Optional Ground-Truth Answers (separate with '|')").fill(ground_truths)
        for pct in ("1%", "5%", "10%", "25%", "100%"):
            cb = tab3.get_by_label(pct, exact=True)
            if not cb.is_checked():
                cb.check()
        tab3.get_by_role("button", name="Run Few-Shot Scaling Comparison").click()

        # Wait until 5 non-empty result rows with OK status appear in table
        deadline = time.time() + 180.0
        while time.time() < deadline:
            ready = tab3.evaluate(
                """(el) => {
                    const rows = Array.from(el.querySelectorAll('table tbody tr'));
                    if (rows.length < 5) return false;
                    return rows.every(r => {
                        const cells = Array.from(r.querySelectorAll('td'));
                        return cells.length >= 8 && cells[7].innerText.trim() === 'OK';
                    });
                }"""
            )
            if ready:
                break
            time.sleep(0.5)
        time.sleep(0.8)

        p_tab3 = out_dir / "tab3_few_shot.png"
        page.screenshot(path=str(p_tab3), full_page=True)
        saved["tab3"] = p_tab3.relative_to(_PROJECT_ROOT).as_posix()

        # 4. Tab 4 — Thesis Benchmark Dashboard
        page.get_by_role("tab", name="4. Thesis Benchmark Dashboard").click()
        tab4 = page.get_by_role("tabpanel")
        tab4.get_by_text("Phase A8/A9 Zero-Shot Latent Domain Gap").wait_for(state="visible", timeout=30000)
        _wait_for_active_images_loaded(tab4, timeout_ms=30000)
        time.sleep(0.8)

        p_tab4 = out_dir / "tab4_benchmarks.png"
        page.screenshot(path=str(p_tab4), full_page=True)
        saved["tab4"] = p_tab4.relative_to(_PROJECT_ROOT).as_posix()

        # 5. FastAPI Swagger UI (/docs)
        page.goto(base_url.rstrip("/") + "/docs", wait_until="domcontentloaded")
        page.get_by_text("CrossVQA Inference API").first.wait_for(state="visible", timeout=30000)
        page.get_by_text("/v1/predict").first.wait_for(state="visible", timeout=30000)
        time.sleep(1.0)

        p_docs = out_dir / "fastapi_swagger_docs.png"
        page.screenshot(path=str(p_docs), full_page=True)
        saved["swagger"] = p_docs.relative_to(_PROJECT_ROOT).as_posix()

        browser.close()

    return saved


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture 5 full-page screenshots of CrossVQA unified demo.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--doc-image", default="DEMO/.cache/demo_inputs/docvqa/docvqa_740.png")
    parser.add_argument("--scene-image", default="DEMO/.cache/demo_inputs/textvqa/textvqa_680.png")
    parser.add_argument("--out-dir", default="DEMO/assets/screenshots")
    parser.add_argument("--question", default="what company is mentioned on the cargo label?")
    parser.add_argument("--ground-truths", default="schenker | schenker | schenker")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    saved = capture_all_screenshots(
        base_url=args.base_url,
        doc_img=_PROJECT_ROOT / args.doc_image,
        scene_img=_PROJECT_ROOT / args.scene_image,
        out_dir=_PROJECT_ROOT / args.out_dir,
        question=args.question,
        ground_truths=args.ground_truths,
    )
    print(json.dumps(saved, indent=2))


if __name__ == "__main__":
    main()
