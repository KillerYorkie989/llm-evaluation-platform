"""Drive the real Streamlit dashboard with Chromium and capture screenshots of the mock workflow.

Development tool only (Playwright is a dev dependency). Uses a temporary SQLite database, so the
project's data/evals.db is not touched. Every experiment shown is a MOCK experiment.

Usage:
    uv run playwright install chromium   # once
    uv run python scripts/capture_screenshots.py [--out-dir docs/screenshots] [--port 8511]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import Page, expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "src" / "llm_evaluation_platform" / "dashboard" / "app.py"


def wait_for_http(url: str, timeout_s: float = 60) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:  # noqa: S310 (local URL)
                if resp.status == 200:
                    return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError(f"Streamlit did not start at {url}")


def sidebar(page: Page, label: str) -> None:
    page.locator('[data-testid="stSidebar"]').get_by_text(label, exact=True).click()


def capture(out_dir: Path, port: int) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="llm-eval-screens-"))
    env = {
        **os.environ,
        "LLM_EVAL_DB": str(tmp / "screens.db"),
        "LLM_EVAL_ENABLE_LIVE": "false",
        "PYTHONUNBUFFERED": "1",
    }
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(APP),
            "--server.headless",
            "true",
            "--server.port",
            str(port),
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"http://localhost:{port}"
    written: dict[str, str] = {}
    try:
        wait_for_http(url)
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": 1400, "height": 1000})
            page.goto(url)
            expect(page.get_by_text("Overview", exact=True).first).to_be_visible(timeout=60_000)

            # 1. Overview: run the deterministic mock demonstration through the UI.
            page.get_by_role("button", name="Run mock demonstration (dev split)").click()
            expect(page.get_by_text("Finished:", exact=False)).to_be_visible(timeout=180_000)
            expect(page.get_by_text("MOCK RESULTS", exact=False).first).to_be_visible(
                timeout=60_000
            )
            written["dashboard"] = str(out_dir / "dashboard.png")
            page.screenshot(path=written["dashboard"], full_page=True)

            # 2. Model comparison: accuracy, CIs, pairwise results.
            sidebar(page, "Model Comparison")
            expect(page.get_by_text("Pairwise comparisons", exact=False)).to_be_visible(
                timeout=60_000
            )
            written["model-comparison"] = str(out_dir / "model-comparison.png")
            page.screenshot(path=written["model-comparison"], full_page=True)

            # 3. Individual and failed test results.
            page.get_by_text("Individual test results", exact=True).scroll_into_view_if_needed()
            written["evaluation-results"] = str(out_dir / "evaluation-results.png")
            page.screenshot(path=written["evaluation-results"], full_page=False)

            # 4. Human review: verify the blinded layout and validation. No review is submitted,
            #    so no human scores are created by this script.
            sidebar(page, "Human Review")
            expect(page.get_by_text("Original question or task", exact=False)).to_be_visible(
                timeout=60_000
            )
            # Wait until Streamlit has finished rendering the new section (no stale elements left).
            expect(page.locator('[data-stale="true"]')).to_have_count(0, timeout=60_000)
            page.wait_for_timeout(1500)
            main_text = page.locator('[data-testid="stMain"]').inner_text()
            for leaked in ("mock-", "simulated-", "sim-", "judge-"):
                if leaked in main_text:
                    i = main_text.index(leaked)
                    raise AssertionError(
                        f"blinding failure: {leaked!r} visible near: {main_text[max(0, i - 80) : i + 40]!r}"
                    )
            page.get_by_role("button", name="9. Submit review").click()
            expect(page.get_by_text("Reviewer name is required.", exact=False)).to_be_visible(
                timeout=60_000
            )
            # Streamlit scrolls inside its own container, so use a viewport tall enough for the
            # whole review item (sections 1 to 9) to appear in one screenshot.
            page.set_viewport_size({"width": 1400, "height": 3000})
            page.evaluate("document.querySelector('[data-testid=\"stMain\"]')?.scrollTo(0, 0)")
            page.wait_for_timeout(800)
            written["human-review"] = str(out_dir / "human-review.png")
            page.screenshot(path=written["human-review"], full_page=False)
            page.set_viewport_size({"width": 1400, "height": 1000})

            # 5. Statistical analysis.
            sidebar(page, "Statistical Analysis")
            expect(page.get_by_text("Holm", exact=False).first).to_be_visible(timeout=60_000)
            written["statistical-analysis"] = str(out_dir / "statistical-analysis.png")
            page.screenshot(path=written["statistical-analysis"], full_page=True)

            # 6. Reports and exports: download the JSON report and check it parses.
            sidebar(page, "Reports and Exports")
            with page.expect_download(timeout=60_000) as dl:
                page.get_by_role("button", name="Download report (JSON)").click()
            report_path = tmp / "downloaded-report.json"
            dl.value.save_as(report_path)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            assert report["experiment"]["mode"] == "mock", "exported report must be labelled mock"
            written["report_export_check"] = (
                f"ok: {len(report['models'])} models, status={report['experiment']['status']}"
            )
            browser.close()
    finally:
        server.terminate()
        server.wait(timeout=30)
    return written


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(ROOT / "docs" / "screenshots"))
    parser.add_argument("--port", type=int, default=8511)
    args = parser.parse_args()
    result = capture(Path(args.out_dir), args.port)
    for key, value in result.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
