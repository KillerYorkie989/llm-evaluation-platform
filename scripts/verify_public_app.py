"""Browser verification of the public read-only dashboard, with no API credentials and no outbound network.

Development tool. Starts the public Streamlit app with a clean environment (no provider keys),
blocks every request that is not to localhost, walks each section, checks that no exception is
rendered, and writes screenshots and a JSON report. It never touches data/evals.db or results/private.

Usage:
    uv run python scripts/verify_public_app.py [--port 8611] [--out-dir docs/screenshots/public]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "src" / "llm_evaluation_platform" / "dashboard" / "public_app.py"
CLEAN_ENV_KEYS = ("PATH", "HOME", "LANG", "TMPDIR", "SYSTEMROOT")


def wait_for_http(url: str, timeout_s: float = 90) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:  # noqa: S310 (localhost)
                if resp.status == 200:
                    return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError(f"public app did not start at {url}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8611)
    ap.add_argument("--out-dir", default=str(ROOT / "docs" / "screenshots" / "public"))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    url = f"http://localhost:{args.port}"

    env = {k: os.environ[k] for k in CLEAN_ENV_KEYS if k in os.environ}
    env.update({"PYTHONUNBUFFERED": "1", "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false"})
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
            str(args.port),
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    report: dict = {
        "app": "public_app.py",
        "url": url,
        "env_has_provider_keys": any(k.endswith("_API_KEY") for k in env),
        "external_requests_blocked": [],
        "sections": {},
        "errors": [],
    }
    try:
        wait_for_http(url)
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1440, "height": 1000})

            def route(r):
                if (
                    r.request.url.startswith(url)
                    or r.request.url.startswith(f"ws://localhost:{args.port}")
                    or r.request.url.startswith("data:")
                    or r.request.url.startswith("blob:")
                ):
                    return r.continue_()
                report["external_requests_blocked"].append(r.request.url)
                return r.abort()

            page.route("**/*", route)
            page.goto(url, wait_until="networkidle")
            page.wait_for_selector('[data-testid="stSidebar"]', timeout=60000)

            # Each section must show its required wording (checked as page text).
            sections = [
                (
                    "Overview",
                    "overview",
                    "Project 1: LLM evaluation benchmark",
                    ["Genuine historical results", "Mock demonstration"],
                ),
                (
                    "Historical benchmark (live results)",
                    "historical",
                    "Historical benchmark (genuine live results)",
                    ["Genuine historical results", "0.654", "0.846"],
                ),
                (
                    "Human-judge agreement",
                    "human_agreement",
                    "Human-judge agreement",
                    ["One human reviewer", "Reviewer identity is withheld"],
                ),
                (
                    "Mock demonstration (simulated)",
                    "mock_demo",
                    "Mock demonstration (simulated)",
                    ["SIMULATED RESULTS"],
                ),
                (
                    "Method and limitations",
                    "method",
                    "Method and limitations",
                    ["Known duplicate", "Privacy"],
                ),
            ]
            for label, slug, heading, required in sections:
                page.locator('[data-testid="stSidebar"]').get_by_text(label, exact=True).click()
                page.get_by_role("heading", name=heading).first.wait_for(timeout=60000)
                page.wait_for_load_state("networkidle")
                time.sleep(1.5)
                exceptions = page.locator('[data-testid="stException"]').count()
                body = page.inner_text("body")
                missing = [text for text in required if text not in body]
                report["sections"][slug] = {
                    "exceptions": exceptions,
                    "heading_visible": True,
                    "required_text_missing": missing,
                }
                page.screenshot(path=str(out_dir / f"{slug}.png"), full_page=True)

            # Historical numbers must come from the sanitized summary
            page.locator('[data-testid="stSidebar"]').get_by_text(
                sections[1][0], exact=True
            ).click()
            page.get_by_role("heading", name=sections[1][2]).first.wait_for(timeout=60000)
            time.sleep(1)
            hist_text = page.inner_text("body")
            report["historical_shows_expected_values"] = {
                "0.654_claude_accuracy": "0.654" in hist_text,
                "0.846_gpt_accuracy": "0.846" in hist_text,
                "mcnemar_p_0.0625": "0.0625" in hist_text,
            }

            # Mock demonstration must run without keys and show simulated labels
            page.locator('[data-testid="stSidebar"]').get_by_text(
                sections[3][0], exact=True
            ).click()
            page.get_by_role("heading", name=sections[3][2]).first.wait_for(timeout=60000)
            page.get_by_role("button", name="Run mock demonstration (dev split)").click()
            page.get_by_text("Finished:", exact=False).first.wait_for(timeout=180000)
            time.sleep(1)
            report["mock_demo_completed"] = True
            report["sections"]["mock_demo"]["exceptions_after_run"] = page.locator(
                '[data-testid="stException"]'
            ).count()
            page.screenshot(path=str(out_dir / "mock_demo_after_run.png"), full_page=True)
            browser.close()
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()

    total_exc = sum(s["exceptions"] for s in report["sections"].values()) + report["sections"][
        "mock_demo"
    ].get("exceptions_after_run", 0)
    all_required_present = all(
        not s.get("required_text_missing") for s in report["sections"].values()
    )
    report["passed"] = (
        total_exc == 0
        and not report["external_requests_blocked"]
        and report["mock_demo_completed"]
        and all(report["historical_shows_expected_values"].values())
        and all_required_present
        and not report["env_has_provider_keys"]
    )
    (ROOT / "docs" / "browser-verification.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "exceptions": total_exc,
                "blocked_external_requests": len(report["external_requests_blocked"]),
            },
            indent=2,
        )
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
