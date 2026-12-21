"""Public, read-only deployment of the Project 1 evaluation dashboard.

Guarantees (enforced in code and tested):
- Never opens the owner database (data/evals.db) or any results/private file.
- Never reads .env or provider API keys, and never constructs a live provider.
- Historical results come only from sanitized aggregate files in results/.
- The mock demonstration runs against a throwaway database in a temporary directory.
- Reviewer identities and raw live responses are never displayed.

Run locally:  uv run streamlit run src/llm_evaluation_platform/dashboard/public_app.py
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[3]
# Let the app run from a plain checkout (for example Streamlit Community Cloud) without an install step.
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from llm_evaluation_platform.config import Settings  # noqa: E402
from llm_evaluation_platform.demo import run_demo  # noqa: E402
from llm_evaluation_platform.persistence.db import Store  # noqa: E402
from llm_evaluation_platform.providers.registry import ProviderRegistry  # noqa: E402
from llm_evaluation_platform.reporting import build_report  # noqa: E402

SUMMARY_PATH = REPO_ROOT / "results" / "benchmark-summary.json"
AGREEMENT_PATH = REPO_ROOT / "results" / "public" / "p1-human-agreement.json"
EXPERIMENT_ID = "ac655020-19b3-409e-9429-2585f129d76d"

SECTIONS = [
    "Overview",
    "Historical benchmark (live results)",
    "Human-judge agreement",
    "Mock demonstration (simulated)",
    "Method and limitations",
]


@st.cache_data
def load_summary() -> dict:
    return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_agreement() -> dict:
    return json.loads(AGREEMENT_PATH.read_text(encoding="utf-8"))


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def overview() -> None:
    st.header("Project 1: LLM evaluation benchmark")
    st.success(
        "Genuine historical results: live provider calls made in a single controlled experiment. "
        "This public deployment shows sanitized aggregates only and cannot make live calls."
    )
    st.info(
        "Mock demonstration: deterministic simulated providers. Its numbers are not measurements of any model."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Held-out cases", 26)
    c2.metric("Human-reviewed responses", 12)
    c3.metric("Live requests in experiment", 78)
    st.markdown(
        "Two models were compared on an original, project-authored held-out set. Accuracy uses a "
        "conservative rule where failures count as incorrect. An LLM rubric judge and a pairwise judge "
        "were applied, and a single human reviewer scored a 12-response sample. The results are exploratory: "
        "the sample is small and the evidence does not establish a ranking of the two models."
    )
    st.caption(f"Historical experiment reference: {EXPERIMENT_ID}")


def historical() -> None:
    st.header("Historical benchmark (genuine live results)")
    st.success(
        "Genuine historical results: sanitized aggregates from the completed live experiment. No raw responses are shown."
    )
    s = load_summary()
    rows = []
    for m in s["models"].values():
        rows.append(
            {
                "model": m["model_identifier"],
                "accuracy (conservative)": m["accuracy_conservative"],
                "ci_low": m["ci_conservative"][0],
                "ci_high": m["ci_conservative"][1],
                "correct / 26": m["correct_conservative"],
                "median latency (ms)": round(m["latency_ms"]["median"]),
                "mean output tokens": round(m["output_tokens"]["mean"], 1),
                "generation cost (USD)": m["generation_cost_usd"],
            }
        )
    df = pd.DataFrame(rows)
    gpt = s["models"]["openai"]
    cla = s["models"]["anthropic"]
    st.markdown(
        f"Conservative accuracy: **{gpt['model_identifier']} {gpt['accuracy_conservative']:.3f}** "
        f"({gpt['correct_conservative']} of 26); **{cla['model_identifier']} {cla['accuracy_conservative']:.3f}** "
        f"({cla['correct_conservative']} of 26)."
    )
    st.dataframe(df, use_container_width=True)
    fig = px.bar(
        df,
        x="model",
        y="accuracy (conservative)",
        error_y=df["ci_high"] - df["accuracy (conservative)"],
        title="Accuracy with Wilson 95% interval (n = 26 per model)",
    )
    fig.update_yaxes(range=[0, 1])
    st.plotly_chart(fig, use_container_width=True)

    cats = []
    for m in s["models"].values():
        for cat, val in m["by_category"].items():
            cats.append(
                {"model": m["model_identifier"], "category": cat.replace("_", " "), "accuracy": val}
            )
    st.subheader("Accuracy by category (5 to 6 items per category)")
    st.plotly_chart(
        px.bar(pd.DataFrame(cats), x="category", y="accuracy", color="model", barmode="group"),
        use_container_width=True,
    )

    st.subheader("Paired comparison (primary, pre-specified)")
    comp = s["comparisons"][0]
    st.markdown(
        f"- Accuracy difference (claude-haiku-5-5 minus gpt-6-luna): **{comp['accuracy_difference_a_minus_b']:.3f}**\n"
        f"- Discordant pairs: {comp['mcnemar_discordant'][0]} vs {comp['mcnemar_discordant'][1]}\n"
        f"- McNemar exact p-value: **{comp['mcnemar_p']}** (not significant at alpha 0.05)\n"
        f"- Paired bootstrap 95% interval (5,000 resamples): [{comp['bootstrap_ci_95'][0]:.3f}, {comp['bootstrap_ci_95'][1]:.3f}]\n"
        f"- Cohen's h: {comp['cohen_h']:.3f}"
    )
    st.caption(
        comp["conclusion"]
        + " The bootstrap interval is not a substitute for the exact test at this sample size."
    )

    st.subheader("Pairwise order consistency")
    p = s["pairwise"]
    st.markdown(
        f"Position-consistency rate **{p['position_consistency_rate']:.3f}** "
        f"({p['order_consistent']} of 6 comparisons gave the same verdict in both orders)."
    )
    st.caption("Exploratory: six comparisons cannot estimate this rate precisely.")

    st.subheader("Judge and cost summary")
    b = s["budget"]
    st.markdown(
        f"- Total live requests: {b['total_requests']} (0 failed, 0 refused)\n"
        f"- Estimated spend: USD {b['total_estimated_cost_usd']:.7f} against a USD 1.00 limit (an estimate from reported tokens, not billing data)\n"
        "- Rubric judge and pairwise judge were invoked on the sample described under Human-judge agreement."
    )


def human_agreement() -> None:
    st.header("Human-judge agreement")
    st.warning(
        "One human reviewer scored 12 responses (6 per model) on five rubric criteria. "
        "The 60 criterion scores come from 12 responses, so they are not independent. Reviewer identity is withheld."
    )
    a = load_agreement()
    o = a["overall"]
    c = st.columns(5)
    c[0].metric("Human mean", f"{o['human_mean']:.2f}")
    c[1].metric("Judge mean", f"{o['judge_mean']:.2f}")
    c[2].metric("Mean absolute difference", f"{o['mean_absolute_difference']:.2f}")
    c[3].metric("Exact agreement", pct(o["exact_agreement"]))
    c[4].metric("Within one point", pct(o["within_one_point"]))
    st.caption(
        f"Bootstrap 95% interval for mean absolute difference (clustered by response): "
        f"[{o['bootstrap_95ci_mad_clustered_by_response'][0]:.2f}, {o['bootstrap_95ci_mad_clustered_by_response'][1]:.2f}]"
    )

    crit = a["by_criterion"]
    names = list(crit.keys())
    df = pd.DataFrame(
        {
            "criterion": [n.replace("_", " ") for n in names] * 2,
            "rater": ["human"] * len(names) + ["LLM judge"] * len(names),
            "mean score": [crit[n]["human_mean"] for n in names]
            + [crit[n]["judge_mean"] for n in names],
        }
    )
    st.plotly_chart(
        px.bar(
            df,
            x="criterion",
            y="mean score",
            color="rater",
            barmode="group",
            title="Mean score by criterion (scale 1 to 5)",
        ),
        use_container_width=True,
    )

    st.subheader("Agreement by criterion")
    table = pd.DataFrame(
        [
            {
                "criterion": n.replace("_", " "),
                "n": crit[n]["n"],
                "human mean": round(crit[n]["human_mean"], 3),
                "judge mean": round(crit[n]["judge_mean"], 3),
                "mean absolute difference": round(crit[n]["mean_absolute_difference"], 3),
                "exact agreement": pct(crit[n]["exact_agreement"]),
                "within one point": pct(crit[n]["within_one_point"]),
                "weighted kappa": (
                    round(crit[n]["weighted_kappa_quadratic"], 3)
                    if crit[n]["weighted_kappa_quadratic"] is not None
                    else "undefined"
                ),
            }
            for n in names
        ]
    )
    st.dataframe(table, use_container_width=True)
    st.caption(
        "Weighted kappa is undefined wherever either rater gives every response the same score. "
        "For these criteria the judge scored almost every response 5 (ceiling), and the human scored some responses below 5."
    )

    st.subheader("Score distributions (criterion scores pooled)")
    dist = []
    for rater, key in [("human", "human_distribution"), ("LLM judge", "judge_distribution")]:
        for score, count in o[key].items():
            dist.append({"rater": rater, "score": int(score), "count": count})
    st.plotly_chart(
        px.bar(pd.DataFrame(dist), x="score", y="count", color="rater", barmode="group"),
        use_container_width=True,
    )

    st.subheader("Disagreements of two or more points")
    dis = a.get("disagreement_cases", [])
    if dis:
        st.dataframe(pd.DataFrame(dis), use_container_width=True)
    else:
        st.write("None.")
    st.caption(
        "Case identifiers only. Judge explanations and quoted response text are not shown in the public view."
    )

    st.subheader("Interpretation limits")
    st.markdown(
        "- Kappa for the pass/fail label is undefined: the human label was 'pass' for all 12 responses, and the judge emits no such label.\n"
        "- The judge is near its ceiling, so it cannot measure quality differences between models.\n"
        "- Each judge scored responses from the other model family, so judge-versus-human differences by model are confounded with the judge.\n"
        "- One reviewer and 12 responses cannot support population-level claims about judge reliability."
    )


def mock_demo() -> None:
    st.header("Mock demonstration (simulated)")
    st.warning(
        "SIMULATED RESULTS. These use deterministic mock providers that stand in for models. "
        "They are not measurements of any real model and do not come from the historical benchmark."
    )
    st.caption(
        "Runs in a temporary database. No network calls, no API keys, nothing is saved to the project."
    )
    if st.button("Run mock demonstration (dev split)"):
        with tempfile.TemporaryDirectory() as tmp:
            settings = Settings(
                database_path=Path(tmp) / "demo.sqlite3", data_dir=Path(tmp), live_enabled=False
            )
            registry = ProviderRegistry(settings, live_factories={})
            store = Store(settings.database_path)
            try:
                with st.spinner("Running mock demonstration..."):
                    summary = asyncio.run(run_demo(store, registry, session_id="public-demo"))
                report = build_report(store, summary["experiment_id"])
            finally:
                store.close()
        st.success(f"Finished: {summary['status']} ({summary['cases']} cases)")
        rows = []
        for mk, m in report["models"].items():
            rows.append(
                {
                    "model (mock)": mk,
                    "accuracy (conservative)": m["accuracy"]["accuracy_conservative"],
                    "scored": m["accuracy"]["scored"],
                    "missing": m["accuracy"]["missing"],
                }
            )
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
        st.caption("Labelled SIMULATED throughout. The numbers depend only on the mock settings.")


def method() -> None:
    st.header("Method and limitations")
    st.markdown(
        "- **Dataset:** original-heldout v1.0.0, 26 cases, project-authored. It is not a standardized benchmark.\n"
        "- **Scoring:** normalized exact match. It penalises correct verbose answers and unnormalized subscripts, so factual-category accuracy is partly a scoring artifact.\n"
        "- **Known duplicate:** math-024 and math-006 are duplicates across splits (see the dataset audit).\n"
        "- **Judges:** rubric judge at a score ceiling; each response was judged by the other model family's judge. Self-preference was not detectable.\n"
        "- **Inference:** McNemar exact test is the primary test. Bootstrap intervals differ from it at this sample size.\n"
        "- **Cost:** estimated from reported tokens and configured prices, not from billing data.\n"
        "- **Live mode:** disabled in this deployment and not reachable from it.\n"
        "- **Privacy:** reviewer identity, raw responses, judge explanations, the owner database and credentials are not included."
    )


def main() -> None:
    st.set_page_config(page_title="Project 1 LLM evaluation (public)", layout="wide")
    st.sidebar.title("Project 1 evaluation")
    st.sidebar.caption("Public, read-only. Live API execution is disabled in this deployment.")
    section = st.sidebar.radio("Section", SECTIONS)
    pages = {
        "Overview": overview,
        "Historical benchmark (live results)": historical,
        "Human-judge agreement": human_agreement,
        "Mock demonstration (simulated)": mock_demo,
        "Method and limitations": method,
    }
    pages[section]()


if __name__ == "__main__":
    main()
