"""Streamlit dashboard. Run: uv run streamlit run src/llm_evaluation_platform/dashboard/app.py"""

from __future__ import annotations

import asyncio
import json
import uuid

import pandas as pd
import plotly.express as px
import streamlit as st

from llm_evaluation_platform.config import Settings
from llm_evaluation_platform.demo import DEMO_MODELS, ensure_seed_datasets, run_demo
from llm_evaluation_platform.judging.judges import MockJudge, judge_experiment
from llm_evaluation_platform.judging.rubric import CRITERIA
from llm_evaluation_platform.orchestration.runner import ExperimentConfig, run_experiment
from llm_evaluation_platform.persistence.db import Store
from llm_evaluation_platform.providers.registry import build_registry
from llm_evaluation_platform.reporting import build_report, export_rows_csv
from llm_evaluation_platform.review.queue import LABELS, submit_review
from llm_evaluation_platform.review.view import DISPLAY_SEED, build_review_view, display_order

SECTIONS = [
    "Overview",
    "Dataset Management",
    "Experiment Configuration",
    "Evaluation Execution",
    "Model Comparison",
    "Human Review",
    "Statistical Analysis",
    "Reports and Exports",
]


@st.cache_resource
def get_store() -> Store:
    return Store(Settings.from_env().database_path)


def session_id() -> str:
    """Owner of the experiments shown. CLI runs use --session; enter that ID in the sidebar."""
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = str(uuid.uuid4())
    return st.session_state["session_id"]


def my_experiments(store: Store) -> list[dict]:
    return store.list_experiments(session_id())


def pick_experiment(store: Store, key: str) -> str | None:
    exps = my_experiments(store)
    if not exps:
        st.info("No experiments yet. Run one in Evaluation Execution.")
        return None
    labels = {f"{e['name']} · {e['created_at']} · {e['status']}": e["experiment_id"] for e in exps}
    choice = st.selectbox("Experiment", list(labels), key=key)
    exp_id = labels[choice]
    mode = next(e["mode"] for e in exps if e["experiment_id"] == exp_id)
    if mode == "live":
        st.info("LIVE results: produced by live provider calls in this experiment.")
    else:
        st.warning(
            "MOCK RESULTS: simulated responses from deterministic mock providers. These numbers "
            "demonstrate the pipeline. They are not measurements of any model."
        )
    return exp_id


def overview(store: Store) -> None:
    st.header("Overview")
    st.markdown(
        "A deterministic evaluation platform for LLM outputs. **The default demo uses simulated "
        "mock providers. Its numbers are not measurements of real models.** Live calls need "
        "explicit activation (`LLM_EVAL_ENABLE_LIVE=true`) and an API key."
    )
    settings = Settings.from_env()
    c1, c2, c3 = st.columns(3)
    c1.metric("Live mode", "enabled" if settings.live_enabled else "disabled")
    c2.metric("Datasets stored", len(store.list_datasets()))
    c3.metric("Your experiments", len(my_experiments(store)))
    if st.button("Run mock demonstration (dev split)"):
        with st.spinner("Running mock demonstration..."):
            summary = asyncio.run(
                run_demo(store, build_registry(settings), session_id=session_id())
            )
        st.success(f"Finished: {summary['status']} ({summary['cases']} cases)")
        st.warning("MOCK RESULTS: simulated providers. Not measurements of any model.")


def datasets(store: Store) -> None:
    st.header("Dataset Management")
    st.caption(
        "Original items are project-authored. Public benchmark items carry license and "
        "attribution fields."
    )
    ds_list = store.list_datasets()
    st.dataframe(pd.DataFrame(ds_list), use_container_width=True)
    choice = st.selectbox("Inspect dataset", [d["dataset_id"] for d in ds_list])
    ds = store.get_dataset(choice)
    if ds:
        rows = [
            {
                "case_id": c.case_id,
                "category": c.category.value,
                "method": c.evaluation_method.value,
                "difficulty": c.difficulty.value,
                "split": c.split.value,
                "origin": c.provenance.origin,
                "license": c.provenance.license,
                "prompt": c.input_prompt[:120],
            }
            for c in ds.cases
        ]
        df = pd.DataFrame(rows)
        st.write(f"{len(df)} cases · content hash `{ds.content_hash()[:16]}`")
        st.plotly_chart(
            px.histogram(
                df,
                x="category",
                color="difficulty",
                barmode="group",
                title="Cases by category and difficulty",
            ),
            use_container_width=True,
        )
        st.dataframe(df, use_container_width=True)
    st.caption(
        "Import CSV or JSON with `llm-eval validate PATH`. Public benchmark subsets: "
        "`llm-eval import-gsm8k PATH --out FILE` (local copy required)."
    )


def configuration(store: Store) -> None:
    st.header("Experiment Configuration")
    ds_ids = [d["dataset_id"] for d in store.list_datasets()]
    with st.form("config"):
        name = st.text_input("Experiment name", "My mock experiment")
        dataset_id = st.selectbox(
            "Dataset", ds_ids, index=ds_ids.index("original-dev") if "original-dev" in ds_ids else 0
        )
        system_prompt = st.text_area("System prompt override (optional)", "")
        concurrency = st.slider("Concurrency", 1, 16, 4)
        timeout_s = st.number_input("Timeout (s)", 0.5, 120.0, 5.0)
        max_retries = st.number_input("Max retries", 0, 5, 2)
        max_requests = st.number_input("Max requests", 1, 100000, 1000)
        max_cost = st.number_input("Max estimated cost (USD)", 0.0, 1000.0, 1.0)
        models_json = st.text_area(
            "Models (JSON list of ModelConfig)",
            json.dumps([m.model_dump() for m in DEMO_MODELS[:2]], indent=1),
            height=200,
        )
        submitted = st.form_submit_button("Save configuration")
    if submitted:
        try:
            models = json.loads(models_json)
            cfg = ExperimentConfig(
                name=name,
                dataset_id=dataset_id,
                models=models,
                system_prompt=system_prompt or None,
                concurrency=concurrency,
                timeout_s=timeout_s,
                max_retries=max_retries,
                max_requests=max_requests,
                max_estimated_cost_usd=max_cost,
            )
            st.session_state["pending_config"] = cfg.model_dump(mode="json")
            st.success("Configuration saved. Continue in Evaluation Execution.")
        except Exception as exc:
            st.error(f"Invalid configuration: {exc}")


def execution(store: Store) -> None:
    st.header("Evaluation Execution")
    cfg_dict = st.session_state.get("pending_config")
    if not cfg_dict:
        st.info("Save a configuration first, or run the built-in mock demo.")
    if cfg_dict and st.button("Run saved configuration"):
        settings = Settings.from_env()
        cfg = ExperimentConfig.model_validate(cfg_dict)
        ds = store.get_dataset(cfg.dataset_id, cfg.dataset_version)
        try:
            with st.spinner("Running experiment..."):
                summary = asyncio.run(
                    run_experiment(
                        store, build_registry(settings), ds, cfg, session_id=session_id()
                    )
                )
                asyncio.run(judge_experiment(store, ds, summary["experiment_id"], MockJudge()))
            st.success(f"{summary['status']}: {summary['response_counts']}")
        except Exception as exc:
            st.error(f"Run stopped: {exc}")
    exp_id = pick_experiment(store, "exec_exp")
    if exp_id:
        exp = store.get_experiment(exp_id)
        counts = store.count_responses(exp_id)
        total = sum(counts.values())
        n_models = len(json.loads(exp["config_json"])["models"])
        n_cases = len({r["case_id"] for r in store.get_responses(exp_id)}) or 0
        expected = n_models * n_cases
        st.write(f"Mode: **{exp['mode']}** · Status: **{exp['status']}**")
        st.progress(
            min(1.0, total / expected) if expected else 0.0,
            text=f"{total} of {expected} responses recorded",
        )
        st.bar_chart(pd.Series(counts, name="responses"))
        st.caption("Failed and skipped responses are stored explicitly. Resume reruns them.")
        if st.button("Resume experiment"):
            ds = store.get_dataset(exp["dataset_id"], exp["dataset_version"])
            cfg = ExperimentConfig.model_validate_json(exp["config_json"])
            summary = asyncio.run(
                run_experiment(
                    store,
                    build_registry(Settings.from_env()),
                    ds,
                    cfg,
                    session_id=session_id(),
                    experiment_id=exp_id,
                )
            )
            st.success(f"Resumed: {summary['status']}")


def comparison(store: Store) -> None:
    st.header("Model Comparison")
    exp_id = pick_experiment(store, "cmp_exp")
    if not exp_id:
        return
    report = build_report(store, exp_id)
    if not report["models"]:
        st.info("No results yet.")
        return
    acc = pd.DataFrame(
        [
            {
                "model": mk,
                "mode": m["mode"],
                "accuracy (conservative)": m["accuracy"]["accuracy_conservative"],
                "ci_low": (m["accuracy"]["ci_conservative"] or (None, None))[0],
                "ci_high": (m["accuracy"]["ci_conservative"] or (None, None))[1],
                "scored": m["accuracy"]["scored"],
                "missing": m["accuracy"]["missing"],
                "latency_ms (median)": m["latency_ms"]["median"],
                "output tokens (mean)": m["output_tokens"]["mean"],
                "est. cost USD": m["estimated_cost_usd_total"],
            }
            for mk, m in report["models"].items()
        ]
    )
    st.dataframe(acc, use_container_width=True)
    st.plotly_chart(
        px.bar(
            acc,
            x="model",
            y="accuracy (conservative)",
            error_y=(acc["ci_high"] - acc["accuracy (conservative)"]),
            title="Accuracy with Wilson 95% CI",
        ),
        use_container_width=True,
    )
    cat_rows = [
        {"model": mk, "category": c, "accuracy": v}
        for mk, m in report["models"].items()
        for c, v in m["by_category"].items()
    ]
    st.plotly_chart(
        px.bar(
            pd.DataFrame(cat_rows),
            x="category",
            y="accuracy",
            color="model",
            barmode="group",
            title="Performance by category",
        ),
        use_container_width=True,
    )
    st.plotly_chart(
        px.bar(acc, x="model", y="latency_ms (median)", title="Latency (median ms)"),
        use_container_width=True,
    )
    st.subheader("Pairwise comparisons (deterministic metric)")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "A": c["model_a"],
                    "B": c["model_b"],
                    "n": c["n_paired"],
                    "acc diff": c["accuracy_diff"],
                    "p (McNemar)": c["mcnemar"]["p_value"],
                    "p (Holm)": c["p_value_holm"],
                    "conclusion": c["conclusion"],
                }
                for c in report["comparisons"]
            ]
        ),
        use_container_width=True,
    )
    st.subheader("Judge pairwise verdicts (blind, both orders)")
    st.json(report["pairwise"])
    for w in report["warnings"]:
        st.warning(w)
    st.subheader("Individual test results")
    st.dataframe(
        pd.DataFrame(store.get_results(exp_id)).drop(columns=["details"], errors="ignore"),
        use_container_width=True,
    )
    failed = [
        r for r in store.get_results(exp_id) if r["response_status"] != "ok" or r["passed"] is False
    ]
    st.subheader(f"Failed or missing test cases ({len(failed)})")
    st.dataframe(
        pd.DataFrame(failed).drop(columns=["details"], errors="ignore"), use_container_width=True
    )


def _render_review_item(view: dict) -> None:
    """Render a blinded review item in the required order. Model text is shown as plain text."""
    st.subheader(view["progress"]["label"])  # 1. progress
    st.markdown("**2. Original question or task**")
    with st.container(border=True):
        st.text(view["question"])
    st.markdown("**3. System instructions and task constraints**")
    with st.container(border=True):
        st.text(f"System instructions: {view['system_instructions'] or 'None'}")
        constraints = view["task_constraints"]
        st.text(
            "Task constraints: "
            + (
                "; ".join(
                    c.get("type", "") + (f" = {c['value']}" if c.get("value") is not None else "")
                    for c in constraints
                )
                if constraints
                else "None"
            )
        )
    st.markdown("**4. Reference context**")
    with st.container(border=True):
        st.text(view["reference_context"] or "Not applicable")
    st.markdown("**5. Reference answer (from the test case, not model output)**")
    with st.container(border=True):
        st.text(view["reference_answer"] or "No reference answer for this item")
    st.markdown("**6. Model response under evaluation (candidate, untrusted text)**")
    with st.container(border=True):
        st.text(view["candidate_response"])
    st.markdown("**7. Evaluation rubric**")
    for item in view["rubric"]:
        st.markdown(f"**{item['criterion']}**: {item['question']}")
        st.text("  ".join(f"{k} = {v}" for k, v in item["scale"].items()))


def human_review(store: Store) -> None:
    st.header("Human Review")
    exp_id = pick_experiment(store, "rev_exp")
    if not exp_id:
        return
    queue = store.review_queue(exp_id)
    if not queue:
        st.info("No items are queued for review in this experiment.")
        return
    ordered = display_order(queue, DISPLAY_SEED)
    total = len(ordered)
    done = [q["n_reviews"] > 0 for q in ordered]
    c1, c2 = st.columns(2)
    c1.metric("Items queued", total)
    c2.metric("Completed reviews", sum(done))
    options = [
        f"Item {i + 1} of {total}" + ("  (review completed)" if d else "")
        for i, d in enumerate(done)
    ]
    pending = [i for i, d in enumerate(done) if not d]
    if not pending:
        st.success("Every queued item has at least one completed review.")
        default = 0
    else:
        default = pending[0]
    chosen = st.selectbox("Item", options, index=default, key=f"rev_item_{exp_id}")
    pos = options.index(chosen)
    item = ordered[pos]
    view = build_review_view(store, exp_id, item["model_key"], item["case_id"], pos + 1, total)
    _render_review_item(view)  # 1-7

    token = f"{exp_id}_{pos}"  # widgets reset per item
    with st.form(f"review_form_{token}"):
        st.markdown("**8. Human scoring**")
        reviewer = st.text_input("Reviewer name", key=f"rn_{token}")
        scores: dict[str, int | None] = {}
        for c in CRITERIA:
            scores[c] = st.radio(
                f"{c} (1 to 5)",
                [1, 2, 3, 4, 5],
                index=None,
                horizontal=True,
                key=f"sc_{c}_{token}",
            )
        label = st.radio(
            "Categorical label", LABELS, index=None, horizontal=True, key=f"lb_{token}"
        )
        note = st.text_area("Reviewer notes (optional)", key=f"nt_{token}")
        submitted = st.form_submit_button("9. Submit review")  # noqa: E501
    if submitted:
        missing = [c for c, v in scores.items() if v is None]
        if not reviewer.strip():
            st.error("Reviewer name is required.")
        elif missing:
            st.error(f"Score every criterion before submitting. Missing: {', '.join(missing)}")
        elif label is None:
            st.error("Choose a categorical label before submitting.")
        else:
            try:
                submit_review(
                    store,
                    exp_id,
                    item["model_key"],
                    item["case_id"],
                    reviewer,
                    {c: int(v) for c, v in scores.items()},
                    label,
                    note,
                )
                st.success("Review saved. Select the next item to continue.")
            except ValueError as exc:
                st.error(str(exc))
    with st.expander("Judge-human agreement (computed after reviews; not shown per item)"):
        report = build_report(store, exp_id)
        st.json(report["judge_agreement"])


def statistics(store: Store) -> None:
    st.header("Statistical Analysis")
    exp_id = pick_experiment(store, "stat_exp")
    if not exp_id:
        return
    report = build_report(store, exp_id)
    st.caption(
        "Wilson intervals for proportions. Paired bootstrap and McNemar for model pairs. "
        "Holm correction across pairs. Significance and practical margin are reported "
        "separately."
    )
    rows = [
        {
            "model": mk,
            **{k: v for k, v in m["accuracy"].items() if not k.startswith("ci")},
            "ci_low": (m["accuracy"]["ci_scored"] or (None, None))[0],
            "ci_high": (m["accuracy"]["ci_scored"] or (None, None))[1],
        }
        for mk, m in report["models"].items()
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
    st.json(report["comparisons"])
    st.warning(
        "Multiple comparisons: p-values are Holm-adjusted. Non-significant results are "
        "not evidence of equivalence."
    )


def exports(store: Store) -> None:
    st.header("Reports and Exports")
    exp_id = pick_experiment(store, "exp_exp")
    if not exp_id:
        return
    report = build_report(store, exp_id)
    st.download_button(
        "Download report (JSON)",
        json.dumps(report, indent=2, default=str),
        file_name=f"{exp_id}-report.json",
        mime="application/json",
    )
    st.download_button(
        "Download responses and results (CSV)",
        export_rows_csv(store, exp_id),
        file_name=f"{exp_id}-results.csv",
        mime="text/csv",
    )
    config_text = json.dumps(json.loads(store.get_experiment(exp_id)["config_json"]), indent=2)
    st.download_button(
        "Download config (JSON)",
        config_text,
        file_name=f"{exp_id}-config.json",
        mime="application/json",
    )


def main() -> None:
    st.set_page_config(page_title="LLM Evaluation Platform", layout="wide")
    store = get_store()
    ensure_seed_datasets(store)
    st.sidebar.title("LLM Evaluation")
    st.sidebar.caption("Mock-first. Live calls disabled unless explicitly enabled.")
    st.sidebar.text_input(
        "Session ID (owner of runs)",
        value=session_id(),
        key="session_id",
        help="Use the --session value of a CLI run to see its experiments here.",
    )
    section = st.sidebar.radio("Section", SECTIONS)
    pages = {
        "Overview": overview,
        "Dataset Management": datasets,
        "Experiment Configuration": configuration,
        "Evaluation Execution": execution,
        "Model Comparison": comparison,
        "Human Review": human_review,
        "Statistical Analysis": statistics,
        "Reports and Exports": exports,
    }
    pages[section](store)


main()
