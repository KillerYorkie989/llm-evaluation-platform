"""Human vs LLM-judge agreement analysis for Project 1 (experiment ac655020...).

Read-only: makes no network or paid API calls. Reads data/evals.db.
Writes:
  results/private/p1-human-agreement.json   (private: may contain reviewer identity and judge text)
  results/public/p1-human-agreement.json    (sanitized aggregate: no reviewer, no raw responses)
Undefined statistics are returned as None with a reason string.
"""

from __future__ import annotations

import json
import random
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from llm_evaluation_platform.stats.agreement import weighted_kappa

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "ac655020-19b3-409e-9429-2585f129d76d"
CRITERIA = ["correctness", "relevance", "completeness", "groundedness", "instruction_adherence"]
SCALE = [1, 2, 3, 4, 5]


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def main():
    db = sqlite3.connect(ROOT / "data" / "evals.db")
    db.row_factory = sqlite3.Row

    human = {}
    reviewers = set()
    for r in db.execute("SELECT * FROM human_reviews WHERE experiment_id=?", (EXPERIMENT,)):
        reviewers.add(r["reviewer"].strip().lower())
        human[(r["model_key"], r["case_id"])] = {
            "scores": json.loads(r["scores"]),
            "label": r["label"],
        }

    judge = defaultdict(dict)
    judge_meta = {}
    judge_text = {}
    for r in db.execute(
        "SELECT * FROM judge_scores WHERE experiment_id=? AND status='ok'", (EXPERIMENT,)
    ):
        key = (r["model_key"], r["case_id"])
        judge[key][r["criterion"]] = r["score"]
        judge_meta[key] = r["judge_id"]
        judge_text[(key, r["criterion"])] = (r["explanation"], r["evidence"])

    pairs = []  # (model, case, criterion, human, judge)
    for key, hs in human.items():
        js = judge.get(key)
        if js is None:
            raise SystemExit(f"human review without matching judge row: {key}")
        for c in CRITERIA:
            pairs.append((key[0], key[1], c, hs["scores"][c], js[c]))
    assert len(human) == 12 and len(pairs) == 60, (len(human), len(pairs))

    def block(rows):
        hh = [p[3] for p in rows]
        jj = [p[4] for p in rows]
        dd = [j - h for h, j in zip(hh, jj, strict=True)]
        out = {
            "n": len(rows),
            "human_mean": _mean(hh),
            "judge_mean": _mean(jj),
            "mean_signed_judge_minus_human": _mean(dd),
            "mean_absolute_difference": _mean([abs(x) for x in dd]),
            "exact_agreement": sum(1 for x in dd if x == 0) / len(dd),
            "within_one_point": sum(1 for x in dd if abs(x) <= 1) / len(dd),
            "human_distribution": dict(sorted(Counter(hh).items())),
            "judge_distribution": dict(sorted(Counter(jj).items())),
            "judge_share_at_5": sum(1 for x in jj if x == 5) / len(jj),
            "human_share_at_5": sum(1 for x in hh if x == 5) / len(hh),
        }
        kw, why_w = weighted_kappa(hh, jj, "quadratic")
        kl, why_l = weighted_kappa(hh, jj, "linear")
        out["weighted_kappa_quadratic"] = kw
        out["weighted_kappa_linear"] = kl
        out["weighted_kappa_reason"] = why_w or why_l
        return out

    overall = block(pairs)
    by_criterion = {c: block([p for p in pairs if p[2] == c]) for c in CRITERIA}
    by_model = {m: block([p for p in pairs if p[0] == m]) for m in sorted({p[0] for p in pairs})}

    # Categorical label: human pass/fail. No judge counterpart exists, so kappa is not applicable.
    labels = [human[k]["label"] for k in human]
    label_kappa = {
        "human_label_distribution": dict(Counter(labels)),
        "judge_categorical_label": None,
        "cohen_kappa": None,
        "reason": "not applicable: the rubric judge emits no pass/fail label; the human label has zero variance",
    }

    # Pairwise order consistency is already reported in results; no human counterpart.
    # Bootstrap CI over responses (12 clusters), not over the 60 criterion pairs.
    rng = random.Random(0)
    resp_keys = list(human.keys())
    boot_mad, boot_exact = [], []
    for _ in range(5000):
        sample = [rng.choice(resp_keys) for _ in resp_keys]
        rows = [p for k in sample for p in pairs if (p[0], p[1]) == k]
        boot_mad.append(_mean([abs(p[4] - p[3]) for p in rows]))
        boot_exact.append(sum(1 for p in rows if p[4] == p[3]) / len(rows))
    boot_mad.sort()
    boot_exact.sort()

    def ci(xs):
        return [xs[int(0.025 * len(xs))], xs[int(0.975 * len(xs))]]

    overall["bootstrap_95ci_mad_clustered_by_response"] = ci(boot_mad)
    overall["bootstrap_95ci_exact_agreement_clustered_by_response"] = ci(boot_exact)

    # Disagreement examples (private only: include judge explanation text)
    disagreements = []
    for m, c_, crit, h, j in pairs:
        if abs(j - h) >= 2:
            expl, ev = judge_text[((m, c_), crit)]
            disagreements.append(
                {
                    "model": m,
                    "case_id": c_,
                    "criterion": crit,
                    "human": h,
                    "judge": j,
                    "judge_explanation": expl,
                    "judge_evidence": ev,
                }
            )
    # Judge ceiling: fraction of judge scores at the maximum
    leniency = {
        "judge_mean_minus_human_mean": overall["judge_mean"] - overall["human_mean"],
        "judge_share_at_5": overall["judge_share_at_5"],
        "human_share_at_5": overall["human_share_at_5"],
        "note": "Judge scores are near the ceiling; a low-variance judge cannot discriminate quality.",
    }

    private = {
        "experiment_id": EXPERIMENT,
        "reviewers_observed": len(reviewers),
        "reviewers_observed_names": sorted(reviewers),  # private only
        "reviewed_responses": len(human),
        "criterion_observations": len(pairs),
        "unit_of_analysis_note": "60 criterion pairs come from 12 responses; they are not independent. Summaries are reported with response-level bootstrap intervals.",
        "overall": overall,
        "by_criterion": by_criterion,
        "by_model": by_model,
        "label_agreement": label_kappa,
        "leniency": leniency,
        "disagreements_ge2": disagreements,
        "judge_assignment": {
            "anthropic_responses_judged_by": "llm-rubric:judge-openai",
            "openai_responses_judged_by": "llm-rubric:judge-anthropic",
        },
    }
    (ROOT / "results" / "private").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "private" / "p1-human-agreement.json").write_text(
        json.dumps(private, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )

    public = {
        "experiment_id": EXPERIMENT,
        "reviewed_responses": len(human),
        "criterion_observations": len(pairs),
        "reviewer_count": "1 (identity withheld)",
        "unit_of_analysis_note": private["unit_of_analysis_note"],
        "overall": {k: v for k, v in overall.items()},
        "by_criterion": by_criterion,
        "by_model": by_model,
        "label_agreement": {
            "human_label_distribution": label_kappa["human_label_distribution"],
            "cohen_kappa": None,
            "reason": label_kappa["reason"],
        },
        "leniency": leniency,
        "disagreement_count_ge2": len(disagreements),
        "disagreement_cases": [
            {
                "model": d["model"],
                "case_id": d["case_id"],
                "criterion": d["criterion"],
                "human": d["human"],
                "judge": d["judge"],
            }
            for d in disagreements
        ],
    }
    (ROOT / "results" / "public").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "public" / "p1-human-agreement.json").write_text(
        json.dumps(public, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )

    print(
        json.dumps(
            {
                "overall": {
                    k: overall[k]
                    for k in [
                        "n",
                        "human_mean",
                        "judge_mean",
                        "mean_absolute_difference",
                        "exact_agreement",
                        "within_one_point",
                        "weighted_kappa_quadratic",
                        "weighted_kappa_reason",
                    ]
                },
                "disagreements_ge2": len(disagreements),
                "reviewers": len(reviewers),
            },
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
