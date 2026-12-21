"""Optional importer for public benchmark subsets.

Nothing is downloaded. The user supplies a local copy of a licensed benchmark file and the
importer keeps attribution, license and the file hash so results stay traceable.
Items are labelled as standardized benchmark items only when imported through this module.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from llm_evaluation_platform.datasets.loaders import sha256_file
from llm_evaluation_platform.datasets.schema import (
    Category,
    Dataset,
    Difficulty,
    EvaluationMethod,
    Provenance,
    Split,
    TestCase,
)

GSM8K_ATTRIBUTION = (
    "Cobbe et al. (2021), 'Training Verifiers to Solve Math Word Problems' (GSM8K), MIT license"
)


def import_gsm8k_jsonl(
    path: str | Path, *, split: Split, version: str = "1.0.0", limit: int | None = None
) -> Dataset:
    """Import a local GSM8K-format JSONL file (fields: question, answer with '#### <n>')."""
    path = Path(path)
    file_hash = sha256_file(path)
    provenance = Provenance(
        origin="public_benchmark",
        name="GSM8K",
        license="MIT",
        attribution=GSM8K_ATTRIBUTION,
        version="openai/gsm8k (local copy)",
        source_sha256=file_hash,
    )
    cases: list[TestCase] = []
    with path.open(encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if limit is not None and idx >= limit:
                break
            if not line.strip():
                continue
            item = json.loads(line)
            match = re.search(r"####\s*(-?[\d,\.]+)\s*$", item["answer"].strip())
            if not match:
                raise ValueError(f"line {idx + 1}: no '#### <answer>' marker")
            answer = match.group(1).replace(",", "")
            cases.append(
                TestCase(
                    case_id=f"gsm8k-{split.value}-{idx:05d}",
                    category=Category.MATH,
                    input_prompt=item["question"],
                    expected_answer=answer,
                    evaluation_method=EvaluationMethod.NUMERIC,
                    difficulty=Difficulty.MEDIUM,
                    split=split,
                    provenance=provenance,
                )
            )
    return Dataset(
        dataset_id=f"gsm8k-{split.value}",
        version=version,
        split=split,
        description="Imported GSM8K subset (public benchmark, MIT).",
        cases=cases,
    )
