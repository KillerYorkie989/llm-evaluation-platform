"""Run the deterministic dataset audit over the original dev and held-out sets.

Usage: uv run python scripts/audit_dataset.py [--json]
"""

from __future__ import annotations

import json
import sys

from llm_evaluation_platform.datasets.audit import audit
from llm_evaluation_platform.datasets.seed import build_datasets


def main() -> int:
    result = audit(list(build_datasets()))
    if "--json" in sys.argv:
        print(json.dumps(result, indent=2))
    else:
        for key, value in result.items():
            text = json.dumps(value) if not isinstance(value, (int, str)) else value
            print(f"{key}: {text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
