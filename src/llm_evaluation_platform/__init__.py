"""LLM evaluation and benchmarking platform."""

__version__ = "0.1.0"


def main() -> None:
    from llm_evaluation_platform.cli import main as cli_main

    raise SystemExit(cli_main())
