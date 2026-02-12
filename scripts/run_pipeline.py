#!/usr/bin/env python3
"""
Run the optimized RAG pipeline on a query or batch of queries.

Loads the extracted best configuration and executes the full pipeline
(query expansion -> retrieval -> reranking -> generation).

Usage:
    python scripts/run_pipeline.py --yaml_path config/best.yaml --project_dir ./project --query "What is RAG?"
    python scripts/run_pipeline.py --trial_path /path/to/trial --query "How does retrieval work?"
    python scripts/run_pipeline.py --help
"""

import argparse
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--yaml_path",
        type=str,
        help="Path to the extracted best.yaml config file.",
    )
    group.add_argument(
        "--trial_path",
        type=str,
        help="Path to the evaluated trial folder (extracts config automatically).",
    )
    parser.add_argument(
        "--project_dir",
        type=str,
        default=None,
        help="Project directory containing corpus data and resources. "
        "Required when using --yaml_path.",
    )
    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="The query to run through the pipeline.",
    )
    parser.add_argument(
        "--result_column",
        type=str,
        default="generated_texts",
        help="Which output column to return (default: generated_texts).",
    )
    args = parser.parse_args()

    from src.runner import Runner

    if args.yaml_path:
        if args.project_dir is None:
            parser.error("--project_dir is required when using --yaml_path")
        logger.info("Loading pipeline from YAML: %s", args.yaml_path)
        runner = Runner.from_yaml(args.yaml_path, project_dir=args.project_dir)
    else:
        logger.info("Loading pipeline from trial: %s", args.trial_path)
        runner = Runner.from_trial_folder(args.trial_path)

    logger.info("Running query: %s", args.query)
    result = runner.run(args.query, result_column=args.result_column)
    print("\n--- Result ---")
    print(result)
    logger.info("Pipeline execution completed.")


if __name__ == "__main__":
    main()
