#!/usr/bin/env python3
"""
Evaluate the extracted pipeline on a held-out test dataset.

Re-runs the optimized pipeline (single-module config) against separate
test QA and corpus data to verify generalization performance.

Usage:
    python scripts/evaluate_test.py \\
        --qa_data_path /path/to/test_qa.parquet \\
        --corpus_data_path /path/to/test_corpus.parquet \\
        --yaml_path config/best.yaml \\
        --project_dir ./test_project

    python scripts/evaluate_test.py --help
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
    parser.add_argument(
        "--qa_data_path",
        type=str,
        required=True,
        help="Path to the test QA parquet file.",
    )
    parser.add_argument(
        "--corpus_data_path",
        type=str,
        required=True,
        help="Path to the test corpus parquet file.",
    )
    parser.add_argument(
        "--yaml_path",
        type=str,
        required=True,
        help="Path to the extracted best.yaml config from extract_config.py.",
    )
    parser.add_argument(
        "--project_dir",
        type=str,
        default=None,
        help="Separate project directory for test evaluation output. "
        "Avoids data conflicts with training project.",
    )
    parser.add_argument(
        "--skip_validation",
        action="store_true",
        help="Skip config/data validation before the trial.",
    )
    args = parser.parse_args()

    from autorag.evaluator import Evaluator

    logger.info("Initializing evaluator with test data...")
    logger.info("  QA data:     %s", args.qa_data_path)
    logger.info("  Corpus data: %s", args.corpus_data_path)

    evaluator = Evaluator(
        qa_data_path=args.qa_data_path,
        corpus_data_path=args.corpus_data_path,
        project_dir=args.project_dir,
    )

    logger.info("Starting trial with best config: %s", args.yaml_path)
    evaluator.start_trial(
        yaml_path=args.yaml_path,
        skip_validation=args.skip_validation,
    )
    logger.info("Test evaluation completed. Results in: %s", args.project_dir)


if __name__ == "__main__":
    main()
