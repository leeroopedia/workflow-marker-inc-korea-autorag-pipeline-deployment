#!/usr/bin/env python3
"""
Extract the best pipeline configuration from an evaluated AutoRAG trial.

Reads the trial summary to identify the winning module per node and
produces a standalone YAML configuration file.

Usage:
    python scripts/extract_config.py --trial_path /path/to/trial
    python scripts/extract_config.py --trial_path /path/to/trial --output_path best.yaml
    python scripts/extract_config.py --help
"""

import argparse
import logging
from pathlib import Path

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
        "--trial_path",
        type=str,
        required=True,
        help="Path to the evaluated trial directory (must contain summary.csv and config.yaml).",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="Output path for the best pipeline YAML. "
        "Defaults to <trial_path>/best.yaml if not specified.",
    )
    args = parser.parse_args()

    trial_path = args.trial_path
    output_path = args.output_path
    if output_path is None:
        output_path = str(Path(trial_path) / "best.yaml")

    logger.info("Extracting best config from trial: %s", trial_path)

    from src.config_extraction import extract_best_config

    config = extract_best_config(trial_path, output_path=output_path)

    node_count = sum(
        len(nl["nodes"]) for nl in config.get("node_lines", [])
    )
    logger.info(
        "Extracted pipeline with %d node(s). Saved to: %s",
        node_count,
        output_path,
    )


if __name__ == "__main__":
    main()
