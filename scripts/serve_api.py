#!/usr/bin/env python3
"""
Deploy the optimized RAG pipeline as a REST API server.

Starts an async HTTP server (Quart-based) with these endpoints:
    POST /v1/run      - Full pipeline query
    POST /v1/retrieve  - Retrieval only
    POST /v1/stream    - Streaming generation
    GET  /version      - API version

Usage:
    python scripts/serve_api.py --yaml_path config/best.yaml --project_dir ./project
    python scripts/serve_api.py --trial_path /path/to/trial --port 8000
    python scripts/serve_api.py --help
"""

import argparse
import logging

import nest_asyncio

nest_asyncio.apply()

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
        help="Path to the evaluated trial folder.",
    )
    parser.add_argument(
        "--project_dir",
        type=str,
        default=None,
        help="Project directory containing corpus data and resources.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Server bind address (default: 0.0.0.0).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Server port (default: 8000).",
    )
    parser.add_argument(
        "--remote",
        action="store_true",
        help="Expose server via ngrok tunnel for public access.",
    )
    args = parser.parse_args()

    from src.api import ApiRunner

    if args.yaml_path:
        project_dir = args.project_dir
        if project_dir is None:
            parser.error("--project_dir is required when using --yaml_path")
        logger.info("Loading API runner from YAML: %s", args.yaml_path)
        runner = ApiRunner.from_yaml(args.yaml_path, project_dir=project_dir)
    else:
        logger.info("Loading API runner from trial: %s", args.trial_path)
        runner = ApiRunner.from_trial_folder(args.trial_path)

    logger.info("Starting API server at %s:%d", args.host, args.port)
    runner.run_api_server(host=args.host, port=args.port, remote=args.remote)


if __name__ == "__main__":
    main()
