#!/usr/bin/env python3
"""
Launch the interactive web chat interface for the RAG pipeline.

Supports two frontends:
    - Gradio (default): Interactive chat with shareable links
    - Streamlit: Message-based chat with conversation history

Usage:
    python scripts/serve_web.py --yaml_path config/best.yaml --project_dir ./project
    python scripts/serve_web.py --trial_path /path/to/trial --frontend gradio
    python scripts/serve_web.py --trial_path /path/to/trial --frontend streamlit
    python scripts/serve_web.py --help
"""

import argparse
import logging
import subprocess
import sys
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
        "--frontend",
        type=str,
        choices=["gradio", "streamlit"],
        default="gradio",
        help="Which web frontend to use (default: gradio).",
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
        default=7680,
        help="Server port (default: 7680).",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a publicly shareable link (Gradio only).",
    )
    args = parser.parse_args()

    if args.frontend == "gradio":
        from src.web import GradioRunner

        if args.yaml_path:
            if args.project_dir is None:
                parser.error("--project_dir is required when using --yaml_path")
            logger.info("Loading Gradio runner from YAML: %s", args.yaml_path)
            runner = GradioRunner.from_yaml(
                args.yaml_path, project_dir=args.project_dir
            )
        else:
            logger.info("Loading Gradio runner from trial: %s", args.trial_path)
            runner = GradioRunner.from_trial_folder(args.trial_path)

        runner.run_web(
            server_name=args.host,
            server_port=args.port,
            share=args.share,
        )
    else:
        # Streamlit mode: launch as subprocess
        streamlit_app = str(
            Path(__file__).parent.parent / "src" / "web" / "streamlit_app.py"
        )
        cmd = [sys.executable, "-m", "streamlit", "run", streamlit_app, "--"]
        if args.yaml_path:
            cmd.extend(["--yaml_path", args.yaml_path])
            if args.project_dir:
                cmd.extend(["--project_dir", args.project_dir])
        else:
            cmd.extend(["--trial_path", args.trial_path])
        logger.info("Launching Streamlit: %s", " ".join(cmd))
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
