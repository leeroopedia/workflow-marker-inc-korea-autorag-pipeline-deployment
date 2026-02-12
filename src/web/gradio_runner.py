"""
Gradio-based web chat interface for the RAG pipeline.

Provides a conversational UI where users can type questions and receive
RAG-generated answers interactively.

Usage:
    from src.web import GradioRunner

    runner = GradioRunner.from_yaml("best.yaml", project_dir="./project")
    runner.run_web(server_port=7680)
"""

import logging
import uuid
from typing import Optional

import pandas as pd
import gradio as gr

from src.runner.base_runner import BaseRunner

logger = logging.getLogger("AutoRAG")


class GradioRunner(BaseRunner):
    """Interactive web chat deployment using Gradio.

    Extends BaseRunner to serve the pipeline through a Gradio ChatInterface,
    suitable for demos and interactive testing.
    """

    def run_web(
        self,
        server_name: str = "0.0.0.0",
        server_port: int = 7680,
        share: bool = False,
        **kwargs,
    ) -> None:
        """Launch the Gradio web chat interface.

        Args:
            server_name: Bind address. Default "0.0.0.0".
            server_port: Port number. Default 7680.
            share: If True, create a publicly shareable Gradio link.
            **kwargs: Additional arguments passed to gr.ChatInterface.launch().
        """
        logger.info(
            "Starting web interface at http://%s:%d", server_name, server_port
        )

        def get_response(message, _):
            return self.run(message)

        gr.ChatInterface(
            get_response, title="AutoRAG", retry_btn=None, undo_btn=None
        ).launch(
            server_name=server_name,
            server_port=server_port,
            share=share,
            **kwargs,
        )

    def run(
        self, query: str, result_column: str = "generated_texts"
    ) -> str:
        """Run the full pipeline on a single query.

        Args:
            query: Natural language question from the user.
            result_column: Which output column to return.

        Returns:
            Generated answer text.
        """
        previous_result = pd.DataFrame(
            {
                "qid": str(uuid.uuid4()),
                "query": [query],
                "retrieval_gt": [[]],
                "generation_gt": [""],
            }
        )
        for module_instance, module_param in zip(
            self.module_instances, self.module_params
        ):
            new_result = module_instance.pure(
                previous_result=previous_result, **module_param
            )
            duplicated_columns = previous_result.columns.intersection(
                new_result.columns
            )
            drop_previous_result = previous_result.drop(columns=duplicated_columns)
            previous_result = pd.concat(
                [drop_previous_result, new_result], axis=1
            )

        return previous_result[result_column].tolist()[0]
