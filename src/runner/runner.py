"""
Pipeline runner for executing optimized RAG pipelines in Python code.

Usage:
    from src.runner import Runner

    runner = Runner.from_yaml("best.yaml", project_dir="/path/to/project")
    answer = runner.run("What is retrieval augmented generation?")
"""

import logging
import uuid
from typing import Optional

import pandas as pd

from src.runner.base_runner import BaseRunner

logger = logging.getLogger("AutoRAG")


class Runner(BaseRunner):
    """Execute an optimized RAG pipeline against user queries.

    The Runner creates a pseudo QA DataFrame from the query, then passes it
    sequentially through each module. Each module transforms the DataFrame,
    adding its output columns. The final output is extracted from the
    specified result column (default: generated_texts).

    Example:
        >>> runner = Runner.from_yaml("config/best.yaml", project_dir="./project")
        >>> answer = runner.run("What is machine learning?")
        >>> print(answer)
    """

    def run(
        self, query: str, result_column: str = "generated_texts"
    ) -> str:
        """Run the full pipeline on a single query.

        Args:
            query: Natural language question from the user.
            result_column: Which output column to return. Common values:
                - "generated_texts" (default): Final generated answer.
                - "retrieved_contents": Retrieved passage texts.
                - "retrieved_ids": Retrieved document IDs.

        Returns:
            The value from the specified result column for this query.
        """
        logger.info("Processing query: %s", query[:100])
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
            previous_result = pd.concat([drop_previous_result, new_result], axis=1)

        result = previous_result[result_column].tolist()[0]
        logger.info("Query processed successfully.")
        return result
