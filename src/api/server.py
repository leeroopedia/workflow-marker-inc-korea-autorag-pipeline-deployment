"""
Async REST API server for serving an optimized RAG pipeline.

Provides endpoints for full pipeline execution, retrieval-only queries,
streaming generation, and version info. Built on Quart (async Flask).

Usage:
    from src.api import ApiRunner

    runner = ApiRunner.from_yaml("best.yaml", project_dir="./project")
    runner.run_api_server(host="0.0.0.0", port=8000)
"""

import logging
import os
import uuid
from typing import Dict, List, Optional

import pandas as pd
from pydantic import ValidationError
from quart import Quart, request, jsonify
from quart.helpers import stream_with_context

from src.runner.base_runner import BaseRunner
from src.api.models import (
    QueryRequest,
    RetrievedPassage,
    RunResponse,
    RetrievalResponse,
    StreamResponse,
    VersionResponse,
)

logger = logging.getLogger("AutoRAG")


class ApiRunner(BaseRunner):
    """REST API deployment for an optimized RAG pipeline.

    Extends BaseRunner to serve the pipeline over HTTP with these endpoints:
        POST /v1/run      - Full pipeline: query -> generated answer
        POST /v1/retrieve  - Retrieval only: query -> passages
        POST /v1/stream    - Streaming: query -> SSE stream
        GET  /version      - API version info

    Args:
        config: Pipeline config dict (one module per node).
        project_dir: Project directory with corpus data and resources.
    """

    def __init__(self, config: Dict, project_dir: Optional[str] = None):
        super().__init__(config, project_dir)
        self.app = Quart(__name__)

        data_dir = os.path.join(
            project_dir if project_dir else os.getcwd(), "data"
        )
        self.corpus_df = pd.read_parquet(
            os.path.join(data_dir, "corpus.parquet"), engine="pyarrow"
        )
        self._add_api_routes()

    def _add_api_routes(self) -> None:
        """Register all API endpoint handlers on the Quart app."""

        @self.app.route("/v1/run", methods=["POST"])
        async def run_query():
            try:
                data = await request.get_json()
                data = QueryRequest(**data)
            except ValidationError as e:
                return jsonify(e.errors()), 400

            previous_result = pd.DataFrame(
                {
                    "qid": str(uuid.uuid4()),
                    "query": [data.query],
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
                drop_previous_result = previous_result.drop(
                    columns=duplicated_columns
                )
                previous_result = pd.concat(
                    [drop_previous_result, new_result], axis=1
                )

            generated_text = previous_result[data.result_column].tolist()[0]
            retrieved_passage = self._extract_retrieved_passages(previous_result)

            response = RunResponse(
                result=generated_text, retrieved_passage=retrieved_passage
            )
            return jsonify(response.model_dump()), 200

        @self.app.route("/v1/retrieve", methods=["POST"])
        async def run_retrieve_only():
            data = await request.get_json()
            query = data.get("query", None)
            if query is None:
                return jsonify(
                    {
                        "error": "Invalid request. Include 'query' in the request body."
                    }
                ), 400

            # Import here to avoid circular deps at module level
            from autorag.nodes.generator.base import BaseGenerator
            from autorag.nodes.promptmaker.base import BasePromptMaker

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
                if isinstance(module_instance, (BasePromptMaker, BaseGenerator)):
                    continue
                new_result = module_instance.pure(
                    previous_result=previous_result, **module_param
                )
                duplicated_columns = previous_result.columns.intersection(
                    new_result.columns
                )
                drop_previous_result = previous_result.drop(
                    columns=duplicated_columns
                )
                previous_result = pd.concat(
                    [drop_previous_result, new_result], axis=1
                )

            retrieved_passages = self._extract_retrieved_passages(previous_result)
            retrieval_response = RetrievalResponse(passages=retrieved_passages)
            return jsonify(retrieval_response.model_dump()), 200

        @self.app.route("/v1/stream", methods=["POST"])
        async def stream_query():
            try:
                data = await request.get_json()
                data = QueryRequest(**data)
            except ValidationError as e:
                return jsonify(e.errors()), 400

            from autorag.nodes.generator.base import BaseGenerator

            @stream_with_context
            async def generate():
                previous_result = pd.DataFrame(
                    {
                        "qid": str(uuid.uuid4()),
                        "query": [data.query],
                        "retrieval_gt": [[]],
                        "generation_gt": [""],
                    }
                )

                for module_instance, module_param in zip(
                    self.module_instances, self.module_params
                ):
                    if not isinstance(module_instance, BaseGenerator):
                        new_result = module_instance.pure(
                            previous_result=previous_result, **module_param
                        )
                        duplicated_columns = (
                            previous_result.columns.intersection(
                                new_result.columns
                            )
                        )
                        drop_previous_result = previous_result.drop(
                            columns=duplicated_columns
                        )
                        previous_result = pd.concat(
                            [drop_previous_result, new_result], axis=1
                        )
                    else:
                        retrieved_passages = self._extract_retrieved_passages(
                            previous_result
                        )
                        for i, passage in enumerate(retrieved_passages):
                            yield (
                                StreamResponse(
                                    type="retrieved_passage",
                                    retrieved_passage=passage,
                                    passage_index=i,
                                )
                                .model_dump_json()
                                .encode("utf-8")
                            )
                        assert len(previous_result) == 1
                        prompt: str = previous_result["prompts"].tolist()[0]
                        async for delta in module_instance.astream(
                            prompt=prompt, **module_param
                        ):
                            response = StreamResponse(
                                type="generated_text",
                                generated_text=delta,
                            )
                            yield response.model_dump_json().encode("utf-8")

            return generate(), 200, {"X-Something": "value"}

        @self.app.route("/version", methods=["GET"])
        def get_version():
            response = VersionResponse(version="1.0.0")
            return jsonify(response.model_dump()), 200

    def _extract_retrieved_passages(
        self, df: pd.DataFrame
    ) -> List[RetrievedPassage]:
        """Extract retrieved passages from the pipeline result DataFrame.

        Handles different column naming conventions from various retrieval
        modules (semantic, lexical, hybrid).

        Args:
            df: Pipeline result DataFrame with retrieval columns.

        Returns:
            List of RetrievedPassage objects.
        """
        from autorag.utils.util import fetch_contents, to_list

        if "retrieved_ids" not in df.columns and "retrieved_ids_semantic" in df.columns:
            retrieved_ids: List[str] = df["retrieved_ids_semantic"].tolist()[0]
            scores = df["retrieve_scores_semantic"].tolist()[0]
        elif (
            "retrieved_ids" not in df.columns
            and "retrieved_ids_semantic" not in df.columns
        ):
            retrieved_ids: List[str] = df["retrieved_ids_lexical"].tolist()[0]
            scores = df["retrieve_scores_lexical"].tolist()[0]
        else:
            retrieved_ids: List[str] = df["retrieved_ids"].tolist()[0]
            scores = df["retrieve_scores"].tolist()[0]

        contents = fetch_contents(self.corpus_df, [retrieved_ids])[0]
        if "path" in self.corpus_df.columns:
            paths = fetch_contents(
                self.corpus_df, [retrieved_ids], column_name="path"
            )[0]
        else:
            paths = [None] * len(retrieved_ids)
        metadatas = fetch_contents(
            self.corpus_df, [retrieved_ids], column_name="metadata"
        )[0]
        if "start_end_idx" in self.corpus_df.columns:
            start_end_indices = fetch_contents(
                self.corpus_df, [retrieved_ids], column_name="start_end_idx"
            )[0]
        else:
            start_end_indices = [None] * len(retrieved_ids)
        start_end_indices = to_list(start_end_indices)

        return [
            RetrievedPassage(
                content=content,
                doc_id=doc_id,
                score=score,
                filepath=path,
                file_page=metadata.get("page", None),
                start_idx=start_end_idx[0] if start_end_idx else None,
                end_idx=start_end_idx[1] if start_end_idx else None,
            )
            for content, doc_id, score, path, metadata, start_end_idx in zip(
                contents,
                retrieved_ids,
                scores,
                paths,
                metadatas,
                start_end_indices,
            )
        ]

    def run_api_server(
        self,
        host: str = "0.0.0.0",
        port: int = 8000,
        remote: bool = False,
        **kwargs,
    ) -> None:
        """Start the REST API server.

        Args:
            host: Bind address. Default "0.0.0.0".
            port: Port number. Default 8000.
            remote: If True, expose publicly via ngrok tunnel.
            **kwargs: Additional arguments passed to Quart's app.run().
        """
        logger.info("Starting API server at %s:%d", host, port)
        if remote:
            from pyngrok import ngrok

            http_tunnel = ngrok.connect(str(port), "http")
            public_url = http_tunnel.public_url
            logger.info("Public API URL: %s", public_url)
        self.app.run(host=host, port=port, **kwargs)
