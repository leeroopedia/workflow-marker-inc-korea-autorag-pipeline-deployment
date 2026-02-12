"""
Pydantic request/response models for the AutoRAG REST API.

These models define the API contract for the /v1/run, /v1/retrieve,
/v1/stream, and /version endpoints.
"""

from typing import List, Literal, Optional, Union

from pydantic import BaseModel


class QueryRequest(BaseModel):
    """Request body for pipeline query endpoints.

    Attributes:
        query: The user's natural language question.
        result_column: Which pipeline output to return. Defaults to
            "generated_texts" for the full answer.
    """

    query: str
    result_column: Optional[str] = "generated_texts"


class RetrievedPassage(BaseModel):
    """A single passage retrieved by the RAG pipeline.

    Attributes:
        content: The text content of the passage.
        doc_id: Unique document identifier in the corpus.
        score: Retrieval relevance score.
        filepath: Original file path (if available).
        file_page: Page number in the source file (if available).
        start_idx: Start character index in the source (if available).
        end_idx: End character index in the source (if available).
    """

    content: str
    doc_id: str
    score: float
    filepath: Optional[str] = None
    file_page: Optional[int] = None
    start_idx: Optional[int] = None
    end_idx: Optional[int] = None


class RunResponse(BaseModel):
    """Response for /v1/run endpoint (full pipeline execution).

    Attributes:
        result: Generated answer text (or list of texts).
        retrieved_passage: List of passages used for generation.
    """

    result: Union[str, List[str]]
    retrieved_passage: List[RetrievedPassage]


class RetrievalResponse(BaseModel):
    """Response for /v1/retrieve endpoint (retrieval only).

    Attributes:
        passages: List of retrieved passages without generation.
    """

    passages: List[RetrievedPassage]


class StreamResponse(BaseModel):
    """Response chunk for /v1/stream endpoint (streaming generation).

    When type is "generated_text", only generated_text is set.
    When type is "retrieved_passage", only retrieved_passage and
    passage_index are set.

    Attributes:
        type: Discriminator for the response type.
        generated_text: A text chunk from the generator (streaming).
        retrieved_passage: A retrieved passage sent before generation starts.
        passage_index: Index of the retrieved passage in the results.
    """

    type: Literal["generated_text", "retrieved_passage"]
    generated_text: Optional[str] = None
    retrieved_passage: Optional[RetrievedPassage] = None
    passage_index: Optional[int] = None


class VersionResponse(BaseModel):
    """Response for /version endpoint.

    Attributes:
        version: Current API version string.
    """

    version: str
