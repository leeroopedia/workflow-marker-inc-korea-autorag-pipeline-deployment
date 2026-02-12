"""Tests for the API Pydantic models."""

import pytest
from pydantic import ValidationError

from src.api.models import (
    QueryRequest,
    RetrievedPassage,
    RunResponse,
    RetrievalResponse,
    StreamResponse,
    VersionResponse,
)


class TestQueryRequest:
    def test_defaults(self):
        req = QueryRequest(query="What is RAG?")
        assert req.query == "What is RAG?"
        assert req.result_column == "generated_texts"

    def test_custom_result_column(self):
        req = QueryRequest(query="test", result_column="retrieved_contents")
        assert req.result_column == "retrieved_contents"

    def test_missing_query_raises(self):
        with pytest.raises(ValidationError):
            QueryRequest()


class TestRetrievedPassage:
    def test_minimal(self):
        p = RetrievedPassage(content="text", doc_id="d1", score=0.95)
        assert p.filepath is None
        assert p.file_page is None

    def test_full(self):
        p = RetrievedPassage(
            content="text",
            doc_id="d1",
            score=0.95,
            filepath="/docs/a.pdf",
            file_page=3,
            start_idx=100,
            end_idx=200,
        )
        assert p.filepath == "/docs/a.pdf"
        assert p.start_idx == 100


class TestRunResponse:
    def test_string_result(self):
        r = RunResponse(result="answer", retrieved_passage=[])
        assert r.result == "answer"

    def test_list_result(self):
        r = RunResponse(result=["a1", "a2"], retrieved_passage=[])
        assert len(r.result) == 2


class TestStreamResponse:
    def test_generated_text_type(self):
        s = StreamResponse(type="generated_text", generated_text="hello")
        assert s.type == "generated_text"
        assert s.retrieved_passage is None

    def test_retrieved_passage_type(self):
        p = RetrievedPassage(content="c", doc_id="d", score=0.5)
        s = StreamResponse(
            type="retrieved_passage", retrieved_passage=p, passage_index=0
        )
        assert s.passage_index == 0


class TestVersionResponse:
    def test_version(self):
        v = VersionResponse(version="1.0.0")
        assert v.version == "1.0.0"
