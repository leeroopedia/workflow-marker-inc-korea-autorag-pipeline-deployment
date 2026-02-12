"""Tests for the configuration extraction module."""

import os
import tempfile

import pandas as pd
import pytest
import yaml

from src.config_extraction.extractor import (
    extract_node_line_names,
    extract_node_strategy,
    summary_df_to_yaml,
    load_summary_file,
)


@pytest.fixture
def sample_config():
    """Sample pipeline configuration dict."""
    return {
        "node_lines": [
            {
                "node_line_name": "pre_retrieve_node_line",
                "nodes": [
                    {
                        "node_type": "query_expansion",
                        "strategy": {"metrics": ["retrieval_f1"]},
                        "modules": [
                            {"module_type": "pass_query_expansion"},
                            {"module_type": "query_decompose"},
                        ],
                    }
                ],
            },
            {
                "node_line_name": "retrieve_node_line",
                "nodes": [
                    {
                        "node_type": "retrieval",
                        "strategy": {"metrics": ["retrieval_f1", "retrieval_recall"]},
                        "modules": [
                            {"module_type": "bm25", "top_k": 10},
                            {"module_type": "vectordb", "top_k": 5},
                        ],
                    }
                ],
            },
        ]
    }


@pytest.fixture
def sample_summary_df():
    """Sample trial summary DataFrame."""
    return pd.DataFrame(
        {
            "node_line_name": ["pre_retrieve_node_line", "retrieve_node_line"],
            "node_type": ["query_expansion", "retrieval"],
            "best_module_filename": ["module_0.parquet", "module_1.parquet"],
            "best_module_name": ["pass_query_expansion", "bm25"],
            "best_module_params": [{}, {"top_k": 10}],
            "best_execution_time": [0.1, 1.5],
        }
    )


class TestExtractNodeLineNames:
    def test_returns_ordered_names(self, sample_config):
        names = extract_node_line_names(sample_config)
        assert names == ["pre_retrieve_node_line", "retrieve_node_line"]

    def test_empty_config(self):
        names = extract_node_line_names({"node_lines": []})
        assert names == []


class TestExtractNodeStrategy:
    def test_returns_strategies(self, sample_config):
        strategies = extract_node_strategy(sample_config)
        assert "query_expansion" in strategies
        assert "retrieval" in strategies
        assert strategies["retrieval"] == {
            "metrics": ["retrieval_f1", "retrieval_recall"]
        }


class TestSummaryDfToYaml:
    def test_produces_single_module_config(self, sample_summary_df, sample_config):
        result = summary_df_to_yaml(sample_summary_df, sample_config)
        assert "node_lines" in result
        for node_line in result["node_lines"]:
            for node in node_line["nodes"]:
                assert len(node["modules"]) == 1

    def test_preserves_best_module_name(self, sample_summary_df, sample_config):
        result = summary_df_to_yaml(sample_summary_df, sample_config)
        retrieval_node = result["node_lines"][1]["nodes"][0]
        assert retrieval_node["modules"][0]["module_type"] == "bm25"

    def test_preserves_best_module_params(self, sample_summary_df, sample_config):
        result = summary_df_to_yaml(sample_summary_df, sample_config)
        retrieval_module = result["node_lines"][1]["nodes"][0]["modules"][0]
        assert retrieval_module.get("top_k") == 10


class TestLoadSummaryFile:
    def test_loads_csv_with_dict_columns(self):
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False
        ) as f:
            f.write("name,params\n")
            f.write('bm25,"{\'top_k\': 10}"\n')
            f.flush()
            try:
                df = load_summary_file(f.name, dict_columns=["params"])
                assert isinstance(df, pd.DataFrame)
                assert len(df) == 1
            finally:
                os.unlink(f.name)
