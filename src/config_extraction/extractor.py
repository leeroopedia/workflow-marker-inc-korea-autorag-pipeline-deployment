"""
Extract the best pipeline configuration from an evaluated AutoRAG trial.

This module reads the trial summary (which records the best module and parameters
per node) and the original pipeline config to produce a minimal YAML configuration
with exactly one module per node -- the best end-to-end pipeline.

Usage:
    from src.config_extraction import extract_best_config

    config = extract_best_config("path/to/trial_dir")
    # or save to file:
    config = extract_best_config("path/to/trial_dir", output_path="best.yaml")
"""

import logging
import os
import pathlib
from typing import Dict, List, Optional

import pandas as pd
import yaml

logger = logging.getLogger("AutoRAG")


def load_summary_file(
    filepath: str, dict_columns: Optional[List[str]] = None
) -> pd.DataFrame:
    """Load a trial summary CSV file and parse dict columns from string to dict.

    Args:
        filepath: Path to the summary CSV file.
        dict_columns: Column names that contain stringified dicts to be evaluated.

    Returns:
        DataFrame with parsed dict columns.
    """
    df = pd.read_csv(filepath)
    if dict_columns is not None:
        import ast

        for col in dict_columns:
            if col in df.columns:
                df[col] = df[col].apply(
                    lambda x: ast.literal_eval(x) if isinstance(x, str) else x
                )
    return df


def extract_node_line_names(config_dict: Dict) -> List[str]:
    """Extract node line names from the config dictionary, preserving order.

    Args:
        config_dict: The YAML configuration dict for the pipeline.

    Returns:
        Ordered list of node line names.
    """
    return [node_line["node_line_name"] for node_line in config_dict["node_lines"]]


def extract_node_strategy(config_dict: Dict) -> Dict:
    """Extract node strategies from the config dictionary.

    Args:
        config_dict: The YAML configuration dict for the pipeline.

    Returns:
        Dictionary mapping node_type to its strategy dict.
    """
    return {
        node["node_type"]: node.get("strategy", {})
        for node_line in config_dict["node_lines"]
        for node in node_line["nodes"]
    }


def summary_df_to_yaml(summary_df: pd.DataFrame, config_dict: Dict) -> Dict:
    """Convert a trial summary DataFrame to a deployable YAML config.

    Takes the summary of an evaluated trial (which records the best module per
    node) and the original pipeline config (for ordering and strategies), and
    produces a minimal config with exactly one module per node.

    Args:
        summary_df: Trial summary DataFrame with columns: node_line_name,
            node_type, best_module_filename, best_module_name,
            best_module_params, best_execution_time.
        config_dict: The original YAML config used for the trial.

    Returns:
        Dictionary suitable for YAML serialization or Runner initialization.
    """
    node_line_names = extract_node_line_names(config_dict)
    node_strategies = extract_node_strategy(config_dict)
    strategy_df = pd.DataFrame(
        {
            "node_type": list(node_strategies.keys()),
            "strategy": list(node_strategies.values()),
        }
    )
    summary_df = summary_df.merge(strategy_df, on="node_type", how="left")
    summary_df["categorical_node_line_name"] = pd.Categorical(
        summary_df["node_line_name"], categories=node_line_names, ordered=True
    )
    summary_df = summary_df.sort_values(by="categorical_node_line_name")
    grouped = summary_df.groupby("categorical_node_line_name", observed=False)

    node_lines = [
        {
            "node_line_name": node_line_name,
            "nodes": [
                {
                    "node_type": row["node_type"],
                    "strategy": row["strategy"],
                    "modules": [
                        {
                            "module_type": row["best_module_name"],
                            **row["best_module_params"],
                        }
                    ],
                }
                for _, row in node_line.iterrows()
            ],
        }
        for node_line_name, node_line in grouped
    ]
    return {"node_lines": node_lines}


def extract_vectordb_config(trial_path: str) -> List[Dict]:
    """Extract vector database configuration from the project resources.

    Args:
        trial_path: Path to the trial directory.

    Returns:
        List of vectordb config dicts. Falls back to default ChromaDB settings
        if no custom config is found.
    """
    project_dir = pathlib.PurePath(os.path.realpath(trial_path)).parent
    vectordb_config_path = os.path.join(project_dir, "resources", "vectordb.yaml")
    if not os.path.exists(vectordb_config_path):
        raise ValueError(f"vectordb.yaml does not exist in {vectordb_config_path}.")
    with open(vectordb_config_path, "r") as f:
        vectordb_dict = yaml.safe_load(f)
    result = vectordb_dict.get("vectordb", [])
    if len(result) != 0:
        return result
    # Default ChromaDB settings
    return [
        {
            "name": "default",
            "db_type": "chroma",
            "client_type": "persistent",
            "embedding_model": "openai",
            "collection_name": "openai",
            "path": os.path.join(str(project_dir), "resources", "chroma"),
        }
    ]


def extract_best_config(
    trial_path: str, output_path: Optional[str] = None
) -> Dict:
    """Extract the optimal pipeline configuration from an evaluated trial.

    Reads the trial's summary.csv (recording the best module per node) and the
    original config.yaml to produce a minimal YAML configuration representing
    the best end-to-end pipeline.

    Args:
        trial_path: Path to the evaluated trial directory. Must contain
            summary.csv and config.yaml.
        output_path: If provided, saves the extracted config to this YAML file.
            Must end with .yaml or .yml.

    Returns:
        Dictionary of the extracted pipeline configuration.

    Raises:
        ValueError: If summary.csv does not exist in the trial path.
    """
    summary_path = os.path.join(trial_path, "summary.csv")
    if not os.path.exists(summary_path):
        raise ValueError(f"summary.csv does not exist in {trial_path}.")
    trial_summary_df = load_summary_file(
        summary_path, dict_columns=["best_module_params"]
    )
    config_yaml_path = os.path.join(trial_path, "config.yaml")
    with open(config_yaml_path, "r") as f:
        config_dict = yaml.safe_load(f)
    yaml_dict = summary_df_to_yaml(trial_summary_df, config_dict)
    yaml_dict["vectordb"] = extract_vectordb_config(trial_path)
    if output_path is not None:
        with open(output_path, "w") as f:
            yaml.safe_dump(yaml_dict, f)
    return yaml_dict
