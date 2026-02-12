"""
Base runner class for loading and executing optimized RAG pipeline modules.

The BaseRunner parses a pipeline configuration (one module per node),
dynamically resolves module classes through AutoRAG's support registry,
and instantiates them with their winning parameters.

This serves as the foundation for Runner (code), ApiRunner (REST API),
and GradioRunner (web chat) deployment modes.
"""

import logging
import os
from copy import deepcopy
from typing import Dict, Optional

import yaml

logger = logging.getLogger("AutoRAG")


def _load_yaml_config(yaml_path: str) -> Dict:
    """Load and return a YAML configuration file as a dictionary.

    Args:
        yaml_path: Path to the YAML file.

    Returns:
        Parsed configuration dictionary.
    """
    with open(yaml_path, "r") as f:
        return yaml.safe_load(f)


class BaseRunner:
    """Base class for running optimized AutoRAG pipelines.

    Loads a pipeline configuration with exactly one module per node,
    resolves each module via AutoRAG's support registry, and instantiates
    them in the correct execution order.

    Args:
        config: Pipeline config dict (from extract_best_config or YAML).
        project_dir: Project directory with corpus data and resources.
            Defaults to the current working directory.
    """

    def __init__(self, config: Dict, project_dir: Optional[str] = None):
        self.config = config
        project_dir = os.getcwd() if project_dir is None else project_dir
        os.environ["PROJECT_DIR"] = project_dir

        # Dynamically import AutoRAG's module registry
        from autorag.support import get_support_modules

        node_lines = deepcopy(self.config["node_lines"])
        self.module_instances = []
        self.module_params = []
        for node_line in node_lines:
            for node in node_line["nodes"]:
                if len(node["modules"]) != 1:
                    raise ValueError(
                        "The number of modules in a node must be 1 for using runner. "
                        "Please use extract_best_config to extract a single-module "
                        "config from an evaluated trial."
                    )
                module = node["modules"][0]
                module_type = module.pop("module_type")
                module_params = module
                module_instance = get_support_modules(module_type)(
                    project_dir=project_dir,
                    **module_params,
                )
                self.module_instances.append(module_instance)
                self.module_params.append(module_params)

        logger.info(
            "Loaded %d pipeline modules from config.", len(self.module_instances)
        )

    @classmethod
    def from_yaml(cls, yaml_path: str, project_dir: Optional[str] = None):
        """Create a runner from an extracted best-config YAML file.

        Args:
            yaml_path: Path to the best.yaml file.
            project_dir: Project directory with data and resources.

        Returns:
            Initialized runner instance.
        """
        config = _load_yaml_config(yaml_path)
        return cls(config, project_dir=project_dir)

    @classmethod
    def from_trial_folder(cls, trial_path: str):
        """Create a runner directly from an evaluated trial folder.

        Combines config extraction and initialization in one step.
        Sets project_dir to the parent directory of the trial folder.

        Args:
            trial_path: Path to the evaluated trial directory.

        Returns:
            Initialized runner instance.
        """
        from src.config_extraction import extract_best_config

        config = extract_best_config(trial_path)
        return cls(config, project_dir=os.path.dirname(trial_path))
