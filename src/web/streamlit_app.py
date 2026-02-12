"""
Streamlit-based web chat interface for the RAG pipeline.

Provides a message-based chat UI with conversation history.

Usage:
    streamlit run src/web/streamlit_app.py -- --yaml_path best.yaml --project_dir ./project
"""

from typing import Optional

import click
import streamlit as st

from src.runner import Runner


def get_runner(
    yaml_path: Optional[str],
    project_dir: Optional[str],
    trial_path: Optional[str],
) -> Runner:
    """Create a Runner instance from either a YAML config or trial folder.

    Args:
        yaml_path: Path to the best.yaml config file.
        project_dir: Project directory with data and resources.
        trial_path: Path to the evaluated trial directory.

    Returns:
        Initialized Runner instance.

    Raises:
        ValueError: If neither or both of yaml_path and trial_path are given.
    """
    if not yaml_path and not trial_path:
        raise ValueError("yaml_path or trial_path must be given.")
    elif yaml_path and trial_path:
        raise ValueError("yaml_path and trial_path cannot be given at the same time.")
    elif yaml_path:
        return Runner.from_yaml(yaml_path, project_dir=project_dir)
    elif trial_path:
        return Runner.from_trial_folder(trial_path)


def set_initial_state() -> None:
    """Initialize Streamlit session state for chat messages."""
    if "messages" not in st.session_state:
        st.session_state["messages"] = [
            {"role": "assistant", "content": "Welcome! Ask me anything."}
        ]


def set_page_config() -> None:
    """Configure Streamlit page settings."""
    st.set_page_config(
        page_title="AutoRAG",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded",
        menu_items={
            "Get help": "https://github.com/Marker-Inc-Korea/AutoRAG/discussions",
            "Report a bug": "https://github.com/Marker-Inc-Korea/AutoRAG/issues",
        },
    )


def set_page_header() -> None:
    """Render the page header."""
    st.header("AutoRAG", anchor=False)
    st.caption("Input a question and get an answer from the given documents.")


def chat_box(runner: Runner) -> None:
    """Handle chat input and display responses.

    Args:
        runner: Initialized Runner for pipeline execution.
    """
    if query := st.chat_input("How can I help?"):
        st.session_state["messages"].append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("Processing..."):
                response = st.write(runner.run(query))

        st.session_state["messages"].append(
            {"role": "assistant", "content": response}
        )


@click.command()
@click.option("--yaml_path", type=str, help="Path to the YAML config file.")
@click.option("--project_dir", type=str, help="Path to the project directory.")
@click.option("--trial_path", type=str, help="Path to the trial directory.")
def run_web_server(
    yaml_path: Optional[str],
    project_dir: Optional[str],
    trial_path: Optional[str],
) -> None:
    """Launch the Streamlit web chat interface."""
    runner = get_runner(yaml_path, project_dir, trial_path)
    set_initial_state()
    set_page_config()
    set_page_header()
    chat_box(runner)


if __name__ == "__main__":
    run_web_server()
