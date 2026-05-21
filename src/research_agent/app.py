"""Streamlit web UI for the research agent."""

import glob
import os
import re
import tempfile
from pathlib import Path

import streamlit as st

from core.model import load_model
from research_agent.config import Config
from research_agent.qa_agent import QAAgent
from research_agent.researcher import Researcher
from research_agent.session import Session
from research_agent.synthesizer import synthesize, report_to_markdown
from research_agent.answer import answer_to_markdown


MODEL_DIR = os.path.expanduser("~/Desktop/llama.cpp/models")
CONFIG_PATH = Path(__file__).parent.parent / "research_config.yaml"


def get_available_models() -> dict[str, str]:
    """Find all GGUF model files, grouping shards together."""
    models = {}
    shard_pattern = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")

    for path in glob.glob(os.path.join(MODEL_DIR, "*.gguf")):
        name = os.path.basename(path)
        if "vocab" in name.lower():
            continue

        match = shard_pattern.search(name)
        if match:
            part = int(match.group(1))
            if part == 1:
                base_name = name[:match.start()] + ".gguf"
                safe_label = base_name.replace("_", " ").replace("-", " ")
                size_mb = os.path.getsize(path) / (1024 * 1024)
                label = f"{safe_label} ({size_mb:.0f} MB)"
                models[label] = path
        else:
            size_mb = os.path.getsize(path) / (1024 * 1024)
            safe_name = name.replace("_", " ").replace("-", " ")
            label = f"{safe_name} ({size_mb:.0f} MB)"
            models[label] = path

    return dict(sorted(models.items()))


def init_session_state():
    if "running" not in st.session_state:
        st.session_state.running = False
    if "result_file" not in st.session_state:
        st.session_state.result_file = None
    if "result_text" not in st.session_state:
        st.session_state.result_text = ""
    if "progress_text" not in st.session_state:
        st.session_state.progress_text = ""


def run_qa(llm, question, config):
    """Run QA mode with progress tracking."""
    agent = QAAgent(llm, config, question)

    progress_bar = st.progress(0, text="Classifying question complexity...")

    def on_progress(stage, current, total):
        if stage == "classifying":
            progress_bar.progress(10, text="Classifying question complexity...")
        elif stage == "researching":
            pct = 10 + int((current / max(total, 1)) * 70)
            progress_bar.progress(pct, text=f"Researching (iteration {current}/{total})...")
        elif stage == "synthesizing answer":
            progress_bar.progress(90, text="Synthesizing answer...")

    answer = agent.run(progress_callback=on_progress)
    progress_bar.progress(100, text="Done!")

    return answer_to_markdown(answer)


def run_research(llm, topic, config):
    """Run research mode with progress tracking."""
    session = Session.create(topic=topic, sub_questions=[])

    progress_bar = st.progress(0, text="Generating research plan...")

    def on_progress(idx, total):
        pct = 10 + int((idx / max(total, 1)) * 70)
        sq = session.sub_questions[idx] if idx < len(session.sub_questions) else f"Sub-question {idx + 1}"
        progress_bar.progress(pct, text=f"Researching: {sq[:80]}")

    researcher = Researcher(llm, config, session)
    session = researcher.run(progress_callback=on_progress)

    progress_bar.progress(90, text="Synthesizing report...")
    report = synthesize(llm, session)
    progress_bar.progress(100, text="Done!")

    return report_to_markdown(report)


def main():
    st.set_page_config(
        page_title="Research Agent",
        page_icon="🔍",
        layout="wide",
    )

    st.title("🔍 Research Agent")

    init_session_state()

    with st.sidebar:
        st.header("Settings")

        models = get_available_models()
        if not models:
            st.error(f"No GGUF models found in {MODEL_DIR}")
            return

        selected_label = st.selectbox("Model", list(models.keys()))
        model_path = models[selected_label]

        mode = st.radio("Mode", ["QA", "Research"], help="QA: answer a question. Research: generate a topic report.")

        st.divider()
        st.caption(f"Models in: {MODEL_DIR}")

    question = st.text_area(
        "Question" if mode == "QA" else "Topic",
        placeholder="Why did the housing market crash in 2008?" if mode == "QA" else "climate change",
        height=100,
    )

    col1, col2 = st.columns([1, 4])
    with col1:
        run_btn = st.button("Research", type="primary", use_container_width=True, disabled=st.session_state.running)
    with col2:
        if question:
            st.caption(f"Mode: {mode} | Model: {os.path.basename(model_path)}")

    if run_btn and question:
        st.session_state.running = True
        st.session_state.result_file = None
        st.session_state.result_text = ""

        config = Config.from_file(CONFIG_PATH)
        config.model.path = model_path

        try:
            llm = load_model(
                model_path=model_path,
                n_ctx=config.model.n_ctx,
                n_gpu_layers=config.model.n_gpu_layers,
            )

            if mode == "QA":
                result = run_qa(llm, question, config)
            else:
                result = run_research(llm, question, config)

            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".md", mode="w")
            tmp.write(result)
            tmp.close()
            st.session_state.result_file = tmp.name
            st.session_state.result_text = result
        except Exception as e:
            st.error(f"Error: {e}")
        finally:
            st.session_state.running = False

    if st.session_state.result_text:
        st.divider()
        st.markdown(st.session_state.result_text)

        if st.session_state.result_file:
            st.download_button(
                label="Download as Markdown",
                data=st.session_state.result_text,
                file_name="research_result.md",
                mime="text/markdown",
            )


if __name__ == "__main__":
    main()
