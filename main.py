"""Rama V2 root orchestrator and Streamlit evaluation GUI.

Usage: python main.py [gui|paraphrase TEXT|info]
Direct GUI launch: streamlit run main.py
"""
from __future__ import annotations
import os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def launch_gui():
    try:
        import streamlit  # noqa: F401
    except ImportError as exc:
        raise SystemExit('GUI dependency missing. Install with: pip install -e ".[gui]"') from exc
    command = [sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve())]
    raise SystemExit(subprocess.call(command, cwd=ROOT))

def render_gui():
    import streamlit as st
    import pandas as pd
    from rama.config import RamaConfig
    from rama.pipeline import RamaParaphraserSystem
    from rama.feedback_store import FeedbackStore

    st.set_page_config(page_title="Rama Paraphraser V2", page_icon="🧠", layout="wide")
    st.title("Rama Paraphraser V2")
    st.caption("Generate · inspect · score · teach Rama with human feedback")
    with st.sidebar:
        st.header("Engine settings")
        cfg = RamaConfig.from_env()
        cfg.score_threshold = st.slider("Automatic acceptance threshold", 0.0, 1.0, float(cfg.score_threshold), 0.01)
        cfg.max_retries = st.number_input("Generation attempts", min_value=1, max_value=5, value=int(cfg.max_retries), step=1)
        st.caption(f"Generator: `{cfg.generator_model}`")
        st.caption(f"Embedding model: `{cfg.embedding_model}`")
        st.caption("Human score scale: 0.00 = 0/100 · 1.00 = 100/100")

    @st.cache_resource(show_spinner="Loading Rama models (first run downloads model weights)...")
    def load_system(generator_model, embedding_model, ranker_model, device, threshold, retries, sem_w, nov_w, min_nov, max_nov, max_chars):
        config = RamaConfig(generator_model=generator_model, embedding_model=embedding_model, ranker_model=ranker_model, device=device, score_threshold=threshold, max_retries=int(retries), semantic_weight=sem_w, novelty_weight=nov_w, min_novelty=min_nov, max_novelty=max_nov, max_input_chars=max_chars)
        return RamaParaphraserSystem(config)

    config = RamaConfig.from_env()
    config.score_threshold = float(cfg.score_threshold); config.max_retries = int(cfg.max_retries)
    try:
        system = load_system(config.generator_model, config.embedding_model, config.ranker_model, config.device, config.score_threshold, config.max_retries, config.semantic_weight, config.novelty_weight, config.min_novelty, config.max_novelty, config.max_input_chars)
    except Exception as exc:
        st.error(f"Could not initialize the model stack: {exc}")
        st.info("Check network access, model names, available memory, and installation dependencies.")
        st.stop()

    if "original_text" not in st.session_state: st.session_state.original_text = ""
    if "candidate_text" not in st.session_state: st.session_state.candidate_text = ""
    if "generation_history" not in st.session_state: st.session_state.generation_history = []
    original = st.text_area("Original text", key="original_text", height=180, placeholder="Paste the text you want Rama to paraphrase...")
    left, right = st.columns([1, 1])
    with left:
        generate = st.button("Generate paraphrase", type="primary", use_container_width=True, disabled=not original.strip())
    with right:
        st.metric("Saved human ratings", FeedbackStore(os.getenv("RAMA_FEEDBACK_FILE", "data/feedback.tsv")).count())
    if generate:
        try:
            with st.spinner("Generating and evaluating candidate(s)..."):
                st.session_state.generation_history = system.generate_candidates(original)
            best = max(st.session_state.generation_history, key=lambda row: row["score"])
            st.session_state.candidate_text = best["candidate"]
            st.session_state.selected_attempt = best["attempt"]
        except Exception as exc:
            st.error(f"Generation failed: {exc}")

    history = st.session_state.generation_history
    if history:
        st.subheader("Generation attempts")
        for row in history:
            st.write(f"Attempt {row['attempt']} · model score **{row['score']*100:.1f}/100** · semantic {row['semantic_similarity']:.3f} · lexical novelty {row['lexical_novelty']:.3f}")
        options = {f"Attempt {row['attempt']} — {row['score']*100:.1f}/100": row["attempt"] for row in history}
        selected_label = st.selectbox("Candidate to review", list(options), index=max(0, list(options.values()).index(st.session_state.get("selected_attempt", options[list(options)[0]]))))
        chosen_attempt = options[selected_label]
        selected_row = next(row for row in history if row["attempt"] == chosen_attempt)
        if st.session_state.get("selected_attempt") != chosen_attempt:
            st.session_state.selected_attempt = chosen_attempt
            st.session_state.candidate_text = selected_row["candidate"]

    st.subheader("Review and score")
    candidate = st.text_area("Candidate paraphrase (you may edit it before scoring)", key="candidate_text", height=180, placeholder="Generated candidate appears here...")
    if original.strip() and candidate.strip():
        try:
            breakdown = system.evaluate(original, candidate)
            a,b,c = st.columns(3)
            a.metric("Rama model score", f"{breakdown.final_score*100:.1f}/100")
            b.metric("Semantic similarity", f"{breakdown.semantic_similarity*100:.1f}%")
            c.metric("Lexical novelty", f"{breakdown.lexical_novelty*100:.1f}%")
            st.caption("Model score is an estimate. Your human score below is the feedback label saved for future ranker training.")
        except Exception as exc:
            breakdown = None
            st.warning(f"Could not score this candidate: {exc}")
    else:
        breakdown = None
        st.caption("Enter original text and generate or paste a candidate to enable evaluation.")

    human_score = st.slider("Your correct quality score", min_value=0.0, max_value=1.0, value=0.80, step=0.01, format="%.2f", help="0.00 means 0/100 (completely wrong); 1.00 means 100/100 (excellent paraphrase).")
    st.metric("Your score", f"{human_score*100:.0f}/100")
    feedback = st.text_area("Feedback / correction notes", placeholder="Explain what is correct, incorrect, missing, distorted, or unnatural...")
    if st.button("Save human feedback to TSV", use_container_width=True, disabled=not (original.strip() and candidate.strip())):
        path = FeedbackStore(os.getenv("RAMA_FEEDBACK_FILE", "data/feedback.tsv")).save(original, candidate, human_score, feedback)
        st.success(f"Saved rating: {human_score:.2f} ({human_score*100:.0f}/100) → {path}")
        st.caption("Ratings are stored locally. They do not change model weights until you explicitly train the V2 ranker.")

    feedback_path = Path(os.getenv("RAMA_FEEDBACK_FILE", "data/feedback.tsv"))
    if feedback_path.exists():
        st.subheader("Feedback dataset")
        try:
            frame = pd.read_csv(feedback_path, sep="\t")
            st.dataframe(frame.tail(20), use_container_width=True, hide_index=True)
            st.download_button("Download feedback.tsv", data=feedback_path.read_bytes(), file_name="feedback.tsv", mime="text/tab-separated-values")
        except Exception as exc: st.warning(f"Could not display the feedback TSV: {exc}")

    st.divider()
    st.caption("Rama V2 · Human-in-the-loop evaluation. Feedback is append-only and stored in data/feedback.tsv by default.")

def main():
    args = sys.argv[1:]
    if args and args[0] in {"paraphrase", "info"}:
        from rama.cli import main as cli_main
        cli_main(); return
    if args and args[0] == "gui":
        launch_gui(); return
    # When invoked by Streamlit, render the application; python main.py defaults to launching it.
    if "streamlit" in sys.modules or os.environ.get("STREAMLIT_SERVER_RUNNING") or "streamlit" in Path(sys.argv[0]).name.lower():
        render_gui()
    else:
        launch_gui()

if __name__ == "__main__": main()
