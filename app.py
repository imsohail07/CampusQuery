"""CampusQuery AI — Streamlit interface for the existing RAG pipeline."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

# Streamlit Community Cloud stores credentials in st.secrets rather than .env.
# Bridge those values into the environment because GroqAnswerGenerator reads
# GROQ_API_KEY and GROQ_MODEL from os.environ. Local .env remains supported.
try:
    cloud_api_key = st.secrets.get("GROQ_API_KEY")
    cloud_model = st.secrets.get("GROQ_MODEL")
except Exception:
    cloud_api_key = None
    cloud_model = None

if cloud_api_key:
    os.environ["GROQ_API_KEY"] = str(cloud_api_key)
if cloud_model:
    os.environ["GROQ_MODEL"] = str(cloud_model)

from src.answer_generator import AnswerGenerationError, FALLBACK_ANSWER, GroqAnswerGenerator
from src.chatbot import RAGChatbot
from src.data_loader import dataset_summary, load_faq_dataset
from src.retriever import FAQRetriever

DATA_PATH = ROOT / "data" / "college_faq.csv"
INDEX_PATH = ROOT / "artifacts" / "faiss_index"

st.set_page_config(
    page_title="CampusQuery AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #f5f7fb; }
    [data-testid="stSidebar"] { background: #101b2d; }
    [data-testid="stSidebar"] * { color: #e8eef8; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label { color: #e8eef8 !important; }
    .brand { font-family: 'Manrope', sans-serif; font-size: 1.55rem; font-weight: 800;
             letter-spacing: -0.04em; color: #14243b; margin-bottom: 0.1rem; }
    .brand span { color: #2864dc; }
    .subtitle { color: #64748b; margin-top: -0.25rem; margin-bottom: 1.2rem; }
    .eyebrow { color: #52709b; font-size: .72rem; font-weight: 700; letter-spacing: .12em;
               text-transform: uppercase; }
    .metric-card { background: white; border: 1px solid #e5eaf2; border-radius: 14px;
                   padding: 17px 19px; min-height: 104px; }
    .metric-label { color: #64748b; font-size: .82rem; font-weight: 600; }
    .metric-value { color: #14243b; font-family: 'Manrope',sans-serif; font-size: 1.7rem;
                    font-weight: 800; margin-top: 5px; }
    .info-strip { background: #edf4ff; border: 1px solid #d8e7ff; color: #294c7d;
                  border-radius: 12px; padding: 12px 15px; font-size: .88rem; }
    .source-id { color: #2864dc; font-weight: 700; font-size: .78rem; }
    .muted { color: #64748b; font-size: .84rem; }
    div[data-testid="stChatMessage"] { border: 1px solid #e7ebf2; border-radius: 14px;
                                      background: white; padding: 12px 15px; }
    .stButton button { border-radius: 9px; font-weight: 600; }
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_dataset() -> pd.DataFrame:
    return load_faq_dataset(DATA_PATH)


@st.cache_resource(show_spinner="Loading the retrieval model and knowledge index…")
def get_chatbot():
    if not INDEX_PATH.exists():
        raise FileNotFoundError(
            "The FAISS index was not found. Build it from the project root with: "
            "python scripts/build_index.py"
        )
    retriever = FAQRetriever.from_saved_index(INDEX_PATH)
    generator = GroqAnswerGenerator()
    return RAGChatbot(retriever, generator, top_k=5, min_similarity=0.30)


def metric_card(label: str, value: str) -> None:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div></div>',
        unsafe_allow_html=True,
    )


def render_sources(sources: tuple[dict, ...] | list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Evidence · {len(sources)} supporting record(s)", expanded=False):
        for source in sources:
            st.markdown(
                f'<div class="source-id">{source["record_id"]} · {source["category"]}'
                f' · similarity {source["similarity"]:.4f}</div>',
                unsafe_allow_html=True,
            )
            st.markdown(f'**Dataset question:** {source["question"]}')
            st.markdown(f'**Dataset answer:** {source["answer"]}')
            st.divider()


def render_sidebar(summary: dict) -> str:
    with st.sidebar:
        st.markdown(
            '<div style="font-family:Manrope;font-size:1.35rem;font-weight:800;'
            'letter-spacing:-.04em">CampusQuery <span style="color:#83aaff">AI</span></div>',
            unsafe_allow_html=True,
        )
        st.caption("Dataset-grounded university FAQ assistant")
        st.divider()
        page = st.radio(
            "WORKSPACE",
            ["Chat", "Dataset", "Evaluation", "About"],
            label_visibility="visible",
        )
        st.divider()
        st.markdown("**KNOWLEDGE BASE**")
        st.markdown(f"**{summary['record_count']}** FAQ records")
        st.markdown(f"**{summary['category_count']}** subject categories")
        st.markdown("FAISS · MiniLM · Groq")
        st.divider()
        st.caption("Prototype dataset: Northstar Institute of Technology")
        st.caption("All institutional information is synthetic.")
    return page


def run_chat_page(chatbot) -> None:
    st.markdown('<div class="eyebrow">CAMPUS ASSISTANT</div>', unsafe_allow_html=True)
    st.markdown('<div class="brand">Ask <span>CampusQuery</span></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Find answers from the supplied university FAQ dataset, '
        'with source evidence attached.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="info-strip">Answers are restricted to the project dataset. '
        'If the dataset does not contain enough evidence, the assistant will say so.</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    if "messages" not in st.session_state:
        st.session_state.messages = []

    top_left, top_right = st.columns([5, 1])
    with top_right:
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    if not st.session_state.messages:
        st.markdown("#### Try asking")
        suggestions = [
            "When does the central library close?",
            "What scholarships are available?",
            "How can I contact student support?",
        ]
        cols = st.columns(len(suggestions))
        for col, question in zip(cols, suggestions):
            with col:
                if st.button(question, key=f"suggest_{question}", use_container_width=True):
                    st.session_state.pending_question = question

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_sources(message.get("sources", []))
                if message.get("status") == "unavailable":
                    st.caption("No supporting dataset records were found.")
                elif message.get("status") == "error":
                    st.caption("The response could not be generated. Check the configuration and try again.")

    prompt = st.chat_input("Ask about admissions, academics, library, fees, campus services…")
    if st.session_state.get("pending_question"):
        prompt = st.session_state.pop("pending_question")
    if prompt:
        clean_prompt = prompt.strip()
        if not clean_prompt:
            st.warning("Please enter a question.")
            return
        st.session_state.messages.append({"role": "user", "content": clean_prompt})
        with st.chat_message("user"):
            st.markdown(clean_prompt)
        with st.chat_message("assistant"):
            with st.spinner("Searching the FAQ dataset and preparing an evidence-based answer…"):
                try:
                    request_start = time.perf_counter()
                    response = chatbot.ask(clean_prompt)
                    total_time = time.perf_counter() - request_start
                    st.markdown(response.answer)
                    st.caption(f"Response generated in {total_time:.2f} seconds")
                    render_sources(response.source_records)
                    if not response.answerable:
                        st.caption("No supporting dataset records were found.")
                    assistant_message = {
                        "role": "assistant",
                        "content": response.answer,
                        "sources": list(response.source_records),
                        "status": "answered" if response.answerable else "unavailable",
                    }
                except AnswerGenerationError as exc:
                    # The exception is shown without environment values or API credentials.
                    st.error(f"Answer generation failed: {exc}")
                    st.caption("Check that GROQ_API_KEY and GROQ_MODEL are correctly configured in .env.")
                    assistant_message = {
                        "role": "assistant",
                        "content": "I couldn't complete this request because the answer service is unavailable. Please try again.",
                        "sources": [],
                        "status": "error",
                    }
                except Exception as exc:
                    st.error(f"Application error: {exc}")
                    st.caption("Check the index files and local dependencies, then restart the app.")
                    assistant_message = {
                        "role": "assistant",
                        "content": "The application encountered an error while processing this question.",
                        "sources": [],
                        "status": "error",
                    }
        st.session_state.messages.append(assistant_message)


def run_dataset_page(frame: pd.DataFrame, summary: dict) -> None:
    st.markdown('<div class="eyebrow">KNOWLEDGE BASE</div>', unsafe_allow_html=True)
    st.markdown('<div class="brand">Dataset <span>overview</span></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Inspect the source corpus used by the retrieval pipeline.</div>',
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("FAQ records", str(summary["record_count"]))
    with c2:
        metric_card("Categories", str(summary["category_count"]))
    with c3:
        metric_card("Missing required values", str(summary["missing_required_values"]))
    st.write("")
    left, right = st.columns([1.05, 1])
    with left:
        st.markdown("#### Category distribution")
        counts = frame["category"].value_counts().rename_axis("Category").reset_index(name="Records")
        st.bar_chart(counts.set_index("Category"))
    with right:
        st.markdown("#### Dataset validation")
        st.success("CSV loaded and validated successfully.")
        st.markdown(f"- Unique record IDs: **{summary['record_count']}**")
        st.markdown(f"- Duplicate record IDs: **{summary['duplicate_record_ids']}**")
        st.markdown(f"- Missing required values: **{summary['missing_required_values']}**")
        st.markdown(f"- Source file: `data/college_faq.csv`")
        st.markdown(f"- Columns: `{', '.join(frame.columns)}`")
    st.markdown("#### Browse FAQ records")
    category_options = ["All categories"] + sorted(frame["category"].unique().tolist())
    selected = st.selectbox("Filter by category", category_options)
    view = frame if selected == "All categories" else frame[frame["category"] == selected]
    st.dataframe(
        view[["record_id", "category", "question", "answer"]],
        use_container_width=True,
        hide_index=True,
        height=440,
    )
    st.download_button(
        "Download source CSV",
        data=frame.to_csv(index=False).encode("utf-8"),
        file_name="college_faq.csv",
        mime="text/csv",
    )


def build_evaluation_cases(frame: pd.DataFrame) -> list[dict]:
    # Select one canonical question from five categories, plus three deliberately
    # out-of-corpus questions. This is a small smoke evaluation, not a full benchmark.
    cases = []
    for category in sorted(frame["category"].unique())[:5]:
        row = frame[frame["category"] == category].iloc[0]
        cases.append({
            "question": str(row["question"]),
            "expected_answerable": True,
            "expected_record_id": str(row["record_id"]),
            "category": category,
        })
    for question in [
        "What was the university's annual revenue last year?",
        "Who won the national cricket championship?",
        "What is the personal mobile number of the university president?",
    ]:
        cases.append({
            "question": question,
            "expected_answerable": False,
            "expected_record_id": "",
            "category": "Out-of-dataset",
        })
    return cases


def run_evaluation_page(chatbot, frame: pd.DataFrame) -> None:
    st.markdown('<div class="eyebrow">QUALITY CHECKS</div>', unsafe_allow_html=True)
    st.markdown('<div class="brand">RAG <span>evaluation</span></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Run a small end-to-end check of answerability and source citation behaviour.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="info-strip">This evaluation makes live Groq requests for each test question. '
        'It is a smoke test, not a statistically complete measure of factual accuracy.</div>',
        unsafe_allow_html=True,
    )
    cases = build_evaluation_cases(frame)
    st.write(f"**{len(cases)} test cases** · {sum(c['expected_answerable'] for c in cases)} answerable · "
             f"{sum(not c['expected_answerable'] for c in cases)} expected fallback")
    if st.button("Run evaluation", type="primary"):
        rows = []
        progress = st.progress(0, text="Starting evaluation…")
        for index, case in enumerate(cases, start=1):
            started = time.perf_counter()
            try:
                result = chatbot.ask(case["question"])
                elapsed = time.perf_counter() - started
                cited_ids = [source["record_id"] for source in result.source_records]
                if case["expected_answerable"]:
                    answerability_ok = result.answerable
                    citation_ok = case["expected_record_id"] in cited_ids
                    passed = answerability_ok and citation_ok
                else:
                    answerability_ok = not result.answerable and result.answer == FALLBACK_ANSWER
                    citation_ok = not result.source_records
                    passed = answerability_ok and citation_ok
                rows.append({
                    "Question": case["question"],
                    "Expected": "Answer" if case["expected_answerable"] else "Fallback",
                    "Actual": "Answer" if result.answerable else "Fallback",
                    "Pass": passed,
                    "Citation check": citation_ok,
                    "Expected source": case["expected_record_id"] or "—",
                    "Returned sources": ", ".join(cited_ids) or "—",
                    "Latency (s)": round(elapsed, 2),
                    "Response": result.answer,
                })
            except Exception as exc:
                elapsed = time.perf_counter() - started
                rows.append({
                    "Question": case["question"],
                    "Expected": "Answer" if case["expected_answerable"] else "Fallback",
                    "Actual": "Error",
                    "Pass": False,
                    "Citation check": False,
                    "Expected source": case["expected_record_id"] or "—",
                    "Returned sources": "—",
                    "Latency (s)": round(elapsed, 2),
                    "Response": str(exc),
                })
            progress.progress(index / len(cases), text=f"Evaluated {index} of {len(cases)}")
        st.session_state.evaluation_rows = rows
        progress.empty()

    if st.session_state.get("evaluation_rows"):
        results = st.session_state.evaluation_rows
        result_frame = pd.DataFrame(results)
        passed = int(result_frame["Pass"].sum())
        total = len(result_frame)
        a, b, c = st.columns(3)
        with a:
            metric_card("Passed", f"{passed}/{total}")
        with b:
            metric_card("Pass rate", f"{passed / total:.0%}")
        with c:
            metric_card("Avg. latency", f"{result_frame['Latency (s)'].mean():.2f}s")
        st.write("")
        st.dataframe(
            result_frame[["Question", "Expected", "Actual", "Pass", "Citation check",
                          "Expected source", "Returned sources", "Latency (s)"]],
            use_container_width=True,
            hide_index=True,
        )
        with st.expander("Inspect generated responses"):
            for row in results:
                st.markdown(f"**{row['Question']}**")
                st.markdown(row["Response"])
                st.caption(
                    f"Expected source: {row['Expected source']} · "
                    f"Returned: {row['Returned sources']} · "
                    f"{'PASS' if row['Pass'] else 'REVIEW'}"
                )
                st.divider()
        st.download_button(
            "Download evaluation report (CSV)",
            data=result_frame.to_csv(index=False).encode("utf-8"),
            file_name="campusquery_evaluation.csv",
            mime="text/csv",
        )


def run_about_page() -> None:
    st.markdown('<div class="eyebrow">PROJECT INFORMATION</div>', unsafe_allow_html=True)
    st.markdown('<div class="brand">About <span>CampusQuery AI</span></div>', unsafe_allow_html=True)
    st.markdown(
        "CampusQuery AI is a Retrieval-Augmented Generation (RAG) demonstration that answers "
        "questions using a bounded CSV FAQ corpus. It retrieves relevant records with semantic "
        "embeddings and FAISS, then asks a language model to produce a concise answer grounded "
        "in those records."
    )
    st.markdown("#### Architecture")
    st.code(
        "User question\n"
        "    ↓\n"
        "Sentence Transformers · all-MiniLM-L6-v2\n"
        "    ↓\n"
        "FAISS similarity search · top 5\n"
        "    ↓\n"
        "Similarity threshold · 0.30\n"
        "    ↓\n"
        "Groq structured answer generation\n"
        "    ↓\n"
        "Answer + validated source record IDs\n"
        "    ↓\n"
        "Streamlit chat and evidence panel",
        language="text",
    )
    st.markdown("#### Technology")
    st.markdown(
        "- **Interface:** Streamlit\n"
        "- **Data processing:** Python and Pandas\n"
        "- **Embeddings:** Sentence Transformers (`all-MiniLM-L6-v2`)\n"
        "- **Vector search:** FAISS with normalized inner-product similarity\n"
        "- **Answer generation:** Groq API\n"
        "- **Validation:** Pytest"
    )
    st.warning(
        "**Synthetic dataset notice:** Northstar Institute of Technology is fictional. "
        "All policies, timings, fees, contacts and services in the included dataset are "
        "synthetic examples and must not be treated as real institutional information."
    )
    st.markdown("#### Grounding limitations")
    st.markdown(
        "A valid source ID confirms that a cited record was retrieved; it does not mathematically "
        "prove every generated sentence is entailed by that record. Similarity thresholds are "
        "heuristics and require evaluation against representative questions."
    )


def main() -> None:
    try:
        frame = get_dataset()
        summary = dataset_summary(frame)
    except Exception as exc:
        st.error(f"Dataset could not be loaded: {exc}")
        st.info("Check that data/college_faq.csv exists and follows the required schema.")
        st.stop()

    page = render_sidebar(summary)
    chatbot = None
    if page in ("Chat", "Evaluation"):
        try:
            chatbot = get_chatbot()
        except Exception as exc:
            st.error(f"RAG components could not be initialized: {exc}")
            st.info(
                "From the project root, install requirements with "
                "`python -m pip install -r requirements.txt`. If the index is missing, "
                "run `python scripts/build_index.py`. Confirm GROQ_API_KEY is set in .env."
            )
            st.stop()

    if page == "Chat":
        run_chat_page(chatbot)
    elif page == "Dataset":
        run_dataset_page(frame, summary)
    elif page == "Evaluation":
        run_evaluation_page(chatbot, frame)
    else:
        run_about_page()


if __name__ == "__main__":
    main()
