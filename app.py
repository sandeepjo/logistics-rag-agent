"""
Streamlit chat app: a tool-calling agent over your documents (runs locally with Ollama).

    streamlit run app.py

Sidebar: Ollama status, document list, upload, re-index.
Main:    chat with the agent; every answer shows which tools were used and
         the document chunks (sources) it retrieved, with cited ones marked.

The agent (build_agent / run_agent) lives in this file. The LLM decides per question
whether to search the documents (search_documents), call a calculator or the SKU
lookup, chain several, or say it doesn't know.
"""

from __future__ import annotations

import logging
import os
import re
import sys
from pathlib import Path

# chromadb needs SQLite >= 3.35. On an older system, `pip install pysqlite3-binary`
# and this swaps it in. Harmless if the package is not installed.
try:
    import pysqlite3  # noqa: F401

    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import streamlit as st

st.set_page_config(page_title="Document Q&A Agent", page_icon="📚", layout="wide")

from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402

try:  # langchain 0.x
    from langchain.agents import AgentExecutor, create_tool_calling_agent  # noqa: E402
except ImportError:  # langchain 1.x moved the classic agent API
    from langchain_classic.agents import AgentExecutor, create_tool_calling_agent  # noqa: E402

from ingest import (  # noqa: E402
    default_data_dir,
    default_persist_dir,
    index_directory,
    index_stats,
    list_documents,
)
from models import (  # noqa: E402
    CHAT_MODEL,
    EMBED_MODEL,
    OLLAMA_BASE_URL,
    get_embeddings,
    get_llm,
    has_model,
    ollama_status,
)
from prompts import AGENT_PROMPT  # noqa: E402
from tools import get_tools  # noqa: E402

# ------------------------------------------------------------------ config
DATA_DIR = Path(default_data_dir())  # documents to index (env DATA_DIR)
MAX_UPLOAD_MB = 50
UPLOAD_TYPES = ["txt", "md", "pdf", "csv", "xlsx", "xlsm", "xls"]
TOP_K = int(os.getenv("TOP_K", "4"))
MAX_DISTANCE = float(os.environ["MAX_DISTANCE"]) if os.getenv("MAX_DISTANCE") else None

# Persistent vector store (git-ignored), kept apart from the documents in data/.
PERSIST_DIR = default_persist_dir()

EXAMPLES = [
    "What does the inventory routing problem (IRP) address?",
    "What is the EOQ for 12,000 units a year, $50 per order and $2.40 holding cost per unit?",
    "Is SKU-1002 below its reorder point?",
]

DATA_DIR.mkdir(parents=True, exist_ok=True)


@st.cache_resource
def load_embeddings():
    return get_embeddings()


# ----------------------------------------------------------------- logging
logger = logging.getLogger("rag")
if not logger.handlers:  # Streamlit re-runs this script often; add handlers once
    logger.setLevel(logging.DEBUG)
    _fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for _handler in (logging.StreamHandler(sys.stderr), logging.FileHandler("rag_debug.log")):
        _handler.setFormatter(_fmt)
        logger.addHandler(_handler)


# ------------------------------------------------------------------- agent
def build_agent(persist_dir: str, llm, k: int = 4, max_distance: float | None = None,
                embeddings=None, collector: list | None = None) -> AgentExecutor:
    """Build the tool-calling agent.

    llm:       a tool-calling chat model (see models.get_llm)
    collector: optional list that search_documents fills with the chunks it returns
    """
    tools = get_tools(persist_dir, k, max_distance, embeddings, collector)
    agent = create_tool_calling_agent(llm, tools, AGENT_PROMPT)
    return AgentExecutor(
        agent=agent,
        tools=tools,
        return_intermediate_steps=True,  # so the UI can show which tools were called
        max_iterations=6,                # stop runaway tool loops
        handle_parsing_errors=True,
    )


def run_agent(executor: AgentExecutor, question: str, history: list | None = None):
    """Run one question. Returns (answer, steps) where steps is a list of
    {"tool": name, "input": args, "output": text} in call order."""
    logger.debug("USER QUESTION: %s", question)
    result = executor.invoke({"input": question, "chat_history": history or []})

    steps = []
    for action, observation in result.get("intermediate_steps", []):
        logger.debug("TOOL CALL %s(%s) -> %s", action.tool, action.tool_input, observation)
        steps.append({"tool": action.tool, "input": action.tool_input, "output": str(observation)})
    return result["output"], steps


# ------------------------------------------------------------------- state
def init_state() -> None:
    defaults = {
        "messages": [],        # {"role", "content", "tools", "sources"}
        "pending": None,       # example question clicked
        "collector": [],       # chunks retrieved during the current question
        "executor": None,
        "executor_key": None,
        "index_stats": None,   # {"chunks": n, "per_file": {...}}
        "index_version": 0,    # bumped on re-index so the agent is rebuilt
        "index_error": None,
        "uploader_n": 0,       # changing the key resets the file uploader
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def reindex(progress_slot=None) -> None:
    """Rebuild the index from the data folder."""
    bar = progress_slot.progress(0.0, text="Reading documents…") if progress_slot else None

    def progress(done: int, total: int) -> None:
        if bar:
            bar.progress(done / total, text=f"Embedding {done}/{total} chunks")

    try:
        stats = index_directory(str(DATA_DIR), PERSIST_DIR, load_embeddings(), progress)
        st.session_state.index_stats = stats
        st.session_state.index_error = None
        st.session_state.index_version += 1
    except Exception as exc:
        st.session_state.index_error = f"{type(exc).__name__}: {exc}"
    finally:
        if bar:
            bar.empty()


def ensure_index() -> None:
    """Reuse an existing index, or build one the first time documents are present."""
    if st.session_state.index_stats is not None or st.session_state.index_error:
        return
    try:
        if Path(PERSIST_DIR).is_dir():
            stats = index_stats(PERSIST_DIR, load_embeddings())
            if stats["chunks"]:
                st.session_state.index_stats = stats
                return
        if list_documents(str(DATA_DIR)):
            with st.spinner("Indexing documents (first run)…"):
                reindex()
        else:
            st.session_state.index_stats = {"chunks": 0, "per_file": {}}
    except Exception as exc:
        st.session_state.index_error = f"{type(exc).__name__}: {exc}"


# ----------------------------------------------------------------- helpers
def fmt_size(num: float) -> str:
    for unit in ("B", "KB", "MB"):
        if num < 1024 or unit == "MB":
            return f"{num:.0f} {unit}" if unit == "B" else f"{num:.1f} {unit}"
        num /= 1024
    return f"{num} B"


def cited_ids(answer: str) -> set[int]:
    return {int(n) for n in re.findall(r"\[(\d+)\]", answer)}


def tool_label(step: dict) -> str:
    args = step["input"]
    if isinstance(args, dict):
        args = ", ".join(f"{k}={v!r}" for k, v in args.items())
    label = f"{step['tool']}({args})"
    return label if len(label) <= 110 else label[:107] + "…)"


def history_messages(messages: list[dict]) -> list:
    out = []
    for m in messages[-10:]:
        out.append(HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"]))
    return out


def get_executor(model: str):
    cfg = (model, st.session_state.index_version)
    if st.session_state.executor is None or st.session_state.executor_key != cfg:
        collector: list = []
        st.session_state.collector = collector
        st.session_state.executor = build_agent(
            PERSIST_DIR, get_llm(model), TOP_K, MAX_DISTANCE, load_embeddings(), collector
        )
        st.session_state.executor_key = cfg
    return st.session_state.executor


def render_meta(msg: dict) -> None:
    """Tools-used note and source citations under an assistant answer."""
    steps = msg.get("tools", [])
    if steps:
        st.caption("🛠️ **Tools used:** " + " · ".join(f"`{tool_label(s)}`" for s in steps))
    else:
        st.caption("🛠️ **Tools used:** none (answered directly)")

    other = [s for s in steps if s["tool"] != "search_documents"]
    if other:
        with st.expander("Tool results"):
            for s in other:
                st.markdown(f"**{s['tool']}**")
                st.code(s["output"][:1500], language="json")

    sources = msg.get("sources", [])
    if sources:
        cited = cited_ids(msg["content"])
        n_cited = len(cited & {s["id"] for s in sources})
        with st.expander(f"📎 Sources — {len(sources)} chunk(s) retrieved, {n_cited} cited"):
            for s in sources:
                status = "cited" if s["id"] in cited else "retrieved"
                where = f" · {s['location']}" if s["location"] else ""
                st.markdown(f"**[{s['id']}] {s['source']}**{where} · distance {s['distance']:.3f} · _{status}_")
                text = s["text"]
                st.text(text if len(text) <= 600 else text[:600] + " …")


# ------------------------------------------------------------------ layout
init_state()
status = ollama_status()
embed_ok = status["running"] and has_model(status["models"], EMBED_MODEL)
if embed_ok:
    ensure_index()

with st.sidebar:
    st.title("📚 Document Q&A")

    # ---- Ollama status and model choice
    if not status["running"]:
        st.error(f"Ollama is not reachable at {OLLAMA_BASE_URL}. Start it (`ollama serve`, or open "
                 "the Ollama app) and reload this page.")
    else:
        st.success("Ollama is running")
        if not embed_ok:
            st.warning(f"Embedding model missing. Run:\n\n`ollama pull {EMBED_MODEL}`")

    chat_models = [m for m in status["models"] if m.split(":")[0] != EMBED_MODEL.split(":")[0]]
    if chat_models:
        default_idx = next((i for i, m in enumerate(chat_models) if has_model([m], CHAT_MODEL)), 0)
        chat_model = st.selectbox("Chat model", chat_models, index=default_idx)
    else:
        chat_model = CHAT_MODEL
        if status["running"]:
            st.warning(f"No chat model installed. Run:\n\n`ollama pull {CHAT_MODEL}`")
    chat_ready = status["running"] and bool(chat_models)
    st.caption(f"Embeddings: `{EMBED_MODEL}`")

    # ---- documents
    st.subheader("Documents")
    files = list_documents(str(DATA_DIR))
    stats = st.session_state.index_stats
    per_file = stats["per_file"] if stats else {}
    if not files:
        st.caption("No documents yet. Add some below, or copy files into the `data/` folder.")
    for f in files:
        chunks = per_file.get(f.name)
        st.markdown(f"{'✅' if chunks else '⏳'} **{f.relative_to(DATA_DIR)}**")
        st.caption(f"{fmt_size(f.stat().st_size)} · " + (f"{chunks} chunks" if chunks else "not indexed yet"))

    uploads = st.file_uploader(
        "Add documents", type=UPLOAD_TYPES, accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_n}",
        help=f"Saved into the data/ folder. Up to {MAX_UPLOAD_MB} MB each.",
    )
    if uploads:
        saved = 0
        for up in uploads:
            name = Path(up.name).name
            if name.startswith((".", "~$")):
                continue
            if up.size > MAX_UPLOAD_MB * 1024 * 1024:
                st.warning(f"{name} is larger than {MAX_UPLOAD_MB} MB; skipped.")
                continue
            (DATA_DIR / name).write_bytes(up.getbuffer())
            saved += 1
        if saved:
            st.session_state.uploader_n += 1
            st.rerun()

    if any(f.name not in per_file for f in files):
        st.warning("New or changed files are not searchable until you re-index.")

    progress_slot = st.empty()
    if st.button("🔄 Re-index documents", type="primary", disabled=not embed_ok):
        reindex(progress_slot)
        st.rerun()

    if st.session_state.index_error:
        st.error(f"Indexing failed: {st.session_state.index_error}")
    elif stats is not None:
        st.caption(f"Index: {stats['chunks']} chunks from {len(per_file)} file(s)")

    st.divider()
    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()
    with st.expander("About"):
        st.markdown(
            "The agent chooses between four tools:\n"
            "- `search_documents` — retrieve passages from the indexed files\n"
            "- `eoq_calculator` — Economic Order Quantity\n"
            "- `safety_stock_estimator` — safety stock\n"
            "- `lookup_sample_inventory` — mock SKU records\n\n"
            "Answers about documents are limited to retrieved text; if it isn't there, "
            "the agent says it doesn't know."
        )

# ---- main chat area
st.title("Document Q&A Agent")
st.caption("Ask about your documents, or request an inventory calculation. "
           "Each answer lists the tools used and the sources retrieved.")

stats = st.session_state.index_stats
if embed_ok and stats is not None and not stats["chunks"] and not st.session_state.index_error:
    st.info("No documents are indexed yet. Add files in the sidebar and click **Re-index**. "
            "Calculator and SKU questions still work.")
if not chat_ready:
    st.info("Waiting for Ollama and a chat model. See the sidebar for what to fix.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_meta(msg)

if not st.session_state.messages:
    cols = st.columns(len(EXAMPLES))
    for col, text in zip(cols, EXAMPLES):
        if col.button(text, disabled=not chat_ready):
            st.session_state.pending = text
            st.rerun()

prompt = st.chat_input("Ask a question…", disabled=not chat_ready)
if st.session_state.pending:
    prompt, st.session_state.pending = st.session_state.pending, None

if prompt:
    history = history_messages(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.spinner(f"Thinking with {chat_model}…"):
                executor = get_executor(chat_model)
                st.session_state.collector.clear()
                answer, steps = run_agent(executor, prompt, history)
                sources = list(st.session_state.collector)
            reply = {"role": "assistant", "content": answer, "tools": steps, "sources": sources}
            st.markdown(answer)
            render_meta(reply)
            st.session_state.messages.append(reply)
        except Exception as exc:
            st.error(f"Something went wrong: {type(exc).__name__}: {exc}\n\n"
                     "If this mentions tools, pick a chat model that supports tool calling "
                     "(for example llama3.1:8b or qwen2.5).")
            st.session_state.messages.pop()  # drop the unanswered question
