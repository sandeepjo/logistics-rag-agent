# 📚 Document Q&A Agent (local, Ollama)

A chat app that answers questions from your own documents (RAG) and can also call
inventory tools. Everything runs on your computer through [Ollama](https://ollama.com),
with no API keys and no cloud services.

Every answer shows **which tools were used** and **which document chunks it retrieved**,
with the ones the answer cites marked.

## Quick start

```bash
# 1. Install Ollama (see below), then download the two models
ollama pull llama3.2
ollama pull nomic-embed-text

# 2. Get the code and install the Python packages
cd logistics-rag-agent
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Check everything is ready (optional but recommended)
python check_setup.py

# 4. Start the app
streamlit run app.py
```

The app opens at <http://localhost:8501>. **`app.py` is the file you run**, through
`streamlit run`.

## Prerequisites

| Requirement | Details |
|---|---|
| **Python 3.10 or newer** | Check with `python --version`. Download from <https://www.python.org/downloads/> |
| **Ollama** | macOS / Windows: installer from <https://ollama.com/download>. Linux: `curl -fsSL https://ollama.com/install.sh \| sh`. It must be running while you use the app (the desktop app starts it; otherwise run `ollama serve` in a spare terminal). |
| **Chat model** | `ollama pull llama3.2`. Any Ollama model with tool-calling support works (for example `qwen2.5`). |
| **Embedding model** | `ollama pull nomic-embed-text` |
| **Disk and memory** | A few GB for the models. `llama3.2` (3B) runs on most laptops. |
| **Internet** | Only to install packages and download the models. After that it runs offline. |

## Using the app

1. On first start the app indexes the sample files in `data/`. This takes a few seconds.
2. Click one of the example questions, or type your own.
3. Under each answer you will see:
   - 🛠️ **Tools used**, such as `search_documents(query='…')` or `eoq_calculator(annual_demand=12000, …)`
   - 📎 **Sources**: every retrieved chunk with its file, page or sheet, distance, and a
     *cited* or *retrieved* badge
4. **Your own documents:** drop files into the `data/` folder or use the sidebar upload box,
   then click **🔄 Re-index documents**. Supported: `.txt` `.md` `.pdf` `.csv` `.xlsx` `.xlsm` `.xls`.
5. Switch chat models from the sidebar's **Chat model** list (it shows what you have installed).

The agent has four tools and decides which to use for each question:

| Tool | Purpose |
|---|---|
| `search_documents` | Retrieve passages from the indexed files |
| `eoq_calculator` | Economic Order Quantity |
| `safety_stock_estimator` | Safety stock from demand variability, lead time, z-score |
| `lookup_sample_inventory` | Mock SKU records (SKU-1001, 1002, 2001, 3001) |

Answers about documents must come from retrieved text. If the documents don't cover the
question, the agent says it doesn't know.

## Command-line indexing (optional)

The app indexes `data/` by itself, but you can also build the index from a terminal:

```bash
python ingest.py                                   # data/  ->  chroma_db/
python ingest.py --data ./my_files --persist ./my_chroma_db
```

Re-running rebuilds the index from scratch, so it never creates duplicates. The agent itself
lives in `app.py` and is used through the app.

## Configuration (optional)

Environment variables, for example `CHAT_MODEL=qwen2.5 streamlit run app.py`
(Windows PowerShell: `$env:CHAT_MODEL="qwen2.5"; streamlit run app.py`).

| Name | Default | Meaning |
|---|---|---|
| `CHAT_MODEL` | `llama3.2` | Default chat model |
| `EMBED_MODEL` | `nomic-embed-text` | Embedding model. Changing it creates a separate index |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Where Ollama listens |
| `TOP_K` | `4` | Chunks retrieved per search |
| `MAX_DISTANCE` | unset | Ignore chunks farther than this; tune using `rag_debug.log` |
| `DATA_DIR` | `data` | Folder with the documents to index |
| `PERSIST_DIR` | `chroma_db` | Where the persistent vector store is kept (separate from `data/`) |

Each question is logged with the retrieved chunks and their distances in `rag_debug.log`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Sidebar says **Ollama is not reachable** | Start Ollama (open the app, or `ollama serve`) and reload the page |
| Sidebar asks for a missing model | Run the `ollama pull ...` command it shows, then reload |
| `ModuleNotFoundError` | Activate your virtual environment, then `pip install -r requirements.txt` |
| `SyntaxError` or odd type-hint errors | Python is older than 3.10. Install a newer one |
| Answers ignore the documents, or tool errors appear | The chat model may not support tool calling well. Try `llama3.2` or `qwen2.5`, or a larger model |
| New files don't show up in answers | Click **Re-index documents** |
| Slow first answer | The model is loading into memory. Later answers are faster |
| chromadb complains about SQLite (older Linux) | `pip install pysqlite3-binary`. The app uses it automatically |
| Want a clean slate | Stop the app and delete the `chroma_db/` folder (not `data/`, which holds your documents). It is rebuilt on next start |

## Sharing the code through git

Clone the repo, then follow the Quick start above. `chroma_db/`, `rag_debug.log` and `.venv/` are
git-ignored, so each person builds their own index on first run. The documents in `data/`
are committed, so everyone indexes the same files. Other machines may install newer
LangChain versions than yours. Once the app works for you, run `pip freeze > requirements.txt`
and commit it so everyone gets the same versions.

## Project layout

```
app.py             Streamlit UI and the agent (run this)
check_setup.py     checks Python, packages, Ollama and models
tools.py           search_documents, EOQ, safety stock, SKU lookup
prompts.py         agent system prompt
models.py          Ollama chat and embedding models, health check
ingest.py          loaders, chunking, indexing (also a CLI)
data/              documents to index (two samples included)
chroma_db/         persistent vector store, created on first run (git-ignored)
requirements.txt
.streamlit/        theme and upload size
```
