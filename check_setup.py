"""
Check that this machine is ready to run the app. Run it before `streamlit run app.py`:

    python check_setup.py

Prints what is missing and the exact command that fixes each problem.
"""

import importlib
import sys

from models import CHAT_MODEL, EMBED_MODEL, OLLAMA_BASE_URL, has_model, ollama_status

problems = 0


def report(ok: bool, label: str, fix: str = "") -> None:
    global problems
    print(f"[{'OK' if ok else 'FAIL'}] {label}")
    if not ok:
        problems += 1
        if fix:
            print(f"       fix: {fix}")


report(sys.version_info >= (3, 10), f"Python {sys.version.split()[0]} (need 3.10 or newer)",
       "install Python 3.10+ from https://www.python.org/downloads/")

PACKAGES = {
    "streamlit": "streamlit",
    "langchain_core": "langchain-core",
    "langchain_community": "langchain-community",
    "langchain_text_splitters": "langchain-text-splitters",
    "langchain_chroma": "langchain-chroma",
    "langchain_ollama": "langchain-ollama",
    "chromadb": "chromadb",
    "pypdf": "pypdf",
    "pandas": "pandas",
    "openpyxl": "openpyxl",
}
missing = []
for module, package in PACKAGES.items():
    try:
        importlib.import_module(module)
    except ImportError:
        missing.append(package)
report(not missing, "Python packages" + (f" (missing: {', '.join(missing)})" if missing else ""),
       "pip install -r requirements.txt")

try:  # AgentExecutor lives in `langchain` (0.x) or `langchain_classic` (1.x)
    try:
        importlib.import_module("langchain.agents").AgentExecutor
    except (ImportError, AttributeError):
        importlib.import_module("langchain_classic.agents").AgentExecutor
    agent_ok = True
except Exception:
    agent_ok = False
report(agent_ok, "AgentExecutor available (langchain or langchain-classic)",
       "pip install -r requirements.txt")

status = ollama_status()
report(status["running"], f"Ollama reachable at {OLLAMA_BASE_URL}",
       "start Ollama (open the Ollama app, or run `ollama serve`)")
if status["running"]:
    report(has_model(status["models"], CHAT_MODEL), f"Chat model '{CHAT_MODEL}' installed",
           f"ollama pull {CHAT_MODEL}")
    report(has_model(status["models"], EMBED_MODEL), f"Embedding model '{EMBED_MODEL}' installed",
           f"ollama pull {EMBED_MODEL}")

print()
if problems:
    print(f"{problems} problem(s) found. Fix them, then run this check again.")
    sys.exit(1)
print("All good. Start the app with:  streamlit run app.py")
