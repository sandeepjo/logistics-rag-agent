"""
Split documents into chunks, embed them, and store them in a persistent Chroma
vector store. Used by the CLI below and by the Streamlit app (app.py).

Documents are read from data/ and the vector store is written to chroma_db/ (git-ignored).

Embeddings come from models.get_embeddings() (Ollama, nomic-embed-text by default).

Setup (local, Ollama):
    ollama pull nomic-embed-text
    pip install -r requirements.txt

Usage:
    python ingest.py                                  # data/  ->  chroma_db/
    python ingest.py --data ./my_files --persist ./my_chroma_db
"""

import argparse
import csv
import os
from collections import Counter
from pathlib import Path
from typing import Callable

import pandas as pd

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from models import COLLECTION_NAME, get_embeddings

CHUNK_SIZE = 700       # within the 500-800 range
CHUNK_OVERLAP = 100    # within the 80-120 range


EXCEL_SUFFIXES = {".xlsx", ".xlsm", ".xls"}


def default_data_dir() -> str:
    """Folder that holds the documents to index (env DATA_DIR, default 'data')."""
    return os.getenv("DATA_DIR", "data")


def default_persist_dir() -> str:
    """Persistent vector store folder (env PERSIST_DIR, default 'chroma_db')."""
    return os.getenv("PERSIST_DIR", "chroma_db")


def dataframe_to_text(df: pd.DataFrame) -> str:
    """Turn a table into 'col: value | col: value' lines, skipping blank cells/rows."""
    df = df.dropna(how="all").dropna(axis=1, how="all")
    lines = []
    for _, row in df.iterrows():
        cells = [f"{col}: {val}" for col, val in row.items() if pd.notna(val)]
        if cells:
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def load_csv(path: Path) -> list[Document]:
    """One Document per CSV file, rows rendered as 'col: value | ...' lines."""
    last_exc: Exception | None = None
    for encoding in ("utf-8-sig", "latin-1"):  # utf-8-sig strips an Excel BOM
        try:
            with open(path, encoding=encoding, newline="") as fh:
                sample = fh.read(8192)
            try:  # restrict candidates so text letters are never mistaken for delimiters
                sep = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
            except csv.Error:  # e.g. single-column file
                sep = ","
            df = pd.read_csv(path, dtype=str, sep=sep, encoding=encoding)
            break
        except UnicodeDecodeError as exc:
            last_exc = exc
    else:
        raise last_exc  # type: ignore[misc]
    text = dataframe_to_text(df)
    if not text:
        return []
    return [Document(page_content=text, metadata={"source": str(path)})]


def load_excel(path: Path) -> list[Document]:
    """One Document per non-empty sheet; each row becomes a 'col: value | ...' line.

    Keeping the column name next to every value makes rows self-explanatory
    once they are split into chunks and embedded. (.xlsx/.xlsm need openpyxl,
    legacy .xls needs xlrd.)
    """
    docs: list[Document] = []
    sheets = pd.read_excel(path, sheet_name=None, dtype=str)  # {sheet name: DataFrame}
    for sheet_name, df in sheets.items():
        text = dataframe_to_text(df)
        if not text:
            continue
        docs.append(
            Document(
                page_content=f"Sheet: {sheet_name}\n{text}",
                metadata={"source": str(path), "sheet": str(sheet_name)},
            )
        )
    return docs


SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf", ".csv"} | EXCEL_SUFFIXES


def list_documents(docs_dir: str) -> list[Path]:
    """Supported files under docs_dir (recursive), sorted; skips Excel '~$' lock files."""
    root = Path(docs_dir)
    if not root.is_dir():
        return []
    return [
        p for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES and not p.name.startswith("~$")
    ]


def load_documents(docs_dir: str) -> list[Document]:
    """Load .txt, .md, .pdf, .csv and Excel (.xlsx/.xlsm/.xls) files from a directory (recursively)."""
    docs: list[Document] = []
    for path in sorted(Path(docs_dir).rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        try:
            if suffix in {".txt", ".md"}:
                docs.extend(TextLoader(str(path), encoding="utf-8").load())
            elif suffix == ".pdf":
                docs.extend(PyPDFLoader(str(path)).load())
            elif suffix == ".csv":
                docs.extend(load_csv(path))
            elif suffix in EXCEL_SUFFIXES:
                if path.name.startswith("~$"):  # Excel lock/temp file
                    continue
                docs.extend(load_excel(path))
        except Exception as exc:  # keep going if one file fails
            print(f"Skipping {path}: {exc}")
    return docs


def split_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,  # stores each chunk's offset in metadata
    )
    return splitter.split_documents(docs)


def open_vectorstore(persist_dir: str, embeddings=None) -> Chroma:
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings or get_embeddings(),
        persist_directory=persist_dir,
    )


def build_vectorstore(chunks: list[Document], persist_dir: str, embeddings=None,
                      progress: Callable[[int, int], None] | None = None) -> Chroma:
    """Embed chunks into the collection (adds to whatever is already there)."""
    vectordb = open_vectorstore(persist_dir, embeddings)
    batch_size = 100  # avoid overloading the embedding backend on large corpora
    for i in range(0, len(chunks), batch_size):
        vectordb.add_documents(chunks[i : i + batch_size])
        done = min(i + batch_size, len(chunks))
        print(f"Embedded {done}/{len(chunks)} chunks")
        if progress:
            progress(done, len(chunks))
    return vectordb


def index_directory(docs_dir: str, persist_dir: str, embeddings=None,
                    progress: Callable[[int, int], None] | None = None) -> dict:
    """Rebuild the index from scratch: load, split, embed, store.

    The existing collection is deleted first, so re-running never duplicates
    chunks and removed files disappear from the index.

    Returns {"files": n, "documents": n, "chunks": n, "per_file": {name: chunks}}.
    """
    embeddings = embeddings or get_embeddings()
    open_vectorstore(persist_dir, embeddings).delete_collection()

    docs = load_documents(docs_dir)
    chunks = split_documents(docs) if docs else []
    if chunks:
        build_vectorstore(chunks, persist_dir, embeddings, progress)
    else:
        open_vectorstore(persist_dir, embeddings)  # leave an empty collection

    per_file = Counter(Path(c.metadata.get("source", "unknown")).name for c in chunks)
    return {
        "files": len(per_file),
        "documents": len(docs),
        "chunks": len(chunks),
        "per_file": dict(per_file),
    }


def index_stats(persist_dir: str, embeddings=None) -> dict:
    """Describe the existing index: {"chunks": n, "per_file": {name: chunks}}."""
    data = open_vectorstore(persist_dir, embeddings).get(include=["metadatas"])
    per_file = Counter(Path((m or {}).get("source", "unknown")).name for m in data["metadatas"])
    return {"chunks": len(data["metadatas"]), "per_file": dict(per_file)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into Chroma.")
    parser.add_argument("--data", default=default_data_dir(), help="Directory of documents")
    parser.add_argument("--persist", default=default_persist_dir(), help="Chroma persist dir")
    parser.add_argument("--query", default=None, help="Optional test query")
    args = parser.parse_args()

    embeddings = get_embeddings()
    stats = index_directory(args.data, args.persist, embeddings)
    if not stats["chunks"]:
        raise SystemExit(f"No supported documents found in {args.data}")
    print(f"Indexed {stats['documents']} document(s) from {stats['files']} file(s) "
          f"into {stats['chunks']} chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    print(f"Saved to '{args.persist}' (Chroma persists automatically)")

    if args.query:
        for hit in open_vectorstore(args.persist, embeddings).similarity_search(args.query, k=3):
            print("\n---", hit.metadata.get("source"))
            print(hit.page_content[:300])


if __name__ == "__main__":
    main()
