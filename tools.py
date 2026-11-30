"""
Inventory tools + a document-search tool, as LangChain tools.

Plain functions (call them directly):
    eoq_calculator, safety_stock_estimator, lookup_sample_inventory

LangChain tools (hand these to an agent):
    get_tools(persist_dir=...)  -> [eoq, safety stock, SKU lookup, search_documents]

The document tool is built by `make_document_search_tool`, which opens the
Chroma store created by ingest.py. It is skipped if that store is missing.

Run `python tools.py` for a quick demo of the three calculators.
"""

from __future__ import annotations

import functools
import logging
import math
import os

from langchain_core.tools import StructuredTool

logger = logging.getLogger("rag")  # same logger name as rag_chain.py

NO_DOCS = "NO_RELEVANT_DOCUMENTS: nothing in the document store matched this query."

# --------------------------------------------------------------- mock data
SAMPLE_INVENTORY: dict[str, dict] = {
    "SKU-1001": {"name": "Widget A", "on_hand": 420, "reorder_point": 150,
                 "unit_cost": 12.50, "lead_time_days": 7, "warehouse": "HYD-01"},
    "SKU-1002": {"name": "Widget B", "on_hand": 85, "reorder_point": 100,
                 "unit_cost": 8.75, "lead_time_days": 14, "warehouse": "HYD-01"},
    "SKU-2001": {"name": "Gasket Set", "on_hand": 1300, "reorder_point": 400,
                 "unit_cost": 2.10, "lead_time_days": 5, "warehouse": "BLR-02"},
    "SKU-3001": {"name": "Control Board", "on_hand": 0, "reorder_point": 25,
                 "unit_cost": 64.00, "lead_time_days": 21, "warehouse": "BLR-02"},
}


# ------------------------------------------------------------------- tools
def eoq_calculator(annual_demand: float, order_cost: float, holding_cost: float) -> dict:
    """Compute the classic Economic Order Quantity: EOQ = sqrt(2*D*S/H).

    Args:
        annual_demand: Units demanded per year (D). Must be > 0.
        order_cost: Fixed cost per order placed (S). Must be > 0.
        holding_cost: Cost to hold one unit for one year (H). Must be > 0.

    Returns eoq (units per order), orders_per_year, days_between_orders and
    total_annual_cost (ordering + holding, excluding purchase cost).
    """
    for name, value in (("annual_demand", annual_demand),
                        ("order_cost", order_cost),
                        ("holding_cost", holding_cost)):
        if value <= 0:
            raise ValueError(f"{name} must be greater than 0 (got {value})")

    eoq = math.sqrt(2 * annual_demand * order_cost / holding_cost)
    orders_per_year = annual_demand / eoq
    total_cost = orders_per_year * order_cost + (eoq / 2) * holding_cost
    return {
        "eoq": round(eoq, 2),
        "orders_per_year": round(orders_per_year, 2),
        "days_between_orders": round(365 / orders_per_year, 1),
        "total_annual_cost": round(total_cost, 2),
    }


def safety_stock_estimator(demand_std: float, lead_time: float, z_score: float) -> dict:
    """Estimate safety stock (constant lead time): z * demand_std * sqrt(lead_time).

    Args:
        demand_std: Standard deviation of demand per period (e.g. per day). Must be >= 0.
        lead_time: Lead time in the SAME period unit as demand_std. Must be > 0.
        z_score: Z-score for the target service level
            (about 1.28 for 90%, 1.65 for 95%, 2.33 for 99%).

    Returns safety_stock (rounded up to whole units) and the inputs used.
    """
    if demand_std < 0:
        raise ValueError(f"demand_std must be >= 0 (got {demand_std})")
    if lead_time <= 0:
        raise ValueError(f"lead_time must be greater than 0 (got {lead_time})")

    raw = z_score * demand_std * math.sqrt(lead_time)
    return {
        "safety_stock": math.ceil(max(raw, 0)),
        "unrounded": round(raw, 2),
        "inputs": {"demand_std": demand_std, "lead_time": lead_time, "z_score": z_score},
    }


def lookup_sample_inventory(sku: str) -> dict:
    """Return the mock inventory record for a SKU such as "SKU-1001".

    Case and surrounding spaces are ignored. Returns the record plus a
    below_reorder_point flag, or an error entry listing the known SKUs.
    """
    key = sku.strip().upper()
    record = SAMPLE_INVENTORY.get(key)
    if record is None:
        return {"error": f"SKU '{sku}' not found", "known_skus": sorted(SAMPLE_INVENTORY)}
    return {
        "sku": key,
        **record,
        "below_reorder_point": record["on_hand"] <= record["reorder_point"],
    }


# --------------------------------------------------------- document search
def make_document_search_tool(
    persist_dir: str | None = None,
    k: int = 4,
    max_distance: float | None = None,
    embeddings=None,
    collector: list | None = None,
) -> StructuredTool:
    """Build a LangChain tool that searches the Chroma store from ingest.py.

    If `collector` (a list) is given, every kept chunk is also appended to it as a
    dict {id, source, location, distance, text}. The UI uses this to show citations.
    Ids continue across calls, so they match the [n] labels the model sees.
    """
    from langchain_chroma import Chroma

    from ingest import default_persist_dir
    from models import COLLECTION_NAME, get_embeddings

    persist_dir = persist_dir or default_persist_dir()

    db = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings or get_embeddings(),
        persist_directory=persist_dir,
    )

    def search_documents(query: str) -> str:
        results = db.similarity_search_with_score(query, k=k)
        logger.debug("TOOL search_documents query=%r -> %d chunk(s)", query, len(results))
        parts: list[str] = []
        start = len(collector) if collector is not None else 0
        for rank, (doc, dist) in enumerate(results, start=1):
            keep = max_distance is None or dist <= max_distance
            logger.debug(
                "  #%d dist=%.4f %s | source=%s page=%s\n%s\n%s",
                rank, dist, "KEPT" if keep else "DROPPED(threshold)",
                doc.metadata.get("source"), doc.metadata.get("page"),
                doc.page_content, "-" * 60,
            )
            if not keep:
                continue
            chunk_id = start + len(parts) + 1
            source = os.path.basename(str(doc.metadata.get("source", "unknown")))
            if "sheet" in doc.metadata:
                location = f"sheet: {doc.metadata['sheet']}"
            elif "page" in doc.metadata:
                location = f"page: {doc.metadata['page']}"
            else:
                location = ""
            header = f"[{chunk_id}] (source: {source}" + (f", {location}" if location else "") + ")"
            parts.append(f"{header}\n{doc.page_content}")
            if collector is not None:
                collector.append({
                    "id": chunk_id, "source": source, "location": location,
                    "distance": float(dist), "text": doc.page_content,
                })
        return "\n\n".join(parts) if parts else NO_DOCS

    return StructuredTool.from_function(
        func=search_documents,
        name="search_documents",
        description=(
            "Search the user's ingested documents (knowledge base) and return the most "
            "relevant text chunks with sources. Use this for any question about the "
            "content of the documents, policies, procedures or facts that might be "
            "written there. Input: the user's full question in their own words, keeping "
            "every key term, name, acronym, SKU and number; do not shorten it to "
            "keywords. For a multi-part question, search once per part. If it returns "
            "NO_RELEVANT_DOCUMENTS, the documents do not cover the topic."
        ),
    )


# --------------------------------------------------------------- tool list
def _as_tool(fn) -> StructuredTool:
    """Wrap a plain function as a tool whose bad-input errors go back to the LLM.

    LangChain's handle_tool_error only covers ToolException, so a plain ValueError
    would crash the agent run. Here it is turned into {"error": ...}, which the
    model reads and can correct (e.g. by asking the user for a valid value).
    The undecorated function still raises ValueError when called directly.
    """

    @functools.wraps(fn)
    def safe(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ValueError as exc:
            logger.debug("TOOL %s rejected input: %s", fn.__name__, exc)
            return {"error": str(exc)}

    return StructuredTool.from_function(safe, name=fn.__name__, description=fn.__doc__)


def get_tools(persist_dir: str | None = None, k: int = 4,
              max_distance: float | None = None, embeddings=None,
              collector: list | None = None) -> list[StructuredTool]:
    """All tools for the agent. The document tool is included only if the store exists."""
    from ingest import default_persist_dir

    persist_dir = persist_dir or default_persist_dir()
    tools = [
        _as_tool(eoq_calculator),
        _as_tool(safety_stock_estimator),
        _as_tool(lookup_sample_inventory),
    ]
    if os.path.isdir(persist_dir):
        tools.append(make_document_search_tool(persist_dir, k, max_distance, embeddings, collector))
    else:
        logger.warning("Chroma dir %r not found: search_documents tool disabled "
                       "(run ingest.py first)", persist_dir)
    return tools


if __name__ == "__main__":
    print(eoq_calculator(annual_demand=12000, order_cost=50, holding_cost=2.4))
    print(safety_stock_estimator(demand_std=20, lead_time=9, z_score=1.65))
    print(lookup_sample_inventory("sku-1002"))
    print(lookup_sample_inventory("SKU-9999"))
