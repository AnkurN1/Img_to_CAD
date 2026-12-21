"""LangGraph orchestration of the AltoCAD AI pipeline."""
from __future__ import annotations

from typing import Any, Dict, Optional

from langgraph.graph import END, START, StateGraph

from .nodes import (
    analyze_node, clean_topview_node, export_node, generate_topview_node,
    ingest_node, qa_node, route_after_qa, segment_node, vectorize_node,
)
from .state import AltoState


def build_graph():
    """
    ingest -> segment -> analyze -> generate_topview -> clean_topview
           -> vectorize -> qa --(pass)--> export -> END
                              \\-(fail, retries left)--> generate_topview (with QA feedback)
    """
    g = StateGraph(AltoState)
    g.add_node("ingest", ingest_node)
    g.add_node("segment", segment_node)
    g.add_node("analyze", analyze_node)
    g.add_node("generate_topview", generate_topview_node)
    g.add_node("clean_topview", clean_topview_node)
    g.add_node("vectorize", vectorize_node)
    g.add_node("qa", qa_node)
    g.add_node("export", export_node)

    g.add_edge(START, "ingest")
    g.add_edge("ingest", "segment")
    g.add_edge("segment", "analyze")
    g.add_edge("analyze", "generate_topview")
    g.add_edge("generate_topview", "clean_topview")
    g.add_edge("clean_topview", "vectorize")
    g.add_edge("vectorize", "qa")
    g.add_conditional_edges("qa", route_after_qa, {"retry": "generate_topview", "export": "export"})
    g.add_edge("export", END)
    return g.compile()


def run_pipeline(input_path: str, output_dir: str = "output", provider: str = "offline",
                 hints: Optional[Dict[str, Any]] = None, topview_path: Optional[str] = None,
                 max_retries: int = 2, oda_path: Optional[str] = None) -> AltoState:
    graph = build_graph()
    init: AltoState = {
        "input_path": str(input_path), "output_dir": str(output_dir), "provider": provider,
        "hints": hints or {}, "topview_path": topview_path, "max_retries": max_retries,
        "oda_path": oda_path, "log": [],
    }
    return graph.invoke(init, config={"recursion_limit": 40})
