"""
AltoCAD AI — agentic image-to-CAD pipeline for furniture.

A LangGraph state machine that takes a product photo of a piece of furniture,
isolates it, asks a vision LLM to understand it, generates an orthographic
top (plan) view drawing, vectorizes that drawing with the AltoCAD engine
(app.py) and exports a dimensioned DXF/DWG.
"""
from .graph import build_graph, run_pipeline  # noqa: F401

__version__ = "3.0.0"
