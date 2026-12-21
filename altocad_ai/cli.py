"""
Command line entry point for the AI pipeline.

    python -m altocad_ai.cli --input chair.jpg --provider openai
    python -m altocad_ai.cli --input sofa.png --provider offline --category sofa --width-mm 2200
    python -m altocad_ai.cli --mermaid          # print the LangGraph diagram
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

from .graph import build_graph, run_pipeline


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="altocad-ai", description="AltoCAD AI: furniture photo -> top-view CAD")
    ap.add_argument("--input", "-i", help="Furniture photo (png/jpg)")
    ap.add_argument("--output", "-o", default="output", help="Output directory")
    ap.add_argument("--provider", choices=["offline", "openai", "gemini"], default="offline",
                    help="Model provider for vision analysis + top-view generation")
    ap.add_argument("--category", help="Override category (armchair, chair, sofa, table_rect, ...)")
    ap.add_argument("--width-mm", type=float, help="Known overall width in mm")
    ap.add_argument("--depth-mm", type=float, help="Known overall depth in mm")
    ap.add_argument("--topview", help="Use this existing top-view drawing instead of generating one")
    ap.add_argument("--max-retries", type=int, default=2, help="QA-driven regeneration attempts")
    ap.add_argument("--oda", help="Path to ODA File Converter for DWG output")
    ap.add_argument("--mermaid", action="store_true", help="Print the pipeline graph as Mermaid and exit")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    logging.basicConfig(level=logging.WARNING if a.quiet else logging.INFO, format="%(message)s")
    if a.mermaid:
        print(build_graph().get_graph().draw_mermaid())
        return 0
    if not a.input:
        ap.error("--input is required")

    hints = {"category": a.category, "width_mm": a.width_mm, "depth_mm": a.depth_mm}
    state = run_pipeline(a.input, a.output, a.provider, hints, a.topview, a.max_retries, a.oda)
    print(json.dumps({"qa": state.get("qa"), "artifacts": state.get("artifacts")}, indent=2))
    return 0 if state.get("qa", {}).get("passed") else 2


if __name__ == "__main__":
    sys.exit(main())
