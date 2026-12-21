"""Typed state shared by every node of the LangGraph pipeline."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict

import numpy as np
from pydantic import BaseModel, Field


class FurnitureSpec(BaseModel):
    """Structured understanding of the furniture, produced by the vision LLM."""

    category: str = Field(
        description="One of: armchair, chair, sofa, table_rect, table_round, "
        "coffee_table, bed, stool, other"
    )
    description: str = Field(default="", description="One-sentence description of the item")
    width_mm: float = Field(description="Overall width (left-right) in millimetres")
    depth_mm: float = Field(description="Overall depth (front-back) in millimetres")
    height_mm: float = Field(default=0.0, description="Overall height in millimetres")
    seats: int = Field(default=1, description="Seat count for seating, else 0")
    has_arms: bool = Field(default=False, description="True if the item has armrests")
    top_view_features: List[str] = Field(
        default_factory=list,
        description="Features visible from directly above, e.g. 'rounded back', "
        "'two seat cushions', 'tapered arms'",
    )
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class AltoState(TypedDict, total=False):
    # ---- inputs / options ----
    input_path: str
    output_dir: str
    provider: str                  # "offline" | "openai" | "gemini"
    hints: Dict[str, Any]          # user overrides: category, width_mm, depth_mm ...
    topview_path: Optional[str]    # skip generation and use this drawing
    max_retries: int
    oda_path: Optional[str]

    # ---- working data ----
    image: np.ndarray              # original BGR
    isolated: np.ndarray           # BGR on white background
    mask: np.ndarray               # uint8 0/255 foreground mask
    segmentation_method: str
    spec: Dict[str, Any]           # FurnitureSpec.model_dump()
    topview_raw: np.ndarray        # generated top-view (BGR/gray)
    topview: np.ndarray            # cleaned binary drawing, dark lines on white
    mm_per_px: float
    entities: list                 # app.VectorEntity list (mm units)
    attempt: int
    qa: Dict[str, Any]
    feedback: str

    # ---- outputs ----
    artifacts: Dict[str, str]
    log: List[str]
