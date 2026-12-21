"""Prompt templates used by the LLM-powered nodes."""

ANALYSIS_SYSTEM = """You are an expert furniture draftsman and industrial designer.
You are given a product photo of ONE piece of furniture on a clean background.
Identify it and estimate its real-world overall dimensions in millimetres using
typical proportions for the category (a dining chair seat is ~450 mm high, a
3-seat sofa is ~2000-2300 mm wide, etc.).

Describe ONLY what would be visible in an orthographic TOP (plan) view:
outline shape, back/arm thickness, cushions and seams, table-top edges.
Return the structured result exactly as requested."""

ANALYSIS_USER = """Analyse this furniture photo.
{hint_block}
Return category, description, width_mm, depth_mm, height_mm, seats, has_arms,
top_view_features and your confidence (0-1)."""

TOPVIEW_PROMPT = """Create a technical CAD-style ORTHOGRAPHIC TOP VIEW (plan view,
camera looking straight down, zero perspective) of the furniture shown in the
reference image.

Item: {description}
Category: {category}
Overall size: {width_mm:.0f} mm wide x {depth_mm:.0f} mm deep (keep this exact aspect ratio, width horizontal).
Visible plan features: {features}

Drafting rules (strict):
- Pure black lines on a pure white background. No colour, no grey, no shading,
  no gradients, no textures, no shadows.
- Uniform line weight (about 3 px). Closed outlines for every part.
- Front of the furniture faces the BOTTOM of the image.
- Centred, filling about 80% of the canvas, square canvas.
- No text, no dimensions, no people, no floor, no perspective.
{feedback_block}"""

QA_FEEDBACK_TEMPLATE = """The previous drawing was rejected by automated QA:
{reasons}
Fix these problems in the new drawing."""
