"""
Model providers.

Two capabilities are needed by the graph:

* VisionAnalyzer   — photo  -> FurnitureSpec   (multimodal LLM, structured output)
* TopViewGenerator — photo + spec -> orthographic top-view line drawing

Each has an OpenAI and a Google Gemini implementation (imported lazily, so the
package works without those SDKs installed), plus an OFFLINE implementation that
needs no API key: a heuristic analyser and a deterministic parametric plan-view
renderer. The offline path is what the tests and the example in /examples use.
"""
from __future__ import annotations

import base64
import os
from typing import Any, Dict, Optional, Protocol

import cv2
import numpy as np

from .prompts import ANALYSIS_SYSTEM, ANALYSIS_USER, QA_FEEDBACK_TEMPLATE, TOPVIEW_PROMPT
from .state import FurnitureSpec

# Typical sizes (width, depth, height in mm) used by the offline analyser.
CATEGORY_DEFAULTS: Dict[str, tuple] = {
    "armchair": (850, 820, 800),
    "chair": (480, 520, 850),
    "sofa": (2200, 950, 820),
    "table_rect": (1600, 900, 750),
    "table_round": (1100, 1100, 750),
    "coffee_table": (1200, 600, 420),
    "bed": (1800, 2100, 1000),
    "stool": (400, 400, 650),
}


def _b64_png(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("Could not encode image")
    return base64.b64encode(buf.tobytes()).decode()


def _decode_b64_image(data: str | bytes) -> np.ndarray:
    raw = base64.b64decode(data) if isinstance(data, str) else data
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Model returned an image that could not be decoded")
    return img


def _hint_block(hints: Dict[str, Any]) -> str:
    if not hints:
        return ""
    pairs = ", ".join(f"{k}={v}" for k, v in hints.items() if v is not None)
    return f"The user supplied these facts, treat them as ground truth: {pairs}."


# --------------------------------------------------------------------------- #
# Protocols
# --------------------------------------------------------------------------- #
class VisionAnalyzer(Protocol):
    def analyze(self, image: np.ndarray, mask: np.ndarray, hints: Dict[str, Any]) -> FurnitureSpec: ...


class TopViewGenerator(Protocol):
    def generate(self, image: np.ndarray, spec: FurnitureSpec, feedback: str = "") -> np.ndarray: ...


def build_topview_prompt(spec: FurnitureSpec, feedback: str = "") -> str:
    fb = QA_FEEDBACK_TEMPLATE.format(reasons=feedback) if feedback else ""
    return TOPVIEW_PROMPT.format(
        description=spec.description or spec.category,
        category=spec.category,
        width_mm=spec.width_mm,
        depth_mm=spec.depth_mm,
        features=", ".join(spec.top_view_features) or "n/a",
        feedback_block=fb,
    )


# --------------------------------------------------------------------------- #
# OpenAI
# --------------------------------------------------------------------------- #
class OpenAIVisionAnalyzer:
    """Multimodal chat model via LangChain with Pydantic structured output."""

    def __init__(self, model: Optional[str] = None):
        from langchain_openai import ChatOpenAI  # lazy import

        self.llm = ChatOpenAI(
            model=model or os.getenv("ALTOCAD_OPENAI_VISION_MODEL", "gpt-4o"), temperature=0
        ).with_structured_output(FurnitureSpec)

    def analyze(self, image, mask, hints):
        from langchain_core.messages import HumanMessage, SystemMessage

        msg = HumanMessage(content=[
            {"type": "text", "text": ANALYSIS_USER.format(hint_block=_hint_block(hints))},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_b64_png(image)}"}},
        ])
        return self.llm.invoke([SystemMessage(content=ANALYSIS_SYSTEM), msg])


class OpenAITopViewGenerator:
    """Image-to-image generation with the OpenAI Images API (edit endpoint)."""

    def __init__(self, model: Optional[str] = None):
        from openai import OpenAI  # lazy import

        self.client = OpenAI()
        self.model = model or os.getenv("ALTOCAD_OPENAI_IMAGE_MODEL", "gpt-image-1")

    def generate(self, image, spec, feedback=""):
        import io

        ok, buf = cv2.imencode(".png", image)
        f = io.BytesIO(buf.tobytes())
        f.name = "reference.png"
        res = self.client.images.edit(
            model=self.model, image=f, prompt=build_topview_prompt(spec, feedback), size="1024x1024"
        )
        return _decode_b64_image(res.data[0].b64_json)


# --------------------------------------------------------------------------- #
# Google Gemini
# --------------------------------------------------------------------------- #
class GeminiVisionAnalyzer:
    def __init__(self, model: Optional[str] = None):
        from langchain_google_genai import ChatGoogleGenerativeAI  # lazy import

        self.llm = ChatGoogleGenerativeAI(
            model=model or os.getenv("ALTOCAD_GEMINI_VISION_MODEL", "gemini-2.5-flash"), temperature=0
        ).with_structured_output(FurnitureSpec)

    def analyze(self, image, mask, hints):
        from langchain_core.messages import HumanMessage, SystemMessage

        msg = HumanMessage(content=[
            {"type": "text", "text": ANALYSIS_USER.format(hint_block=_hint_block(hints))},
            {"type": "image_url", "image_url": f"data:image/png;base64,{_b64_png(image)}"},
        ])
        return self.llm.invoke([SystemMessage(content=ANALYSIS_SYSTEM), msg])


class GeminiTopViewGenerator:
    """Native image generation/editing with the google-genai SDK."""

    def __init__(self, model: Optional[str] = None):
        from google import genai  # lazy import

        self.client = genai.Client()
        self.model = model or os.getenv("ALTOCAD_GEMINI_IMAGE_MODEL", "gemini-2.5-flash-image")

    def generate(self, image, spec, feedback=""):
        from PIL import Image

        pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        res = self.client.models.generate_content(
            model=self.model, contents=[build_topview_prompt(spec, feedback), pil]
        )
        for part in res.candidates[0].content.parts:
            if getattr(part, "inline_data", None) and part.inline_data.data:
                return _decode_b64_image(part.inline_data.data)
        raise RuntimeError("Gemini returned no image")


# --------------------------------------------------------------------------- #
# Offline (no API key)
# --------------------------------------------------------------------------- #
class OfflineAnalyzer:
    """Heuristic analyser: category from hints or silhouette shape, typical sizes."""

    def analyze(self, image, mask, hints):
        ys, xs = np.nonzero(mask)
        aspect = (np.ptp(xs) + 1) / max(1, np.ptp(ys) + 1) if len(xs) else 1.0
        cat = hints.get("category")
        if not cat:
            if aspect > 1.8:
                cat = "sofa"
            elif aspect < 0.75:
                cat = "chair"
            else:
                cat = "armchair"
        w, d, h = CATEGORY_DEFAULTS.get(cat, (1000, 1000, 800))
        spec = FurnitureSpec(
            category=cat,
            description=hints.get("description", f"{cat.replace('_', ' ')} (offline estimate)"),
            width_mm=float(hints.get("width_mm") or w),
            depth_mm=float(hints.get("depth_mm") or d),
            height_mm=float(hints.get("height_mm") or h),
            seats=int(hints.get("seats") or (3 if cat == "sofa" else 1 if cat in ("armchair", "chair", "stool") else 0)),
            has_arms=cat in ("armchair", "sofa"),
            top_view_features=["parametric template"],
            confidence=0.9 if hints.get("category") else 0.35,
        )
        return spec


class ParametricTopViewGenerator:
    """
    Deterministic plan-view renderer. Draws a clean black-on-white top view
    from the FurnitureSpec at a known scale, so the downstream vectorizer and QA
    receive a drawing with exactly the specified width/depth.
    """

    PX_PER_MM = 0.8

    def generate(self, image, spec, feedback=""):
        s = self.PX_PER_MM
        W, D = spec.width_mm * s, spec.depth_mm * s
        pad = int(0.12 * max(W, D)) + 20
        canvas = np.full((int(D) + 2 * pad, int(W) + 2 * pad), 255, np.uint8)
        t = max(2, int(round(3 * max(W, D) / 900)))  # line thickness
        x0, y0 = pad, pad
        draw = getattr(self, f"_draw_{spec.category}", self._draw_generic)
        draw(canvas, x0, y0, W, D, t, spec)
        return cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)

    # ---- helpers ----
    @staticmethod
    def _rrect(img, x, y, w, h, r, t):
        x, y, w, h, r = int(x), int(y), int(w), int(h), int(max(1, min(r, w / 2 - 1, h / 2 - 1)))
        L = cv2.LINE_AA
        cv2.line(img, (x + r, y), (x + w - r, y), 0, t, L)
        cv2.line(img, (x + r, y + h), (x + w - r, y + h), 0, t, L)
        cv2.line(img, (x, y + r), (x, y + h - r), 0, t, L)
        cv2.line(img, (x + w, y + r), (x + w, y + h - r), 0, t, L)
        cv2.ellipse(img, (x + r, y + r), (r, r), 180, 0, 90, 0, t, L)
        cv2.ellipse(img, (x + w - r, y + r), (r, r), 270, 0, 90, 0, t, L)
        cv2.ellipse(img, (x + r, y + h - r), (r, r), 90, 0, 90, 0, t, L)
        cv2.ellipse(img, (x + w - r, y + h - r), (r, r), 0, 0, 90, 0, t, L)

    # ---- categories ----
    def _draw_armchair(self, img, x, y, W, D, t, spec, seats=1):
        r = 0.08 * min(W, D)
        self._rrect(img, x, y, W, D, r, t)                       # overall footprint
        back = 0.22 * D
        arm = 0.17 * W if spec.has_arms else 0
        self._rrect(img, x + t * 2, y + t * 2, W - t * 4, back, r * 0.7, t)   # backrest
        if arm:
            self._rrect(img, x + t * 2, y + t * 2, arm, D - t * 4, r * 0.7, t)          # left arm
            self._rrect(img, x + W - arm - t * 2, y + t * 2, arm, D - t * 4, r * 0.7, t)  # right arm
        sx, sw = x + arm + 0.02 * W, W - 2 * arm - 0.04 * W
        sy, sd = y + back + 0.02 * D, D - back - 0.05 * D
        n = max(1, seats)
        cw = sw / n
        for i in range(n):                                        # seat cushions
            self._rrect(img, sx + i * cw + (0 if i == 0 else 0.01 * W), sy, cw - 0.01 * W, sd, 0.06 * min(cw, sd), t)

    def _draw_sofa(self, img, x, y, W, D, t, spec):
        self._draw_armchair(img, x, y, W, D, t, spec, seats=max(2, spec.seats))

    def _draw_chair(self, img, x, y, W, D, t, spec):
        self._rrect(img, x, y + 0.12 * D, W, 0.88 * D, 0.1 * W, t)              # seat
        cv2.ellipse(img, (int(x + W / 2), int(y + 0.16 * D)), (int(W / 2), int(0.16 * D)),
                    0, 180, 360, 0, t, cv2.LINE_AA)                              # curved back
        cv2.line(img, (int(x), int(y + 0.16 * D)), (int(x + W), int(y + 0.16 * D)), 0, t, cv2.LINE_AA)

    def _draw_table_rect(self, img, x, y, W, D, t, spec):
        self._rrect(img, x, y, W, D, 0.02 * min(W, D), t)
        inset = 0.03 * min(W, D)
        self._rrect(img, x + inset, y + inset, W - 2 * inset, D - 2 * inset, 0.01 * min(W, D), t)

    _draw_coffee_table = _draw_table_rect

    def _draw_table_round(self, img, x, y, W, D, t, spec):
        c = (int(x + W / 2), int(y + D / 2))
        cv2.ellipse(img, c, (int(W / 2), int(D / 2)), 0, 0, 360, 0, t, cv2.LINE_AA)
        cv2.ellipse(img, c, (int(W / 2 * 0.94), int(D / 2 * 0.94)), 0, 0, 360, 0, t, cv2.LINE_AA)

    def _draw_stool(self, img, x, y, W, D, t, spec):
        c = (int(x + W / 2), int(y + D / 2))
        cv2.ellipse(img, c, (int(W / 2), int(D / 2)), 0, 0, 360, 0, t, cv2.LINE_AA)
        cv2.ellipse(img, c, (int(W / 2 * 0.8), int(D / 2 * 0.8)), 0, 0, 360, 0, t, cv2.LINE_AA)

    def _draw_bed(self, img, x, y, W, D, t, spec):
        self._rrect(img, x, y, W, D, 0.02 * W, t)
        self._rrect(img, x, y, W, 0.07 * D, 0.01 * W, t)                      # headboard
        pw = 0.4 * W
        for px in (x + 0.06 * W, x + W - 0.06 * W - pw):                      # pillows
            self._rrect(img, px, y + 0.1 * D, pw, 0.14 * D, 0.04 * W, t)
        cv2.line(img, (int(x), int(y + 0.32 * D)), (int(x + W), int(y + 0.32 * D)), 0, t, cv2.LINE_AA)

    def _draw_generic(self, img, x, y, W, D, t, spec):
        self._rrect(img, x, y, W, D, 0.05 * min(W, D), t)


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #
def get_providers(name: str):
    name = (name or "offline").lower()
    if name == "openai":
        return OpenAIVisionAnalyzer(), OpenAITopViewGenerator()
    if name == "gemini":
        return GeminiVisionAnalyzer(), GeminiTopViewGenerator()
    if name == "offline":
        return OfflineAnalyzer(), ParametricTopViewGenerator()
    raise ValueError(f"Unknown provider: {name}")
