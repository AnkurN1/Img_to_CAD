"""
LangGraph nodes. Each node takes the shared AltoState and returns a partial
update. Heavy lifting for vectorization is delegated to the AltoCAD engine in
app.py (ImageProcessor + Vectorizer), so the GUI/CLI and the AI pipeline share
exactly the same geometry code.
"""
from __future__ import annotations

import json
import logging
import pathlib
import sys
from typing import Any, Dict

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import app as engine  # noqa: E402  (AltoCAD core: ImageProcessor, Vectorizer, ...)

from .providers import get_providers  # noqa: E402
from .state import AltoState, FurnitureSpec  # noqa: E402

log = logging.getLogger("altocad.ai")
logging.getLogger("ezdxf").setLevel(logging.WARNING)
MAX_SIDE = 2048


def _log(state: AltoState, msg: str) -> list:
    log.info(msg)
    return [*state.get("log", []), msg]


# 1 ─────────────────────────────────────────────────────────────── ingest
def ingest_node(state: AltoState) -> Dict[str, Any]:
    p = pathlib.Path(state["input_path"])
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {p}")
    h, w = img.shape[:2]
    s = min(1.0, MAX_SIDE / max(h, w))
    if s < 1.0:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return {"image": img, "attempt": 0, "artifacts": {},
            "log": _log(state, f"ingest: {p.name} {w}x{h} -> {img.shape[1]}x{img.shape[0]}")}


# 2 ─────────────────────────────────────────────────────────── segmentation
def segment_node(state: AltoState) -> Dict[str, Any]:
    """Isolate the furniture: rembg (U^2-Net) when installed, else GrabCut."""
    img = state["image"]
    method = "grabcut"
    mask = None
    try:
        from rembg import remove  # optional deep-learning background removal

        rgba = remove(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        mask = (np.asarray(rgba)[:, :, 3] > 127).astype(np.uint8) * 255
        method = "rembg (U2-Net)"
    except Exception:
        h, w = img.shape[:2]
        gc = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
        # Seed: near-white pixels are probable background, the rest probable foreground
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gc[gray < 235] = cv2.GC_PR_FGD
        gc[:3, :] = gc[-3:, :] = cv2.GC_BGD
        gc[:, :3] = gc[:, -3:] = cv2.GC_BGD
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(img, gc, None, bgd, fgd, 4, cv2.GC_INIT_WITH_MASK)
        mask = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    # keep largest component, fill holes
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n > 1:
        big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = np.where(lab == big, 255, 0).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    isolated = np.full_like(img, 255)
    isolated[mask > 0] = img[mask > 0]
    cov = float((mask > 0).mean())
    return {"mask": mask, "isolated": isolated, "segmentation_method": method,
            "log": _log(state, f"segment: {method}, foreground={cov:.1%}")}


# 3 ──────────────────────────────────────────────────── vision LLM analysis
def analyze_node(state: AltoState) -> Dict[str, Any]:
    analyzer, _ = get_providers(state.get("provider", "offline"))
    hints = {k: v for k, v in (state.get("hints") or {}).items() if v is not None}
    spec: FurnitureSpec = analyzer.analyze(state["isolated"], state["mask"], hints)
    # user hints always win over model estimates
    data = spec.model_dump()
    for k in ("category", "width_mm", "depth_mm", "height_mm"):
        if k in hints:
            data[k] = type(data[k])(hints[k])
    return {"spec": data,
            "log": _log(state, f"analyze[{state.get('provider','offline')}]: {data['category']} "
                               f"{data['width_mm']:.0f}x{data['depth_mm']:.0f} mm (conf {data['confidence']:.2f})")}


# 4 ─────────────────────────────────────────────────── top-view generation
def generate_topview_node(state: AltoState) -> Dict[str, Any]:
    attempt = state.get("attempt", 0) + 1
    if state.get("topview_path"):
        tv = cv2.imread(state["topview_path"], cv2.IMREAD_COLOR)
        src = f"user drawing {pathlib.Path(state['topview_path']).name}"
    else:
        _, generator = get_providers(state.get("provider", "offline"))
        tv = generator.generate(state["isolated"], FurnitureSpec(**state["spec"]), state.get("feedback", ""))
        src = type(generator).__name__
    return {"topview_raw": tv, "attempt": attempt,
            "log": _log(state, f"generate_topview: attempt {attempt} via {src}")}


# 5 ──────────────────────────────────────────────── clean / normalise drawing
def clean_topview_node(state: AltoState) -> Dict[str, Any]:
    raw = state["topview_raw"]
    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY) if raw.ndim == 3 else raw
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if (bw == 0).mean() > 0.5:          # ensure dark lines on white
        bw = 255 - bw
    ys, xs = np.nonzero(bw == 0)
    if len(xs) == 0:
        raise RuntimeError("Top view is empty")
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    crop = bw[y0:y1 + 1, x0:x1 + 1]
    pad = int(0.05 * max(crop.shape))
    crop = cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    spec = state["spec"]
    content_w = (x1 - x0 + 1)
    mm_per_px = spec["width_mm"] / content_w
    return {"topview": crop, "mm_per_px": float(mm_per_px),
            "log": _log(state, f"clean_topview: {crop.shape[1]}x{crop.shape[0]} px, {mm_per_px:.3f} mm/px")}


# 6 ──────────────────────────────────────────────── vectorize (AltoCAD core)
def vectorize_node(state: AltoState) -> Dict[str, Any]:
    cfg = engine.ProcessingConfig(
        mode=engine.VectorMode.CENTERLINE, scale=state["mm_per_px"],
        blur_kernel=3, denoise_kernel=2, min_area=12, min_perimeter=12,
    )
    proc, vect = engine.ImageProcessor(cfg), engine.Vectorizer(cfg)
    binary = proc.preprocess(state["topview"])
    skel = proc.apply_skeletonization(binary)
    entities = _drop_twin_polylines(vect.extract_geometry(skel), tol_mm=3.0 * state["mm_per_px"])
    st = vect.last_stats
    return {"entities": entities,
            "log": _log(state, f"vectorize: contours={st['num_contours']} final_entities={st['entities_final']}")}


def _drop_twin_polylines(entities, tol_mm: float):
    """Contour tracing of a 1-px skeleton returns both sides of each stroke; keep one."""
    kept, boxes = [], []
    for e in entities:
        if not isinstance(e, engine.Polyline):
            kept.append(e)
            continue
        bb = np.r_[e.points.min(0), e.points.max(0)]
        L = float(np.linalg.norm(np.diff(e.points, axis=0), axis=1).sum())
        if any(np.all(np.abs(bb - b) < tol_mm) and abs(L - l) < 0.08 * max(L, l) for b, l in boxes):
            continue
        kept.append(e)
        boxes.append((bb, L))
    return kept


# 7 ───────────────────────────────────────────────────────── QA / critic
def qa_node(state: AltoState) -> Dict[str, Any]:
    ents, spec = state.get("entities") or [], state["spec"]
    reasons = []
    if not ents:
        reasons.append("no vector geometry was extracted")
        bw = bd = 0.0
    else:
        pts = np.vstack([e.points for e in ents if isinstance(e, engine.Polyline)])
        bw, bd = float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1]))
        if abs(bw - spec["width_mm"]) / spec["width_mm"] > 0.10:
            reasons.append(f"width {bw:.0f} mm differs from expected {spec['width_mm']:.0f} mm")
        if abs(bd - spec["depth_mm"]) / spec["depth_mm"] > 0.15:
            reasons.append(f"depth {bd:.0f} mm differs from expected {spec['depth_mm']:.0f} mm "
                           f"(keep the {spec['width_mm']:.0f}:{spec['depth_mm']:.0f} aspect ratio)")
        if len(ents) > 400:
            reasons.append(f"drawing too noisy ({len(ents)} entities): use fewer, cleaner lines")
    passed = not reasons
    qa = {"passed": passed, "reasons": reasons, "measured_width_mm": round(bw, 1),
          "measured_depth_mm": round(bd, 1), "entities": len(ents), "attempt": state.get("attempt", 1)}
    return {"qa": qa, "feedback": "\n".join(f"- {r}" for r in reasons),
            "log": _log(state, f"qa: {'PASS' if passed else 'FAIL'} {reasons or ''}")}


def route_after_qa(state: AltoState) -> str:
    if state["qa"]["passed"]:
        return "export"
    if state.get("attempt", 1) <= state.get("max_retries", 2) and not state.get("topview_path"):
        return "retry"
    return "export"   # give up gracefully, export best effort with QA report


# 8 ─────────────────────────────────────────────────────────────── export
def export_node(state: AltoState) -> Dict[str, Any]:
    import ezdxf
    from ezdxf.enums import TextEntityAlignment

    out = pathlib.Path(state.get("output_dir") or "output")
    out.mkdir(parents=True, exist_ok=True)
    stem = pathlib.Path(state["input_path"]).stem
    spec, ents = state["spec"], state.get("entities") or []

    doc = ezdxf.new("R2018", setup=True)
    doc.units = ezdxf.units.MM
    msp = doc.modelspace()
    doc.layers.add("FURNITURE_OUTLINE", color=7, lineweight=35)
    doc.layers.add("DIMENSIONS", color=1, lineweight=18)
    doc.layers.add("ANNOTATION", color=8, lineweight=13)

    for e in ents:
        if isinstance(e, engine.Polyline):
            msp.add_lwpolyline(e.points.tolist(), close=e.closed, dxfattribs={"layer": "FURNITURE_OUTLINE"})
        elif isinstance(e, engine.Circle):
            msp.add_circle((e.cx, e.cy), e.radius, dxfattribs={"layer": "FURNITURE_OUTLINE"})

    if ents:
        pts = np.vstack([e.points for e in ents if isinstance(e, engine.Polyline)])
        minx, miny = pts.min(axis=0)
        maxx, maxy = pts.max(axis=0)
        off = 0.12 * max(maxx - minx, maxy - miny)
        dim_attr = {"layer": "DIMENSIONS"}
        k = max(maxx - minx, maxy - miny)
        ov = {"dimtxt": 0.035 * k, "dimasz": 0.025 * k, "dimexo": 0.01 * k, "dimexe": 0.015 * k,
              "dimgap": 0.01 * k, "dimdec": 0, "dimtad": 1}
        msp.add_linear_dim(base=(minx, miny - off), p1=(minx, miny), p2=(maxx, miny),
                           text=f"{maxx - minx:.0f}", dimstyle="EZDXF", override=ov, dxfattribs=dim_attr).render()
        msp.add_linear_dim(base=(maxx + off, miny), p1=(maxx, miny), p2=(maxx, maxy), angle=90,
                           text=f"{maxy - miny:.0f}", dimstyle="EZDXF", override=ov, dxfattribs=dim_attr).render()
        label = f"{spec['category'].upper()} - TOP VIEW  {spec['width_mm']:.0f} x {spec['depth_mm']:.0f} mm"
        msp.add_text(label, height=0.035 * (maxx - minx), dxfattribs={"layer": "ANNOTATION"}).set_placement(
            (minx, maxy + off * 0.6), align=TextEntityAlignment.BOTTOM_LEFT)

    dxf_path = out / f"{stem}_topview.dxf"
    doc.saveas(dxf_path)
    arts = {**state.get("artifacts", {}), "dxf": str(dxf_path)}

    # supporting images
    for key, img in (("isolated", state.get("isolated")), ("mask", state.get("mask")),
                     ("topview", state.get("topview"))):
        if img is not None:
            pth = out / f"{stem}_{key}.png"
            cv2.imwrite(str(pth), img)
            arts[key] = str(pth)

    # CAD preview render
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from ezdxf.addons.drawing import Frontend, RenderContext
        from ezdxf.addons.drawing.matplotlib import MatplotlibBackend
        from ezdxf.addons.drawing.config import Configuration, BackgroundPolicy, ColorPolicy

        fig = plt.figure(figsize=(8, 8), dpi=150)
        ax = fig.add_axes([0, 0, 1, 1])
        cfg = Configuration(background_policy=BackgroundPolicy.WHITE, color_policy=ColorPolicy.BLACK)
        Frontend(RenderContext(doc), MatplotlibBackend(ax), config=cfg).draw_layout(msp)
        prev = out / f"{stem}_cad_preview.png"
        fig.savefig(prev, facecolor="white")
        plt.close(fig)
        arts["cad_preview"] = str(prev)
    except Exception as exc:  # preview is optional
        log.warning("CAD preview failed: %s", exc)

    # optional DWG through ODA File Converter
    if state.get("oda_path"):
        dwg = engine.DWGConverter(state["oda_path"]).convert(dxf_path, out)
        arts["dwg"] = str(dwg)

    report = {"input": state["input_path"], "provider": state.get("provider", "offline"),
              "segmentation": state.get("segmentation_method"), "spec": spec, "qa": state.get("qa"),
              "mm_per_px": state.get("mm_per_px"), "artifacts": arts, "log": state.get("log", [])}
    rp = out / f"{stem}_report.json"
    rp.write_text(json.dumps(report, indent=2, default=str))
    arts["report"] = str(rp)
    return {"artifacts": arts, "log": _log(state, f"export: {dxf_path}")}
