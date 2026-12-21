"""
AltoCAD web demo (Streamlit).

    streamlit run streamlit_app.py

Deployable for free on Streamlit Community Cloud (share.streamlit.io): main file = streamlit_app.py.
API keys can be added in the app's Secrets as OPENAI_API_KEY / GOOGLE_API_KEY.
"""
import json
import os
import pathlib
import tempfile

import cv2
import numpy as np
import streamlit as st

from altocad_ai import build_graph, run_pipeline
from altocad_ai.providers import CATEGORY_DEFAULTS

ROOT = pathlib.Path(__file__).parent
SAMPLE = ROOT / "examples" / "armchair_photo.png"

st.set_page_config(page_title="AltoCAD — Photo to CAD", page_icon="📐", layout="wide")

# make secrets visible to the SDKs
for k in ("OPENAI_API_KEY", "GOOGLE_API_KEY"):
    try:
        if k in st.secrets and not os.getenv(k):
            os.environ[k] = st.secrets[k]
    except Exception:
        pass

st.title("📐 AltoCAD — furniture photo → top-view CAD")
st.caption("A LangGraph agent: segmentation → vision LLM → top-view generation → vectorization → QA loop → DXF")

with st.sidebar:
    st.header("Input")
    up = st.file_uploader("Furniture photo", type=["png", "jpg", "jpeg", "webp"])
    use_sample = up is None
    if use_sample:
        st.info("No upload — using the sample armchair.")
    st.header("AI settings")
    providers = ["offline"]
    if os.getenv("OPENAI_API_KEY"):
        providers.append("openai")
    if os.getenv("GOOGLE_API_KEY"):
        providers.append("gemini")
    provider = st.selectbox("Model provider", providers,
                            help="openai / gemini appear when their API key is set in Secrets.")
    category = st.selectbox("Category", ["auto-detect"] + list(CATEGORY_DEFAULTS),
                            index=1 + list(CATEGORY_DEFAULTS).index("armchair") if use_sample else 0)
    c1, c2 = st.columns(2)
    width = c1.number_input("Width mm", 0, 5000, 0, step=10, help="0 = let the AI estimate")
    depth = c2.number_input("Depth mm", 0, 5000, 0, step=10, help="0 = let the AI estimate")
    retries = st.slider("Max QA retries", 0, 4, 2)
    run = st.button("Generate CAD", type="primary", width="stretch")

if not run:
    st.image(str(ROOT / "docs" / "pipeline.png"), width="stretch")
    with st.expander("Agent graph (LangGraph)"):
        st.code(build_graph().get_graph().draw_mermaid(), language="mermaid")
    st.stop()

work = pathlib.Path(tempfile.mkdtemp(prefix="altocad_"))
if use_sample:
    src = SAMPLE
else:
    src = work / up.name
    src.write_bytes(up.getvalue())

hints = {"category": None if category == "auto-detect" else category,
         "width_mm": width or None, "depth_mm": depth or None}

with st.status("Running the AltoCAD agent…", expanded=True) as status:
    try:
        state = run_pipeline(str(src), str(work / "out"), provider, hints, max_retries=retries)
    except Exception as exc:
        status.update(label="Pipeline failed", state="error")
        st.exception(exc)
        st.stop()
    for line in state.get("log", []):
        st.write("✅ " + line)
    status.update(label="Done", state="complete", expanded=False)

arts, spec, qa = state["artifacts"], state["spec"], state["qa"]


def show(path_or_arr, caption):
    if isinstance(path_or_arr, np.ndarray):
        img = path_or_arr
    else:
        img = cv2.imread(path_or_arr, cv2.IMREAD_UNCHANGED)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    st.image(img, caption=caption, width="stretch")


cols = st.columns(4)
with cols[0]:
    show(str(src), "1 · Input photo")
with cols[1]:
    show(arts["isolated"], f"2 · Segmented ({state.get('segmentation_method')})")
with cols[2]:
    show(arts["topview"], "3 · Generated top view")
with cols[3]:
    show(arts.get("cad_preview", arts["topview"]), "4 · CAD output (DXF)")

m = st.columns(4)
m[0].metric("Category", spec["category"])
m[1].metric(f"Width mm (spec {spec['width_mm']:.0f})", f"{qa['measured_width_mm']:.0f}")
m[2].metric(f"Depth mm (spec {spec['depth_mm']:.0f})", f"{qa['measured_depth_mm']:.0f}")
m[3].metric(f"QA (attempt {qa['attempt']})", "PASS ✅" if qa["passed"] else "FAIL ⚠️")

d1, d2, d3 = st.columns(3)
d1.download_button("⬇️ Download DXF", pathlib.Path(arts["dxf"]).read_bytes(),
                   file_name=pathlib.Path(arts["dxf"]).name, mime="application/dxf", width="stretch")
d2.download_button("⬇️ Top-view PNG", pathlib.Path(arts["topview"]).read_bytes(),
                   file_name=pathlib.Path(arts["topview"]).name, mime="image/png", width="stretch")
d3.download_button("⬇️ JSON report", pathlib.Path(arts["report"]).read_bytes(),
                   file_name=pathlib.Path(arts["report"]).name, mime="application/json", width="stretch")

with st.expander("Vision LLM output (FurnitureSpec)"):
    st.json(spec)
with st.expander("QA critic result"):
    st.json(qa)
if provider == "offline":
    st.caption("Offline mode: heuristic analyser + parametric top-view template. "
               "Add an OpenAI or Google key in Secrets to use the real vision/image models.")
