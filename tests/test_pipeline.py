"""End-to-end tests for the AltoCAD AI LangGraph pipeline (offline, no API keys)."""
import pathlib

import ezdxf
import numpy as np
import pytest

from altocad_ai import nodes, run_pipeline
from altocad_ai.providers import OfflineAnalyzer, ParametricTopViewGenerator

ROOT = pathlib.Path(__file__).resolve().parent.parent
PHOTO = ROOT / "examples" / "armchair_photo.png"


@pytest.mark.parametrize("category", ["armchair", "sofa", "chair", "table_rect", "table_round", "bed"])
def test_offline_pipeline_produces_dimensioned_dxf(tmp_path, category):
    st = run_pipeline(str(PHOTO), str(tmp_path), "offline", {"category": category})
    assert st["qa"]["passed"], st["qa"]
    doc = ezdxf.readfile(st["artifacts"]["dxf"])
    msp = doc.modelspace()
    assert len(msp.query('LWPOLYLINE[layer=="FURNITURE_OUTLINE"]')) > 0
    assert len(msp.query("DIMENSION")) == 2
    spec = st["spec"]
    assert abs(st["qa"]["measured_width_mm"] - spec["width_mm"]) / spec["width_mm"] < 0.05


def test_user_dimensions_override_model(tmp_path):
    st = run_pipeline(str(PHOTO), str(tmp_path), "offline",
                      {"category": "table_rect", "width_mm": 2000, "depth_mm": 1000})
    assert st["spec"]["width_mm"] == 2000
    assert abs(st["qa"]["measured_depth_mm"] - 1000) < 60


def test_qa_retry_loop_regenerates_with_feedback(tmp_path, monkeypatch):
    calls = []

    class FlakyGenerator(ParametricTopViewGenerator):
        def generate(self, image, spec, feedback=""):
            calls.append(feedback)
            img = super().generate(image, spec, feedback)
            if len(calls) == 1:        # first attempt: squash the drawing -> wrong aspect
                h, w = img.shape[:2]
                import cv2
                img = cv2.resize(img, (w, h // 2))
            return img

    monkeypatch.setattr(nodes, "get_providers", lambda name: (OfflineAnalyzer(), FlakyGenerator()))
    st = run_pipeline(str(PHOTO), str(tmp_path), "offline", {"category": "armchair"})
    assert len(calls) == 2, "QA failure should trigger exactly one regeneration"
    assert calls[0] == "" and "depth" in calls[1], "QA feedback must be passed to the generator"
    assert st["qa"]["passed"] and st["attempt"] == 2


def test_segmentation_isolates_object(tmp_path):
    st = run_pipeline(str(PHOTO), str(tmp_path), "offline", {"category": "armchair"})
    fg = (st["mask"] > 0).mean()
    assert 0.05 < fg < 0.6
    assert np.all(st["isolated"][st["mask"] == 0] == 255)
