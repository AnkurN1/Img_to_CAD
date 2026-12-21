#!/usr/bin/env python3
"""
Enhanced Raster to Vector Converter
Converts raster line drawings to clean CAD vector files (DXF/DWG)
Supports CLI and GUI modes with advanced vectorization features
"""
import argparse
import hashlib
import logging
import math
import pathlib
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import List, Optional, Set, Tuple, Union
from enum import Enum
from datetime import datetime

import cv2
import ezdxf
import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from io import BytesIO
from matplotlib import cm, colors
Image.MAX_IMAGE_PIXELS = None

try:
    # Core
    from PySide6.QtCore import (
        Qt, QRunnable, QThreadPool, Signal, Slot, QObject,
        QRectF, QMarginsF,
    )

    # Gui (QPainter constants for render hints, etc.)
    from PySide6.QtGui import (
        QFont, QImage, QPixmap, QPainter, QPen, QPainterPath,
    )

    # Widgets
    from PySide6.QtWidgets import (
        QApplication, QMainWindow, QWidget,
        QVBoxLayout, QHBoxLayout, QGridLayout, QFormLayout,
        QTabWidget, QGroupBox, QScrollArea,
        QLabel, QPushButton, QProgressBar, QComboBox,
        QDoubleSpinBox, QSpinBox, QLineEdit, QCheckBox,
        QFileDialog, QMessageBox, QStatusBar, QDialog,
        QGraphicsView, QGraphicsScene, QPlainTextEdit,
    )

    PYSIDE_AVAILABLE = True
except ImportError:
    PYSIDE_AVAILABLE = False
    QObject = object
    QMainWindow = object

# Constants
APP_NAME = "AltoCAD"
VERSION = "2.0"
LOG_FILE = "vectorizer.log"

# --- NEW: resolve the user's Downloads folder cross-platform ---
def get_downloads_dir() -> pathlib.Path:
    home = pathlib.Path.home()
    # common default
    downloads = home / "Downloads"
    if downloads.exists():
        return downloads
    # fallback: current working directory
    return pathlib.Path.cwd()

class VectorMode(Enum):
    """Vectorization modes"""
    CENTERLINE = "centerline"
    OUTLINE = "outline"


class OutputFormat(Enum):
    """Output file formats"""
    DXF = "dxf"
    DWG = "dwg"


@dataclass
class ProcessingConfig:
    """Configuration for image processing and vectorization"""
    mode: VectorMode = VectorMode.CENTERLINE
    scale: float = 1.0
    min_perimeter: float = 10.0
    eps_factor: float = 0.01
    circularity_threshold: float = 0.85
    close_tolerance: float = 0.01
    invert: bool = False
    denoise_kernel: int = 2
    min_area: int = 10
    blur_kernel: int = 5
    adaptive_block_size: int = 11
    adaptive_c: int = 2
    save_diagnostics: bool = False   # NEW

@dataclass
class VectorEntity:
    """Base class for vector entities"""
    layer: str = "DEFAULT"
    
    def get_hash(self) -> str:
        raise NotImplementedError


@dataclass
class Circle(VectorEntity):
    """Circle entity"""
    cx: float = 0.0
    cy: float = 0.0
    radius: float = 0.0
    layer: str = "CIRCLES"
    
    def get_hash(self) -> str:
        data = f"c,{self.cx:.3f},{self.cy:.3f},{self.radius:.3f}"
        return hashlib.md5(data.encode()).hexdigest()


@dataclass
class Polyline(VectorEntity):
    """Polyline entity"""
    points: np.ndarray = field(default_factory=lambda: np.array([]))
    closed: bool = False
    layer: str = "EDGES"
    
    def get_hash(self) -> str:
        if len(self.points) < 2:
            return ""
        
        points_to_hash = self.points
        if self.closed and len(self.points) > 1:
            min_idx = np.argmin(points_to_hash[:, 0] * 1e9 + points_to_hash[:, 1])
            points_to_hash = np.roll(points_to_hash, -min_idx, axis=0)
        
        data = f"p,{self.closed}," + ",".join(f"{x:.3f},{y:.3f}" for x, y in points_to_hash)
        return hashlib.md5(data.encode()).hexdigest()


class ImageProcessor:
    """Handles image preprocessing pipeline"""
    
    def __init__(self, config: ProcessingConfig):
        self.config = config
    
    def load_image(self, path: pathlib.Path) -> Optional[np.ndarray]:
        """Load and validate image"""
        try:
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                logging.error(f"Failed to load: {path}")
                return None
            logging.info(f"Loaded image: {path.name} ({img.shape[1]}x{img.shape[0]})")
            return img
        except Exception as e:
            logging.error(f"Error loading {path}: {e}")
            return None
    
    def preprocess(self, img: np.ndarray) -> Optional[np.ndarray]:
        """Apply preprocessing that reduces staircase pixels and heals micro-gaps."""
        # 1) Gentle smoothing to stabilize diagonals/curves
        k = max(3, int(self.config.blur_kernel) | 1)  # force odd
        blurred = cv2.GaussianBlur(img, (k, k), 0)

        # 2) Robust binarization: Otsu with adaptive fallback, polarity auto
        white_ratio = float(np.sum(blurred > 128)) / float(blurred.size)
        inv = not self.config.invert  # usual input is dark lines on white
        thresh_mode = cv2.THRESH_BINARY_INV if inv else cv2.THRESH_BINARY
        if self.config.invert or white_ratio < 0.10 or white_ratio > 0.90:
            binary = cv2.adaptiveThreshold(
                blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                thresh_mode, self.config.adaptive_block_size, self.config.adaptive_c
            )
        else:
            _, binary = cv2.threshold(blurred, 0, 255, thresh_mode + cv2.THRESH_OTSU)

        # 3) Heal gaps before thinning/contours:
        #    close (fill pinholes / short breaks) THEN open (remove specks)
        den_k = max(2, int(self.config.denoise_kernel))
        kernel = np.ones((den_k + 1, den_k + 1), np.uint8)  # slightly stronger than before
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN,  np.ones((den_k, den_k), np.uint8), iterations=1)

        # 4) Remove tiny components
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        min_area = max(8, int(self.config.min_area))
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] < min_area:
                binary[labels == i] = 0

        return binary
    
    # --- NEW: minimal threshold used for RAW path (no preprocessing) ---
    def basic_threshold(self, img: np.ndarray) -> np.ndarray:
        """Otsu with auto polarity, no blur/morph/morphology; returns binary uint8."""
        dark_ratio = float((img < 128).sum()) / float(img.size)
        use_inverse = (dark_ratio < 0.5)
        flag = cv2.THRESH_BINARY_INV if use_inverse else cv2.THRESH_BINARY
        _, binary = cv2.threshold(img, 0, 255, flag + cv2.THRESH_OTSU)
        return binary

    def zhang_suen_thinning(self, img: np.ndarray) -> np.ndarray:
        """Zhang-Suen thinning algorithm"""
        thin = img.copy()
        changing = True
        
        while changing:
            changing = False
            
            # Iteration 1
            p2 = thin[:-2, 1:-1]
            p3 = thin[:-2, 2:]
            p4 = thin[1:-1, 2:]
            p5 = thin[2:, 2:]
            p6 = thin[2:, 1:-1]
            p7 = thin[2:, :-2]
            p8 = thin[1:-1, :-2]
            p9 = thin[:-2, :-2]
            
            b = (p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9) // 255
            c = ((p2 == 0) & (p3 == 255)).astype(int) + \
                ((p3 == 0) & (p4 == 255)).astype(int) + \
                ((p4 == 0) & (p5 == 255)).astype(int) + \
                ((p5 == 0) & (p6 == 255)).astype(int) + \
                ((p6 == 0) & (p7 == 255)).astype(int) + \
                ((p7 == 0) & (p8 == 255)).astype(int) + \
                ((p8 == 0) & (p9 == 255)).astype(int) + \
                ((p9 == 0) & (p2 == 255)).astype(int)
            
            m1 = p2 * p4 * p6
            m2 = p4 * p6 * p8
            
            to_delete = np.zeros_like(thin, dtype=bool)
            to_delete[1:-1, 1:-1] = (b >= 2) & (b <= 6) & (c == 1) & (m1 == 0) & (m2 == 0)
            
            if np.any(to_delete):
                thin[to_delete] = 0
                changing = True
            
            # Iteration 2
            m1 = p2 * p4 * p8
            m2 = p2 * p6 * p8
            
            to_delete = np.zeros_like(thin, dtype=bool)
            to_delete[1:-1, 1:-1] = (b >= 2) & (b <= 6) & (c == 1) & (m1 == 0) & (m2 == 0)
            
            if np.any(to_delete):
                thin[to_delete] = 0
                changing = True
        
        return thin
    
    def apply_skeletonization(self, binary: np.ndarray) -> np.ndarray:
        """Apply thinning for centerline mode"""
        padded = cv2.copyMakeBorder(binary, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        thinned = self.zhang_suen_thinning(padded)
        return thinned[1:-1, 1:-1]
    
    def process(self, path: pathlib.Path, *, skip_preprocess: bool = False) -> Optional[np.ndarray]:
        """Complete processing pipeline. If skip_preprocess=True, use direct threshold."""
        img = self.load_image(path)
        if img is None:
            return None

        if skip_preprocess:
            binary = self.basic_threshold(img)
        else:
            binary = self.preprocess(img)

        if self.config.mode == VectorMode.CENTERLINE:
            return self.apply_skeletonization(binary)
        return binary

class Vectorizer:
    """Extract vector geometry from binary image"""
    
    def __init__(self, config: ProcessingConfig):
        self.config = config
        # NEW: public stats dictionary filled by extract_geometry()
        self.last_stats = {
            "num_contours": 0,
            "entities_before_merge": 0,
            "entities_after_merge": 0,
            "entities_final": 0,
        }
    
    def _resample_polyline(self, pts: np.ndarray, step: float = 1.0) -> np.ndarray:
        """Uniformly resample a polyline at ~step pixels to stabilize later smoothing."""
        if len(pts) < 2:
            return pts
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        d = np.concatenate(([0.0], np.cumsum(seg)))
        if d[-1] < 1e-6:
            return pts
        n = max(2, int(d[-1] / max(step, 0.5)) + 1)
        target = np.linspace(0.0, d[-1], n)
        out = np.empty((n, 2), dtype=np.float64)
        j = 0
        for i, t in enumerate(target):
            while j < len(d) - 2 and d[j+1] < t:
                j += 1
            t0, t1 = d[j], d[j+1]
            if t1 <= t0:
                out[i] = pts[j]
            else:
                a = (t - t0) / (t1 - t0)
                out[i] = (1 - a) * pts[j] + a * pts[j+1]
        return out

    def _regularize_polyline(self, pts: np.ndarray, smooth_iters: int = 1, dp_eps: float = 0.75) -> np.ndarray:
        """
        Adaptive anti-zigzag regularizer for staircase curves:
        1) Resample to uniform spacing (~1 px)
        2) Apply curvature-adaptive smoothing (B-spline style)
        3) Gentle Chaikin corner cutting
        4) Douglas–Peucker simplification (in pixels)
        """
        if len(pts) < 3:
            return pts

        # 1) Resample for even spacing
        p = self._resample_polyline(pts, step=1.0)

        # 2) Curvature-adaptive smoothing
        p = self._smooth_curve_path(p, alpha=0.35, beta=0.65, window=5)

        # 3) Chaikin corner cutting (2 iterations to remove residual steps)
        for _ in range(max(1, smooth_iters)):
            q = np.empty((p.shape[0]*2 - 2, 2), dtype=np.float64)
            q[0::2] = 0.75*p[:-1] + 0.25*p[1:]
            q[1::2] = 0.25*p[:-1] + 0.75*p[1:]
            p = np.vstack([p[0], q, p[-1]])

        # 4) Douglas–Peucker simplification
        epsilon = float(max(0.15, dp_eps))
        simp = cv2.approxPolyDP(p.astype(np.float32), epsilon, False).reshape(-1, 2)

        return simp if len(simp) >= 2 else p
    
    def _smooth_curve_path(self, pts: np.ndarray, alpha=0.3, beta=0.7, window=5) -> np.ndarray:
        """
        Curvature-adaptive smoothing:
        - Uses local tangent & curvature to remove staircase artifacts.
        - Keeps straight segments stable, bends become smoother arcs.
        """
        if len(pts) < window + 2:
            return pts

        out = pts.copy()
        n = len(pts)
        half = window // 2

        for i in range(half, n - half):
            seg = pts[i - half:i + half + 1]
            # Local direction variance (curvature indicator)
            diffs = np.diff(seg, axis=0)
            norms = np.linalg.norm(diffs, axis=1) + 1e-6
            dirs = diffs / norms[:, None]
            kappa = np.mean(np.linalg.norm(np.diff(dirs, axis=0), axis=1))
            w = np.clip(kappa * 10.0, 0.2, 1.0)  # stronger smoothing for higher curvature

            # Weighted moving average with curvature-based weights
            smoothed = alpha * np.mean(seg, axis=0) + beta * pts[i]
            out[i] = (1 - w) * pts[i] + w * smoothed

        return out

    def detect_circle(self, contour: np.ndarray) -> Optional[Circle]:
        """Detect if contour is a circle"""
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        
        if area < 1.0 or perimeter < self.config.min_perimeter:
            return None
        
        circularity = (4 * math.pi * area) / (perimeter ** 2) if perimeter > 0 else 0
        
        if circularity >= self.config.circularity_threshold:
            (cx, cy), radius = cv2.minEnclosingCircle(contour)
            distances = np.sqrt(np.sum((contour - (cx, cy)) ** 2, axis=1))
            
            if np.std(distances) / radius < 0.1:
                return Circle(cx=cx, cy=cy, radius=radius)
        
        return None
    
    def simplify_polyline(self, contour: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Simplify contour to polyline"""
        perimeter = cv2.arcLength(contour, True)
        epsilon = self.config.eps_factor * perimeter
        simplified = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
        
        # Check if should be closed
        if len(simplified) > 2:
            dist = np.linalg.norm(simplified[0] - simplified[-1])
            closed = dist < self.config.close_tolerance
            if closed:
                simplified = simplified[:-1]
            return simplified, closed
        
        return simplified, False
    
    def extract_geometry(self, binary: np.ndarray) -> List[VectorEntity]:
        """
        Extract geometry with: bridging → contours (no data loss) → anti-zigzag regularization
        → endpoint merge → transform/dedupe. Also records stats in self.last_stats.
        """
        h, w = binary.shape
        mode = cv2.RETR_LIST if self.config.mode == VectorMode.CENTERLINE else cv2.RETR_EXTERNAL

        # Bridge tiny gaps (helps broken joints)
        bridged = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8), iterations=1)

        # Preserve every pixel along strokes
        contours, _ = cv2.findContours(bridged, mode, cv2.CHAIN_APPROX_NONE)
        logging.info(f"Found {len(contours)} contours")
        self.last_stats["num_contours"] = int(len(contours))

        entities: List[VectorEntity] = []

        for cnt in contours:
            pts = cnt.reshape(-1, 2).astype(np.float64)
            perim = cv2.arcLength(cnt.astype(np.float32), False)
            if perim < self.config.min_perimeter:
                continue

            if self.config.mode == VectorMode.OUTLINE:
                circ = self.detect_circle(pts.astype(np.float32))
                if circ:
                    entities.append(circ)
                    continue
                simp, closed = self.simplify_polyline(pts.astype(np.float32))
                entities.append(Polyline(points=simp.astype(np.float64), closed=closed))
            else:
                smoothed = self._regularize_polyline(pts, smooth_iters=1, dp_eps=0.75)
                entities.append(Polyline(points=smoothed, closed=False))

        logging.info(f"Extracted {len(entities)} entities before merging")
        self.last_stats["entities_before_merge"] = int(len(entities))

        # Merge endpoints to eliminate tiny gaps between segments
        merged = self._merge_nearby_segments(entities)
        self.last_stats["entities_after_merge"] = int(len(merged))

        cleaned = self.transform_and_deduplicate(merged, h)
        self.last_stats["entities_final"] = int(len(cleaned))

        logging.info(
            "Vectorizer stats: contours=%d, before_merge=%d, after_merge=%d, final=%d",
            self.last_stats["num_contours"],
            self.last_stats["entities_before_merge"],
            self.last_stats["entities_after_merge"],
            self.last_stats["entities_final"],
        )
        return cleaned

    def _merge_nearby_segments(self, entities: List[VectorEntity]) -> List[VectorEntity]:
        """
        Merge polyline endpoints that are within a small tolerance to fix gaps
        and reconnect strokes that thinning may have separated.
        """
        if not entities:
            return entities

        polylines = [e for e in entities if isinstance(e, Polyline)]
        circles = [e for e in entities if isinstance(e, Circle)]
        if not polylines:
            return entities

        tol = 1.5  # pixel tolerance for connection
        merged: List[Polyline] = []
        used = [False] * len(polylines)

        for i, p1 in enumerate(polylines):
            if used[i]:
                continue
            pts = p1.points.copy()
            changed = True
            used[i] = True

            while changed:
                changed = False
                for j, p2 in enumerate(polylines):
                    if used[j] or i == j:
                        continue
                    d_start = np.linalg.norm(pts[0] - p2.points[-1])
                    d_end = np.linalg.norm(pts[-1] - p2.points[0])
                    if d_end < tol:
                        pts = np.vstack([pts, p2.points])
                        used[j] = True
                        changed = True
                    elif d_start < tol:
                        pts = np.vstack([p2.points, pts])
                        used[j] = True
                        changed = True

            merged.append(Polyline(points=pts, closed=False))

        merged.extend(circles)
        return merged

    def transform_and_deduplicate(self, entities: List[VectorEntity], height: int) -> List[VectorEntity]:
        """Transform coordinates and remove duplicates"""
        cleaned = []
        seen = set()
        
        for entity in entities:
            # Flip Y and scale
            if isinstance(entity, Circle):
                entity.cy = height - 1 - entity.cy
                entity.cx *= self.config.scale
                entity.cy *= self.config.scale
                entity.radius *= self.config.scale
            elif isinstance(entity, Polyline):
                # Ensure points are floating type so scaling by a float works without casting errors
                entity.points = entity.points.astype(np.float64)
                entity.points[:, 1] = height - 1 - entity.points[:, 1]
                entity.points *= self.config.scale
                
                # Weld close vertices
                if len(entity.points) > 1:
                    dists = np.sum((entity.points[1:] - entity.points[:-1]) ** 2, axis=1)
                    keep = np.concatenate(([True], dists > 1e-6))
                    entity.points = entity.points[keep]
                
                if len(entity.points) < 2:
                    continue
            
            # Deduplicate
            entity_hash = entity.get_hash()
            if entity_hash and entity_hash not in seen:
                cleaned.append(entity)
                seen.add(entity_hash)
        
        # Sort for deterministic output
        cleaned.sort(key=lambda e: (
            e.cx if isinstance(e, Circle) else e.points[0, 0],
            e.cy if isinstance(e, Circle) else e.points[0, 1]
        ))
        
        logging.info(f"Final count after deduplication: {len(cleaned)}")
        return cleaned


class DXFExporter:
    """Export geometry to DXF format"""
    
    def __init__(self, config: ProcessingConfig):
        self.config = config
    
    def export(self, entities: List[VectorEntity], output: pathlib.Path):
        """Create and save DXF file"""
        if not entities:
            logging.warning(f"No entities to export to {output}")
            return
        
        doc = ezdxf.new('R2018')
        msp = doc.modelspace()
        
        # Setup layers
        doc.layers.add(name="EDGES", color=7, lineweight=35)
        doc.layers.add(name="CIRCLES", color=1, lineweight=35)
        
        for entity in entities:
            if isinstance(entity, Circle):
                msp.add_circle(
                    center=(entity.cx, entity.cy),
                    radius=entity.radius,
                    dxfattribs={"layer": entity.layer}
                )
            elif isinstance(entity, Polyline):
                msp.add_lwpolyline(
                    points=entity.points,
                    close=entity.closed,
                    dxfattribs={"layer": entity.layer}
                )
        
        try:
            doc.saveas(output)
            logging.info(f"Saved DXF: {output}")
        except IOError as e:
            logging.error(f"Failed to save DXF {output}: {e}")
            raise


class DWGConverter:
    """Convert DXF to DWG using ODA converter"""
    
    def __init__(self, oda_path: str):
        self.oda_path = pathlib.Path(oda_path)
        if not self.oda_path.is_file():
            raise FileNotFoundError(f"ODA converter not found: {self.oda_path}")
    
    def convert(self, dxf_path: pathlib.Path, output_dir: pathlib.Path) -> pathlib.Path:
        """Convert DXF to DWG and return the created DWG path."""
        if not dxf_path.exists():
            raise FileNotFoundError(f"DXF not found: {dxf_path}")

        expected_dwg = output_dir / f"{dxf_path.stem}.dwg"
        cmd = [
            str(self.oda_path),
            str(dxf_path.parent),
            str(output_dir),
            "ACAD2018",
            "DWG",
            "0",
            "1",
            str(dxf_path.name)
        ]

        logging.info(f"Converting to DWG: {dxf_path.name}")
        try:
            time.sleep(0.2)
            subprocess.run(
                cmd, capture_output=True, text=True, timeout=60, check=True,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            )
            # Return whatever was created (expected name)
            if expected_dwg.exists():
                logging.info(f"Created DWG: {expected_dwg}")
                return expected_dwg
            # If ODA used a different casing/extension handling, try to find it
            for p in output_dir.glob(f"{dxf_path.stem}*.dwg"):
                return p
            raise IOError("DWG file not created")
        except subprocess.CalledProcessError as e:
            logging.error(f"ODA conversion failed: {e}")
            raise

class Diagnostics:
    """Light-weight metrics & visual dumps."""
    @staticmethod
    def save_images(prefix: pathlib.Path, gray: np.ndarray, binary: np.ndarray):
        try:
            cv2.imwrite(str(prefix.with_suffix('.bin.png')), binary)
            # Simple edge heatmap for visual inspection
            edges = cv2.Canny(gray, 80, 160)
            cv2.imwrite(str(prefix.with_suffix('.edges.png')), edges)
        except Exception:
            logging.exception("Failed to write diagnostic images")

    @staticmethod
    def save_metrics(prefix: pathlib.Path, binary: np.ndarray, contours: List[np.ndarray]):
        try:
            import json
            on = int((binary > 0).sum())
            off = int(binary.size - on)
            lengths = [float(cv2.arcLength(c, False)) for c in contours]
            data = {
                "pixels_on": on,
                "pixels_off": off,
                "num_contours": len(contours),
                "avg_contour_perimeter": (sum(lengths)/len(lengths)) if lengths else 0.0,
            }
            prefix.with_suffix('.json').write_text(json.dumps(data, indent=2))
        except Exception:
            logging.exception("Failed to write diagnostic metrics")

class ConversionPipeline:
    """Main conversion pipeline"""
    
    def __init__(self, config: ProcessingConfig):
        self.config = config
        self.processor = ImageProcessor(config)
        self.vectorizer = Vectorizer(config)
        self.exporter = DXFExporter(config)
    
    def convert_file(self, input_path: pathlib.Path, output_dir: pathlib.Path,
                     output_format: OutputFormat = OutputFormat.DXF,
                     oda_path: Optional[str] = None,
                     *, run_raw: bool = False) -> Optional[pathlib.Path]:
        """
        Run the 'processed' pipeline; if run_raw=True, also run the RAW (no preprocess) pipeline.
        Returns the main processed output path.
        """
        try:
            # Honor an explicit output directory (CLI --output); fall back to Downloads
            downloads = pathlib.Path(output_dir) if output_dir else get_downloads_dir()
            downloads.mkdir(parents=True, exist_ok=True)

            # processed path
            main_out = self._run_variant(
                input_path, downloads, output_format, oda_path,
                skip_preprocess=False, suffix="_proc"
            )

            # optional raw path
            if run_raw:
                _ = self._run_variant(
                    input_path, downloads, output_format, oda_path,
                    skip_preprocess=True, suffix="_raw"
                )

            return main_out
        except Exception as e:
            logging.error(f"Error processing {input_path}: {e}", exc_info=True)
            return None

    # --- NEW: run one variant and return (dxf_path, contours_for_metrics, gray_for_metrics) ---
    def _run_variant(self, input_path: pathlib.Path, downloads: pathlib.Path,
                     output_format: OutputFormat, oda_path: Optional[str],
                     *, skip_preprocess: bool, suffix: str) -> Optional[pathlib.Path]:
        # Process
        binary = self.processor.process(input_path, skip_preprocess=skip_preprocess)
        if binary is None:
            return None

        # Vectorize (return contours for metrics by re-detecting from binary)
        # NOTE: we reuse the vectorizer’s exact findContours settings via extract_geometry
        entities = self.vectorizer.extract_geometry(binary)
        if not entities:
            logging.warning(f"No geometry extracted ({'raw' if skip_preprocess else 'proc'})")
            return None

        # Unique name with suffix
        def unique(p: pathlib.Path) -> pathlib.Path:
            if not p.exists():
                return p
            i = 1
            while True:
                cand = p.with_name(f"{p.stem}_{i:03d}{p.suffix}")
                if not cand.exists():
                    return cand
                i += 1

        dxf_target = unique(downloads / f"{input_path.stem}{suffix}.dxf")
        self.exporter.export(entities, dxf_target)

        # Optional DWG
        if output_format == OutputFormat.DWG and oda_path:
            converter = DWGConverter(oda_path)
            dwg = converter.convert(dxf_target, downloads)
            # ensure unique DWG if duplicate
            dwg_unique = unique(dwg)
            if dwg_unique != dwg:
                try:
                    dwg.replace(dwg_unique)
                    dwg = dwg_unique
                except Exception:
                    pass
            return dwg

        return dxf_target

# GUI Implementation
if PYSIDE_AVAILABLE:
    class WorkerSignals(QObject):
        finished = Signal(str)
        progress = Signal(int, str)
        preview_proc = Signal(object)
        preview_raw  = Signal(object)
        stage_update = Signal(int, object)
        log_update   = Signal(str)

        # Existing image snapshot for CAD tab (kept)
        cad_update   = Signal(object)

        # NEW: send vector entities + canvas size to the CAD viewer
        # payload: {"entities": List[VectorEntity], "canvas_hw": (H, W), "scale": float}
        cad_entities = Signal(object)

    class CadViewWidget(QGraphicsView):
        """
        Lightweight CAD-style vector viewer:
        - Panning (drag with left mouse)
        - Zoom (wheel)
        - Cosmetic pens (1px on-screen regardless of zoom)
        """
        def __init__(self, parent=None):
            super().__init__(parent)
            self.setRenderHints(self.renderHints() |
                                QPainter.Antialiasing |
                                QPainter.TextAntialiasing |
                                QPainter.SmoothPixmapTransform)

            # White background for better contrast
            self._scene = QGraphicsScene(self)
            self.setScene(self._scene)
            self.setBackgroundBrush(Qt.white)              # ← white canvas
            self.setStyleSheet("background: white;")       # ← white viewport

            # Interaction
            self.setDragMode(QGraphicsView.NoDrag)
            self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
            self.setResizeAnchor(QGraphicsView.AnchorViewCenter)

            self._panning = False
            self._pan_start = None

            # Flip Y so CAD "up" is positive
            self.resetTransform()
            self.scale(1, -1)

            # Remember extents for fit-to-view
            self._extents = QRectF(0, 0, 1, 1)

        # -------- interaction --------
        def wheelEvent(self, ev):
            s = 1.15 if ev.angleDelta().y() > 0 else 1/1.15
            self.scale(s, s)

        def mousePressEvent(self, ev):
            if ev.button() == Qt.LeftButton:
                self._panning = True
                self._pan_start = ev.pos()
                self.setCursor(Qt.ClosedHandCursor)
            super().mousePressEvent(ev)

        def mouseMoveEvent(self, ev):
            if self._panning and self._pan_start is not None:
                delta = self.mapToScene(ev.pos()) - self.mapToScene(self._pan_start)
                self._pan_start = ev.pos()
                self.translate(delta.x(), delta.y())
            super().mouseMoveEvent(ev)

        def mouseReleaseEvent(self, ev):
            if ev.button() == Qt.LeftButton:
                self._panning = False
                self._pan_start = None
                self.setCursor(Qt.ArrowCursor)
            super().mouseReleaseEvent(ev)

        # -------- loading & rendering --------
        def clear(self):
            self._scene.clear()
            self._extents = QRectF(0, 0, 1, 1)

        def fit_to_view(self):
            if self._extents.width() > 0 and self._extents.height() > 0:
                r = self._extents.marginsAdded(QMarginsF(10, 10, 10, 10))
                self.fitInView(r, Qt.KeepAspectRatio)

        def load_from_entities(self, payload: dict):
            """
            payload = {
            "entities": List[VectorEntity],
            "canvas_hw": (H, W),
            "scale": float
            }
            """
            self.clear()
            entities = payload.get("entities", [])
            H, W = payload.get("canvas_hw", (0, 0))
            S = float(payload.get("scale", 1.0)) or 1.0

            pen = QPen(Qt.black)
            pen.setCosmetic(True)   # 1px on screen regardless of zoom
            pen.setWidthF(0)
            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)

            ext = QRectF()
            for e in entities:
                if isinstance(e, Circle):
                    cx, cy, r = float(e.cx), float(e.cy), float(e.radius)
                    item = self._scene.addEllipse(cx - r, cy - r, 2*r, 2*r, pen)
                    ext = ext.united(item.boundingRect())
                elif isinstance(e, Polyline):
                    if e.points is None or len(e.points) < 2:
                        continue
                    path = QPainterPath()
                    path.moveTo(float(e.points[0, 0]), float(e.points[0, 1]))
                    for i in range(1, len(e.points)):
                        path.lineTo(float(e.points[i, 0]), float(e.points[i, 1]))
                    if e.closed:
                        path.closeSubpath()
                    item = self._scene.addPath(path, pen)
                    ext = ext.united(item.boundingRect())

            if ext.isNull():
                ext = QRectF(0, 0, max(1.0, W * S), max(1.0, H * S))
            self._extents = ext
            self.fit_to_view()

    class ConversionWorker(QRunnable):
        def __init__(self, input_path, output_dir, config, output_format, oda_path,
                    run_raw=False):
            super().__init__()
            self.input_path = input_path
            self.output_dir = output_dir
            self.config = config
            self.output_format = output_format
            self.oda_path = oda_path
            self.run_raw = run_raw
            self.signals = WorkerSignals()

        def _np_to_pixmap(self, arr: np.ndarray) -> QPixmap:
            """Convert grayscale or BGR numpy image to QPixmap (safe copy)."""
            arr_c = np.ascontiguousarray(arr)
            if arr_c.ndim == 2:
                qimg = QImage(arr_c.data, arr_c.shape[1], arr_c.shape[0], arr_c.strides[0],
                            QImage.Format_Grayscale8).copy()
            else:
                # assume BGR
                rgb = cv2.cvtColor(arr_c, cv2.COLOR_BGR2RGB)
                qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0],
                            QImage.Format_RGB888).copy()
            return QPixmap.fromImage(qimg)

        def _make_hist_panel(self, gray: np.ndarray, binary: np.ndarray,
                            *, method_label: str, otsu_t: float | None,
                            inverted: bool, white_ratio: float) -> QPixmap:
            """
            Diagnostic panel for the Thresholding stage.
            Left  : Canny edges (from blurred gray)
            Middle: Intensity histogram with threshold marker
            Right : Resulting binary (thumbnail)
            """
            # Left: edges
            edges = cv2.Canny(gray, 80, 160)
            edges_rgb = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

            # Middle: histogram (dark background so bars are visible)
            hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
            hist = hist / (hist.max() + 1e-9)
            Hh, Ww = 180, 320
            hist_img = np.zeros((Hh, Ww, 3), np.uint8)  # black
            # draw bars
            for x, v in enumerate(hist):
                xpix = int(x / 256.0 * (Ww - 1))
                cv2.line(hist_img, (xpix, Hh - 10), (xpix, int(Hh - 10 - v * (Hh - 30))), (200, 200, 200), 1)
            # threshold marker (red)
            if otsu_t is not None:
                xthr = int(otsu_t / 255.0 * (Ww - 1))
                cv2.line(hist_img, (xthr, 10), (xthr, Hh - 10), (0, 0, 255), 2)
                cv2.putText(hist_img, f"T={otsu_t:.1f}", (max(5, xthr - 35), 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)

            # labels
            mean = float(gray.mean()); std = float(gray.std())
            cv2.putText(hist_img, f"{method_label}", (8, Hh - 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (170, 200, 255), 1, cv2.LINE_AA)
            cv2.putText(hist_img, f"mean={mean:.1f} std={std:.1f}", (8, Hh - 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1, cv2.LINE_AA)
            pol = "INV" if inverted else "NORM"
            cv2.putText(hist_img, f"white={white_ratio:.3f}  pol={pol}", (8, Hh - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1, cv2.LINE_AA)
            cv2.rectangle(hist_img, (0, 0), (Ww - 1, Hh - 1), (80, 80, 80), 1)

            # Right: binary
            bin_rgb = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

            # Compose panel
            def fit(img, H):
                s = H / img.shape[0]
                return cv2.resize(img, (int(img.shape[1] * s), H), interpolation=cv2.INTER_NEAREST)

            H = 220
            panel = np.hstack([fit(edges_rgb, H), fit(hist_img, H), fit(bin_rgb, H)])

            # annotate columns
            cv2.putText(panel, "Edges", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)
            cv2.putText(panel, "Histogram", (panel.shape[1] // 3 + 10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)
            cv2.putText(panel, "Binary", (2 * panel.shape[1] // 3 + 10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)

            return self._np_to_pixmap(panel)

        def _side_by_side(self, left: np.ndarray, right: np.ndarray,
                        left_title: str, right_title: str) -> QPixmap:
            """Create a labeled side-by-side panel for 'before/after' stages."""
            def to_bgr(x):
                return cv2.cvtColor(x, cv2.COLOR_GRAY2BGR) if x.ndim == 2 else x
            L = to_bgr(left); R = to_bgr(right)
            H = 220
            def fit(img):
                s = H / img.shape[0]
                return cv2.resize(img, (int(img.shape[1]*s), H), interpolation=cv2.INTER_NEAREST)
            panel = np.hstack([fit(L), fit(R)])
            cv2.putText(panel, left_title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220,220,220), 1, cv2.LINE_AA)
            cv2.putText(panel, right_title, (panel.shape[1]//2 + 10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220,220,220), 1, cv2.LINE_AA)
            return self._np_to_pixmap(panel)

        def _threshold_histogram_only_panel(
            self,
            gray: np.ndarray,
            binary: np.ndarray,
            *,
            method_label: str,
            otsu_t: float | None,
            inverted: bool,
            white_ratio: float
        ) -> QPixmap:
            """
            Stage 3B: Clear, annotated BEFORE/AFTER histograms with axes and grid.
            • Left  : Intensity histogram of the blurred grayscale (0–255)
            • Right : Histogram of the thresholded result (will show spikes at 0 and 255)
            • Vertical red line marks Otsu threshold when applicable
            """

            # --- build histograms ---
            # before (grayscale, 256 bins)
            hist_before, bins = np.histogram(gray.ravel(), bins=256, range=(0, 256))
            # after (binary – still show as a histogram so the 0/255 spikes are obvious)
            hist_after, _ = np.histogram(binary.ravel(), bins=256, range=(0, 256))

            # choose y-scale: if distribution is very skewed, a log scale helps readability
            use_log = (hist_before.max() / max(1, hist_before[hist_before > 0].min(initial=1))) > 500

            fig, axes = plt.subplots(1, 2, figsize=(12, 3.2), dpi=170, constrained_layout=True)

            # ---- LEFT: BEFORE ----
            axes[0].bar(np.arange(256), hist_before, width=1.0, color="#8ecae6", edgecolor="#1b1b1b", linewidth=0.2)
            axes[0].set_title("Grayscale intensity distribution before thresholding", fontsize=12, weight="bold")
            axes[0].set_xlabel("Intensity (0–255)")
            axes[0].set_ylabel("Pixel count")
            axes[0].grid(True, axis="y", linestyle=":", alpha=0.35)
            if use_log:
                axes[0].set_yscale("log")

            # ---- RIGHT: AFTER ----
            axes[1].bar(np.arange(256), hist_after, width=1.0, color="#90be6d", edgecolor="#1b1b1b", linewidth=0.2)
            axes[1].set_title(f"after Thresholding (for contour extraction) ({method_label})", fontsize=12, weight="bold")
            axes[1].set_xlabel("Intensity (0–255)")
            axes[1].set_ylabel("Pixel count")
            axes[1].grid(True, axis="y", linestyle=":", alpha=0.35)
            if use_log:
                axes[1].set_yscale("log")

            # Otsu threshold marker (if used)
            if otsu_t is not None:
                axes[1].axvline(otsu_t, color="red", linewidth=2, alpha=0.9)
                axes[1].text(
                    otsu_t + 3, axes[1].get_ylim()[1] * (0.85 if not use_log else 0.25),
                    f"T={otsu_t:.1f}", color="red", fontsize=10, weight="bold"
                )

            # small footer text on both plots
            pol = "INV" if inverted else "NORM"
            footer = f"white={white_ratio:.3f}   pol={pol}"
            for ax in axes:
                ax.text(0.01, -0.18, footer, transform=ax.transAxes, fontsize=9, color="#666")

            # render to pixmap
            buf = BytesIO()
            fig.savefig(buf, format="png", dpi=170, facecolor="white", bbox_inches="tight")
            plt.close(fig)
            buf.seek(0)

            img_bgr = cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_COLOR)
            return self._np_to_pixmap(img_bgr)

        def _gaussian_diag_panel(self, gray: np.ndarray, blurred: np.ndarray) -> QPixmap:
            """
            Build a single panel for Stage 2:
            - Top row: Before (gray) vs After (blurred)
            - Bottom row: FFT magnitude heatmaps (before & after) for smoothing inspection
            """
            def to_bgr(x):
                return cv2.cvtColor(x, cv2.COLOR_GRAY2BGR) if x.ndim == 2 else x

            # before/after
            top = np.hstack([
                cv2.putText(to_bgr(cv2.resize(gray,  (0, 0), fx=0.5, fy=0.5)), "Before", (10, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA),
                cv2.putText(to_bgr(cv2.resize(blurred, (0, 0), fx=0.5, fy=0.5)), "After", (10, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)
            ])

            # FFT magnitude helper
            def fft_mag(img):
                f = np.fft.fftshift(np.fft.fft2(img.astype(np.float32)))
                mag = np.log(np.abs(f) + 1.0)
                mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                mag = cv2.applyColorMap(mag, cv2.COLORMAP_MAGMA)
                return mag

            fft_before = fft_mag(gray)
            fft_after  = fft_mag(blurred)
            h = min(220, fft_before.shape[0])
            fft_row = np.hstack([
                cv2.putText(cv2.resize(fft_before, (int(fft_before.shape[1] * h / fft_before.shape[0]), h)),
                            "FFT (Before)", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA),
                cv2.putText(cv2.resize(fft_after,  (int(fft_after.shape[1]  * h / fft_after.shape[0]),  h)),
                            "FFT (After)",  (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA),
            ])

            # Ensure both rows are 3-channel BGR
            if top.ndim == 2:
                top = cv2.cvtColor(top, cv2.COLOR_GRAY2BGR)
            if fft_row.ndim == 2:
                fft_row = cv2.cvtColor(fft_row, cv2.COLOR_GRAY2BGR)

            # Pad the narrower image to match widths so vertical stacking succeeds
            w_top = top.shape[1]
            w_fft = fft_row.shape[1]
            target_w = max(w_top, w_fft)
            if w_top < target_w:
                pad = target_w - w_top
                top = cv2.copyMakeBorder(top, 0, 0, 0, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            if w_fft < target_w:
                pad = target_w - w_fft
                fft_row = cv2.copyMakeBorder(fft_row, 0, 0, 0, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))

            # stack rows and return pixmap
            panel = np.vstack([top, fft_row])
            return self._np_to_pixmap(panel)

        # NEW: make two separate panels for Gaussian Blur
        def _gaussian_before_after_panel(self, gray: np.ndarray, blurred: np.ndarray) -> QPixmap:
            def to_bgr(x):
                return cv2.cvtColor(x, cv2.COLOR_GRAY2BGR) if x.ndim == 2 else x
            H = 300  # taller to preserve details
            def fit(img):
                s = H / img.shape[0]
                return cv2.resize(img, (int(img.shape[1]*s), H), interpolation=cv2.INTER_AREA)
            left  = fit(to_bgr(gray))
            right = fit(to_bgr(blurred))
            panel = np.hstack([left, right])
            cv2.putText(panel, "Before", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240,240,240), 2, cv2.LINE_AA)
            cv2.putText(panel, "After",  (left.shape[1]+10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240,240,240), 2, cv2.LINE_AA)
            return self._np_to_pixmap(panel)

        def _gaussian_fft_panel(self, gray: np.ndarray, blurred: np.ndarray) -> QPixmap:
            def fft_mag(img):
                f = np.fft.fftshift(np.fft.fft2(img.astype(np.float32)))
                mag = np.log1p(np.abs(f))
                mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                return cv2.applyColorMap(mag, cv2.COLORMAP_MAGMA)
            H = 260
            def fit(img):
                s = H / img.shape[0]
                return cv2.resize(img, (int(img.shape[1]*s), H), interpolation=cv2.INTER_AREA)
            fft_before = fit(fft_mag(gray))
            fft_after  = fit(fft_mag(blurred))
            panel = np.hstack([fft_before, fft_after])
            cv2.putText(panel, "FFT (Before)", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (250,250,250), 2, cv2.LINE_AA)
            cv2.putText(panel, "FFT (After)",  (fft_before.shape[1]+10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (250,250,250), 2, cv2.LINE_AA)
            return self._np_to_pixmap(panel)

        def _morph_operations_panel(self, binary: np.ndarray) -> QPixmap:
            """Show original, erosion, dilation, opening, and closing results."""
            kernel_size = 3  # auto-selected empirical kernel size
            kernel = np.ones((kernel_size, kernel_size), np.uint8)

            erosion = cv2.erode(binary, kernel, iterations=1)
            dilation = cv2.dilate(binary, kernel, iterations=1)
            opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
            closing = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

            # compose horizontal 5-panel visualization
            imgs = [binary, erosion, dilation, opening, closing]
            titles = ["Original", "Erosion", "Dilation", "Opening", "Closing"]
            panels = []
            H = 220
            for im, t in zip(imgs, titles):
                im_bgr = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
                im_bgr = cv2.resize(im_bgr, (int(im_bgr.shape[1] * H / im_bgr.shape[0]), H), interpolation=cv2.INTER_AREA)
                cv2.putText(im_bgr, t, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
                panels.append(im_bgr)
            combined = np.hstack(panels)
            return self._np_to_pixmap(combined)

        def _removed_heatmap_panel(
            self,
            cleaned_bin: np.ndarray,
            removed_mask: Optional[np.ndarray] = None,
            before_bin: Optional[np.ndarray] = None,
        ) -> QPixmap:
            """
            Stage-5 visualization: Morphology change heatmap.

            Left  : cleaned binary (after removing small components)
            Right : heatmap of morphology changes (Stage-4 close/open neighborhood + Stage-5 removals)
                    with a colorbar. Always shows a visible heat pattern even when few pixels were
                    actually deleted, by adding a light morphological gradient cue.
            """

            # ---------- helpers ----------
            def to_u8(x):
                if x is None:
                    return None
                x = x.copy()
                if x.dtype != np.uint8:
                    x = x.astype(np.uint8)
                if x.max() <= 1:
                    x = (x * 255).astype(np.uint8)
                return x

            cleaned = to_u8(cleaned_bin)
            before  = to_u8(before_bin)
            rmask   = to_u8(removed_mask)

            H, W = cleaned.shape[:2]

            # ---------- change sources ----------
            # A) Direct removals / differences between before (post-morph) and cleaned (post-remove)
            if before is not None and before.shape[:2] == (H, W):
                change_map = cv2.absdiff(before, cleaned)         # 0/255
            else:
                change_map = np.zeros((H, W), np.uint8)

            if rmask is not None and rmask.shape[:2] == (H, W):
                change_map = cv2.bitwise_or(change_map, rmask)    # ensure removals are included

            # B) Morphological gradient cue from the 'before' image (edges of close/open result)
            #    This produces a faint but always present neighborhood signal, so the heatmap
            #    remains informative even when few pixels were removed.
            grad = np.zeros_like(change_map)
            if before is not None and before.shape[:2] == (H, W):
                k3 = np.ones((3, 3), np.uint8)
                grad = cv2.morphologyEx(before, cv2.MORPH_GRADIENT, k3)  # 0/255 edges around strokes

            # Combine: direct changes (strong) + gradient (soft)
            # Weight the gradient lightly to avoid overpowering true removals.
            combined = cv2.addWeighted(change_map, 1.0, grad, 0.35, 0)

            # ---------- visibility boosts ----------
            if np.count_nonzero(combined) > 0:
                # Thicken sparse pixels so they don’t vanish after resize
                vis = cv2.dilate(combined, np.ones((3, 3), np.uint8), iterations=1)
                # Spread local energy to look like a heat field
                vis = cv2.GaussianBlur(vis, (0, 0), 1.8)

                # Robust percentile normalization (ignore outliers)
                nz = vis[vis > 0].astype(np.float32)
                lo = float(np.percentile(nz, 1.0))
                hi = float(np.percentile(nz, 99.0))
                if hi <= lo:
                    lo, hi = 0.0, 255.0
                heat_f = (vis.astype(np.float32) - lo) / (hi - lo)
                heat_f = np.clip(heat_f, 0.0, 1.0)

                # Mild gamma (<1 brightens low values) so subtle changes are visible
                heat_f = np.power(heat_f, 0.85)
            else:
                heat_f = np.zeros((H, W), np.float32)

            # ---------- composite on white & draw legend ----------
            cmap = matplotlib.colormaps['turbo']
            heat_rgb = (cmap(heat_f)[..., :3] * 255).astype(np.uint8)

            # Intensity-dependent alpha so higher changes are more opaque
            alpha = np.where(heat_f > 0, 0.30 + 0.70 * heat_f, 0.0).astype(np.float32)[..., None]
            white = np.full_like(heat_rgb, 255, np.uint8)
            comp  = (heat_rgb.astype(np.float32) * alpha + white.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)

            # ---------- figure (same 1x2 layout & legend) ----------
            fig, axes = plt.subplots(1, 2, figsize=(12, 6), dpi=170, constrained_layout=True)

            # Left: cleaned on black (unchanged)
            axes[0].imshow(cleaned, cmap="gray", vmin=0, vmax=255)
            axes[0].set_title("Cleaned", color="white", pad=6)
            axes[0].set_axis_off()
            axes[0].set_facecolor("black")

            # Right: heatmap on white with colorbar
            axes[1].imshow(comp)
            axes[1].set_title("Removed Heatmap", color="white", pad=6)
            axes[1].set_axis_off()
            axes[1].set_facecolor("white")

            norm = colors.Normalize(vmin=0.0, vmax=1.0)
            mappable = cm.ScalarMappable(norm=norm, cmap=cmap)
            cbar = fig.colorbar(mappable, ax=axes[1], fraction=0.046, pad=0.04)
            cbar.set_label("Pixel change / removal intensity", rotation=90)
            cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])

            # Render → QPixmap
            buf = BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight", facecolor="#222222")
            plt.close(fig)
            buf.seek(0)
            panel_bgr = cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_COLOR)
            return self._np_to_pixmap(panel_bgr)

        def _skeleton_thickness_panel(self, skel: np.ndarray, cleaned_bin: np.ndarray) -> QPixmap:
            """
            Build a 1x2 panel for Skeleton diagnostics:
            Left  : Distance-transform heatmap sampled on skeleton (thickness proxy) with legend
            Right : Histogram of thickness values (in pixels)

            skel        : binary skeleton (0/255)
            cleaned_bin : binary after Stage-5 (0/255)
            """

            # Ensure uint8 single-channel inputs
            sk = (skel > 0).astype(np.uint8) * 255
            fg = (cleaned_bin > 0).astype(np.uint8) * 255

            # Distance transform on foreground: per-pixel distance to nearest background (thickness proxy)
            # OpenCV expects foreground>0 as "object"
            dist = cv2.distanceTransform((fg > 0).astype(np.uint8), cv2.DIST_L2, 3)  # float32

            # Sample distance only at skeleton pixels
            dist_on_skel = dist.copy()
            dist_on_skel[sk == 0] = 0.0

            # Normalize for heatmap (robust percentiles)
            if np.count_nonzero(dist_on_skel) > 0:
                nz = dist_on_skel[dist_on_skel > 0]
                lo = float(np.percentile(nz, 1.0))
                hi = float(np.percentile(nz, 99.0))
                if hi <= lo:
                    lo, hi = 0.0, float(nz.max())
                heat_f = np.clip((dist_on_skel - lo) / max(1e-6, (hi - lo)), 0.0, 1.0)
            else:
                heat_f = np.zeros_like(dist_on_skel, dtype=np.float32)

            # Colorize only where skeleton exists; background stays white
            cmap = matplotlib.colormaps['turbo']
            heat_rgb = (cmap(heat_f)[..., :3] * 255).astype(np.uint8)
            white = np.full_like(heat_rgb, 255, np.uint8)

            # Build composite on white with per-pixel alpha (stronger for thicker branches)
            alpha = np.where(heat_f > 0, 0.25 + 0.65 * heat_f, 0.0)[..., None].astype(np.float32)
            comp = (heat_rgb.astype(np.float32) * alpha + white.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)

            # Prepare histogram data (use raw distances at skeleton pixels, not normalized)
            vals = dist[sk > 0]
            # Convert to pixel units directly (already in pixels for DIST_L2 with mask=1)
            fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=170, constrained_layout=True)

            # Left: heatmap with legend
            axes[0].imshow(comp)
            axes[0].set_title("Skeleton Thickness Heatmap", color="white", pad=6)
            axes[0].set_axis_off()
            # Colorbar tied to normalized heat_f
            norm = colors.Normalize(vmin=0.0, vmax=1.0)
            mappable = cm.ScalarMappable(norm=norm, cmap=cmap)
            cbar = fig.colorbar(mappable, ax=axes[0], fraction=0.046, pad=0.04)
            cbar.set_label("Relative thickness (normalized)", rotation=90)
            cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])

            # Right: thickness histogram
            axes[1].set_title("Thickness Histogram (px)", color="white", pad=6)
            if vals.size > 0:
                axes[1].hist(vals, bins=30, color="#88c0ff", edgecolor="#1b1b1b")
            else:
                axes[1].text(0.5, 0.5, "No skeleton pixels", ha="center", va="center")
            axes[1].set_xlabel("Distance to background (px)")
            axes[1].set_ylabel("Pixel count")
            for spine in axes[1].spines.values():
                spine.set_color("#dddddd")
            axes[1].tick_params(colors="#dddddd")
            axes[1].set_facecolor("#222222")

            # Render -> QPixmap
            buf = BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight", facecolor="#222222")
            plt.close(fig)
            buf.seek(0)
            panel_bgr = cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_COLOR)
            return self._np_to_pixmap(panel_bgr)

        def _vectorization_preview_counts_panel(self, entities: list, canvas_hw: tuple[int, int]) -> QPixmap:
            """
            Stage-7A panel:
            Left  : color-coded raster preview by entity type (line/poly/circle)
            Right : bar chart with counts (numbers printed inside bars)
            """

            H, W = canvas_hw
            S = float(self.config.scale) if getattr(self.config, "scale", 1.0) else 1.0

            # --- left: preview canvas (BGR, OpenCV) ---
            COL_LINE   = (255, 200,  60)   # orange-ish
            COL_POLY   = (  0, 140, 255)   # deep blue
            COL_CIRCLE = ( 40, 220,  40)   # green
            BG = (255, 255, 255)

            targetH = 260
            scale_draw = targetH / float(H)
            targetW = max(1, int(W * scale_draw))
            canvas = np.full((targetH, targetW, 3), BG, np.uint8)

            def to_panel_pts(pts_world: np.ndarray) -> np.ndarray:
                if pts_world.size == 0:
                    return np.zeros((0, 2), np.int32)
                pts_img = np.empty_like(pts_world, dtype=np.float32)
                pts_img[:, 0] = pts_world[:, 0] / S
                pts_img[:, 1] = (H - 1) - (pts_world[:, 1] / S)
                pts_pan = pts_img * scale_draw
                return np.round(pts_pan).astype(np.int32)

            n_line = n_poly = n_circle = 0
            for e in entities:
                if isinstance(e, Circle):
                    cx = int(round((e.cx / S) * scale_draw))
                    cy = int(round(((H - 1) - (e.cy / S)) * scale_draw))
                    r  = max(1, int(round((e.radius / S) * scale_draw)))
                    cv2.circle(canvas, (cx, cy), r, COL_CIRCLE, 2, cv2.LINE_AA)
                    n_circle += 1
                elif isinstance(e, Polyline):
                    pts = to_panel_pts(e.points)
                    if len(pts) >= 2:
                        if e.closed:
                            cv2.polylines(canvas, [pts], True, COL_POLY, 2, cv2.LINE_AA)
                            n_poly += 1
                        else:
                            cv2.polylines(canvas, [pts], False, COL_LINE, 2, cv2.LINE_AA)
                            n_line += 1

            cv2.putText(canvas, "line",   (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COL_LINE,   2, cv2.LINE_AA)
            cv2.putText(canvas, "poly",   (80, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COL_POLY,   2, cv2.LINE_AA)
            cv2.putText(canvas, "circle", (150,22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COL_CIRCLE, 2, cv2.LINE_AA)

            # --- right: count bar chart (matplotlib) ---
            cats = ["line", "poly", "circle"]
            vals = [n_line, n_poly, n_circle]
            fig, ax = plt.subplots(figsize=(3.8, 2.6), dpi=170)
            bars = ax.bar(cats, vals, color=["#5ec8ff", "#ffb366", "#59c67a"])
            for rect, v in zip(bars, vals):
                ax.text(rect.get_x() + rect.get_width()/2.0, rect.get_height()*0.5,
                        f"{v}", ha="center", va="center", color="#1b1b1b",
                        fontsize=11, fontweight="bold")
            ax.set_title("Count per type", fontsize=11)
            for s in ax.spines.values():
                s.set_color("#444444")
            ax.tick_params(colors="#444444")
            ax.set_ylim(0, max(1, max(vals)) * 1.15)
            fig.tight_layout(pad=0.6)
            buf = BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight", facecolor="#f5f5f5")
            plt.close(fig); buf.seek(0)
            chart = cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_COLOR)

            # --- stack left+right into one panel ---
            Ht = canvas.shape[0]
            chart_resized = cv2.resize(chart, (int(chart.shape[1] * Ht / chart.shape[0]), Ht), interpolation=cv2.INTER_AREA)
            panel = np.hstack([canvas, chart_resized])
            return self._np_to_pixmap(panel)


        def _vectorization_final_panel(self, entities: list, canvas_hw: tuple[int, int]) -> QPixmap:
            """
            Stage-7B panel:
            Clean 'final vectorized result' preview (CAD-style monochrome).
            """
            H, W = canvas_hw
            S = float(self.config.scale) if getattr(self.config, "scale", 1.0) else 1.0

            BG = (255, 255, 255)
            FG = (30, 30, 30)  # near-black

            targetH = 300
            scale_draw = targetH / float(H)
            targetW = max(1, int(W * scale_draw))
            canvas = np.full((targetH, targetW, 3), BG, np.uint8)

            def to_panel_pts(pts_world: np.ndarray) -> np.ndarray:
                if pts_world.size == 0:
                    return np.zeros((0, 2), np.int32)
                pts_img = np.empty_like(pts_world, dtype=np.float32)
                pts_img[:, 0] = pts_world[:, 0] / S
                pts_img[:, 1] = (H - 1) - (pts_world[:, 1] / S)
                pts_pan = pts_img * scale_draw
                return np.round(pts_pan).astype(np.int32)

            for e in entities:
                if isinstance(e, Circle):
                    cx = int(round((e.cx / S) * scale_draw))
                    cy = int(round(((H - 1) - (e.cy / S)) * scale_draw))
                    r  = max(1, int(round((e.radius / S) * scale_draw)))
                    cv2.circle(canvas, (cx, cy), r, FG, 2, cv2.LINE_AA)
                elif isinstance(e, Polyline):
                    pts = to_panel_pts(e.points)
                    if len(pts) >= 2:
                        cv2.polylines(canvas, [pts], bool(e.closed), FG, 2, cv2.LINE_AA)

            cv2.putText(canvas, "Final vectorized preview", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (90, 90, 90), 2, cv2.LINE_AA)
            return self._np_to_pixmap(canvas)

        # in class ConversionWorker
        @Slot()
        def run(self):
            try:
                pipeline = ConversionPipeline(self.config)
                proc = pipeline.processor
                vect = pipeline.vectorizer

                # Stage 1: Load
                self.signals.log_update.emit("Stage 1: Loading image...")
                gray = proc.load_image(self.input_path)
                if gray is None:
                    self.signals.finished.emit("Error: Failed to load image")
                    return
                self.signals.stage_update.emit(0, self._np_to_pixmap(gray))

                # Stage 2a/2b: Gaussian Blur
                self.signals.log_update.emit("Stage 2: Applying Gaussian Blur...")
                blur_k = max(3, int(self.config.blur_kernel) | 1)
                blurred = cv2.GaussianBlur(gray, (blur_k, blur_k), 0)

                # 2a) Before vs After
                gb_before_after = self._gaussian_before_after_panel(gray, blurred)
                self.signals.stage_update.emit(1, gb_before_after)
                self.signals.log_update.emit(f"Stage 2a: Blur before/after (k={blur_k})")

                # 2b) FFT heatmaps
                gb_fft = self._gaussian_fft_panel(gray, blurred)
                self.signals.stage_update.emit(2, gb_fft)
                self.signals.log_update.emit("Stage 2b: FFT diagnostics")

                # Stage 3: Thresholding
                self.signals.log_update.emit("Stage 3: Thresholding...")
                white_ratio = float((blurred > 128).sum()) / float(blurred.size)
                inverted = not self.config.invert
                mode_flag = cv2.THRESH_BINARY_INV if inverted else cv2.THRESH_BINARY

                use_adapt = self.config.invert or white_ratio < 0.10 or white_ratio > 0.90
                otsu_val = None
                if use_adapt:
                    binary = cv2.adaptiveThreshold(
                        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                        mode_flag, self.config.adaptive_block_size, self.config.adaptive_c
                    )
                    method_label = "Adaptive-Gaussian"
                    self.signals.log_update.emit(
                        f"Stage 3: Adaptive | white_ratio={white_ratio:.3f} | "
                        f"block={self.config.adaptive_block_size}, C={self.config.adaptive_c}"
                    )
                else:
                    otsu_val, binary = cv2.threshold(blurred, 0, 255, mode_flag + cv2.THRESH_OTSU)
                    method_label = "Otsu"
                    self.signals.log_update.emit(
                        f"Stage 3: Otsu | T={otsu_val:.2f} | white_ratio={white_ratio:.3f}"
                    )

                # 3A: Edges vs Binary → stage index 3
                edges = cv2.Canny(blurred, 80, 160)
                edges_bin_panel = self._side_by_side(edges, binary, "Edges", "Binary")
                self.signals.stage_update.emit(3, edges_bin_panel)

                # 3B: Histogram → stage index 4  (REVISED)
                hist_pm = self._threshold_histogram_only_panel(
                    blurred, binary,
                    method_label=method_label,
                    otsu_t=otsu_val,
                    inverted=inverted,
                    white_ratio=white_ratio
                )
                self.signals.stage_update.emit(4, hist_pm)
                self.signals.log_update.emit("Stage 3: Emitted histogram panel (Before/After with threshold marker).")

                self.signals.log_update.emit("Stage 3: Emitted (Edges/Binary) and (Histogram).")

                # ------- Stage 4: Morphology --------
                den_k = max(2, int(self.config.denoise_kernel))
                close_kernel = np.ones((den_k + 1, den_k + 1), np.uint8)
                open_kernel  = np.ones((den_k, den_k), np.uint8)

                morph_before = binary.copy()
                morph = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_kernel, iterations=1)
                morph = cv2.morphologyEx(morph,  cv2.MORPH_OPEN,  open_kernel,  iterations=1)
                self.signals.log_update.emit(f"Stage 4A: Morphology close({den_k+1}) → open({den_k})")
                self.signals.stage_update.emit(5, self._side_by_side(morph_before, morph, "Before", "After"))

                # 4A.5: Operations breakdown (visual only)
                morph_ops_panel = self._morph_operations_panel(morph_before)
                self.signals.stage_update.emit(6, morph_ops_panel)
                self.signals.log_update.emit("Stage 4A.5: Morphological sub-operations visualization")

                # 4B: Connected-component overlay (colored) → index 7
                nlab, labels = cv2.connectedComponents(morph)
                if nlab > 0:
                    norm = (255.0 * labels.astype(np.float32) / max(1, nlab - 1)).astype(np.uint8)
                    comp_color = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
                    bg = cv2.cvtColor(morph, cv2.COLOR_GRAY2BGR)
                    overlay = cv2.addWeighted(bg, 0.35, comp_color, 0.65, 0)
                else:
                    overlay = cv2.cvtColor(morph, cv2.COLOR_GRAY2BGR)
                self.signals.log_update.emit(f"Stage 4B: Components overlay | labels={nlab - 1}")
                self.signals.stage_update.emit(7, self._np_to_pixmap(overlay))

                # Stage 5: Remove small components → **index 8 (plus heatmap at 9)**
                num_labels, labels2, stats2, _ = cv2.connectedComponentsWithStats(morph, connectivity=8)
                removed = 0
                min_area = max(8, int(self.config.min_area))
                cleaned = morph.copy()
                removed_mask = np.zeros_like(morph)

                for i in range(1, num_labels):
                    if stats2[i, cv2.CC_STAT_AREA] < min_area:
                        cleaned[labels2 == i] = 0
                        removed_mask[labels2 == i] = 255
                        removed += 1

                self.signals.log_update.emit(
                    f"Stage 5: Connected components | total={num_labels-1} | removed<{min_area}px={removed}"
                )

                # 5A) Before vs After
                before_after_panel = self._side_by_side(morph, cleaned, "Before", "After")
                self.signals.stage_update.emit(8, before_after_panel)

                # 5B) Removed-area heatmap overlay
                panel_removed = self._removed_heatmap_panel(cleaned, removed_mask, morph)
                self.signals.stage_update.emit(9, panel_removed)
                self.signals.log_update.emit("Stage 5B: Visualized removed areas (heatmap overlay + cleaned)")

                # ---------- Stage 6: Skeletonization (overlay + thickness diagnostics) ----------
                skel = proc.apply_skeletonization(cleaned) if self.config.mode == VectorMode.CENTERLINE else cleaned

                # 6A) Overlay on blurred image
                overlay_s = cv2.cvtColor(blurred, cv2.COLOR_GRAY2BGR)
                overlay_s[skel > 0] = (180, 240, 180)
                IDX_SKEL_OVERLAY   = 10   # Stage 6A
                IDX_SKEL_THICKNESS = 11   # Stage 6B
                IDX_VECT           = 12   # Stage 7

                self.signals.stage_update.emit(IDX_SKEL_OVERLAY, self._np_to_pixmap(overlay_s))
                self.signals.log_update.emit(f"Stage 6A: Skeleton overlay (non-zero pixels = {int((skel>0).sum())})")

                # 6B) Thickness heatmap + histogram
                skel_panel = self._skeleton_thickness_panel(skel, cleaned)
                self.signals.stage_update.emit(IDX_SKEL_THICKNESS, skel_panel)
                self.signals.log_update.emit("Stage 6B: Skeleton thickness heatmap + histogram")

                # ---------- Stage 7 : Vectorization (7A + 7B) ----------
                t0 = time.time()
                entities = vect.extract_geometry(skel)
                dt = time.time() - t0
                vs = vect.last_stats
                self.signals.log_update.emit(
                    "Stage 7: Vectorization in %.3fs | contours=%d | before_merge=%d | after_merge=%d | final=%d (eps=%.3f mode=%s)" %
                    (dt, vs.get('num_contours',0), vs.get('entities_before_merge',0),
                    vs.get('entities_after_merge',0), vs.get('entities_final',0),
                    self.config.eps_factor, self.config.mode.name)
                )

                IDX_VECT_7A = 12
                IDX_VECT_7B = 13

                # 7A: preview + counts (single combined panel)
                panel_7a = self._vectorization_preview_counts_panel(entities, skel.shape)
                self.signals.stage_update.emit(IDX_VECT_7A, panel_7a)

                # 7B: final vectorized result preview
                panel_7b = self._vectorization_final_panel(entities, skel.shape)
                self.signals.stage_update.emit(IDX_VECT_7B, panel_7b)

                # NEW: also send to the CAD View tab
                self.signals.cad_update.emit(panel_7b)

                # Keep processed preview (unchanged)
                self.signals.preview_proc.emit(self._np_to_pixmap(skel))

                # NEW: feed the interactive CAD viewer with real vectors
                self.signals.cad_entities.emit({
                    "entities": entities,
                    "canvas_hw": skel.shape,          # (H, W)
                    "scale": self.config.scale
                })

                if self.run_raw:
                    raw_bin = proc.basic_threshold(gray)
                    raw_skel = proc.apply_skeletonization(raw_bin) if self.config.mode == VectorMode.CENTERLINE else raw_bin
                    self.signals.preview_raw.emit(self._np_to_pixmap(raw_skel))

                # Export (Downloads)
                t_save = time.time()
                output_path = pipeline.convert_file(
                    self.input_path, self.output_dir, self.output_format, self.oda_path, run_raw=self.run_raw
                )
                self.signals.log_update.emit(f"Stage 8: Export took {time.time() - t_save:.3f}s")

                self.signals.progress.emit(100, "Complete!")
                self.signals.log_update.emit(f"✅ Conversion complete! Output: {output_path}")
                self.signals.finished.emit(f"Success! Saved to {output_path}")

            except Exception as e:
                logging.error(f"Worker error: {e}", exc_info=True)
                self.signals.log_update.emit(f"❌ Error: {e}")
                self.signals.finished.emit(f"Error: {e}")

    class VectorizerGUI(QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle(f"{APP_NAME} v{VERSION}")
            self.setGeometry(100, 100, 1100, 700)

            self.threadpool = QThreadPool()
            self.input_file = None
            # --- changed: default to Downloads folder ---
            self.output_dir = get_downloads_dir()

            # --- enable drag & drop ---
            self.setAcceptDrops(True)

            self.setup_ui()
        
        def setup_ui(self):
            central = QWidget()
            self.setCentralWidget(central)
            layout = QHBoxLayout(central)

            # Left panel (controls)
            left_panel = self.create_control_panel()
            layout.addWidget(left_panel, 1)

            # Right side → Tabs
            self.tabs = QTabWidget()
            self.tabs.setTabPosition(QTabWidget.North)
            layout.addWidget(self.tabs, 2)

            # Tab 1: Normal preview
            self.preview_tab = self.create_preview_panel()
            self.tabs.addTab(self.preview_tab, "Preview")

            # Tab 2: Internal pipeline visualization
            self.internal_tab = self.create_internal_stage_tab()
            self.tabs.addTab(self.internal_tab, "Internal Stages")

            # Tab 3: CAD View (shows final vectorized preview)
            self.cad_tab = self.create_cad_view_tab()
            self.tabs.addTab(self.cad_tab, "CAD View")

            # Status bar
            self.status_bar = QStatusBar()
            self.setStatusBar(self.status_bar)
            self.status_bar.showMessage("Ready")
        
        def create_control_panel(self):
            widget = QWidget()
            layout = QVBoxLayout(widget)
            
            # Files
            io_group = QGroupBox("Input / Output")
            io_layout = QVBoxLayout()
            
            self.select_btn = QPushButton("Select Image")
            self.select_btn.clicked.connect(self.select_file)
            self.file_label = QLabel("No file selected")
            self.file_label.setWordWrap(True)
            self.open_output_btn = QPushButton("Open Output Folder")
            self.open_output_btn.clicked.connect(self.open_output)
            
            io_layout.addWidget(self.select_btn)
            io_layout.addWidget(self.file_label)
            io_layout.addWidget(self.open_output_btn)
            io_group.setLayout(io_layout)
            layout.addWidget(io_group)
            
            # Settings
            settings_group = QGroupBox("Settings")
            settings_layout = QFormLayout()
            
            self.mode_combo = QComboBox()
            self.mode_combo.addItems(["Centerline", "Outline"])
            
            self.format_combo = QComboBox()
            self.format_combo.addItems(["DXF", "DXF + DWG"])
            
            self.scale_spin = QDoubleSpinBox()
            self.scale_spin.setRange(0.01, 1000.0)
            self.scale_spin.setValue(1.0)
            self.scale_spin.setSingleStep(0.1)
            
            self.eps_spin = QDoubleSpinBox()
            self.eps_spin.setRange(0.001, 0.1)
            self.eps_spin.setValue(0.01)
            self.eps_spin.setSingleStep(0.001)
            self.eps_spin.setDecimals(3)
            
            self.invert_check = QCheckBox("Invert Threshold")
            
            settings_layout.addRow("Mode:", self.mode_combo)
            settings_layout.addRow("Output:", self.format_combo)
            settings_layout.addRow("Scale:", self.scale_spin)
            settings_layout.addRow("Simplification:", self.eps_spin)
            settings_layout.addRow(self.invert_check)

            # NEW toggles
            self.raw_check = QCheckBox("Also run RAW (skip preprocessing)")
            settings_layout.addRow(self.raw_check)

            settings_group.setLayout(settings_layout)
            layout.addWidget(settings_group)
            
            # ODA path
            oda_group = QGroupBox("ODA Converter (for DWG)")
            oda_layout = QHBoxLayout()
            self.oda_edit = QLineEdit()
            self.oda_edit.setPlaceholderText("Path to ODA converter")
            self.oda_browse = QPushButton("...")
            self.oda_browse.setFixedWidth(40)
            self.oda_browse.clicked.connect(self.browse_oda)
            oda_layout.addWidget(self.oda_edit)
            oda_layout.addWidget(self.oda_browse)
            oda_group.setLayout(oda_layout)
            layout.addWidget(oda_group)
            
            # Convert button
            self.convert_btn = QPushButton("Convert")
            self.convert_btn.setFont(QFont("Arial", 12, QFont.Bold))
            self.convert_btn.setMinimumHeight(50)
            self.convert_btn.clicked.connect(self.start_conversion)
            layout.addWidget(self.convert_btn)
            
            # Progress
            self.progress = QProgressBar()
            layout.addWidget(self.progress)
            
            layout.addStretch()
            return widget
        
        def create_preview_panel(self):

            container = QWidget()
            layout = QVBoxLayout(container)

            # Titles
            lbl_top = QLabel("Original")
            lbl_top.setAlignment(Qt.AlignCenter)
            lbl_top.setStyleSheet("color:#888; font-weight:600;")

            lbl_mid = QLabel("Processed (with preprocessing)")
            lbl_mid.setAlignment(Qt.AlignCenter)
            lbl_mid.setStyleSheet("color:#888; margin-top:8px; font-weight:600;")

            lbl_bot = QLabel("Processed (RAW / no preprocessing)")
            lbl_bot.setAlignment(Qt.AlignCenter)
            lbl_bot.setStyleSheet("color:#888; margin-top:8px; font-weight:600;")

            # Previews
            def styled_label(text):
                lbl = QLabel(text)
                lbl.setAlignment(Qt.AlignCenter)
                lbl.setStyleSheet("border:2px solid #ccc; background:#f5f5f5;")
                lbl.setMinimumSize(600, 200)
                return lbl

            self.preview_original = styled_label("Select an image to preview")
            self.preview_result_proc = styled_label("Run conversion to see result")
            self.preview_result_raw = styled_label("(Enabled when RAW is checked)")

            layout.addWidget(lbl_top)
            layout.addWidget(self.preview_original)
            layout.addWidget(lbl_mid)
            layout.addWidget(self.preview_result_proc)
            layout.addWidget(lbl_bot)
            layout.addWidget(self.preview_result_raw)
            layout.addStretch()

            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(container)
            scroll.setStyleSheet("QScrollArea { background: transparent; }")

            group = QGroupBox("Preview")
            group_layout = QVBoxLayout()
            group_layout.addWidget(scroll)
            group.setLayout(group_layout)
            return group
        
        def create_internal_stage_tab(self):
            self.stage_fullres_pixmaps = []
            self.hist_pixmap = None
            self.blur_pixmap = None
            self.blur_fft_pixmap = None

            wrapper = QWidget()
            outer_layout = QVBoxLayout(wrapper)

            header_row = QHBoxLayout()
            header_lbl = QLabel("Internal Processing Pipeline")
            header_lbl.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            header_lbl.setStyleSheet("font-weight:600; font-size:14px; color:#ccc;")
            self.save_all_btn = QPushButton("Save All Stages…")
            self.save_all_btn.clicked.connect(self.save_all_stages)
            header_row.addWidget(header_lbl, 1)
            header_row.addWidget(self.save_all_btn, 0)
            outer_layout.addLayout(header_row)

            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            frame = QWidget()
            grid = QGridLayout(frame)

            self.stage_labels = []
            # UPDATED: add 07b slot
            self.stage_names = [
                "01_load_image",
                "02a_gaussian_blur_before_after",
                "02b_gaussian_blur_fft",
                "03a_threshold_edges_binary",
                "03b_threshold_histogram",
                "04a_morphology_before_after",
                "04a5_morph_operations_breakdown",
                "04b_morphology_components",
                "05a_remove_small_components_before_after",
                "05b_removed_components_heatmap",
                "06a_skeleton_overlay",
                "06b_skeleton_thickness",
                "07a_vectorization_preview_counts",
                "07b_vectorization_final" 
            ]

            stage_titles = [
                "1️⃣ Load Image",
                "2️⃣ Gaussian Blur (Before vs After)",
                "2️⃣ Gaussian Blur (FFT Heatmaps)",
                "3️⃣ Thresholding (Edges & Binary)",
                "3️⃣ Thresholding (Histogram)",
                "4️⃣ Morphology (Close + Open)",
                "4️⃣ Morphology (Operations Breakdown)",
                "4️⃣ Morphology (Components Overlay)",
                "5️⃣ Remove Small Components (Before vs After)",
                "5️⃣ Removed Areas Heatmap",
                "6️⃣ Skeletonization Overlay",
                "6️⃣ Skeleton Thickness Heatmap + Histogram",
                "7️⃣ Vectorization — Preview + Count per type",
                "7️⃣ Vectorization — Final preview" 
            ]

            for i, (fname, title_txt) in enumerate(zip(self.stage_names, stage_titles)):
                title_row = QHBoxLayout()
                title = QLabel(title_txt)
                title.setStyleSheet("color:#aaa; font-weight:bold;")
                title_row.addWidget(title, 1)

                save_btn = QPushButton("Save Image")
                save_btn.setFixedHeight(26)
                save_btn.clicked.connect(lambda _, n=i: self.save_internal_stage(n))
                title_row.addWidget(save_btn, 0)

                if i == 1:
                    btn = QPushButton("View Blur…")
                    btn.setFixedHeight(26)
                    btn.clicked.connect(self.view_blur_before_after)
                    title_row.addWidget(btn, 0)
                elif i == 2:
                    btn = QPushButton("View FFT…")
                    btn.setFixedHeight(26)
                    btn.clicked.connect(self.view_blur_fft)
                    title_row.addWidget(btn, 0)
                elif i == 4:
                    btn = QPushButton("View Histogram…")
                    btn.setFixedHeight(26)
                    btn.clicked.connect(self.view_histogram)
                    title_row.addWidget(btn, 0)
                elif i == 7:
                    btn = QPushButton("View Components…")
                    btn.setFixedHeight(26)
                    btn.clicked.connect(self.view_morph_components)
                    title_row.addWidget(btn, 0)
                elif i == 9:
                    btn = QPushButton("View Removed…")
                    btn.setFixedHeight(26)
                    btn.clicked.connect(self.view_removed_panel)
                    title_row.addWidget(btn, 0)

                grid.addLayout(title_row, i * 2, 0, 1, 2)

                img_label = QLabel("No data yet")
                img_label.setAlignment(Qt.AlignCenter)
                img_label.setStyleSheet("border:2px solid #444; background:#202020;")
                img_label.setMinimumSize(520, 220)
                self.stage_labels.append(img_label)
                self.stage_fullres_pixmaps.append(None)
                grid.addWidget(img_label, i * 2 + 1, 0, 1, 2)

            frame.setLayout(grid)
            scroll.setWidget(frame)
            outer_layout.addWidget(scroll)

            self.debug_console = QPlainTextEdit()
            self.debug_console.setReadOnly(True)
            self.debug_console.setStyleSheet("background:#111; color:#0f0; font-family:Consolas;")
            outer_layout.addWidget(QLabel("Internal Logs"))
            outer_layout.addWidget(self.debug_console, 1)

            return wrapper

        def create_cad_view_tab(self):
            container = QWidget()
            v = QVBoxLayout(container)

            title = QLabel("Interactive CAD Viewer")
            title.setAlignment(Qt.AlignCenter)
            title.setStyleSheet("color:#444; font-weight:600;")
            v.addWidget(title)

            # True vector viewer on white
            self.cad_view = CadViewWidget()
            self.cad_view.setStyleSheet("background:white; border:1px solid #bbb;")
            v.addWidget(self.cad_view, 1)

            # Toolbar
            row = QHBoxLayout()
            row.addStretch(1)

            btn_fit = QPushButton("Fit to View")
            btn_fit.clicked.connect(self.cad_view.fit_to_view)
            row.addWidget(btn_fit)

            btn_clear = QPushButton("Clear")
            btn_clear.clicked.connect(self.cad_view.clear)
            row.addWidget(btn_clear)

            # Keep old bitmap snapshot option if you still want it
            btn_save_img = QPushButton("Save Snapshot (PNG)")
            def _save_snap():
                # Render the current scene to an image at screen-res
                img = QImage(self.cad_view.viewport().size(), QImage.Format_ARGB32_Premultiplied)
                img.fill(Qt.white)
                painter = QPainter(img)
                self.cad_view.render(painter)
                painter.end()
                pth, _ = QFileDialog.getSaveFileName(self, "Save Snapshot", "", "PNG (*.png)")
                if pth:
                    img.save(pth, "PNG")
            btn_save_img.clicked.connect(_save_snap)
            row.addWidget(btn_save_img)

            row.addStretch(1)
            v.addLayout(row)

            # (Hidden) legacy label retained for compatibility
            self.cad_label = QLabel()
            self.cad_label.hide()

            group = QGroupBox("CAD View")
            gl = QVBoxLayout(group)
            scroll = QScrollArea(); scroll.setWidgetResizable(True)
            host = QWidget(); hv = QVBoxLayout(host); hv.addWidget(container)
            host.setLayout(hv); scroll.setWidget(host)
            gl.addWidget(scroll)
            group.setLayout(gl)
            return group

        def save_internal_stage(self, index: int):
            if index >= len(self.stage_labels):
                return
            px = self.stage_fullres_pixmaps[index] or self.stage_labels[index].pixmap()
            if px is None:
                QMessageBox.warning(self, "No Image", "Stage not yet generated.")
                return
            path, _ = QFileDialog.getSaveFileName(self, "Save Stage Image", "", "PNG Images (*.png)")
            if path:
                px.save(path, "PNG")
                self.status_bar.showMessage(f"Saved stage {index+1} to {path}")
        
        def save_all_stages(self):

            out_dir = QFileDialog.getExistingDirectory(self, "Select folder to save all stages")
            
            if not out_dir: return
            out_path = pathlib.Path(out_dir)
            batch = datetime.now().strftime("%Y%m%d_%H%M%S")
            batch_dir = out_path / f"pipeline_dump_{batch}"
            batch_dir.mkdir(parents=True, exist_ok=True)
            saved_any = False
            
            for idx, lbl in enumerate(self.stage_labels):
                px = self.stage_fullres_pixmaps[idx] or lbl.pixmap()
            
                if px is None: continue
                fname = f"{self.stage_names[idx]}.png"
                px.save(str(batch_dir / fname), "PNG"); saved_any = True
            
            (batch_dir / "internal_log.txt").write_text(self.debug_console.toPlainText(), encoding="utf-8")
            msg = f"Saved {'images and ' if saved_any else ''}logs to: {batch_dir}"
            
            self.status_bar.showMessage(msg)
            QMessageBox.information(self, "Saved", msg)

        def view_histogram(self):
            if self.hist_pixmap is None:
                QMessageBox.information(self, "Histogram", "No histogram available yet."); return
            
            dlg = QDialog(self); dlg.setWindowTitle("Thresholding Histogram")
            v = QVBoxLayout(dlg)
            scroll = QScrollArea(); scroll.setWidgetResizable(True)
            holder = QWidget(); hv = QVBoxLayout(holder)
            lbl = QLabel(); lbl.setPixmap(self.hist_pixmap); hv.addWidget(lbl)
            holder.setLayout(hv); scroll.setWidget(holder); v.addWidget(scroll)
            
            btn_row = QHBoxLayout()
            save_btn = QPushButton("Save PNG…")
            
            def _save():
                path, _ = QFileDialog.getSaveFileName(self, "Save Histogram", "", "PNG Images (*.png)")
                if path: self.hist_pixmap.save(path, "PNG")
            
            save_btn.clicked.connect(_save); btn_row.addStretch(1); btn_row.addWidget(save_btn)
            v.addLayout(btn_row)
            dlg.resize(900, 520); dlg.exec()

        def view_blur_before_after(self):
            """Dialog showing ONLY the Gaussian Before/After panel, with a Save button."""
            if self.blur_pixmap is None:
                QMessageBox.information(self, "Gaussian Blur", "No blur image available yet.")
                return
            dlg = QDialog(self); dlg.setWindowTitle("Gaussian Blur — Before vs After")
            v = QVBoxLayout(dlg)
            scroll = QScrollArea(); scroll.setWidgetResizable(True)
            holder = QWidget(); hv = QVBoxLayout(holder)
            lbl = QLabel(); lbl.setPixmap(self.blur_pixmap); hv.addWidget(lbl)
            holder.setLayout(hv); scroll.setWidget(holder); v.addWidget(scroll)
            # Save (full-res)
            row = QHBoxLayout(); row.addStretch(1)
            save_btn = QPushButton("Save PNG…")
            def _save():
                p, _ = QFileDialog.getSaveFileName(self, "Save Before/After", "", "PNG Images (*.png)")
                if p: self.blur_pixmap.save(p, "PNG")
            save_btn.clicked.connect(_save); row.addWidget(save_btn); v.addLayout(row)
            dlg.resize(1100, 650); dlg.exec()

        def view_blur_fft(self):
            """Dialog showing ONLY the FFT heatmaps panel, with a Save button."""
            if self.blur_fft_pixmap is None:
                QMessageBox.information(self, "Gaussian Blur", "No FFT image available yet.")
                return
            
            dlg = QDialog(self); dlg.setWindowTitle("Gaussian Blur — FFT Heatmaps")
            v = QVBoxLayout(dlg)
            scroll = QScrollArea(); scroll.setWidgetResizable(True)
            holder = QWidget(); hv = QVBoxLayout(holder)
            lbl = QLabel(); lbl.setPixmap(self.blur_fft_pixmap); hv.addWidget(lbl)
            holder.setLayout(hv); scroll.setWidget(holder); v.addWidget(scroll)
            
            # Save (full-res)
            row = QHBoxLayout(); row.addStretch(1)
            save_btn = QPushButton("Save PNG…")
            
            def _save():
                p, _ = QFileDialog.getSaveFileName(self, "Save FFT", "", "PNG Images (*.png)")
                if p: self.blur_fft_pixmap.save(p, "PNG")
            
            save_btn.clicked.connect(_save); row.addWidget(save_btn); v.addLayout(row)
            dlg.resize(1100, 650); dlg.exec()

        # in class VectorizerGUI
        def view_morph_components(self):
            """
            Open a dialog with the Stage 4B 'components overlay' image at full resolution,
            with a Save button (PNG).
            """
            idx = 7  # correct index for "04b_morphology_components"
            px = self.stage_fullres_pixmaps[idx] if len(self.stage_fullres_pixmaps) > idx else None
            if px is None:
                QMessageBox.information(self, "Morphology Components", "No components image available yet.")
                return
            dlg = QDialog(self); dlg.setWindowTitle("Morphology — Components Overlay")
            v = QVBoxLayout(dlg)
            scroll = QScrollArea(); scroll.setWidgetResizable(True)
            holder = QWidget(); hv = QVBoxLayout(holder)
            lbl = QLabel(); lbl.setPixmap(px); hv.addWidget(lbl)
            holder.setLayout(hv); scroll.setWidget(holder); v.addWidget(scroll)
            row = QHBoxLayout(); row.addStretch(1)
            save_btn = QPushButton("Save PNG…")
            def _save():
                p, _ = QFileDialog.getSaveFileName(self, "Save Components Overlay", "", "PNG Images (*.png)")
                if p: px.save(p, "PNG")
            save_btn.clicked.connect(_save); row.addWidget(save_btn); v.addLayout(row)
            dlg.resize(1100, 650); dlg.exec()

        def view_blur_panel(self):
            if self.blur_pixmap is None and self.blur_fft_pixmap is None:
                QMessageBox.information(self, "Gaussian Blur", "No blur diagnostics yet."); return
            
            dlg = QDialog(self); dlg.setWindowTitle("Gaussian Blur — Diagnostics")
            v = QVBoxLayout(dlg)
            scroll = QScrollArea(); scroll.setWidgetResizable(True)
            holder = QWidget(); hv = QVBoxLayout(holder)
            
            if self.blur_pixmap is not None:
                lbl1 = QLabel(); lbl1.setPixmap(self.blur_pixmap); hv.addWidget(lbl1)
            if self.blur_fft_pixmap is not None:
                lbl2 = QLabel(); lbl2.setPixmap(self.blur_fft_pixmap); hv.addWidget(lbl2)
            
            holder.setLayout(hv); scroll.setWidget(holder); v.addWidget(scroll)

            btn_row = QHBoxLayout(); btn_row.addStretch(1)
            save_ba = QPushButton("Save Before/After…")
            save_fft = QPushButton("Save FFT…")
            
            def _save_ba():
                if self.blur_pixmap is None: return
                p, _ = QFileDialog.getSaveFileName(self, "Save Before/After", "", "PNG Images (*.png)")
                if p: self.blur_pixmap.save(p, "PNG")
            
            def _save_fft():
                if self.blur_fft_pixmap is None: return
                p, _ = QFileDialog.getSaveFileName(self, "Save FFT", "", "PNG Images (*.png)")
                if p: self.blur_fft_pixmap.save(p, "PNG")
            
            save_ba.clicked.connect(_save_ba); save_fft.clicked.connect(_save_fft)
            btn_row.addWidget(save_ba); btn_row.addWidget(save_fft)
            
            v.addLayout(btn_row)
            dlg.resize(1100, 650); dlg.exec()

        def view_removed_panel(self):
            """
            Show Stage 5B ('Removed Areas Heatmap' panel), full-res with Save.
            """
            idx = 9  # "05b_removed_components_heatmap"
            px = self.stage_fullres_pixmaps[idx] if len(self.stage_fullres_pixmaps) > idx else None
            if px is None:
                QMessageBox.information(self, "Removed Areas", "No removed-areas image available yet.")
                return

            dlg = QDialog(self); dlg.setWindowTitle("Removed Areas — Cleaned | Heatmap | Binary Grid")
            v = QVBoxLayout(dlg)
            scroll = QScrollArea(); scroll.setWidgetResizable(True)
            holder = QWidget(); hv = QVBoxLayout(holder)
            lbl = QLabel(); lbl.setPixmap(px); hv.addWidget(lbl)
            holder.setLayout(hv); scroll.setWidget(holder); v.addWidget(scroll)

            row = QHBoxLayout(); row.addStretch(1)
            save_btn = QPushButton("Save PNG…")
            def _save():
                p, _ = QFileDialog.getSaveFileName(self, "Save Removed Areas", "", "PNG Images (*.png)")
                if p: px.save(p, "PNG")
            save_btn.clicked.connect(_save); row.addWidget(save_btn); v.addLayout(row)
            dlg.resize(1100, 650); dlg.exec()

        def update_internal_stage(self, stage_idx, pixmap):
            if stage_idx < len(self.stage_labels):
                # save full-res for lossless export
                self.stage_fullres_pixmaps[stage_idx] = pixmap
                # show scaled in the UI
            
                scaled = pixmap.scaled(self.stage_labels[stage_idx].size(),
                                    Qt.KeepAspectRatio, Qt.SmoothTransformation)
                self.stage_labels[stage_idx].setPixmap(scaled)
            
                # caches for dialogs
                if stage_idx == 1:   # Gaussian before/after
                    self.blur_pixmap = pixmap
                if stage_idx == 2:   # Gaussian FFT
                    self.blur_fft_pixmap = pixmap
                if stage_idx == 4:   # Histogram
                    self.hist_pixmap = pixmap

        def update_cad_view(self, pixmap: QPixmap):
            # store full-res image for saving; display a scaled copy
            scaled = pixmap.scaled(
                self.cad_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            self.cad_label.setPixmap(scaled)

        def append_internal_log(self, text):
            self.debug_console.appendPlainText(text)

        def dragEnterEvent(self, event):
            if event.mimeData().hasUrls():
                for u in event.mimeData().urls():
                    s = str(u.toLocalFile()).lower()
                    if s.endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")):
                        event.acceptProposedAction()
                        return
            event.ignore()

        def dropEvent(self, event):
            for u in event.mimeData().urls():
                p = pathlib.Path(u.toLocalFile())
                s = p.suffix.lower()
                if s in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp") and p.exists():
                    self.input_file = p
                    self.file_label.setText(f"Selected: {p.name}")
                    self.update_original_preview(QPixmap(str(p)))
                    self.status_bar.showMessage(f"Dropped image: {p.name}")
                    break

        def select_file(self):
            path, _ = QFileDialog.getOpenFileName(
                self, "Select Image", "",
                "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"
            )
            if path:
                self.input_file = pathlib.Path(path)
                self.file_label.setText(f"Selected: {self.input_file.name}")
                self.update_original_preview(QPixmap(path))
                self.status_bar.showMessage(f"Loaded: {self.input_file.name}")
        
        def browse_oda(self):
            path, _ = QFileDialog.getOpenFileName(self, "Select ODA Converter")
            if path:
                self.oda_edit.setText(path)
        
        def open_output(self):
            self.output_dir = get_downloads_dir()
            self.output_dir.mkdir(exist_ok=True, parents=True)
            if sys.platform == "win32":
                import os
                os.startfile(self.output_dir)
            elif sys.platform == "darwin":
                subprocess.Popen(["open", self.output_dir])
            else:
                subprocess.Popen(["xdg-open", self.output_dir])
        
        def start_conversion(self):
            if not self.input_file:
                QMessageBox.warning(self, "No Input", "Select an image first")
                return

            use_dwg = self.format_combo.currentText() == "DXF + DWG"
            oda_path = self.oda_edit.text()
            if use_dwg and not (oda_path and pathlib.Path(oda_path).is_file()):
                QMessageBox.warning(self, "ODA Required", "Provide ODA converter path for DWG")
                return

            mode = VectorMode.CENTERLINE if self.mode_combo.currentIndex() == 0 else VectorMode.OUTLINE
            config = ProcessingConfig(
                mode=mode,
                scale=self.scale_spin.value(),
                eps_factor=self.eps_spin.value(),
                invert=self.invert_check.isChecked(),
                # diagnostics checkbox was removed from the UI; keep diagnostics off here
                save_diagnostics=False
            )
            output_format = OutputFormat.DWG if use_dwg else OutputFormat.DXF

            self.convert_btn.setEnabled(False)
            self.progress.setValue(0)
            self.output_dir = get_downloads_dir()

            worker = ConversionWorker(
                self.input_file, self.output_dir, config, output_format, oda_path,
                run_raw=self.raw_check.isChecked()
            )

            # connect signals then start
            worker.signals.progress.connect(self.update_progress)
            worker.signals.finished.connect(self.conversion_done)
            worker.signals.preview_proc.connect(self.update_preview_proc)
            worker.signals.preview_raw.connect(self.update_preview_raw)
            worker.signals.stage_update.connect(self.update_internal_stage)
            worker.signals.log_update.connect(self.append_internal_log)

            worker.signals.cad_entities.connect(self.cad_view.load_from_entities)

            # NEW: show the final CAD-style preview in the new tab
            worker.signals.cad_update.connect(self.update_cad_view)

            self.threadpool.start(worker)
        
        def update_progress(self, value, message):
            self.progress.setValue(value)
            self.status_bar.showMessage(message)
        
        # --- NEW: set original (top) preview ---
        def update_original_preview(self, pixmap):
            scaled = pixmap.scaled(
                self.preview_original.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            self.preview_original.setPixmap(scaled)

        def update_preview_proc(self, pixmap):
            scaled = pixmap.scaled(self.preview_result_proc.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.preview_result_proc.setPixmap(scaled)

        def update_preview_raw(self, pixmap):
            scaled = pixmap.scaled(self.preview_result_raw.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.preview_result_raw.setPixmap(scaled)

        def conversion_done(self, message):
            self.convert_btn.setEnabled(True)
            self.status_bar.showMessage(message)
            
            if "Error" in message:
                QMessageBox.critical(self, "Error", message)
            else:
                QMessageBox.information(self, "Complete", message)


def setup_logging(quiet=False):
    """Setup logging configuration"""
    level = logging.WARNING if quiet else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(LOG_FILE, mode='w'),
            logging.StreamHandler(sys.stdout)
        ]
    )

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description=f"{APP_NAME} v{VERSION}")
    parser.add_argument("--input", help="Input image file", required=False)
    parser.add_argument("--output", help="Output directory", default="output")
    parser.add_argument(
        "--format", "-f", choices=["dxf", "dwg"], default="dxf",
        help="Output format (dxf or dwg)"
    )
    parser.add_argument("--oda", help="Path to ODA converter (required for DWG)", default=None)
    parser.add_argument("--scale", type=float, default=1.0, help="Scale factor for output coordinates")
    parser.add_argument(
        "--mode", choices=["centerline", "outline"], default="centerline",
        help="Vectorization mode"
    )
    parser.add_argument("--eps", type=float, default=0.01, help="Simplification epsilon factor")
    parser.add_argument("--invert", action="store_true", help="Invert thresholding")
    parser.add_argument("--quiet", action="store_true", help="Reduce logging verbosity")
    parser.add_argument("--gui", action="store_true", help="Start GUI (requires PySide6)")

    parser.add_argument("--raw", action="store_true", help="Also run RAW pipeline (no preprocessing)")
    parser.add_argument("--diag", action="store_true", help="Save diagnostics (PNG/JSON)")

    args = parser.parse_args()
    setup_logging(quiet=args.quiet)

    # If no CLI args provided, default to launching the GUI when available
    if len(sys.argv) == 1:
        if PYSIDE_AVAILABLE:
            args.gui = True
        else:
            # No args and no GUI support: show help and exit
            parser.print_help()
            parser.exit(2)

    # Launch GUI if requested
    if args.gui:
        if not PYSIDE_AVAILABLE:
            logging.error("PySide6 is not available; cannot start GUI")
            parser.exit(1)
        app = QApplication(sys.argv)
        gui = VectorizerGUI()
        # If an input was provided, pre-load it into the GUI
        if args.input:
            p = pathlib.Path(args.input)
            if p.is_file():
                gui.input_file = p
                gui.file_label.setText(f"Selected: {p.name}")
                pixmap = QPixmap(str(p))
                gui.update_original_preview(pixmap)
        gui.show()
        sys.exit(app.exec())

    # CLI mode
    if not args.input:
        parser.print_help()
        parser.exit(2)

    input_path = pathlib.Path(args.input)
    if not input_path.exists():
        logging.error(f"Input not found: {input_path}")
        parser.exit(1)

    if args.format == "dwg" and not args.oda:
        logging.error("DWG output requested but no ODA converter path provided (--oda)")
        parser.exit(1)

    mode = VectorMode.CENTERLINE if args.mode == "centerline" else VectorMode.OUTLINE
    config = ProcessingConfig(
        mode=mode, scale=args.scale, eps_factor=args.eps, invert=args.invert,
        save_diagnostics=args.diag
    )

    pipeline = ConversionPipeline(config)
    outdir = pathlib.Path(args.output)

    try:
        result = pipeline.convert_file(
            input_path, outdir,
            output_format=OutputFormat.DWG if args.format == "dwg" else OutputFormat.DXF,
            oda_path=args.oda, run_raw=args.raw
        )

        if result:
            print(f"Success: saved to {result}")
            logging.info(f"Conversion succeeded: {result}")
            sys.exit(0)
        else:
            logging.error("Conversion failed or produced no output")
            sys.exit(1)
    except Exception as e:
        logging.exception(f"Unhandled error during conversion: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()