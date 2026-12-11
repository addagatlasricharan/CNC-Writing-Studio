import cv2
import numpy as np
import networkx as nx
import math
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Optional, Literal, Union, Set
from pydantic import BaseModel, Field

from app.models.schemas import PageLayoutConfig, BoundingBox, RenderedStrokes
from app.document_processor.processor import PageEnvelopeNegotiator

logger = logging.getLogger(__name__)


class VectorizationConfig(BaseModel):
    """
    Configuration options for image raster-to-vector stroke conversion.
    """
    mode: Literal["centerline", "outline"] = Field(
        default="centerline",
        description="Mode B: centerline (skeletonization) vs Mode A: outline (contour tracing)",
    )
    dpi: float = Field(default=96.0, gt=10.0, le=2400.0, description="Source image resolution in dots per inch")
    invert_polarity: Optional[bool] = Field(
        default=None,
        description="True if strokes are dark on white background, False if light on dark. None auto-detects.",
    )
    blur_kernel_size: int = Field(default=3, description="Gaussian blur kernel size for noise reduction (odd int >= 1)")
    threshold_method: Literal["otsu", "adaptive", "fixed"] = Field(default="otsu")
    fixed_threshold: int = Field(default=128, ge=0, le=255)
    min_component_area_px: int = Field(default=2, ge=0, description="Minimum pixel area to filter dust/noise")
    max_spur_length_mm: float = Field(default=0.2, ge=0.0, description="Max dead-end spur branch length in mm to prune")
    rdp_epsilon_mm: float = Field(default=0.05, ge=0.001, description="Ramer-Douglas-Peucker simplification tolerance in mm")
    thinning_algorithm: Literal["rosenfeld", "zhang_suen"] = Field(
        default="zhang_suen",
        description="Thinning algorithm for Mode B: 'rosenfeld' (diagonal-safe LUT) or 'zhang_suen' (default)",
    )
    adaptive_infill: bool = Field(
        default=False,
        description="In centerline mode, generates adaptive concentric medial infill for thick filled shapes (>6px) to achieve 99%+ envelope coverage",
    )
    max_infill_passes: int = Field(
        default=8,
        ge=1,
        le=20,
        description="Max concentric medial passes inside thick shapes",
    )
    curve_fit_mode: Literal["bezier", "rdp"] = Field(
        default="bezier",
        description="Curve approximation mode: 'bezier' (Schneider cubic fitting) or 'rdp' (poly decimation)",
    )
    bezier_epsilon_mm: float = Field(
        default=0.05,
        ge=0.001,
        description="Max fitting tolerance in mm for Schneider cubic Bezier fitting",
    )
    curve_smoothness: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        description="Outlier-ignoring consensus curve smoothing strength (0.0 = raw exact, 0.35 = balanced, 1.0 = ultra-smooth)",
    )
    snap_primitives: bool = Field(
        default=True,
        description="Snap high-confidence straight segments and circular arcs to exact mathematical primitives",
    )
    subpixel_refine: bool = Field(
        default=True,
        description="Refine integer pixel contours/centerlines toward continuous sub-pixel grayscale edges/ridges",
    )
    target_layout: Optional[PageLayoutConfig] = Field(default=None, description="Target page envelope to fit within")
    fit_mode: Literal["contain", "fit", "raw_mm"] = Field(
        default="contain",
        description="'contain' scales down only if exceeding envelope; 'fit' scales to fill usable bounds; 'raw_mm' uses DPI directly",
    )
    auto_orient: bool = Field(default=True, description="Rotate target page envelope to match image orientation if needed")
    optimize_travel: bool = Field(default=True, description="Sort disjoint strokes via Nearest-Neighbor TSP to minimize air transit")
    bed_width_mm: float = Field(default=300.0, gt=0.0, description="CNC machine bed width limit in mm")
    bed_height_mm: float = Field(default=220.0, gt=0.0, description="CNC machine bed height limit in mm")


class VectorizationResult(BaseModel):
    """
    Result of image vectorization containing physical CNC vector strokes.
    """
    strokes: List[List[Tuple[float, float]]] = Field(
        default_factory=list,
        description="Ordered list of strokes; each stroke is an ordered list of (x, y) coordinates in millimeters",
    )
    bounds: BoundingBox
    stroke_count: int
    point_count: int
    mode: str
    scale_factor: float
    width_mm: float
    height_mm: float
    source_width_px: int
    source_height_px: int


def rdp_simplify(points: List[Tuple[float, float]], epsilon: float) -> List[Tuple[float, float]]:
    """
    Ramer-Douglas-Peucker (RDP) polyline decimation algorithm.
    Decimates intermediate points while preserving sharp corners within tolerance epsilon.
    """
    if len(points) <= 2:
        return points

    start_x, start_y = points[0]
    end_x, end_y = points[-1]
    line_dx = end_x - start_x
    line_dy = end_y - start_y
    line_len = math.hypot(line_dx, line_dy)

    dmax = 0.0
    index = 0

    for i in range(1, len(points) - 1):
        px, py = points[i]
        if line_len == 0.0:
            d = math.hypot(px - start_x, py - start_y)
        else:
            d = abs(line_dx * (start_y - py) - (start_x - px) * line_dy) / line_len

        if d > dmax:
            dmax = float(d)
            index = i

    if dmax > epsilon:
        rec1 = rdp_simplify(points[: index + 1], epsilon)
        rec2 = rdp_simplify(points[index:], epsilon)
        return rec1[:-1] + rec2
    else:
        return [points[0], points[-1]]


# ----------------------------------------------------------------------------
# Rosenfeld 4-Pass Directional Lookup-Table Thinning (AutoTrace-Compatible)
# ----------------------------------------------------------------------------
def _create_rosenfeld_lut() -> np.ndarray:
    """
    Precomputes the 256-entry lookup table for Rosenfeld 8-connectivity simple points.
    Index N in 0..255 represents 8-neighborhood (N0=N, N1=NE, N2=E, N3=SE, N4=S, N5=SW, N6=W, N7=NW).
    LUT[N] is True if pixel is an 8-simple non-endpoint point (2 <= B <= 6 and T == 1).
    """
    lut = np.zeros(256, dtype=bool)
    for n in range(256):
        n_bits = [(n >> i) & 1 for i in range(8)]
        b = sum(n_bits)
        # Require 3 <= b <= 6 so 2-neighbor 45/135-deg diagonal tips are preserved cleanly.
        if 3 <= b <= 6:
            t = sum(1 for i in range(8) if n_bits[i] == 0 and n_bits[(i + 1) % 8] == 1)
            if t == 1:
                lut[n] = True
    return lut

_ROSENFELD_LUT = _create_rosenfeld_lut()


def rosenfeld_thinning(binary_image: np.ndarray) -> np.ndarray:
    """
    Four-pass directional lookup-table Rosenfeld thinning algorithm.
    binary_image: 2D uint8 array where 1 = foreground (stroke), 0 = background.
    Returns 2D uint8 array with 1-pixel-wide centerline skeleton (0 and 1).
    Guarantees 8-connectivity, endpoint preservation, and zero spurious necking.
    """
    img = binary_image.copy().astype(np.uint8)
    padded = np.pad(img, 1, mode="constant", constant_values=0)

    while True:
        deleted_any = False

        # Direction 0: North
        N0 = padded[:-2, 1:-1]
        N1 = padded[:-2, 2:]
        N2 = padded[1:-1, 2:]
        N3 = padded[2:, 2:]
        N4 = padded[2:, 1:-1]
        N5 = padded[2:, :-2]
        N6 = padded[1:-1, :-2]
        N7 = padded[:-2, :-2]
        P = padded[1:-1, 1:-1]

        idx = N0 + (N1 << 1) + (N2 << 2) + (N3 << 3) + (N4 << 4) + (N5 << 5) + (N6 << 6) + (N7 << 7)
        simple = _ROSENFELD_LUT[idx]

        del_n = (P == 1) & simple & (N0 == 0)
        if np.any(del_n):
            padded[1:-1, 1:-1][del_n] = 0
            deleted_any = True

        # Direction 1: East
        N0 = padded[:-2, 1:-1]
        N1 = padded[:-2, 2:]
        N2 = padded[1:-1, 2:]
        N3 = padded[2:, 2:]
        N4 = padded[2:, 1:-1]
        N5 = padded[2:, :-2]
        N6 = padded[1:-1, :-2]
        N7 = padded[:-2, :-2]
        P = padded[1:-1, 1:-1]

        idx = N0 + (N1 << 1) + (N2 << 2) + (N3 << 3) + (N4 << 4) + (N5 << 5) + (N6 << 6) + (N7 << 7)
        simple = _ROSENFELD_LUT[idx]

        del_e = (P == 1) & simple & (N2 == 0)
        if np.any(del_e):
            padded[1:-1, 1:-1][del_e] = 0
            deleted_any = True

        # Direction 2: South
        N0 = padded[:-2, 1:-1]
        N1 = padded[:-2, 2:]
        N2 = padded[1:-1, 2:]
        N3 = padded[2:, 2:]
        N4 = padded[2:, 1:-1]
        N5 = padded[2:, :-2]
        N6 = padded[1:-1, :-2]
        N7 = padded[:-2, :-2]
        P = padded[1:-1, 1:-1]

        idx = N0 + (N1 << 1) + (N2 << 2) + (N3 << 3) + (N4 << 4) + (N5 << 5) + (N6 << 6) + (N7 << 7)
        simple = _ROSENFELD_LUT[idx]

        del_s = (P == 1) & simple & (N4 == 0)
        if np.any(del_s):
            padded[1:-1, 1:-1][del_s] = 0
            deleted_any = True

        # Direction 3: West
        N0 = padded[:-2, 1:-1]
        N1 = padded[:-2, 2:]
        N2 = padded[1:-1, 2:]
        N3 = padded[2:, 2:]
        N4 = padded[2:, 1:-1]
        N5 = padded[2:, :-2]
        N6 = padded[1:-1, :-2]
        N7 = padded[:-2, :-2]
        P = padded[1:-1, 1:-1]

        idx = N0 + (N1 << 1) + (N2 << 2) + (N3 << 3) + (N4 << 4) + (N5 << 5) + (N6 << 6) + (N7 << 7)
        simple = _ROSENFELD_LUT[idx]

        del_w = (P == 1) & simple & (N6 == 0)
        if np.any(del_w):
            padded[1:-1, 1:-1][del_w] = 0
            deleted_any = True

        if not deleted_any:
            break

    return padded[1:-1, 1:-1]


# ----------------------------------------------------------------------------
# Schneider Cubic Bézier Curve Fitting & Adaptive Smoothing
# ----------------------------------------------------------------------------
class CubicBezier:
    """
    Represents a cubic Bezier curve defined by control points P0, P1, P2, P3.
    """
    def __init__(self, p0: Tuple[float, float], p1: Tuple[float, float], p2: Tuple[float, float], p3: Tuple[float, float]):
        self.p0 = p0
        self.p1 = p1
        self.p2 = p2
        self.p3 = p3

    def evaluate(self, u: float) -> Tuple[float, float]:
        u = max(0.0, min(1.0, u))
        om_u = 1.0 - u
        x = (om_u**3 * self.p0[0] +
             3.0 * om_u**2 * u * self.p1[0] +
             3.0 * om_u * u**2 * self.p2[0] +
             u**3 * self.p3[0])
        y = (om_u**3 * self.p0[1] +
             3.0 * om_u**2 * u * self.p1[1] +
             3.0 * om_u * u**2 * self.p2[1] +
             u**3 * self.p3[1])
        return (round(x, 4), round(y, 4))

    def evaluate_derivative(self, u: float) -> Tuple[float, float]:
        u = max(0.0, min(1.0, u))
        om_u = 1.0 - u
        d0x = 3.0 * (self.p1[0] - self.p0[0])
        d0y = 3.0 * (self.p1[1] - self.p0[1])
        d1x = 3.0 * (self.p2[0] - self.p1[0])
        d1y = 3.0 * (self.p2[1] - self.p1[1])
        d2x = 3.0 * (self.p3[0] - self.p2[0])
        d2y = 3.0 * (self.p3[1] - self.p2[1])
        return (
            om_u**2 * d0x + 2.0 * om_u * u * d1x + u**2 * d2x,
            om_u**2 * d0y + 2.0 * om_u * u * d1y + u**2 * d2y,
        )

    def evaluate_second_derivative(self, u: float) -> Tuple[float, float]:
        u = max(0.0, min(1.0, u))
        om_u = 1.0 - u
        dd0x = 6.0 * (self.p2[0] - 2.0 * self.p1[0] + self.p0[0])
        dd0y = 6.0 * (self.p2[1] - 2.0 * self.p1[1] + self.p0[1])
        dd1x = 6.0 * (self.p3[0] - 2.0 * self.p2[0] + self.p1[0])
        dd1y = 6.0 * (self.p3[1] - 2.0 * self.p2[1] + self.p1[1])
        return (
            om_u * dd0x + u * dd1x,
            om_u * dd0y + u * dd1y,
        )

    def sample_polyline(self, tolerance_mm: float = 0.02, min_samples: int = 4) -> List[Tuple[float, float]]:
        """
        Samples the Bezier curve into discrete polyline vertices within chordal error.
        """
        pts = [self.p0]
        poly_len = (math.hypot(self.p1[0] - self.p0[0], self.p1[1] - self.p0[1]) +
                    math.hypot(self.p2[0] - self.p1[0], self.p2[1] - self.p1[1]) +
                    math.hypot(self.p3[0] - self.p2[0], self.p3[1] - self.p2[1]))
        n_samples = max(min_samples, int(math.ceil(poly_len / max(0.01, tolerance_mm * 6.0))))
        for k in range(1, n_samples):
            u = k / float(n_samples)
            pts.append(self.evaluate(u))
        pts.append(self.p3)
        return pts


def _detect_corners_chord_safe(
    pts_arr: np.ndarray,
    min_edge_break_mm: float = 1.0,
) -> List[int]:
    """
    Detects sharp geometric corner indices in a physical mm polyline.
    Separates vertices bordering long straight snapped chords (>= min_edge_break_mm)
    so fixed-index windows never merge distinct corners across straight box/polygon sides.
    """
    n = len(pts_arr)
    if n <= 2:
        return [0, n - 1]

    diffs = np.diff(pts_arr, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])

    hard_breaks: Set[int] = set()
    for i in range(1, n - 1):
        lp = float(seg_lens[i - 1])
        ln = float(seg_lens[i])
        if (lp >= min_edge_break_mm or ln >= min_edge_break_mm) and lp > 1e-4 and ln > 1e-4:
            dot = float((diffs[i - 1, 0] * diffs[i, 0] + diffs[i - 1, 1] * diffs[i, 1]) / (lp * ln))
            if dot < 0.85:
                hard_breaks.add(i)

    k_win = 3
    win_breaks: List[int] = []
    if n > 2 * k_win:
        candidates: List[Tuple[int, float]] = []
        for i in range(k_win, n - k_win):
            if float(np.max(seg_lens[i - k_win : i + k_win])) >= min_edge_break_mm:
                continue
            v1 = pts_arr[i] - pts_arr[i - k_win]
            v2 = pts_arr[i + k_win] - pts_arr[i]
            l1 = math.hypot(v1[0], v1[1])
            l2 = math.hypot(v2[0], v2[1])
            if l1 > 0.001 and l2 > 0.001:
                dot = (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)
                if dot < 0.5:
                    candidates.append((i, dot))

        if candidates:
            cur_group = [candidates[0]]
            for c in candidates[1:]:
                dist_prev = math.hypot(
                    pts_arr[c[0], 0] - pts_arr[cur_group[-1][0], 0],
                    pts_arr[c[0], 1] - pts_arr[cur_group[-1][0], 1],
                )
                if c[0] - cur_group[-1][0] <= k_win and dist_prev < min_edge_break_mm:
                    cur_group.append(c)
                else:
                    win_breaks.append(min(cur_group, key=lambda x: x[1])[0])
                    cur_group = [c]
            win_breaks.append(min(cur_group, key=lambda x: x[1])[0])
    elif n > 2:
        for i in range(1, n - 1):
            l1 = float(seg_lens[i - 1])
            l2 = float(seg_lens[i])
            if l1 > 0.001 and l2 > 0.001:
                dot = float((diffs[i - 1, 0] * diffs[i, 0] + diffs[i - 1, 1] * diffs[i, 1]) / (l1 * l2))
                if dot < 0.3:
                    win_breaks.append(i)

    return sorted(set([0] + list(hard_breaks) + win_breaks + [n - 1]))


def fit_schneider_bezier(
    points: List[Tuple[float, float]],
    epsilon_mm: float = 0.05,
) -> List[CubicBezier]:
    """
    Fits one or more cubic Bezier curves to a polyline using Schneider's algorithm.
    Preserves sharp corners and straight chords without overshoot, bounding max error <= epsilon_mm.
    """
    if len(points) <= 1:
        return []
    if len(points) == 2:
        p0, p1 = points[0], points[1]
        c1 = (p0[0] + (p1[0] - p0[0]) / 3.0, p0[1] + (p1[1] - p0[1]) / 3.0)
        c2 = (p1[0] - (p1[0] - p0[0]) / 3.0, p1[1] - (p1[1] - p0[1]) / 3.0)
        return [CubicBezier(p0, c1, c2, p1)]

    pts_arr = np.asarray(points, dtype=np.float64)
    corner_indices = _detect_corners_chord_safe(pts_arr, min_edge_break_mm=1.0)

    all_curves: List[CubicBezier] = []
    for k in range(len(corner_indices) - 1):
        seg_pts = pts_arr[corner_indices[k] : corner_indices[k + 1] + 1]
        if len(seg_pts) >= 2:
            all_curves.extend(_fit_cubic_bezier_recursive_np(seg_pts, epsilon_mm))

    return all_curves


def _norm_vec_np(v: np.ndarray) -> np.ndarray:
    l = math.hypot(float(v[0]), float(v[1]))
    return (v / l) if l > 1e-9 else np.array([1.0, 0.0], dtype=np.float64)


def _fit_single_bezier_np(
    pts: np.ndarray,
    t1: np.ndarray,
    t2: np.ndarray,
    u: np.ndarray,
    total_len: float,
) -> CubicBezier:
    p0 = pts[0]
    p3 = pts[-1]
    om_u = 1.0 - u
    b0 = om_u ** 3 + 3.0 * (om_u ** 2) * u
    b3 = u ** 3 + 3.0 * om_u * (u ** 2)
    q = pts - (b0[:, None] * p0[None, :] + b3[:, None] * p3[None, :])

    w1 = 3.0 * (om_u ** 2) * u
    w2 = -3.0 * om_u * (u ** 2)
    a1 = w1[:, None] * t1[None, :]
    a2 = w2[:, None] * t2[None, :]

    c11 = float(np.sum(a1 * a1))
    c12 = float(np.sum(a1 * a2))
    c22 = float(np.sum(a2 * a2))
    x1 = float(np.sum(a1 * q))
    x2 = float(np.sum(a2 * q))

    det = c11 * c22 - c12 * c12
    if abs(det) > 1e-9:
        alpha1 = (x1 * c22 - x2 * c12) / det
        alpha2 = (c11 * x2 - c12 * x1) / det
    else:
        alpha1 = total_len / 3.0
        alpha2 = total_len / 3.0

    max_alpha = max(total_len * 1.5, 0.01)
    if alpha1 <= 0.0 or alpha2 <= 0.0 or alpha1 > max_alpha or alpha2 > max_alpha:
        alpha1 = total_len / 3.0
        alpha2 = total_len / 3.0

    p1 = (float(p0[0] + alpha1 * t1[0]), float(p0[1] + alpha1 * t1[1]))
    p2 = (float(p3[0] - alpha2 * t2[0]), float(p3[1] - alpha2 * t2[1]))
    return CubicBezier((float(p0[0]), float(p0[1])), p1, p2, (float(p3[0]), float(p3[1])))


def _eval_and_reparam_np(bez: CubicBezier, pts: np.ndarray, u: np.ndarray) -> Tuple[float, int, np.ndarray]:
    p0 = np.array(bez.p0, dtype=np.float64)
    p1 = np.array(bez.p1, dtype=np.float64)
    p2 = np.array(bez.p2, dtype=np.float64)
    p3 = np.array(bez.p3, dtype=np.float64)
    om_u = 1.0 - u
    c = (
        (om_u ** 3)[:, None] * p0
        + (3.0 * (om_u ** 2) * u)[:, None] * p1
        + (3.0 * om_u * (u ** 2))[:, None] * p2
        + (u ** 3)[:, None] * p3
    )
    diff = c - pts
    dists = np.hypot(diff[:, 0], diff[:, 1])
    max_idx = int(np.argmax(dists))
    max_dist = float(dists[max_idx])

    d0 = 3.0 * (p1 - p0)
    d1 = 3.0 * (p2 - p1)
    d2 = 3.0 * (p3 - p2)
    q1 = (om_u ** 2)[:, None] * d0 + (2.0 * om_u * u)[:, None] * d1 + (u ** 2)[:, None] * d2
    dd0 = 6.0 * (p2 - 2.0 * p1 + p0)
    dd1 = 6.0 * (p3 - 2.0 * p2 + p1)
    q2 = om_u[:, None] * dd0 + u[:, None] * dd1

    num = np.sum(diff * q1, axis=1)
    den = np.sum(q1 * q1, axis=1) + np.sum(diff * q2, axis=1)
    safe = np.abs(den) >= 1e-12
    new_u = u.copy()
    new_u[safe] = np.clip(u[safe] - num[safe] / den[safe], 0.0, 1.0)
    new_u[0] = 0.0
    new_u[-1] = 1.0
    return max_dist, max_idx, new_u


def _fit_cubic_bezier_recursive_np(
    pts: np.ndarray,
    epsilon_mm: float,
    t1: Optional[np.ndarray] = None,
    t2: Optional[np.ndarray] = None,
) -> List[CubicBezier]:
    n = len(pts)
    if n <= 2:
        p0, p3 = pts[0], pts[-1]
        c1 = p0 + (p3 - p0) / 3.0
        c2 = p3 - (p3 - p0) / 3.0
        return [CubicBezier(
            (float(p0[0]), float(p0[1])),
            (float(c1[0]), float(c1[1])),
            (float(c2[0]), float(c2[1])),
            (float(p3[0]), float(p3[1])),
        )]

    if t1 is None:
        t1 = _norm_vec_np(-3.0 * pts[0] + 4.0 * pts[1] - pts[2] if n >= 3 else pts[1] - pts[0])
    if t2 is None:
        t2 = _norm_vec_np(3.0 * pts[-1] - 4.0 * pts[-2] + pts[-3] if n >= 3 else pts[-1] - pts[-2])

    diffs = np.diff(pts, axis=0)
    ds = np.hypot(diffs[:, 0], diffs[:, 1])
    dists = np.concatenate([[0.0], np.cumsum(ds)])
    total_len = float(dists[-1])
    if total_len <= 1e-5:
        return [CubicBezier(
            (float(pts[0, 0]), float(pts[0, 1])),
            (float(pts[0, 0]), float(pts[0, 1])),
            (float(pts[-1, 0]), float(pts[-1, 1])),
            (float(pts[-1, 0]), float(pts[-1, 1])),
        )]

    u = dists / total_len
    candidate = _fit_single_bezier_np(pts, t1, t2, u, total_len)
    for _ in range(3):
        max_dist, split_idx, new_u = _eval_and_reparam_np(candidate, pts, u)
        if max_dist <= epsilon_mm:
            return [candidate]
        u = new_u
        candidate = _fit_single_bezier_np(pts, t1, t2, u, total_len)

    max_dist, split_idx, _ = _eval_and_reparam_np(candidate, pts, u)
    if max_dist <= epsilon_mm:
        return [candidate]

    split_idx = max(1, min(split_idx, n - 2))
    t_split = _norm_vec_np(pts[split_idx + 1] - pts[split_idx - 1])
    return (
        _fit_cubic_bezier_recursive_np(pts[: split_idx + 1], epsilon_mm, t1, t_split)
        + _fit_cubic_bezier_recursive_np(pts[split_idx:], epsilon_mm, t_split, t2)
    )


def zhang_suen_thinning(binary_image: np.ndarray) -> np.ndarray:
    """
    Vectorized Zhang-Suen morphological thinning algorithm.
    binary_image: 2D uint8 array where 1 = foreground (stroke), 0 = background.
    Returns 2D uint8 array with 1-pixel-wide centerline skeleton (0 and 1).
    Uses active-coordinate sparse indexing on large frames (>250k px) for speed.
    """
    img = binary_image.copy().astype(np.uint8)
    h, w = img.shape[:2]
    padded = np.pad(img, 1, mode="constant", constant_values=0)

    if h * w > 250000:
        ys, xs = np.nonzero(padded[1:-1, 1:-1])
        if len(ys) == 0:
            return img
        ys = ys + 1
        xs = xs + 1
        while True:
            P1 = padded[ys, xs]
            P2 = padded[ys - 1, xs]; P3 = padded[ys - 1, xs + 1]; P4 = padded[ys, xs + 1]
            P5 = padded[ys + 1, xs + 1]; P6 = padded[ys + 1, xs]; P7 = padded[ys + 1, xs - 1]
            P8 = padded[ys, xs - 1]; P9 = padded[ys - 1, xs - 1]
            B = P2 + P3 + P4 + P5 + P6 + P7 + P8 + P9
            A = (
                ((P2 == 0) & (P3 == 1)).astype(np.uint8)
                + ((P3 == 0) & (P4 == 1)).astype(np.uint8)
                + ((P4 == 0) & (P5 == 1)).astype(np.uint8)
                + ((P5 == 0) & (P6 == 1)).astype(np.uint8)
                + ((P6 == 0) & (P7 == 1)).astype(np.uint8)
                + ((P7 == 0) & (P8 == 1)).astype(np.uint8)
                + ((P8 == 0) & (P9 == 1)).astype(np.uint8)
                + ((P9 == 0) & (P2 == 1)).astype(np.uint8)
            )
            del1 = (P1 == 1) & (B >= 2) & (B <= 6) & (A == 1) & ((P2 * P4 * P6) == 0) & ((P4 * P6 * P8) == 0)
            any1 = bool(np.any(del1))
            if any1:
                padded[ys[del1], xs[del1]] = 0
                keep = ~del1
                ys, xs = ys[keep], xs[keep]
            if len(ys) == 0:
                break

            P1 = padded[ys, xs]
            P2 = padded[ys - 1, xs]; P3 = padded[ys - 1, xs + 1]; P4 = padded[ys, xs + 1]
            P5 = padded[ys + 1, xs + 1]; P6 = padded[ys + 1, xs]; P7 = padded[ys + 1, xs - 1]
            P8 = padded[ys, xs - 1]; P9 = padded[ys - 1, xs - 1]
            B = P2 + P3 + P4 + P5 + P6 + P7 + P8 + P9
            A = (
                ((P2 == 0) & (P3 == 1)).astype(np.uint8)
                + ((P3 == 0) & (P4 == 1)).astype(np.uint8)
                + ((P4 == 0) & (P5 == 1)).astype(np.uint8)
                + ((P5 == 0) & (P6 == 1)).astype(np.uint8)
                + ((P6 == 0) & (P7 == 1)).astype(np.uint8)
                + ((P7 == 0) & (P8 == 1)).astype(np.uint8)
                + ((P8 == 0) & (P9 == 1)).astype(np.uint8)
                + ((P9 == 0) & (P2 == 1)).astype(np.uint8)
            )
            del2 = (P1 == 1) & (B >= 2) & (B <= 6) & (A == 1) & ((P2 * P4 * P8) == 0) & ((P2 * P6 * P8) == 0)
            any2 = bool(np.any(del2))
            if any2:
                padded[ys[del2], xs[del2]] = 0
                keep = ~del2
                ys, xs = ys[keep], xs[keep]
            if not any1 and not any2:
                break
        return padded[1:-1, 1:-1]

    while True:
        # Sub-iteration 1
        P2 = padded[:-2, 1:-1]
        P3 = padded[:-2, 2:]
        P4 = padded[1:-1, 2:]
        P5 = padded[2:, 2:]
        P6 = padded[2:, 1:-1]
        P7 = padded[2:, :-2]
        P8 = padded[1:-1, :-2]
        P9 = padded[:-2, :-2]
        P1 = padded[1:-1, 1:-1]

        B = P2 + P3 + P4 + P5 + P6 + P7 + P8 + P9
        c1 = (B >= 2) & (B <= 6)

        A = (
            ((P2 == 0) & (P3 == 1)).astype(np.uint8)
            + ((P3 == 0) & (P4 == 1)).astype(np.uint8)
            + ((P4 == 0) & (P5 == 1)).astype(np.uint8)
            + ((P5 == 0) & (P6 == 1)).astype(np.uint8)
            + ((P6 == 0) & (P7 == 1)).astype(np.uint8)
            + ((P7 == 0) & (P8 == 1)).astype(np.uint8)
            + ((P8 == 0) & (P9 == 1)).astype(np.uint8)
            + ((P9 == 0) & (P2 == 1)).astype(np.uint8)
        )
        c2 = A == 1

        c3 = (P2 * P4 * P6) == 0
        c4 = (P4 * P6 * P8) == 0

        del1 = (P1 == 1) & c1 & c2 & c3 & c4
        padded[1:-1, 1:-1][del1] = 0

        # Sub-iteration 2
        P2 = padded[:-2, 1:-1]
        P3 = padded[:-2, 2:]
        P4 = padded[1:-1, 2:]
        P5 = padded[2:, 2:]
        P6 = padded[2:, 1:-1]
        P7 = padded[2:, :-2]
        P8 = padded[1:-1, :-2]
        P9 = padded[:-2, :-2]
        P1 = padded[1:-1, 1:-1]

        B = P2 + P3 + P4 + P5 + P6 + P7 + P8 + P9
        c1 = (B >= 2) & (B <= 6)

        A = (
            ((P2 == 0) & (P3 == 1)).astype(np.uint8)
            + ((P3 == 0) & (P4 == 1)).astype(np.uint8)
            + ((P4 == 0) & (P5 == 1)).astype(np.uint8)
            + ((P5 == 0) & (P6 == 1)).astype(np.uint8)
            + ((P6 == 0) & (P7 == 1)).astype(np.uint8)
            + ((P7 == 0) & (P8 == 1)).astype(np.uint8)
            + ((P8 == 0) & (P9 == 1)).astype(np.uint8)
            + ((P9 == 0) & (P2 == 1)).astype(np.uint8)
        )
        c2 = A == 1

        c3_2 = (P2 * P4 * P8) == 0
        c4_2 = (P2 * P6 * P8) == 0

        del2 = (P1 == 1) & c1 & c2 & c3_2 & c4_2
        padded[1:-1, 1:-1][del2] = 0

        if not np.any(del1) and not np.any(del2):
            break

    return padded[1:-1, 1:-1]


def build_clean_skeleton_graph(skeleton: np.ndarray) -> nx.Graph:
    """
    Constructs an undirected NetworkX graph from a binary 1-pixel skeleton image.
    Prioritizes 4-connected orthogonal edges and only adds diagonal edges when neither
    orthogonal intermediate pixel exists, preventing spurious 3-cycle cliques at junctions.
    """
    G = nx.Graph()
    pts = np.argwhere(skeleton > 0)
    pt_set = set((int(pt[0]), int(pt[1])) for pt in pts)

    for y, x in pt_set:
        G.add_node((y, x))
        # 1. Orthogonal neighbors (4-connectivity)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx_ = y + dy, x + dx
            if (ny, nx_) in pt_set and not G.has_edge((y, x), (ny, nx_)):
                G.add_edge((y, x), (ny, nx_), weight=1.0)

        # 2. Diagonal neighbors: only connect if NEITHER orthogonal neighbor exists
        for dy, dx in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            ny, nx_ = y + dy, x + dx
            if (ny, nx_) in pt_set and not G.has_edge((y, x), (ny, nx_)):
                if (y, nx_) not in pt_set and (ny, x) not in pt_set:
                    G.add_edge((y, x), (ny, nx_), weight=1.4142)

    return G


def prune_spurs(G: nx.Graph, max_spur_length_px: float, ss_factor: float = 1.0) -> nx.Graph:
    """
    Prunes dead-end spur branches of length <= max_spur_length_px that terminate at a junction (degree >= 3).
    Protects small connected components (e.g. punctuation, glyphs, short strokes) from spur erosion.
    """
    if max_spur_length_px <= 0.0:
        return G

    H = G.copy()
    max_len_prot = 25.0 * ss_factor
    max_diag_prot = 25.0 * ss_factor

    # Identify small components to protect from spur removal
    protected_nodes: Set[Tuple[int, int]] = set()
    for comp in nx.connected_components(H):
        if len(comp) <= max_len_prot:
            protected_nodes.update(comp)
        else:
            ys = [n[0] for n in comp]
            xs = [n[1] for n in comp]
            diag = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
            if diag <= max_diag_prot:
                protected_nodes.update(comp)

    changed = True

    while changed:
        changed = False
        endpoints = [n for n in H.nodes if H.degree(n) == 1 and n not in protected_nodes]

        for ep in endpoints:
            if not H.has_node(ep) or H.degree(ep) != 1:
                continue

            path = [ep]
            cur = ep
            length = 0.0

            while True:
                neighbors = list(H.neighbors(cur))
                if len(path) > 1:
                    prev = path[-2]
                    neighbors = [nbr for nbr in neighbors if nbr != prev]

                if not neighbors:
                    break

                nxt = neighbors[0]
                length += H[cur][nxt].get("weight", 1.0)
                path.append(nxt)
                cur = nxt

                if H.degree(cur) != 2:
                    break

            if H.has_node(cur) and H.degree(cur) >= 3 and length <= max_spur_length_px:
                for node_to_remove in path[:-1]:
                    if H.has_node(node_to_remove) and node_to_remove not in protected_nodes:
                        H.remove_node(node_to_remove)
                changed = True

    return H


def decompose_skeleton_graph(G: nx.Graph, ss_factor: float = 1.0) -> List[List[Tuple[float, float]]]:
    """
    Decomposes skeleton graph into ordered stroke paths:
    - Path segments between junctions and endpoints
    - Closed loops (cycles without junctions/endpoints)
    - Returns list of polylines [(x, y), ...] in pixel coordinates.
    """
    strokes: List[List[Tuple[float, float]]] = []
    visited_edges: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()

    def mark_edge(u, v):
        visited_edges.add((u, v))
        visited_edges.add((v, u))

    def is_edge_visited(u, v):
        return (u, v) in visited_edges

    for comp_nodes in nx.connected_components(G):
        if len(comp_nodes) == 1:
            # Single isolated pixel / dot component (e.g. centroid of circle or dot of 'i'/'j'/period)
            n = next(iter(comp_nodes))
            dot_dx = max(0.1, 0.12 * ss_factor)
            strokes.append([(float(n[1]), float(n[0])), (float(n[1] + dot_dx), float(n[0]))])
            continue

        subG = G.subgraph(comp_nodes).copy()
        special_nodes = [n for n in subG.nodes if subG.degree(n) != 2]

        if not special_nodes:
            # Pure cycle (closed loop with all degree-2 nodes)
            start_node = next(iter(subG.nodes))
            path = [start_node]
            cur = start_node
            prev = None

            while True:
                neighbors = [nbr for nbr in subG.neighbors(cur) if nbr != prev]
                if not neighbors:
                    break
                nxt = neighbors[0]
                mark_edge(cur, nxt)
                path.append(nxt)
                prev = cur
                cur = nxt
                if cur == start_node:
                    break

            # Convert (y, x) to (x, y)
            stroke = [(float(x), float(y)) for (y, x) in path]
            if len(stroke) >= 2:
                if stroke[0] != stroke[-1]:
                    stroke.append(stroke[0])
                strokes.append(stroke)
            continue

        for u in special_nodes:
            for v in subG.neighbors(u):
                if is_edge_visited(u, v):
                    continue

                path = [u, v]
                mark_edge(u, v)
                cur = v
                prev = u

                while subG.degree(cur) == 2:
                    neighbors = [nbr for nbr in subG.neighbors(cur) if nbr != prev]
                    if not neighbors:
                        break
                    nxt = neighbors[0]
                    if is_edge_visited(cur, nxt):
                        break
                    mark_edge(cur, nxt)
                    path.append(nxt)
                    prev = cur
                    cur = nxt

                stroke = [(float(x), float(y)) for (y, x) in path]
                if len(stroke) >= 2:
                    strokes.append(stroke)

        # Check for any remaining unvisited edges in this component
        remaining_edges = [(u, v) for u, v in subG.edges() if not is_edge_visited(u, v)]
        if remaining_edges:
            subH = nx.Graph()
            for u, v in remaining_edges:
                subH.add_edge(u, v)
            for sub_comp in nx.connected_components(subH):
                loopG = subH.subgraph(sub_comp)
                for cycle in nx.cycle_basis(loopG):
                    if len(cycle) >= 3:
                        c_stroke = [(float(x), float(y)) for (y, x) in cycle]
                        c_stroke.append(c_stroke[0])
                        strokes.append(c_stroke)

    return strokes


def _thin_by_components(
    binary: np.ndarray, algo: str = "zhang_suen"
) -> Tuple[np.ndarray, int, np.ndarray, np.ndarray]:
    """
    Thins each 8-connected component inside its tight bounding box (exact mathematical
    equivalence to full-image thinning, avoiding wasted passes over empty background).
    """
    h, w = binary.shape[:2]
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    skel = np.zeros_like(binary)
    thin_fn = rosenfeld_thinning if algo == "rosenfeld" else zhang_suen_thinning
    for lbl in range(1, num_labels):
        x, y, cw, ch, area = stats[lbl]
        if area <= 0:
            continue
        x0, y0 = max(0, x - 1), max(0, y - 1)
        x1, y1 = min(w, x + cw + 1), min(h, y + ch + 1)
        sub_mask = (labels[y0:y1, x0:x1] == lbl).astype(np.uint8)
        skel[y0:y1, x0:x1] |= thin_fn(sub_mask)
    return skel, num_labels, labels, stats


def _trace_asymptotic_dir(
    G: nx.Graph,
    start_node: Tuple[int, int],
    first_step: Tuple[int, int],
    ss_factor: float = 1.0,
) -> Tuple[float, float]:
    """Traces outward along a skeleton branch skipping the inner junction neck to estimate true ray direction."""
    pts = [start_node, first_step]
    cur, prev = first_step, start_node
    steps = max(7, int(round(5.0 * ss_factor)))
    for _ in range(steps - 1):
        if G.degree(cur) != 2:
            break
        nbrs = [n for n in G.neighbors(cur) if n != prev]
        if not nbrs:
            break
        prev, cur = cur, nbrs[0]
        pts.append(cur)
    skip = min(len(pts) // 3, int(round(1.5 * ss_factor)))
    p_a, p_b = pts[skip], pts[-1]
    dy = float(p_b[0] - p_a[0])
    dx = float(p_b[1] - p_a[1])
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        dy = float(pts[-1][0] - pts[0][0])
        dx = float(pts[-1][1] - pts[0][1])
        norm = math.hypot(dx, dy)
    return (dx / norm, dy / norm) if norm > 1e-6 else (0.0, 0.0)


def _unpinch_and_decompose_skeleton_graph(
    G: nx.Graph,
    dt_map: np.ndarray,
    ss_factor: float = 1.0,
) -> List[List[Tuple[float, float]]]:
    """
    Merges pinched 4-way crossings (X, x, +) that skeleton thinning split into two nearby
    degree-3 T-junctions separated by a short bridge, while strictly protecting K/T junctions
    whose external arms are already collinear on the same stem.
    """
    merged_bridges = []
    used_nodes: Set[Tuple[int, int]] = set()

    for u in [n for n in G.nodes if G.degree(n) == 3]:
        if u in used_nodes:
            continue
        for nb in list(G.neighbors(u)):
            path = [u, nb]
            cur, prev = nb, u
            plen = G[u][nb].get("weight", 1.0)
            max_bridge = max(4.0 * ss_factor, 2.8 * float(dt_map[u[0], u[1]]) + 2.0 * ss_factor)
            while G.degree(cur) == 2 and plen <= max_bridge:
                nbrs = [x for x in G.neighbors(cur) if x != prev]
                if not nbrs:
                    break
                nxt = nbrs[0]
                plen += G[cur][nxt].get("weight", 1.0)
                path.append(nxt)
                prev, cur = cur, nxt
            v = cur
            if v == u or v in used_nodes or G.degree(v) != 3 or plen > max_bridge:
                continue
            ext_u = [x for x in G.neighbors(u) if x != path[1]]
            ext_v = [x for x in G.neighbors(v) if x != path[-2]]
            if len(ext_u) != 2 or len(ext_v) != 2:
                continue

            du = [_trace_asymptotic_dir(G, u, e, ss_factor) for e in ext_u]
            dv = [_trace_asymptotic_dir(G, v, e, ss_factor) for e in ext_v]
            if any(d == (0.0, 0.0) for d in du + dv):
                continue

            # Reject K/T stems where external arms on the SAME node point ~180 deg opposite
            same_u_dot = du[0][0] * du[1][0] + du[0][1] * du[1][1]
            same_v_dot = dv[0][0] * dv[1][0] + dv[0][1] * dv[1][1]
            if same_u_dot < -0.35 or same_v_dot < -0.35:
                continue

            pair1 = (-(du[0][0] * dv[0][0] + du[0][1] * dv[0][1]), -(du[1][0] * dv[1][0] + du[1][1] * dv[1][1]))
            pair2 = (-(du[0][0] * dv[1][0] + du[0][1] * dv[1][1]), -(du[1][0] * dv[0][0] + du[1][1] * dv[0][1]))
            s1, s2 = min(pair1), min(pair2)
            cross_u = abs(du[0][0] * du[1][1] - du[0][1] * du[1][0])
            if max(s1, s2) > 0.72 and cross_u > 0.20:
                pairing = (0, 0, 1, 1) if s1 >= s2 else (0, 1, 1, 0)
                cy, cx = 0.5 * (u[0] + v[0]), 0.5 * (u[1] + v[1])
                merged_bridges.append((path, ext_u, ext_v, pairing, (cy, cx)))
                used_nodes.update(path)
                break

    if not merged_bridges:
        return decompose_skeleton_graph(G, ss_factor=ss_factor)

    visited_edges: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
    skip_nodes: Set[Tuple[int, int]] = set()
    jump_at: Dict[Tuple[Tuple[int, int], Tuple[int, int]], Tuple[Tuple[float, float], Tuple[int, int], Tuple[int, int]]] = {}

    for path, ext_u, ext_v, (u0, v0, u1, v1), (cy, cx) in merged_bridges:
        u, v = path[0], path[-1]
        cxy = (float(cx), float(cy))
        skip_nodes.update(path)
        eu0, eu1 = ext_u[u0], ext_u[u1]
        ev0, ev1 = ext_v[v0], ext_v[v1]
        jump_at[(eu0, u)] = (cxy, v, ev0)
        jump_at[(ev0, v)] = (cxy, u, eu0)
        jump_at[(eu1, u)] = (cxy, v, ev1)
        jump_at[(ev1, v)] = (cxy, u, eu1)
        for i in range(len(path) - 1):
            a, b = path[i], path[i + 1]
            visited_edges.add((a, b))
            visited_edges.add((b, a))

    strokes: List[List[Tuple[float, float]]] = []

    def walk_from(start_prev: Tuple[int, int], start_cur: Tuple[int, int]) -> Optional[List[Tuple[float, float]]]:
        if (start_prev, start_cur) in visited_edges:
            return None
        visited_edges.add((start_prev, start_cur))
        visited_edges.add((start_cur, start_prev))
        pts_xy: List[Tuple[float, float]] = [(float(start_prev[1]), float(start_prev[0]))]
        prev, cur = start_prev, start_cur
        while True:
            if (prev, cur) in jump_at:
                cxy, pj, pn = jump_at[(prev, cur)]
                pts_xy.append(cxy)
                if (pj, pn) in visited_edges:
                    break
                visited_edges.add((pj, pn))
                visited_edges.add((pn, pj))
                prev, cur = pj, pn
                continue
            pts_xy.append((float(cur[1]), float(cur[0])))
            if cur in skip_nodes or G.degree(cur) != 2:
                break
            nbrs = [n for n in G.neighbors(cur) if n != prev]
            if not nbrs:
                break
            nxt = nbrs[0]
            if (cur, nxt) in visited_edges and (cur, nxt) not in jump_at:
                break
            visited_edges.add((cur, nxt))
            visited_edges.add((nxt, cur))
            prev, cur = cur, nxt
        return pts_xy

    for u in [n for n in G.nodes if n not in skip_nodes and G.degree(n) != 2]:
        for nb in G.neighbors(u):
            st = walk_from(u, nb)
            if st and len(st) >= 2:
                strokes.append(st)

    for path, ext_u, ext_v, _, _ in merged_bridges:
        u, v = path[0], path[-1]
        for nb in ext_u:
            st = walk_from(u, nb)
            if st and len(st) >= 2:
                strokes.append(st)
        for nb in ext_v:
            st = walk_from(v, nb)
            if st and len(st) >= 2:
                strokes.append(st)

    for comp in nx.connected_components(G):
        if len(comp) == 1:
            n = next(iter(comp))
            dot_dx = max(0.1, 0.12 * ss_factor)
            strokes.append([(float(n[1]), float(n[0])), (float(n[1] + dot_dx), float(n[0]))])
            continue
        subG = G.subgraph(comp)
        for u, v in subG.edges():
            if (u, v) not in visited_edges:
                path = [u, v]
                visited_edges.add((u, v))
                visited_edges.add((v, u))
                cur, prev = v, u
                while True:
                    nbrs = [nbr for nbr in subG.neighbors(cur) if nbr != prev]
                    if not nbrs:
                        break
                    nxt = nbrs[0]
                    if (cur, nxt) in visited_edges:
                        if nxt == u:
                            path.append(u)
                        break
                    visited_edges.add((cur, nxt))
                    visited_edges.add((nxt, cur))
                    path.append(nxt)
                    prev, cur = cur, nxt
                    if cur == u:
                        break
                st = [(float(p[1]), float(p[0])) for p in path]
                if st[0] != st[-1]:
                    st.append(st[0])
                if len(st) >= 2:
                    strokes.append(st)

    return strokes


def _extract_bullets_and_arrowheads(
    binary: np.ndarray,
    skel: np.ndarray,
    dt_map: np.ndarray,
    num_labels: int,
    labels: np.ndarray,
    stats: np.ndarray,
    ss_factor: float = 1.0,
) -> Tuple[np.ndarray, List[List[Tuple[float, float]]]]:
    """
    In centerline mode, preserves compact circular typographic bullets (5.8..18 px at 1x)
    and terminal arrowhead flares on thin shafts (diag >= 40 px, single shaft entry) without
    affecting punctuation dots or large filled geometric shapes.
    """
    cleaned_skel = skel.copy()
    extra_strokes: List[List[Tuple[float, float]]] = []
    h, w = binary.shape[:2]

    for lbl in range(1, num_labels):
        x, y, cw, ch, area = stats[lbl]
        cw_1x, ch_1x = cw / ss_factor, ch / ss_factor

        # 1. Typographic bullets (5.8..18.0 px 1x) that collapsed under thinning
        if 5.8 <= cw_1x <= 18.0 and 5.8 <= ch_1x <= 18.0 and 0.65 <= (cw_1x / max(1e-3, ch_1x)) <= 1.55:
            fill_ratio = area / float(cw * ch)
            if fill_ratio >= 0.58:
                sub_sk = cleaned_skel[y : y + ch, x : x + cw]
                ys_sk, xs_sk = np.where(sub_sk > 0)
                sk_diag_1x = (
                    math.hypot(float(xs_sk.max() - xs_sk.min()), float(ys_sk.max() - ys_sk.min())) / ss_factor
                    if len(xs_sk) > 0
                    else 0.0
                )
                mask_diag_1x = math.hypot(cw_1x, ch_1x)
                sub_dt_max = float(dt_map[y : y + ch, x : x + cw].max()) / ss_factor
                if sk_diag_1x < 0.45 * mask_diag_1x and sub_dt_max >= 2.2:
                    sub_m = labels[y : y + ch, x : x + cw] == lbl
                    cleaned_skel[y : y + ch, x : x + cw][sub_m] = 0
                    cx_b = x + cw * 0.5
                    cy_b = y + ch * 0.5
                    rad_b = max(1.5 * ss_factor, sub_dt_max * 0.65 * ss_factor)
                    th = np.linspace(0.0, 2.0 * math.pi, 25)
                    extra_strokes.append([(float(cx_b + rad_b * math.cos(t)), float(cy_b + rad_b * math.sin(t))) for t in th])
            continue

        # 2. Terminal arrowheads on thin elongated shafts
        diag_1x = math.hypot(cw_1x, ch_1x)
        if diag_1x >= 40.0:
            x0, y0 = max(0, x - 2), max(0, y - 2)
            x1, y1 = min(w, x + cw + 2), min(h, y + ch + 2)
            sub_mask = (labels[y0:y1, x0:x1] == lbl).astype(np.uint8)
            sub_dt = dt_map[y0:y1, x0:x1]
            dt_vals = sub_dt[sub_mask > 0]
            if len(dt_vals) < 15:
                continue
            p50_dt = float(np.median(dt_vals))
            max_dt = float(dt_vals.max())
            if p50_dt <= 1.60 * ss_factor and max_dt >= max(2.8 * ss_factor, 2.20 * p50_dt):
                open_d = max(5, int(round(2.0 * p50_dt + 1.5 * ss_factor)) | 1)
                opened = cv2.morphologyEx(
                    sub_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_d, open_d))
                )
                if not np.any(opened):
                    continue
                dil_d = max(5, int(round(2.4 * ss_factor)) | 1)
                flare_heads = (
                    cv2.dilate(opened, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_d, dil_d))) & sub_mask
                )
                sub_skel = cleaned_skel[y0:y1, x0:x1]
                n_f, lbl_f, st_f, _ = cv2.connectedComponentsWithStats(flare_heads, connectivity=8)
                for fl in range(1, n_f):
                    fx, fy, fcw, fch, farea = st_f[fl]
                    fcw_1x, fch_1x = fcw / ss_factor, fch / ss_factor
                    if not (4.0 <= fcw_1x <= 26.0 and 4.0 <= fch_1x <= 26.0) or farea > 0.35 * area:
                        continue
                    px0, py0 = max(0, fx - 2), max(0, fy - 2)
                    px1, py1 = min(sub_mask.shape[1], fx + fcw + 2), min(sub_mask.shape[0], fy + fch + 2)
                    patch_flare = np.zeros((py1 - py0, px1 - px0), dtype=np.uint8)
                    patch_flare[fy - py0 : fy - py0 + fch, fx - px0 : fx - px0 + fcw] = (
                        lbl_f[fy : fy + fch, fx : fx + fcw] == fl
                    ).astype(np.uint8)
                    ring = (cv2.dilate(patch_flare, np.ones((3, 3), dtype=np.uint8)) > 0) & (patch_flare == 0)
                    exit_sk = (ring & (sub_skel[py0:py1, px0:px1] > 0)).astype(np.uint8)
                    n_ex, _ = cv2.connectedComponents(exit_sk, connectivity=8)
                    if (n_ex - 1) == 1:
                        f_sub = (lbl_f[fy : fy + fch, fx : fx + fcw] == fl).astype(np.uint8)
                        f_cnts, _ = cv2.findContours(
                            cv2.copyMakeBorder(f_sub, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0),
                            cv2.RETR_EXTERNAL,
                            cv2.CHAIN_APPROX_NONE,
                        )
                        for fc in f_cnts:
                            if len(fc) >= 4:
                                pts = [(float(p[0][0] - 1 + fx + x0), float(p[0][1] - 1 + fy + y0)) for p in fc]
                                pts.append(pts[0])
                                extra_strokes.append(pts)

    return cleaned_skel, extra_strokes


def order_strokes_tsp(
    strokes: List[List[Tuple[float, float]]],
    start_pos: Tuple[float, float] = (0.0, 0.0),
) -> List[List[Tuple[float, float]]]:
    """
    Greedy Nearest-Neighbor heuristic to order strokes and reverse directions
    where beneficial to minimize pen-up rapid air transit distance.
    """
    if not strokes:
        return []

    remaining = [list(s) for s in strokes if len(s) >= 1]
    ordered: List[List[Tuple[float, float]]] = []
    current_pos = start_pos

    while remaining:
        best_idx = 0
        best_dist = float("inf")
        best_reversed = False

        for i, stroke in enumerate(remaining):
            d_start = math.hypot(current_pos[0] - stroke[0][0], current_pos[1] - stroke[0][1])
            d_end = math.hypot(current_pos[0] - stroke[-1][0], current_pos[1] - stroke[-1][1])

            if d_start < best_dist:
                best_dist = d_start
                best_idx = i
                best_reversed = False

            if d_end < best_dist:
                best_dist = d_end
                best_idx = i
                best_reversed = True

        chosen = remaining.pop(best_idx)
        if best_reversed:
            chosen.reverse()

        ordered.append(chosen)
        current_pos = chosen[-1]

    return ordered


# ----------------------------------------------------------------------------
# Sub-Pixel Refinement, IRLS Consensus Smoothing & Primitive Snapping
# ----------------------------------------------------------------------------
def _subpixel_snap_strokes(
    strokes_px: List[List[Tuple[float, float]]],
    gray_img: np.ndarray,
    is_invert: bool,
    mode: str,
) -> List[List[Tuple[float, float]]]:
    """
    Snaps raw integer pixel stroke vertices onto continuous sub-pixel grayscale
    darkness ridges (centerline) or gradient edges (outline) via 3x3 weighted centroids.
    """
    h, w = gray_img.shape[:2]
    gray_f = gray_img.astype(np.float32)

    if mode == "centerline":
        weight_map = ((255.0 - gray_f) / 255.0) if is_invert else (gray_f / 255.0)
        weight_map = np.square(np.clip(weight_map, 0.0, 1.0))
        max_shift = 0.55
    else:
        gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
        weight_map = np.hypot(gx, gy) + 1e-4
        max_shift = 0.45

    kx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
    ky = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)
    kones = np.ones((3, 3), dtype=np.float32)

    sum_w = cv2.filter2D(weight_map, -1, kones, borderType=cv2.BORDER_REPLICATE) + 1e-6
    dx_map = np.clip(cv2.filter2D(weight_map, -1, kx, borderType=cv2.BORDER_REPLICATE) / sum_w, -max_shift, max_shift)
    dy_map = np.clip(cv2.filter2D(weight_map, -1, ky, borderType=cv2.BORDER_REPLICATE) / sum_w, -max_shift, max_shift)

    snapped: List[List[Tuple[float, float]]] = []
    for st in strokes_px:
        if len(st) < 4:
            snapped.append(list(st))
            continue
        is_closed = math.hypot(st[0][0] - st[-1][0], st[0][1] - st[-1][1]) < 1.5
        out: List[Tuple[float, float]] = [st[0]]
        for idx in range(1, len(st) - 1):
            px, py = st[idx]
            ix = min(w - 1, max(0, int(round(px))))
            iy = min(h - 1, max(0, int(round(py))))
            sx = float(np.clip(px + dx_map[iy, ix], 0.0, w - 1.0))
            sy = float(np.clip(py + dy_map[iy, ix], 0.0, h - 1.0))
            out.append((sx, sy))
        if is_closed:
            px, py = st[0]
            ix = min(w - 1, max(0, int(round(px))))
            iy = min(h - 1, max(0, int(round(py))))
            sx = float(np.clip(px + dx_map[iy, ix], 0.0, w - 1.0))
            sy = float(np.clip(py + dy_map[iy, ix], 0.0, h - 1.0))
            out[0] = (sx, sy)
            out.append((sx, sy))
        else:
            out.append(st[-1])
        snapped.append(out)
    return snapped


def _find_macro_corners(
    pts_arr: np.ndarray,
    is_closed: bool,
    cos_thresh: float = 0.55,
    k_win_override: Optional[int] = None,
) -> List[int]:
    """
    Identifies true geometric sharp corners using macro-window chord angles so
    pixel stair-steps are ignored while sharp petal tips and box corners stay locked.
    """
    n = len(pts_arr)
    if n < 5:
        return [] if is_closed else [0, n - 1]
    k_win = k_win_override if k_win_override is not None else max(3, min(7, n // 5))
    candidates: List[Tuple[int, float]] = []

    if is_closed:
        core = pts_arr[:-1]
        m = len(core)
        if m > 2 * k_win:
            for i in range(m):
                v1 = core[i] - core[(i - k_win) % m]
                v2 = core[(i + k_win) % m] - core[i]
                l1, l2 = math.hypot(v1[0], v1[1]), math.hypot(v2[0], v2[1])
                if l1 > 0.3 and l2 > 0.3:
                    dot = (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)
                    if dot < cos_thresh:
                        candidates.append((i, dot))
        if not candidates:
            return []

        corners: List[int] = []
        cur_grp = [candidates[0]]
        for c in candidates[1:]:
            if c[0] - cur_grp[-1][0] <= k_win:
                cur_grp.append(c)
            else:
                best_i = min(cur_grp, key=lambda x: x[1])[0]
                if k_win_override is None:
                    best_fine = best_i
                    best_fine_dot = 1.0
                    for d_idx in range(-2, 3):
                        idx_f = (best_i + d_idx) % m
                        vv1 = core[idx_f] - core[(idx_f - 2) % m]
                        vv2 = core[(idx_f + 2) % m] - core[idx_f]
                        ll1, ll2 = math.hypot(vv1[0], vv1[1]), math.hypot(vv2[0], vv2[1])
                        if ll1 > 0.2 and ll2 > 0.2:
                            dd = (vv1[0] * vv2[0] + vv1[1] * vv2[1]) / (ll1 * ll2)
                            if dd < best_fine_dot:
                                best_fine_dot = dd
                                best_fine = idx_f
                    corners.append(best_fine)
                else:
                    corners.append(best_i)
                cur_grp = [c]
        if cur_grp:
            corners.append(min(cur_grp, key=lambda x: x[1])[0])

        corners = sorted(set(corners))
        deduped: List[int] = []
        for c in corners:
            if not deduped or (c - deduped[-1]) > k_win:
                deduped.append(c)
        if len(deduped) >= 2 and (deduped[0] + m - deduped[-1]) <= k_win:
            deduped.pop()
        return deduped

    if n > 2 * k_win:
        for i in range(k_win, n - k_win):
            v1 = pts_arr[i] - pts_arr[i - k_win]
            v2 = pts_arr[i + k_win] - pts_arr[i]
            l1, l2 = math.hypot(v1[0], v1[1]), math.hypot(v2[0], v2[1])
            if l1 > 0.3 and l2 > 0.3:
                dot = (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)
                if dot < cos_thresh:
                    candidates.append((i, dot))

    corners = [0]
    if candidates:
        cur_grp = [candidates[0]]
        for c in candidates[1:]:
            if c[0] - cur_grp[-1][0] <= k_win:
                cur_grp.append(c)
            else:
                best_i = min(cur_grp, key=lambda x: x[1])[0]
                best_fine = best_i
                if k_win_override is None:
                    best_dot = 1.0
                    for idx_f in range(max(2, best_i - 2), min(n - 2, best_i + 3)):
                        vv1 = pts_arr[idx_f] - pts_arr[idx_f - 2]
                        vv2 = pts_arr[idx_f + 2] - pts_arr[idx_f]
                        ll1, ll2 = math.hypot(vv1[0], vv1[1]), math.hypot(vv2[0], vv2[1])
                        if ll1 > 0.2 and ll2 > 0.2:
                            dd = (vv1[0] * vv2[0] + vv1[1] * vv2[1]) / (ll1 * ll2)
                            if dd < best_dot:
                                best_dot = dd
                                best_fine = idx_f
                if best_fine > corners[-1] + 2 and best_fine < n - 3:
                    corners.append(best_fine)
                cur_grp = [c]
        if cur_grp:
            best_i = min(cur_grp, key=lambda x: x[1])[0]
            if best_i > corners[-1] + 2 and best_i < n - 3:
                corners.append(best_i)
    corners.append(n - 1)
    return corners


def _solve_3x3_quadratic(
    w: np.ndarray, ds: np.ndarray, px: np.ndarray, py: np.ndarray
) -> Optional[Tuple[float, float, float, float, float, float]]:
    """Closed-form analytic solver for symmetric 3x3 weighted quadratic regression."""
    w0 = float(np.sum(w)) + 1e-6
    wds = w * ds
    wds2 = wds * ds
    s1 = float(np.sum(wds))
    s2 = float(np.sum(wds2)) + 1e-6
    s3 = float(np.sum(wds2 * ds))
    s4 = float(np.sum(wds2 * ds * ds)) + 1e-6

    bx0 = float(np.sum(w * px))
    bx1 = float(np.sum(wds * px))
    bx2 = float(np.sum(wds2 * px))
    by0 = float(np.sum(w * py))
    by1 = float(np.sum(wds * py))
    by2 = float(np.sum(wds2 * py))

    c00 = s2 * s4 - s3 * s3
    c01 = -(s1 * s4 - s2 * s3)
    c02 = s1 * s3 - s2 * s2
    det = w0 * c00 + s1 * c01 + s2 * c02
    if abs(det) < 1e-10:
        return None
    inv_det = 1.0 / det
    c11 = w0 * s4 - s2 * s2
    c12 = -(w0 * s3 - s1 * s2)
    c22 = w0 * s2 - s1 * s1

    b0x = (c00 * bx0 + c01 * bx1 + c02 * bx2) * inv_det
    b1x = (c01 * bx0 + c11 * bx1 + c12 * bx2) * inv_det
    b2x = (c02 * bx0 + c12 * bx1 + c22 * bx2) * inv_det
    b0y = (c00 * by0 + c01 * by1 + c02 * by2) * inv_det
    b1y = (c01 * by0 + c11 * by1 + c12 * by2) * inv_det
    b2y = (c02 * by0 + c12 * by1 + c22 * by2) * inv_det
    return b0x, b1x, b2x, b0y, b1y, b2y


def _irls_consensus_smooth(
    seg_arr: np.ndarray,
    smoothness: float,
    is_pure_closed_loop: bool = False,
) -> np.ndarray:
    """
    Fits a local consensus quadratic polynomial per window using 2-iteration
    Iteratively Reweighted Least Squares (Tukey biweight outlier rejection).
    Deviating pixel bumps are ignored while the majority consensus curve is kept smooth.
    """
    n = len(seg_arr)
    if n < 5 or smoothness <= 0.0:
        return seg_arr.copy()

    sigma = max(1.8, 1.8 + 6.0 * smoothness)
    tau = max(0.35, 0.35 + 1.25 * smoothness)
    radius_s = 2.6 * sigma
    inv_2sig2 = -0.5 / (sigma * sigma)
    inv_25tau = 1.0 / (2.5 * tau)

    if is_pure_closed_loop:
        core = seg_arr[:-1]
        m = len(core)
        diffs = np.roll(core, -1, axis=0) - core
        total_len = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
        if total_len < 3.0 or m < 5:
            return seg_arr.copy()
        pad_k = min(m // 2, int(max(4, math.ceil(radius_s))))
        ext = np.vstack([core[-pad_k:], core, core[:pad_k]])
        ext_diffs = np.diff(ext, axis=0)
        ext_s = np.concatenate([[0.0], np.cumsum(np.hypot(ext_diffs[:, 0], ext_diffs[:, 1]))])
        out_core = core.copy()
        idx_start, idx_end = pad_k, pad_k + m
    else:
        diffs = np.diff(seg_arr, axis=0)
        ext_s = np.concatenate([[0.0], np.cumsum(np.hypot(diffs[:, 0], diffs[:, 1]))])
        if ext_s[-1] < 2.0:
            return seg_arr.copy()
        ext = seg_arr
        out_core = seg_arr.copy()
        idx_start, idx_end = 1, n - 1

    max_drift = max(1.0, 2.5 * smoothness + 0.5)
    ext_x, ext_y = ext[:, 0], ext[:, 1]

    for idx in range(idx_start, idx_end):
        si = ext_s[idx]
        lo = int(np.searchsorted(ext_s, si - radius_s, side="left"))
        hi = int(np.searchsorted(ext_s, si + radius_s, side="right"))
        if hi - lo < 5:
            continue
        ds = ext_s[lo:hi] - si
        px = ext_x[lo:hi]
        py = ext_y[lo:hi]
        w_gauss = np.exp(inv_2sig2 * (ds * ds))

        fit1 = _solve_3x3_quadratic(w_gauss, ds, px, py)
        if fit1 is None:
            continue
        b0x, b1x, b2x, b0y, b1y, b2y = fit1
        pred_x = b0x + b1x * ds + b2x * (ds * ds)
        pred_y = b0y + b1y * ds + b2y * (ds * ds)
        res1 = np.hypot(px - pred_x, py - pred_y)

        u_r = np.minimum(1.0, res1 * inv_25tau)
        w_final = w_gauss * ((1.0 - u_r * u_r) ** 2)

        px_fit, py_fit = b0x, b0y
        if np.sum(w_final > 1e-4) >= 4:
            fit2 = _solve_3x3_quadratic(w_final, ds, px, py)
            if fit2 is not None:
                px_fit, py_fit = fit2[0], fit2[3]

        dx_s = px_fit - ext_x[idx]
        dy_s = py_fit - ext_y[idx]
        shift_len = math.hypot(dx_s, dy_s)
        if shift_len > max_drift:
            scale_d = max_drift / shift_len
            px_fit = ext_x[idx] + dx_s * scale_d
            py_fit = ext_y[idx] + dy_s * scale_d

        out_idx = (idx - pad_k) if is_pure_closed_loop else idx
        out_core[out_idx, 0] = px_fit
        out_core[out_idx, 1] = py_fit

    if is_pure_closed_loop:
        return np.vstack([out_core, out_core[0:1]])
    return out_core


def _snap_segment_to_primitive(
    seg_arr: np.ndarray,
    smoothness: float,
    is_pure_closed_loop: bool = False,
) -> np.ndarray:
    """
    Snaps high-confidence consensus straight segments and circular arcs/circles
    to exact mathematical primitives when >=85% of points satisfy the model.
    """
    n = len(seg_arr)
    if n < 4:
        return seg_arr

    if not is_pure_closed_loop:
        p0, p1 = seg_arr[0], seg_arr[-1]
        v = p1 - p0
        chord = math.hypot(v[0], v[1])
        if chord >= 3.0:
            uv = v / chord
            rel = seg_arr - p0
            perp = np.abs(rel[:, 0] * uv[1] - rel[:, 1] * uv[0])
            line_tol = 0.25 + 0.85 * smoothness
            line_inliers = float(np.mean(perp <= line_tol))
            if line_inliers >= 0.88 and float(np.max(perp)) <= 2.4 * line_tol:
                return np.vstack([p0, p1])

    diffs = np.diff(seg_arr, axis=0)
    arc_len = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
    if n >= 8 and arc_len >= 8.0:
        mean_pt = np.mean(seg_arr, axis=0)
        shifted = seg_arr - mean_pt
        x, y = shifted[:, 0], shifted[:, 1]
        M = np.column_stack([2.0 * x, 2.0 * y, np.ones_like(x)])
        b = x * x + y * y
        try:
            sol, _, _, _ = np.linalg.lstsq(M, b, rcond=None)
            cx_s, cy_s, c_val = sol
            r_sq = cx_s * cx_s + cy_s * cy_s + c_val
            if r_sq > 1.0:
                R = math.sqrt(r_sq)
                if 2.0 <= R <= 4000.0:
                    cx, cy = cx_s + mean_pt[0], cy_s + mean_pt[1]
                    dists = np.hypot(seg_arr[:, 0] - cx, seg_arr[:, 1] - cy)
                    errs = np.abs(dists - R)
                    arc_tol = 0.28 + 0.75 * smoothness
                    inlier_ratio = float(np.mean(errs <= arc_tol))
                    if inlier_ratio >= 0.85 and float(np.percentile(errs, 95)) <= 1.8 * arc_tol:
                        if is_pure_closed_loop:
                            n_circ = max(24, min(180, int(math.ceil(2.0 * math.pi * R / 1.5))))
                            th = np.linspace(0.0, 2.0 * math.pi, n_circ + 1)
                            return np.column_stack([cx + R * np.cos(th), cy + R * np.sin(th)])
                        a_start = math.atan2(seg_arr[0, 1] - cy, seg_arr[0, 0] - cx)
                        a_mid = math.atan2(seg_arr[n // 2, 1] - cy, seg_arr[n // 2, 0] - cx)
                        a_end = math.atan2(seg_arr[-1, 1] - cy, seg_arr[-1, 0] - cx)
                        ccw_mid = (a_mid - a_start) % (2.0 * math.pi)
                        ccw_end = (a_end - a_start) % (2.0 * math.pi)
                        is_ccw = 0.0 < ccw_mid < ccw_end
                        sweep = ccw_end if is_ccw else ((a_start - a_end) % (2.0 * math.pi))
                        if 0.05 < sweep < 1.95 * math.pi:
                            n_arc = max(6, min(90, int(math.ceil((R * sweep) / 1.5))))
                            t_vals = np.linspace(0.0, 1.0, n_arc)
                            sign = 1.0 if is_ccw else -1.0
                            thetas = a_start + sign * sweep * t_vals
                            arc_pts = np.column_stack([cx + R * np.cos(thetas), cy + R * np.sin(thetas)])
                            arc_pts[0] = seg_arr[0]
                            arc_pts[-1] = seg_arr[-1]
                            return arc_pts
        except np.linalg.LinAlgError:
            pass

    return seg_arr


def reconstruct_consensus_strokes(
    strokes_px: List[List[Tuple[float, float]]],
    gray_img: np.ndarray,
    is_invert: bool,
    mode: str,
    smoothness: float = 0.35,
    snap_primitives: bool = True,
    subpixel_refine: bool = True,
    ss_factor: float = 1.0,
) -> List[List[Tuple[float, float]]]:
    """
    Upgrades raw pixel strokes using sub-pixel snapping, scale-aware corner segmentation,
    IRLS outlier-rejecting curve smoothing, and geometric primitive (line/arc) snapping.
    Preserves crisp fine glyph corners, punctuation, and oval loops across all scales.
    """
    working = _subpixel_snap_strokes(strokes_px, gray_img, is_invert, mode) if subpixel_refine else [list(s) for s in strokes_px]
    if smoothness <= 0.0 and not snap_primitives:
        return working

    result_strokes: List[List[Tuple[float, float]]] = []
    for st in working:
        if len(st) < 5:
            result_strokes.append(st)
            continue
        pts_arr = np.array(st, dtype=np.float64)
        xs, ys = pts_arr[:, 0], pts_arr[:, 1]
        bbox_diag_1x = math.hypot(float(xs.max() - xs.min()), float(ys.max() - ys.min())) / ss_factor
        arc_len_1x = float(np.sum(np.hypot(np.diff(xs), np.diff(ys)))) / ss_factor
        is_closed = math.hypot(pts_arr[0, 0] - pts_arr[-1, 0], pts_arr[0, 1] - pts_arr[-1, 1]) < (1.5 * ss_factor) and len(pts_arr) >= 8

        # 3-tier feature scale awareness: lock tiny punctuation/glyphs tight, keep smooth macro arcs smooth
        if bbox_diag_1x < 18.0 or arc_len_1x < 22.0:
            eff_smooth = min(smoothness, 0.08)
            k_win_override = max(1, min(3, int(round(0.9 * ss_factor))))
            drift_cap = 0.18 if mode == "outline" else 0.35
            allow_primitive_snap = snap_primitives and (not is_closed) and arc_len_1x >= 10.0
            cos_thresh = 0.55
        elif bbox_diag_1x < 34.0 or arc_len_1x < 36.0:
            eff_smooth = min(smoothness, 0.20)
            k_win_override = max(2, min(4, int(round(1.4 * ss_factor))))
            drift_cap = 0.28 if mode == "outline" else 0.48
            allow_primitive_snap = snap_primitives
            cos_thresh = 0.55
        else:
            eff_smooth = smoothness
            k_win_override = None
            drift_cap = 1.8
            allow_primitive_snap = snap_primitives
            cos_thresh = 0.55

        corners = _find_macro_corners(pts_arr, is_closed, cos_thresh=cos_thresh, k_win_override=k_win_override)

        def _process_segment(seg: np.ndarray, is_pure_loop: bool) -> np.ndarray:
            seg_1x = seg / ss_factor
            if ss_factor >= 2.0 and len(seg_1x) > 12 and bbox_diag_1x >= 20.0:
                d_s = np.hypot(np.diff(seg_1x[:, 0]), np.diff(seg_1x[:, 1]))
                keep = [0]
                acc = 0.0
                for ii, dd in enumerate(d_s):
                    acc += float(dd)
                    if acc >= 0.45:
                        keep.append(ii + 1)
                        acc = 0.0
                if keep[-1] != len(seg_1x) - 1:
                    keep.append(len(seg_1x) - 1)
                seg_in = seg_1x[keep] if len(keep) >= 6 else seg_1x
            else:
                seg_in = seg_1x

            sm_1x = _irls_consensus_smooth(seg_in, eff_smooth, is_pure_closed_loop=is_pure_loop)
            diff_1x = sm_1x - seg_in
            lens = np.hypot(diff_1x[:, 0], diff_1x[:, 1])
            over = lens > drift_cap
            if np.any(over):
                sm_1x[over] = seg_in[over] + diff_1x[over] * (drift_cap / lens[over, None])

            if allow_primitive_snap:
                allow_snap = True
                if is_pure_loop and len(sm_1x) >= 6:
                    w_l = float(sm_1x[:, 0].max() - sm_1x[:, 0].min())
                    h_l = float(sm_1x[:, 1].max() - sm_1x[:, 1].min())
                    diag_l = math.hypot(w_l, h_l)
                    # Do not force tiny glyph loops (<14 px) or ovals into circles
                    if diag_l < 14.0 or (min(w_l, h_l) > 0.5 and (max(w_l, h_l) / min(w_l, h_l)) > 1.25):
                        allow_snap = False
                if allow_snap:
                    sm_1x = _snap_segment_to_primitive(sm_1x, eff_smooth, is_pure_closed_loop=is_pure_loop)
            return sm_1x * ss_factor

        if is_closed and len(corners) == 0:
            sm = _process_segment(pts_arr, True)
            result_strokes.append([(float(p[0]), float(p[1])) for p in sm])
        elif is_closed and len(corners) >= 1:
            core = pts_arr[:-1]
            m = len(core)
            c0 = corners[0]
            rot_core = np.vstack([core[c0:], core[:c0], core[c0 : c0 + 1]])
            rel_corners = sorted(set([0] + [(c - c0) % m for c in corners[1:]] + [m]))
            assembled: List[List[float]] = []
            for k in range(len(rel_corners) - 1):
                seg = rot_core[rel_corners[k] : rel_corners[k + 1] + 1]
                sm = _process_segment(seg, False)
                if k > 0 and assembled:
                    assembled.extend(sm[1:].tolist())
                else:
                    assembled.extend(sm.tolist())
            result_strokes.append([(float(p[0]), float(p[1])) for p in assembled])
        else:
            assembled = []
            for k in range(len(corners) - 1):
                seg = pts_arr[corners[k] : corners[k + 1] + 1]
                sm = _process_segment(seg, False)
                if k > 0 and assembled:
                    assembled.extend(sm[1:].tolist())
                else:
                    assembled.extend(sm.tolist())
            result_strokes.append([(float(p[0]), float(p[1])) for p in assembled])

    return result_strokes


class ImageVectorizer:
    """
    Dual-mode image vectorization engine for CNC Handwriting Studio.
    Supports Mode B: Centerline Tracing (skeletonization + graph decomposition)
    and Mode A: Outline Tracing (boundary contours).
    """

    def __init__(self, config: Optional[VectorizationConfig] = None):
        self.config = config or VectorizationConfig()

    def _determine_supersample_factor(self, img_bgr: np.ndarray, cfg: VectorizationConfig) -> int:
        """
        Chooses an adaptive integer super-sampling factor (1, 2, or 3) so fine text,
        thin crossbars, and delicate glyphs (< 32 px) thin and contour-trace cleanly
        without slowing down already high-resolution scans or giant solid shapes.
        """
        h_px, w_px = img_bgr.shape[:2]
        max_dim = max(h_px, w_px)
        if max_dim > 1800:
            return 1

        gray_1x = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if len(img_bgr.shape) == 3 else img_bgr
        invert = cfg.invert_polarity if cfg.invert_polarity is not None else bool(np.mean(gray_1x) > 127)
        thresh_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
        if cfg.threshold_method == "otsu":
            _, bin_1x = cv2.threshold(gray_1x, 0, 255, thresh_type + cv2.THRESH_OTSU)
        elif cfg.threshold_method == "adaptive":
            bin_1x = cv2.adaptiveThreshold(gray_1x, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, thresh_type, 15, 2)
        else:
            _, bin_1x = cv2.threshold(gray_1x, cfg.fixed_threshold, 255, thresh_type)
        b1 = (bin_1x > 127).astype(np.uint8)
        fg_count = int(np.sum(b1))
        if fg_count < 12:
            return 1

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(b1, connectivity=8)
        small_glyph_boxes = 0
        for lbl in range(1, num_labels):
            cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area >= 6 and 6 <= ch <= 34 and 2 <= cw <= 50 and area < 0.85 * h_px * w_px:
                small_glyph_boxes += 1
                if small_glyph_boxes >= 3:
                    return 3 if max_dim <= 1250 else 2

        dt = cv2.distanceTransform(b1, cv2.DIST_L2, 3)
        dt_fg = dt[b1 > 0]
        if len(dt_fg) > 20:
            med_dt = float(np.median(dt_fg))
            if med_dt <= 2.3 and max_dim <= 1250:
                return 3
            if med_dt <= 2.3 and max_dim <= 1800:
                return 2
        return 1

    def _preprocess_scaled(
        self, img_bgr: np.ndarray, ss_factor: int = 1, cfg: Optional[VectorizationConfig] = None
    ) -> Tuple[np.ndarray, np.ndarray, bool]:
        """
        Preprocesses image (optionally upscaled by ss_factor via bicubic interpolation)
        into (binary_01, gray_proc, invert_flag). Preserves tight glyph counters and
        gray/tinted-box contrast without slow high-res morphological filtering.
        """
        c = cfg or self.config
        if len(img_bgr.shape) == 3:
            gray_1x = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        else:
            gray_1x = img_bgr.copy()

        invert = c.invert_polarity
        if invert is None:
            invert = bool(np.mean(gray_1x) > 127)

        bg_region = gray_1x[gray_1x > np.percentile(gray_1x, 60)] if invert else gray_1x[gray_1x < np.percentile(gray_1x, 40)]
        bg_std = float(np.std(bg_region)) if len(bg_region) > 50 else 0.0

        bh_1x = None
        if invert and c.threshold_method == "otsu":
            bh_kernel_1x = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
            bh_1x = cv2.morphologyEx(gray_1x, cv2.MORPH_BLACKHAT, bh_kernel_1x)

        if ss_factor > 1:
            h1, w1 = gray_1x.shape
            gray_ss = cv2.resize(gray_1x, (w1 * ss_factor, h1 * ss_factor), interpolation=cv2.INTER_CUBIC)
            bgr_ss = (
                cv2.resize(img_bgr, (w1 * ss_factor, h1 * ss_factor), interpolation=cv2.INTER_CUBIC)
                if len(img_bgr.shape) == 3
                else gray_ss
            )
            bh_ss = (
                cv2.resize(bh_1x, (w1 * ss_factor, h1 * ss_factor), interpolation=cv2.INTER_LINEAR)
                if bh_1x is not None
                else None
            )
        else:
            gray_ss = gray_1x.copy()
            bgr_ss = img_bgr
            bh_ss = bh_1x

        ksize = c.blur_kernel_size
        if ss_factor > 1 and c.threshold_method == "otsu":
            if bg_std <= 6.0 and ksize > 1:
                # Digital document/screenshot: mild unsharp boost separates tight kerning & counters (X/T, e, a, K)
                blur_u = cv2.GaussianBlur(gray_ss, (0, 0), sigmaX=max(1.0, 0.7 * ss_factor))
                gray_proc = cv2.addWeighted(gray_ss, 1.45, blur_u, -0.45, 0)
            elif ksize > 1:
                gray_proc = cv2.GaussianBlur(gray_ss, (3, 3), 0)
            else:
                gray_proc = gray_ss
        elif ksize > 1 and ksize % 2 == 1:
            gray_proc = cv2.GaussianBlur(gray_ss, (ksize, ksize), 0)
        else:
            gray_proc = gray_ss

        thresh_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
        if c.threshold_method == "otsu":
            _, binary = cv2.threshold(gray_proc, 0, 255, thresh_type + cv2.THRESH_OTSU)
        elif c.threshold_method == "adaptive":
            block_sz = max(3, int(round(15 * ss_factor)) | 1)
            binary = cv2.adaptiveThreshold(
                gray_proc, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, thresh_type, block_sz, 2
            )
        else:
            _, binary = cv2.threshold(gray_proc, c.fixed_threshold, 255, thresh_type)

        binary = (binary > 127).astype(np.uint8)

        # Recover faint anti-aliased thin strokes & gray/tinted-box text without expanding halos
        if invert and c.threshold_method == "otsu" and bh_ss is not None:
            bg_p75 = float(np.percentile(gray_ss, 75))
            if bg_p75 > 205.0:
                k_h = max(3, int(round(2 * ss_factor)) | 1)
                halo = cv2.dilate(binary, np.ones((k_h, k_h), dtype=np.uint8)) > 0
                faint_mask = (bh_ss > 42) & (~halo) & (gray_ss < min(198.0, bg_p75 - 40.0))
                if np.any(faint_mask):
                    binary = np.bitwise_or(binary, faint_mask.astype(np.uint8))

        # Preserve colored strokes (e.g. red flowchart arrows) on light background
        if invert and len(img_bgr.shape) == 3:
            hsv = cv2.cvtColor(bgr_ss, cv2.COLOR_BGR2HSV)
            sat = hsv[:, :, 1]
            val = hsv[:, :, 2]
            red_mask = ((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 168)) & (sat > 60) & (val > 40) & (val < 240)
            if np.any(red_mask):
                binary = np.bitwise_or(binary, red_mask.astype(np.uint8))

        # Remove dust/speck noise components (preserving fine punctuation dots when min_area <= 2 at >=2x)
        if c.min_component_area_px > 0:
            scale_sq = ss_factor * ss_factor
            eff_min_area = (
                max(1, int(round(c.min_component_area_px * scale_sq * 0.45)))
                if (ss_factor > 1 and c.min_component_area_px <= 2)
                else c.min_component_area_px * scale_sq
            )
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
            valid = stats[:, cv2.CC_STAT_AREA] >= eff_min_area
            valid[0] = False
            binary = valid[labels].astype(np.uint8)

        return binary, gray_ss, invert

    def preprocess(self, img_bgr: np.ndarray) -> np.ndarray:
        """
        Converts image to grayscale, applies Gaussian blur, and binarizes into uint8
        where 1 = foreground stroke, 0 = background.
        """
        binary, _, _ = self._preprocess_scaled(img_bgr, ss_factor=1, cfg=self.config)
        return binary

    def vectorize(
        self,
        image_input: Union[np.ndarray, bytes, Path, str],
        config: Optional[VectorizationConfig] = None,
    ) -> VectorizationResult:
        """
        Converts raster image input into physical vector strokes in millimeters.
        """
        cfg = config or self.config

        # 1. Load image input
        if isinstance(image_input, (str, Path)):
            img_bgr = cv2.imread(str(image_input))
            if img_bgr is None:
                try:
                    from PIL import Image
                    pil_img = Image.open(str(image_input)).convert("RGB")
                    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                except Exception as e:
                    raise ValueError(f"Failed to read image from path: {image_input} ({e})")
        elif isinstance(image_input, bytes):
            img_bgr = cv2.imdecode(np.frombuffer(image_input, np.uint8), cv2.IMREAD_COLOR)
            if img_bgr is None:
                try:
                    import io
                    from PIL import Image
                    pil_img = Image.open(io.BytesIO(image_input)).convert("RGB")
                    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                except Exception as e:
                    raise ValueError(f"Failed to decode image from raw bytes ({e})")
        elif isinstance(image_input, np.ndarray):
            img_bgr = image_input.copy()
        else:
            raise TypeError(f"Unsupported image input type: {type(image_input)}")

        h_px, w_px = img_bgr.shape[:2]
        if h_px <= 0 or w_px <= 0:
            raise ValueError(f"Invalid image dimensions: {w_px}x{h_px} px")

        # 2. Adaptive super-sampling + binarization for fine text & line precision
        ss_factor = self._determine_supersample_factor(img_bgr, cfg)
        binary, gray_ss, invert_flag = self._preprocess_scaled(img_bgr, ss_factor=ss_factor, cfg=cfg)
        h_ss, w_ss = binary.shape[:2]

        # If image is empty after binarization, return empty result
        if np.sum(binary) == 0:
            empty_box = BoundingBox(x_min=0.0, y_min=0.0, x_max=0.0, y_max=0.0)
            return VectorizationResult(
                strokes=[],
                bounds=empty_box,
                stroke_count=0,
                point_count=0,
                mode=cfg.mode,
                scale_factor=1.0,
                width_mm=0.0,
                height_mm=0.0,
                source_width_px=w_px,
                source_height_px=h_px,
            )

        # 3. Vector extraction by mode (in ss_factor pixel coordinates)
        raw_strokes_px: List[List[Tuple[float, float]]] = []

        if cfg.mode == "outline":
            # Mode A: Outline Tracing (Hierarchy-aware boundary contours preserving small punctuation)
            padded = cv2.copyMakeBorder(binary, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
            contours, hierarchy = cv2.findContours(padded, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
            if hierarchy is not None and len(contours) > 0:
                h_data = hierarchy[0]
                ss_sq = float(ss_factor * ss_factor)
                for idx, cnt in enumerate(contours):
                    if len(cnt) < 3:
                        continue
                    area = cv2.contourArea(cnt)
                    perim = cv2.arcLength(cnt, True)
                    parent_idx = h_data[idx][3]
                    # Allow tiny thin hyphens/periods whose contourArea <= 1px when perimeter >= 3*ss
                    if parent_idx == -1 and perim < 3.0 * ss_factor and area < 1.0 * ss_sq:
                        continue
                    # Preserve tiny inner loops / symbol counters
                    if parent_idx != -1 and area < 0.8 * ss_sq:
                        continue

                    pts = []
                    for pt in cnt:
                        px = float(np.clip(pt[0][0] - 1, 0, w_ss - 1))
                        py = float(np.clip(pt[0][1] - 1, 0, h_ss - 1))
                        pts.append((px, py))

                    if len(pts) >= 3:
                        if pts[0] != pts[-1]:
                            pts.append(pts[0])
                        raw_strokes_px.append(pts)
        else:
            # Mode B: Centerline Tracing (Component-level thinning + X-unpinching + graph decomposition)
            dt_map = cv2.distanceTransform(binary, cv2.DIST_L2, 3)
            skeleton, num_lbl, labels_cc, stats_cc = _thin_by_components(binary, cfg.thinning_algorithm)

            # Adaptive concentric infill for thick filled shapes (>6px at 1x) when explicitly requested
            if cfg.adaptive_infill:
                infill_thresh = 3.5 * ss_factor
                if np.any(dt_map > infill_thresh):
                    thick_mask = (dt_map > (3.0 * ss_factor)).astype(np.uint8)
                    d_k = max(7, int(round(7 * ss_factor)) | 1)
                    thick_region = cv2.dilate(thick_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d_k, d_k))) & binary
                    contours_thick, _ = cv2.findContours(thick_region, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
                    b_mask = np.zeros_like(binary)
                    cv2.drawContours(b_mask, contours_thick, -1, 1, 1)
                    skeleton = cv2.bitwise_or(skeleton, b_mask)

                    curr_bin = binary.copy()
                    e_d = max(4, int(round(4 * ss_factor)))
                    elem_infill = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (e_d, e_d))
                    for _ in range(cfg.max_infill_passes):
                        curr_bin = cv2.erode(curr_bin, elem_infill)
                        if cv2.countNonZero(curr_bin) < 20 * ss_factor * ss_factor:
                            break
                        sk_p, _, _, _ = _thin_by_components(curr_bin, cfg.thinning_algorithm)
                        if np.any(sk_p > 0):
                            skeleton = cv2.bitwise_or(skeleton, sk_p)

            skeleton_clean, extra_feature_strokes = _extract_bullets_and_arrowheads(
                binary, skeleton, dt_map, num_lbl, labels_cc, stats_cc, ss_factor=float(ss_factor)
            )
            G = build_clean_skeleton_graph(skeleton_clean)

            # Convert max spur length in mm to super-sampled pixels
            mm_per_px_raw = 25.4 / (cfg.dpi * ss_factor)
            max_spur_px = cfg.max_spur_length_mm / mm_per_px_raw if mm_per_px_raw > 0 else 5.0 * ss_factor
            G_pruned = prune_spurs(G, max_spur_length_px=max_spur_px, ss_factor=float(ss_factor))

            raw_strokes_px = _unpinch_and_decompose_skeleton_graph(G_pruned, dt_map, ss_factor=float(ss_factor))
            if extra_feature_strokes:
                raw_strokes_px.extend(extra_feature_strokes)

        # 3b. Sub-pixel refinement, scale-aware IRLS consensus smoothing & primitive snapping
        if raw_strokes_px:
            raw_strokes_px = reconstruct_consensus_strokes(
                raw_strokes_px,
                gray_ss,
                is_invert=invert_flag,
                mode=cfg.mode,
                smoothness=cfg.curve_smoothness,
                snap_primitives=cfg.snap_primitives,
                subpixel_refine=cfg.subpixel_refine,
                ss_factor=float(ss_factor),
            )
            if ss_factor > 1:
                inv_ss = 1.0 / float(ss_factor)
                raw_strokes_px = [[(p[0] * inv_ss, p[1] * inv_ss) for p in st] for st in raw_strokes_px]

        # 4. Physical Coordinate Mapping & Stage 1 Page-Envelope Negotiation
        source_width_mm = w_px * (25.4 / cfg.dpi)
        source_height_mm = h_px * (25.4 / cfg.dpi)

        if cfg.target_layout is not None:
            envelope_res = PageEnvelopeNegotiator.negotiate(
                source_width_mm=source_width_mm,
                source_height_mm=source_height_mm,
                target_layout=cfg.target_layout,
                bed_width_mm=cfg.bed_width_mm,
                bed_height_mm=cfg.bed_height_mm,
                auto_orient=cfg.auto_orient,
                fit_mode=cfg.fit_mode if cfg.fit_mode in ["contain", "fit"] else "contain",
            )
            layout = envelope_res.layout
            scale = envelope_res.scale_factor
            offset_x = layout.margin_left_mm
            offset_y = layout.margin_top_mm
            # Physical mm per pixel after scaling
            mm_per_px_x = (source_width_mm * scale) / w_px
            mm_per_px_y = (source_height_mm * scale) / h_px
            max_x = min(cfg.bed_width_mm, layout.page_width_mm - layout.margin_right_mm)
            max_y = min(cfg.bed_height_mm, layout.page_height_mm - layout.margin_bottom_mm)
        else:
            # Raw mm mode using DPI
            scale = 1.0
            offset_x = 0.0
            offset_y = 0.0
            mm_per_px_x = 25.4 / cfg.dpi
            mm_per_px_y = 25.4 / cfg.dpi
            max_x = min(cfg.bed_width_mm, source_width_mm)
            max_y = min(cfg.bed_height_mm, source_height_mm)

            if source_width_mm > cfg.bed_width_mm or source_height_mm > cfg.bed_height_mm:
                if cfg.fit_mode == "raw_mm":
                    raise ValueError(
                        f"Source image physical size ({source_width_mm:.1f}x{source_height_mm:.1f} mm at {cfg.dpi} DPI) "
                        f"exceeds CNC bed limits ({cfg.bed_width_mm:.1f}x{cfg.bed_height_mm:.1f} mm). "
                        f"Select 'contain' or 'fit' mode to scale down automatically."
                    )
                else:
                    scale_x = cfg.bed_width_mm / source_width_mm
                    scale_y = cfg.bed_height_mm / source_height_mm
                    scale = min(1.0, scale_x, scale_y)
                    mm_per_px_x = (source_width_mm * scale) / w_px
                    mm_per_px_y = (source_height_mm * scale) / h_px
                    max_x = source_width_mm * scale
                    max_y = source_height_mm * scale

        # 5. Transform pixels to physical mm & apply RDP simplification
        scaled_strokes: List[List[Tuple[float, float]]] = []
        total_pts = 0

        for stroke in raw_strokes_px:
            pts_mm: List[Tuple[float, float]] = []
            for px, py in stroke:
                x_mm = offset_x + (px * mm_per_px_x)
                y_mm = offset_y + (py * mm_per_px_y)
                # Strict boundary clamping
                x_clamped = min(max_x, max(offset_x, x_mm))
                y_clamped = min(max_y, max(offset_y, y_mm))
                pts_mm.append((round(x_clamped, 3), round(y_clamped, 3)))

            if cfg.curve_fit_mode == "bezier" and len(pts_mm) >= 2:
                # Schneider Cubic Bezier fitting with scale-aware tight glyph tolerance
                mm_per_px_avg = 0.5 * (mm_per_px_x + mm_per_px_y)
                s_xs = [p[0] for p in pts_mm]
                s_ys = [p[1] for p in pts_mm]
                diag_mm = math.hypot(max(s_xs) - min(s_xs), max(s_ys) - min(s_ys))
                if diag_mm < 9.0:
                    eff_bezier_eps = max(min(cfg.bezier_epsilon_mm, 0.04), 0.14 * mm_per_px_avg)
                else:
                    eff_bezier_eps = max(cfg.bezier_epsilon_mm, (0.04 + 0.35 * cfg.curve_smoothness) * mm_per_px_avg)
                beziers = fit_schneider_bezier(pts_mm, epsilon_mm=eff_bezier_eps)
                stroke_samples: List[Tuple[float, float]] = []
                for b_idx, bez in enumerate(beziers):
                    b_pts = bez.sample_polyline(tolerance_mm=max(0.03, eff_bezier_eps))
                    if b_idx > 0 and stroke_samples and b_pts:
                        stroke_samples.extend(b_pts[1:])
                    else:
                        stroke_samples.extend(b_pts)
                clamped_samples = [
                    (round(min(max_x, max(offset_x, px)), 3), round(min(max_y, max(offset_y, py)), 3))
                    for px, py in stroke_samples
                ]
                if len(clamped_samples) >= 2:
                    scaled_strokes.append(clamped_samples)
                    total_pts += len(clamped_samples)
                elif len(clamped_samples) == 1:
                    scaled_strokes.append(clamped_samples)
                    total_pts += 1
            else:
                # Polyline decimation via RDP
                simplified = rdp_simplify(pts_mm, cfg.rdp_epsilon_mm)
                if len(simplified) >= 2:
                    scaled_strokes.append(simplified)
                    total_pts += len(simplified)
                elif len(simplified) == 1:
                    scaled_strokes.append(simplified)
                    total_pts += 1

        # 6. Path ordering to minimize pen-up air travel
        if cfg.optimize_travel and scaled_strokes:
            scaled_strokes = order_strokes_tsp(scaled_strokes, start_pos=(offset_x, offset_y))

        # 7. Compute bounding box
        if scaled_strokes:
            all_x = [p[0] for s in scaled_strokes for p in s]
            all_y = [p[1] for s in scaled_strokes for p in s]
            bounds = BoundingBox(
                x_min=round(min(all_x), 3),
                y_min=round(min(all_y), 3),
                x_max=round(max(all_x), 3),
                y_max=round(max(all_y), 3),
            )
            width_mm = round(bounds.x_max - bounds.x_min, 3)
            height_mm = round(bounds.y_max - bounds.y_min, 3)
        else:
            bounds = BoundingBox(x_min=0.0, y_min=0.0, x_max=0.0, y_max=0.0)
            width_mm = 0.0
            height_mm = 0.0

        return VectorizationResult(
            strokes=scaled_strokes,
            bounds=bounds,
            stroke_count=len(scaled_strokes),
            point_count=total_pts,
            mode=cfg.mode,
            scale_factor=round(scale, 5),
            width_mm=width_mm,
            height_mm=height_mm,
            source_width_px=w_px,
            source_height_px=h_px,
        )

    def to_rendered_strokes(
        self,
        result: VectorizationResult,
        layout: Optional[PageLayoutConfig] = None,
    ) -> RenderedStrokes:
        """
        Converts VectorizationResult into RenderedStrokes for downstream SVG,
        G-code, and simulator pipelines. Scales and centers strokes within layout margins.
        """
        if layout:
            eff_layout = layout
            bed_w = eff_layout.page_width_mm
            bed_h = eff_layout.page_height_mm
            margin_l = eff_layout.margin_left_mm
            margin_r = eff_layout.margin_right_mm
            margin_t = eff_layout.margin_top_mm
            margin_b = eff_layout.margin_bottom_mm
            usable_w = max(10.0, bed_w - margin_l - margin_r)
            usable_h = max(10.0, bed_h - margin_t - margin_b)

            img_w = max(0.1, result.bounds.x_max - result.bounds.x_min)
            img_h = max(0.1, result.bounds.y_max - result.bounds.y_min)

            # Auto-fit within printable margin area if larger than page or if fit is requested
            scale = min(usable_w / img_w, usable_h / img_h, 1.0)
            scaled_w = img_w * scale
            scaled_h = img_h * scale
            offset_x = margin_l + (usable_w - scaled_w) / 2.0
            offset_y = margin_t + (usable_h - scaled_h) / 2.0

            mapped_strokes = []
            for st in result.strokes:
                mapped_st = [
                    (
                        round((p[0] - result.bounds.x_min) * scale + offset_x, 3),
                        round((p[1] - result.bounds.y_min) * scale + offset_y, 3),
                    )
                    for p in st
                ]
                if mapped_st:
                    mapped_strokes.append(mapped_st)

            bounds = BoundingBox(
                x_min=round(offset_x, 3),
                y_min=round(offset_y, 3),
                x_max=round(offset_x + scaled_w, 3),
                y_max=round(offset_y + scaled_h, 3),
            )
            return RenderedStrokes(
                strokes=mapped_strokes,
                bounds=bounds,
                stroke_count=result.stroke_count,
                point_count=result.point_count,
                layout=eff_layout,
            )
        else:
            eff_layout = PageLayoutConfig(
                page_width_mm=min(300.0, max(210.0, result.bounds.x_max + 20.0)),
                page_height_mm=min(220.0, max(150.0, result.bounds.y_max + 20.0)),
            )
            return RenderedStrokes(
                strokes=result.strokes,
                bounds=result.bounds,
                stroke_count=result.stroke_count,
                point_count=result.point_count,
                layout=eff_layout,
            )
