import cv2
import numpy as np
import networkx as nx
import math
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Optional, Literal, Union, Set
from pydantic import BaseModel, ConfigDict, Field

from app.models.schemas import PageLayoutConfig, BoundingBox, RenderedStrokes
from app.document_processor.processor import PageEnvelopeNegotiator

logger = logging.getLogger(__name__)


class VectorizationConfig(BaseModel):
    """
    Configuration options for image raster-to-vector stroke conversion.
    """
    model_config = ConfigDict(extra="forbid")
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
    quality: Literal["standard", "high", "extra_high"] = Field(
        default="high",
        description="Precision tier: 'standard' (fast), 'high' (balanced multi-layer), 'extra_high' (max upsampling & micro-detail recovery)",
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
_ROSENFELD_BIT_IDX = np.arange(256)
_ROSENFELD_LUT_N = (_ROSENFELD_LUT & ((_ROSENFELD_BIT_IDX & 1) == 0)).astype(bool)
_ROSENFELD_LUT_E = (_ROSENFELD_LUT & ((_ROSENFELD_BIT_IDX & 4) == 0)).astype(bool)
_ROSENFELD_LUT_S = (_ROSENFELD_LUT & ((_ROSENFELD_BIT_IDX & 16) == 0)).astype(bool)
_ROSENFELD_LUT_W = (_ROSENFELD_LUT & ((_ROSENFELD_BIT_IDX & 64) == 0)).astype(bool)
_ROSENFELD_LUTS_DIR = (_ROSENFELD_LUT_N, _ROSENFELD_LUT_E, _ROSENFELD_LUT_S, _ROSENFELD_LUT_W)


def rosenfeld_thinning(binary_image: np.ndarray) -> np.ndarray:
    """
    Four-pass directional lookup-table Rosenfeld thinning algorithm.
    binary_image: 2D uint8 array where 1 = foreground (stroke), 0 = background.
    Returns 2D uint8 array with 1-pixel-wide centerline skeleton (0 and 1).
    Guarantees 8-connectivity, endpoint preservation, and zero spurious necking.
    Uses bit-exact active-frontier indexing on larger components for speed.
    """
    img = binary_image.copy().astype(np.uint8)
    padded = np.pad(img, 1, mode="constant", constant_values=0)
    h, w = binary_image.shape[:2]
    padded = np.zeros((h + 2, w + 2), dtype=np.uint8)
    padded[1:-1, 1:-1] = binary_image != 0

    if h * w > 2500:
        S = w + 2
        flat = padded.ravel()
        fg = np.flatnonzero(flat)
        if fg.size == 0:
            return padded[1:-1, 1:-1]
        border = (flat[fg - S] == 0) | (flat[fg + 1] == 0) | (flat[fg + S] == 0) | (flat[fg - 1] == 0)
        cand = fg[border]
        if cand.size == 0:
            return padded[1:-1, 1:-1]
        nbr_offs = (-S, -S + 1, 1, S + 1, S, S - 1, -1, -S - 1)
        in_cand = np.zeros(flat.size, dtype=np.uint8)
        in_cand[cand] = 1

        while cand.size > 0:
            deleted_cycle = []
            for lut_d in _ROSENFELD_LUTS_DIR:
                c = cand[flat[cand] == 1]
                if c.size == 0:
                    continue
                idx = (
                    flat[c - S]
                    + (flat[c - S + 1] << 1)
                    + (flat[c + 1] << 2)
                    + (flat[c + S + 1] << 3)
                    + (flat[c + S] << 4)
                    + (flat[c + S - 1] << 5)
                    + (flat[c - 1] << 6)
                    + (flat[c - S - 1] << 7)
                )
                del_c = c[lut_d[idx]]
                if del_c.size > 0:
                    flat[del_c] = 0
                    deleted_cycle.append(del_c)
                    added = []
                    for o in nbr_offs:
                        n = del_c + o
                        m = (flat[n] == 1) & (in_cand[n] == 0)
                        if np.any(m):
                            nm = n[m]
                            in_cand[nm] = 1
                            added.append(nm)
                    if added:
                        cand = np.concatenate([cand] + added)
            in_cand[cand] = 0
            if not deleted_cycle:
                break
            del_cat = deleted_cycle[0] if len(deleted_cycle) == 1 else np.concatenate(deleted_cycle)
            next_parts = []
            for o in nbr_offs:
                n = del_cat + o
                m = (flat[n] == 1) & (in_cand[n] == 0)
                if np.any(m):
                    nm = n[m]
                    in_cand[nm] = 1
                    next_parts.append(nm)
            cand = np.concatenate(next_parts) if next_parts else np.empty(0, dtype=np.intp)

        return padded[1:-1, 1:-1]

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
        del_n = (P == 1) & _ROSENFELD_LUT_N[idx]
        if np.any(del_n):
            padded[1:-1, 1:-1][del_n] = 0
            P[del_n] = 0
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
        del_e = (P == 1) & _ROSENFELD_LUT_E[idx]
        if np.any(del_e):
            padded[1:-1, 1:-1][del_e] = 0
            P[del_e] = 0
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
        del_s = (P == 1) & _ROSENFELD_LUT_S[idx]
        if np.any(del_s):
            padded[1:-1, 1:-1][del_s] = 0
            P[del_s] = 0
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
        del_w = (P == 1) & _ROSENFELD_LUT_W[idx]
        if np.any(del_w):
            padded[1:-1, 1:-1][del_w] = 0
            P[del_w] = 0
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
        if n_samples <= 4:
            pts = [self.p0]
            for k in range(1, n_samples):
                pts.append(self.evaluate(k / float(n_samples)))
            pts.append(self.p3)
            return pts

        u = np.arange(1, n_samples, dtype=np.float64) / float(n_samples)
        om = 1.0 - u
        om2 = om * om
        u2 = u * u
        b0 = om2 * om
        b1 = 3.0 * om2 * u
        b2 = 3.0 * om * u2
        b3 = u2 * u
        xs = np.round(b0 * self.p0[0] + b1 * self.p1[0] + b2 * self.p2[0] + b3 * self.p3[0], 4).tolist()
        ys = np.round(b0 * self.p0[1] + b1 * self.p1[1] + b2 * self.p2[1] + b3 * self.p3[1], 4).tolist()
        pts = [self.p0]
        pts.extend(zip(xs, ys))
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
    if n >= 3:
        lp = seg_lens[:-1]
        ln = seg_lens[1:]
        hb_mask = ((lp >= min_edge_break_mm) | (ln >= min_edge_break_mm)) & (lp > 1e-4) & (ln > 1e-4)
        if np.any(hb_mask):
            hb_idx = np.flatnonzero(hb_mask)
            dots_hb = (
                diffs[hb_idx, 0] * diffs[hb_idx + 1, 0] + diffs[hb_idx, 1] * diffs[hb_idx + 1, 1]
            ) / (lp[hb_idx] * ln[hb_idx])
            for idx_hb in hb_idx[dots_hb < 0.85].tolist():
                hard_breaks.add(idx_hb + 1)

    k_win = 3
    win_breaks: List[int] = []
    if n > 2 * k_win:
        v1 = pts_arr[k_win : n - k_win] - pts_arr[: n - 2 * k_win]
        v2 = pts_arr[2 * k_win : n] - pts_arr[k_win : n - k_win]
        l1 = np.hypot(v1[:, 0], v1[:, 1])
        l2 = np.hypot(v2[:, 0], v2[:, 1])
        win_max = np.lib.stride_tricks.sliding_window_view(seg_lens, 2 * k_win)[: n - 2 * k_win].max(axis=1)
        valid = (win_max < min_edge_break_mm) & (l1 > 0.001) & (l2 > 0.001)
        candidates: List[Tuple[int, float]] = []
        if np.any(valid):
            v_idx = np.flatnonzero(valid)
            dots = (v1[v_idx, 0] * v2[v_idx, 0] + v1[v_idx, 1] * v2[v_idx, 1]) / (l1[v_idx] * l2[v_idx])
            c_mask = dots < 0.5
            if np.any(c_mask):
                for ci, dv in zip((v_idx[c_mask] + k_win).tolist(), dots[c_mask].tolist()):
                    candidates.append((ci, dv))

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
    diffs_all = np.diff(pts_arr, axis=0)
    ds_all = np.hypot(diffs_all[:, 0], diffs_all[:, 1])
    dists_all = np.concatenate([[0.0], np.cumsum(ds_all)])

    all_curves: List[CubicBezier] = []
    for k in range(len(corner_indices) - 1):
        s0 = corner_indices[k]
        s1 = corner_indices[k + 1] + 1
        seg_pts = pts_arr[s0:s1]
        if len(seg_pts) >= 2:
            seg_dists = dists_all[s0:s1] - dists_all[s0]
            all_curves.extend(
                _fit_cubic_bezier_recursive_np(seg_pts, epsilon_mm, pre_dists=seg_dists)
            )

    return all_curves


def _norm_vec_np(v: np.ndarray) -> np.ndarray:
    l = math.hypot(float(v[0]), float(v[1]))
    return (v / l) if l > 1e-9 else np.array([1.0, 0.0], dtype=np.float64)


def _norm_xy(dx: float, dy: float) -> Tuple[float, float]:
    l = math.hypot(dx, dy)
    return (dx / l, dy / l) if l > 1e-9 else (1.0, 0.0)


def _fit_single_bezier_raw(
    p0x: float,
    p0y: float,
    p3x: float,
    p3y: float,
    px: np.ndarray,
    py: np.ndarray,
    t1x: float,
    t1y: float,
    t2x: float,
    t2y: float,
    u: np.ndarray,
    total_len: float,
) -> Tuple[float, float, float, float]:
    om_u = 1.0 - u
    om_u2 = om_u * om_u
    u2 = u * u
    b0 = om_u2 * (om_u + 3.0 * u)
    b3 = u2 * (u + 3.0 * om_u)
    qx = px - (b0 * p0x + b3 * p3x)
    qy = py - (b0 * p0y + b3 * p3y)

    w1 = 3.0 * om_u2 * u
    w2 = -3.0 * om_u * u2
    c11 = float(np.dot(w1, w1)) * (t1x * t1x + t1y * t1y)
    c12 = float(np.dot(w1, w2)) * (t1x * t2x + t1y * t2y)
    c22 = float(np.dot(w2, w2)) * (t2x * t2x + t2y * t2y)
    x1 = float(np.dot(w1, qx)) * t1x + float(np.dot(w1, qy)) * t1y
    x2 = float(np.dot(w2, qx)) * t2x + float(np.dot(w2, qy)) * t2y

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

    return (
        p0x + alpha1 * t1x,
        p0y + alpha1 * t1y,
        p3x - alpha2 * t2x,
        p3y - alpha2 * t2y,
    )


def _eval_and_reparam_raw(
    p0x: float,
    p0y: float,
    p1x: float,
    p1y: float,
    p2x: float,
    p2y: float,
    p3x: float,
    p3y: float,
    px: np.ndarray,
    py: np.ndarray,
    u: np.ndarray,
) -> Tuple[float, int, np.ndarray]:
    om_u = 1.0 - u
    om_u2 = om_u * om_u
    u2 = u * u
    b0 = om_u2 * om_u
    b1 = 3.0 * om_u2 * u
    b2 = 3.0 * om_u * u2
    b3 = u2 * u

    diff_x = (b0 * p0x + b1 * p1x + b2 * p2x + b3 * p3x) - px
    diff_y = (b0 * p0y + b1 * p1y + b2 * p2y + b3 * p3y) - py
    dist2 = diff_x * diff_x + diff_y * diff_y
    max_idx = int(np.argmax(dist2))
    max_dist = math.sqrt(float(dist2[max_idx]))

    d0x, d0y = 3.0 * (p1x - p0x), 3.0 * (p1y - p0y)
    d1x, d1y = 3.0 * (p2x - p1x), 3.0 * (p2y - p1y)
    d2x, d2y = 3.0 * (p3x - p2x), 3.0 * (p3y - p2y)
    ou2 = 2.0 * om_u * u
    q1x = om_u2 * d0x + ou2 * d1x + u2 * d2x
    q1y = om_u2 * d0y + ou2 * d1y + u2 * d2y

    dd0x, dd0y = 6.0 * (p2x - 2.0 * p1x + p0x), 6.0 * (p2y - 2.0 * p1y + p0y)
    dd1x, dd1y = 6.0 * (p3x - 2.0 * p2x + p1x), 6.0 * (p3y - 2.0 * p2y + p1y)
    q2x = om_u * dd0x + u * dd1x
    q2y = om_u * dd0y + u * dd1y

    num = diff_x * q1x + diff_y * q1y
    den = (q1x * q1x + q1y * q1y) + (diff_x * q2x + diff_y * q2y)
    safe = np.abs(den) >= 1e-12
    new_u = u.copy()
    new_u[safe] = np.clip(u[safe] - num[safe] / den[safe], 0.0, 1.0)
    new_u[0] = 0.0
    new_u[-1] = 1.0
    return max_dist, max_idx, new_u


def _fit_single_bezier_np(
    pts: np.ndarray,
    t1: np.ndarray,
    t2: np.ndarray,
    u: np.ndarray,
    total_len: float,
) -> CubicBezier:
    p0x, p0y = float(pts[0, 0]), float(pts[0, 1])
    p3x, p3y = float(pts[-1, 0]), float(pts[-1, 1])
    p1x, p1y, p2x, p2y = _fit_single_bezier_raw(
        p0x, p0y, p3x, p3y, pts[:, 0], pts[:, 1],
        float(t1[0]), float(t1[1]), float(t2[0]), float(t2[1]), u, total_len,
    )
    return CubicBezier((p0x, p0y), (p1x, p1y), (p2x, p2y), (p3x, p3y))


def _eval_and_reparam_np(bez: CubicBezier, pts: np.ndarray, u: np.ndarray) -> Tuple[float, int, np.ndarray]:
    return _eval_and_reparam_raw(
        bez.p0[0], bez.p0[1], bez.p1[0], bez.p1[1],
        bez.p2[0], bez.p2[1], bez.p3[0], bez.p3[1],
        pts[:, 0], pts[:, 1], u,
    )


def _fit_cubic_bezier_recursive_raw(
    px: np.ndarray,
    py: np.ndarray,
    dists: np.ndarray,
    epsilon_mm: float,
    t1x: float,
    t1y: float,
    t2x: float,
    t2y: float,
) -> List[CubicBezier]:
    n = len(px)
    p0x, p0y = float(px[0]), float(py[0])
    p3x, p3y = float(px[-1]), float(py[-1])
    if n <= 2:
        dx3, dy3 = (p3x - p0x) / 3.0, (p3y - p0y) / 3.0
        return [CubicBezier((p0x, p0y), (p0x + dx3, p0y + dy3), (p3x - dx3, p3y - dy3), (p3x, p3y))]

    total_len = float(dists[-1] - dists[0])
    if total_len <= 1e-5:
        return [CubicBezier((p0x, p0y), (p0x, p0y), (p3x, p3y), (p3x, p3y))]

    u = (dists - dists[0]) / total_len
    p1x, p1y, p2x, p2y = _fit_single_bezier_raw(
        p0x, p0y, p3x, p3y, px, py, t1x, t1y, t2x, t2y, u, total_len
    )
    for _ in range(3):
        max_dist, split_idx, new_u = _eval_and_reparam_raw(
            p0x, p0y, p1x, p1y, p2x, p2y, p3x, p3y, px, py, u
        )
        if max_dist <= epsilon_mm:
            return [CubicBezier((p0x, p0y), (p1x, p1y), (p2x, p2y), (p3x, p3y))]
        u = new_u
        p1x, p1y, p2x, p2y = _fit_single_bezier_raw(
            p0x, p0y, p3x, p3y, px, py, t1x, t1y, t2x, t2y, u, total_len
        )

    max_dist, split_idx, _ = _eval_and_reparam_raw(
        p0x, p0y, p1x, p1y, p2x, p2y, p3x, p3y, px, py, u
    )
    if max_dist <= epsilon_mm:
        return [CubicBezier((p0x, p0y), (p1x, p1y), (p2x, p2y), (p3x, p3y))]

    split_idx = max(1, min(split_idx, n - 2))
    tsx, tsy = _norm_xy(float(px[split_idx + 1] - px[split_idx - 1]), float(py[split_idx + 1] - py[split_idx - 1]))
    return (
        _fit_cubic_bezier_recursive_raw(
            px[: split_idx + 1], py[: split_idx + 1], dists[: split_idx + 1], epsilon_mm, t1x, t1y, tsx, tsy
        )
        + _fit_cubic_bezier_recursive_raw(
            px[split_idx:], py[split_idx:], dists[split_idx:], epsilon_mm, tsx, tsy, t2x, t2y
        )
    )


def _fit_cubic_bezier_recursive_np(
    pts: np.ndarray,
    epsilon_mm: float,
    t1: Optional[np.ndarray] = None,
    t2: Optional[np.ndarray] = None,
    pre_dists: Optional[np.ndarray] = None,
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

    px, py = pts[:, 0], pts[:, 1]
    if t1 is None:
        t1x, t1y = _norm_xy(
            float(-3.0 * px[0] + 4.0 * px[1] - px[2]) if n >= 3 else float(px[1] - px[0]),
            float(-3.0 * py[0] + 4.0 * py[1] - py[2]) if n >= 3 else float(py[1] - py[0]),
        )
    else:
        t1x, t1y = float(t1[0]), float(t1[1])
    if t2 is None:
        t2x, t2y = _norm_xy(
            float(3.0 * px[-1] - 4.0 * px[-2] + px[-3]) if n >= 3 else float(px[-1] - px[-2]),
            float(3.0 * py[-1] - 4.0 * py[-2] + py[-3]) if n >= 3 else float(py[-1] - py[-2]),
        )
    else:
        t2x, t2y = float(t2[0]), float(t2[1])

    if pre_dists is None:
        diffs = np.diff(pts, axis=0)
        ds = np.hypot(diffs[:, 0], diffs[:, 1])
        pre_dists = np.concatenate([[0.0], np.cumsum(ds)])
    return _fit_cubic_bezier_recursive_raw(px, py, pre_dists, epsilon_mm, t1x, t1y, t2x, t2y)


def zhang_suen_thinning(binary_image: np.ndarray) -> np.ndarray:
    """
    Vectorized Zhang-Suen morphological thinning algorithm.
    binary_image: 2D uint8 array where 1 = foreground (stroke), 0 = background.
    Returns 2D uint8 array with 1-pixel-wide centerline skeleton (0 and 1).
    Uses active-coordinate sparse indexing when sparse or on large frames for speed.
    """
    img = binary_image.copy().astype(np.uint8)
    h, w = img.shape[:2]
    padded = np.pad(img, 1, mode="constant", constant_values=0)

    nnz = int(np.count_nonzero(img))
    if nnz == 0:
        return img

    if (h * w > 250000) or (nnz < 0.35 * h * w):
        ys, xs = np.nonzero(padded[1:-1, 1:-1])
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
    sk = (skeleton > 0).astype(np.uint8)
    ys_n, xs_n = np.nonzero(sk)
    if ys_n.size == 0:
        return G

    G.add_nodes_from(zip(ys_n.tolist(), xs_n.tolist()))

    edges: List[Tuple[Tuple[int, int], Tuple[int, int], float]] = []
    # 1. Orthogonal neighbors (4-connectivity)
    yh, xh = np.nonzero(sk[:, :-1] & sk[:, 1:])
    if yh.size > 0:
        edges.extend(((y, x), (y, x + 1), 1.0) for y, x in zip(yh.tolist(), xh.tolist()))

    yv, xv = np.nonzero(sk[:-1, :] & sk[1:, :])
    if yv.size > 0:
        edges.extend(((y, x), (y + 1, x), 1.0) for y, x in zip(yv.tolist(), xv.tolist()))

    # 2. Diagonal neighbors: only connect if NEITHER orthogonal neighbor exists
    yd, xd = np.nonzero(sk[:-1, :-1] & sk[1:, 1:] & (sk[:-1, 1:] == 0) & (sk[1:, :-1] == 0))
    if yd.size > 0:
        edges.extend(((y, x), (y + 1, x + 1), 1.4142) for y, x in zip(yd.tolist(), xd.tolist()))

    yl, xl = np.nonzero(sk[:-1, 1:] & sk[1:, :-1] & (sk[:-1, :-1] == 0) & (sk[1:, 1:] == 0))
    if yl.size > 0:
        edges.extend(((y, x + 1), (y + 1, x), 1.4142) for y, x in zip(yl.tolist(), xl.tolist()))

    if edges:
        G.add_weighted_edges_from(edges)

    return G


def prune_spurs(G: nx.Graph, max_spur_length_px: float, ss_factor: float = 1.0) -> nx.Graph:
    """
    Prunes dead-end spur branches of length <= max_spur_length_px that terminate at a junction (degree >= 3).
    Protects small connected components (e.g. punctuation, glyphs, short strokes) from spur erosion.
    """
    if max_spur_length_px <= 0.0:
        return G

    H = G.copy()
    adj = H._adj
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

    endpoints = [n for n, nbrs in adj.items() if len(nbrs) == 1 and n not in protected_nodes]

    while endpoints:
        next_candidates: Set[Tuple[int, int]] = set()

        for ep in endpoints:
            nbr_dict = adj.get(ep)
            if nbr_dict is None or len(nbr_dict) != 1:
                continue

            path = [ep]
            cur = ep
            length = 0.0
            prev = None

            while True:
                cur_nbrs = adj[cur]
                nxt = None
                for nbr in cur_nbrs:
                    if nbr != prev:
                        nxt = nbr
                        break
                if nxt is None:
                    break

                length += cur_nbrs[nxt].get("weight", 1.0)
                path.append(nxt)
                prev = cur
                cur = nxt

                if len(adj[cur]) != 2:
                    break

            cur_nbrs = adj.get(cur)
            if cur_nbrs is not None and len(cur_nbrs) >= 3 and length <= max_spur_length_px:
                for node_to_remove in path[:-1]:
                    if node_to_remove in adj and node_to_remove not in protected_nodes:
                        H.remove_node(node_to_remove)
                next_candidates.add(cur)

        if not next_candidates:
            break
        endpoints = [
            n for n in next_candidates
            if n in adj and len(adj[n]) == 1 and n not in protected_nodes
        ]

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
            dot_half = max(0.14, 0.17 * ss_factor)
            strokes.append([(float(n[1] - dot_half), float(n[0])), (float(n[1] + dot_half), float(n[0]))])
            continue

        subG = G.subgraph(comp_nodes).copy()
        s_adj = subG._adj
        special_nodes = [n for n, nbrs in s_adj.items() if len(nbrs) != 2]

        if not special_nodes:
            # Pure cycle (closed loop with all degree-2 nodes)
            start_node = next(iter(s_adj))
            path = [start_node]
            cur = start_node
            prev = None

            while True:
                nxt = None
                for nbr in s_adj[cur]:
                    if nbr != prev:
                        nxt = nbr
                        break
                if nxt is None:
                    break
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
            for v in s_adj[u]:
                if is_edge_visited(u, v):
                    continue

                path = [u, v]
                mark_edge(u, v)
                cur = v
                prev = u

                while len(s_adj[cur]) == 2:
                    nxt = None
                    for nbr in s_adj[cur]:
                        if nbr != prev:
                            nxt = nbr
                            break
                    if nxt is None or is_edge_visited(cur, nxt):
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
            subH.add_edges_from(remaining_edges)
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
        sub_skel = thin_fn(sub_mask)
        if not np.any(sub_skel):
            # Parallel sub-iteration thinning can erase small even-width symmetric blobs (e.g. periods & 'i' dots at 2x-4x)
            ys_c, xs_c = np.nonzero(sub_mask)
            sub_skel[int(round(float(np.mean(ys_c)))), int(round(float(np.mean(xs_c))))] = 1
        skel[y0:y1, x0:x1] |= sub_skel
    return skel, num_labels, labels, stats


def _trace_asymptotic_dir(
    G: nx.Graph,
    start_node: Tuple[int, int],
    first_step: Tuple[int, int],
    ss_factor: float = 1.0,
) -> Tuple[float, float]:
    """Traces outward along a skeleton branch skipping the inner junction neck to estimate true ray direction."""
    adj = G._adj
    pts = [start_node, first_step]
    cur, prev = first_step, start_node
    steps = max(7, int(round(5.0 * ss_factor)))
    for _ in range(steps - 1):
        nbr_dict = adj[cur]
        if len(nbr_dict) != 2:
            break
        nxt = None
        for n in nbr_dict:
            if n != prev:
                nxt = n
                break
        if nxt is None:
            break
        prev, cur = cur, nxt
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
    adj = G._adj
    merged_bridges = []
    used_nodes: Set[Tuple[int, int]] = set()

    for u in [n for n, nbrs in adj.items() if len(nbrs) == 3]:
        if u in used_nodes:
            continue
        for nb in list(adj[u]):
            path = [u, nb]
            cur, prev = nb, u
            plen = adj[u][nb].get("weight", 1.0)
            max_bridge = max(4.0 * ss_factor, 2.8 * float(dt_map[u[0], u[1]]) + 2.0 * ss_factor)
            while len(adj[cur]) == 2 and plen <= max_bridge:
                nxt = None
                cur_nbrs = adj[cur]
                for x in cur_nbrs:
                    if x != prev:
                        nxt = x
                        break
                if nxt is None:
                    break
                plen += cur_nbrs[nxt].get("weight", 1.0)
                path.append(nxt)
                prev, cur = cur, nxt
            v = cur
            if v == u or v in used_nodes or len(adj[v]) != 3 or plen > max_bridge:
                continue
            ext_u = [x for x in adj[u] if x != path[1]]
            ext_v = [x for x in adj[v] if x != path[-2]]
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
            cur_nbrs = adj[cur]
            if cur in skip_nodes or len(cur_nbrs) != 2:
                break
            nxt = None
            for n in cur_nbrs:
                if n != prev:
                    nxt = n
                    break
            if nxt is None:
                break
            if (cur, nxt) in visited_edges and (cur, nxt) not in jump_at:
                break
            visited_edges.add((cur, nxt))
            visited_edges.add((nxt, cur))
            prev, cur = cur, nxt
        return pts_xy

    for u in [n for n, nbrs in adj.items() if n not in skip_nodes and len(nbrs) != 2]:
        for nb in adj[u]:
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
            dot_half = max(0.14, 0.17 * ss_factor)
            strokes.append([(float(n[1] - dot_half), float(n[0])), (float(n[1] + dot_half), float(n[0]))])
            continue
        subG = G.subgraph(comp)
        sub_adj = subG._adj
        for u, v in subG.edges():
            if (u, v) not in visited_edges:
                path = [u, v]
                visited_edges.add((u, v))
                visited_edges.add((v, u))
                cur, prev = v, u
                while True:
                    nxt = None
                    for nbr in sub_adj[cur]:
                        if nbr != prev:
                            nxt = nbr
                            break
                    if nxt is None:
                        break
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
    where beneficial to minimize pen-up rapid air transit distance (NumPy vectorized).
    """
    if not strokes:
        return []

    remaining = [list(s) for s in strokes if len(s) >= 1]
    n = len(remaining)
    if n <= 1:
        return remaining

    starts = np.array([s[0] for s in remaining], dtype=np.float64)
    ends = np.array([s[-1] for s in remaining], dtype=np.float64)
    alive = np.ones(n, dtype=bool)
    ordered: List[List[Tuple[float, float]]] = []
    cx, cy = float(start_pos[0]), float(start_pos[1])

    for _ in range(n):
        d_start = (starts[:, 0] - cx) ** 2 + (starts[:, 1] - cy) ** 2
        d_end = (ends[:, 0] - cx) ** 2 + (ends[:, 1] - cy) ** 2
        d_start[~alive] = 1e30
        d_end[~alive] = 1e30

        idx_s = int(np.argmin(d_start))
        idx_e = int(np.argmin(d_end))
        if d_start[idx_s] <= d_end[idx_e]:
            best_idx = idx_s
            best_reversed = False
        else:
            best_idx = idx_e
            best_reversed = True

        alive[best_idx] = False
        chosen = remaining[best_idx]
        if best_reversed:
            chosen.reverse()

        ordered.append(chosen)
        cx, cy = float(chosen[-1][0]), float(chosen[-1][1])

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
    w_lim = float(w - 1)
    h_lim = float(h - 1)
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
        pts = np.asarray(st, dtype=np.float64)
        if is_closed:
            px, py = st[0]
            ix = min(w - 1, max(0, int(round(px))))
            iy = min(h - 1, max(0, int(round(py))))
            sx = float(np.clip(px + dx_map[iy, ix], 0.0, w - 1.0))
            sy = float(np.clip(py + dy_map[iy, ix], 0.0, h - 1.0))
            out[0] = (sx, sy)
            out.append((sx, sy))
            src = pts[:-1]
            ix = np.clip(np.rint(src[:, 0]).astype(np.intp), 0, w - 1)
            iy = np.clip(np.rint(src[:, 1]).astype(np.intp), 0, h - 1)
            sx = np.clip(src[:, 0] + dx_map[iy, ix], 0.0, w_lim).tolist()
            sy = np.clip(src[:, 1] + dy_map[iy, ix], 0.0, h_lim).tolist()
            out = list(zip(sx, sy))
            out.append(out[0])
        else:
            mid = pts[1:-1]
            ix = np.clip(np.rint(mid[:, 0]).astype(np.intp), 0, w - 1)
            iy = np.clip(np.rint(mid[:, 1]).astype(np.intp), 0, h - 1)
            sx = np.clip(mid[:, 0] + dx_map[iy, ix], 0.0, w_lim).tolist()
            sy = np.clip(mid[:, 1] + dy_map[iy, ix], 0.0, h_lim).tolist()
            out = [st[0]]
            out.extend(zip(sx, sy))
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
            v1 = core - np.roll(core, k_win, axis=0)
            v2 = np.roll(core, -k_win, axis=0) - core
            l1 = np.hypot(v1[:, 0], v1[:, 1])
            l2 = np.hypot(v2[:, 0], v2[:, 1])
            valid = (l1 > 0.3) & (l2 > 0.3)
            if np.any(valid):
                v_idx = np.flatnonzero(valid)
                dots = (v1[v_idx, 0] * v2[v_idx, 0] + v1[v_idx, 1] * v2[v_idx, 1]) / (l1[v_idx] * l2[v_idx])
                c_mask = dots < cos_thresh
                if np.any(c_mask):
                    candidates.extend(zip(v_idx[c_mask].tolist(), dots[c_mask].tolist()))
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
        v1 = pts_arr[k_win : n - k_win] - pts_arr[: n - 2 * k_win]
        v2 = pts_arr[2 * k_win : n] - pts_arr[k_win : n - k_win]
        l1 = np.hypot(v1[:, 0], v1[:, 1])
        l2 = np.hypot(v2[:, 0], v2[:, 1])
        valid = (l1 > 0.3) & (l2 > 0.3)
        if np.any(valid):
            v_idx = np.flatnonzero(valid)
            dots = (v1[v_idx, 0] * v2[v_idx, 0] + v1[v_idx, 1] * v2[v_idx, 1]) / (l1[v_idx] * l2[v_idx])
            c_mask = dots < cos_thresh
            if np.any(c_mask):
                candidates.extend(zip((v_idx[c_mask] + k_win).tolist(), dots[c_mask].tolist()))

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
    w0 = float(w.sum()) + 1e-6
    wds = w * ds
    wds2 = wds * ds
    s1 = float(wds.sum())
    s2 = float(wds2.sum()) + 1e-6
    s3 = float(wds2.dot(ds))
    s4 = float((wds2 * ds).dot(ds)) + 1e-6

    bx0 = float(w.dot(px))
    bx1 = float(wds.dot(px))
    bx2 = float(wds2.dot(px))
    by0 = float(w.dot(py))
    by1 = float(wds.dot(py))
    by2 = float(wds2.dot(py))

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


def _solve_3x3_quadratic_batch(
    w: np.ndarray, ds: np.ndarray, px: np.ndarray, py: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Batched closed-form analytic solver for symmetric 3x3 weighted quadratic regression."""
    w0 = w.sum(axis=1) + 1e-6
    wds = w * ds
    wds2 = wds * ds
    s1 = wds.sum(axis=1)
    s2 = wds2.sum(axis=1) + 1e-6
    s3 = (wds2 * ds).sum(axis=1)
    s4 = (wds2 * (ds * ds)).sum(axis=1) + 1e-6

    bx0 = (w * px).sum(axis=1)
    bx1 = (wds * px).sum(axis=1)
    bx2 = (wds2 * px).sum(axis=1)
    by0 = (w * py).sum(axis=1)
    by1 = (wds * py).sum(axis=1)
    by2 = (wds2 * py).sum(axis=1)

    c00 = s2 * s4 - s3 * s3
    c01 = -(s1 * s4 - s2 * s3)
    c02 = s1 * s3 - s2 * s2
    det = w0 * c00 + s1 * c01 + s2 * c02
    ok = np.abs(det) >= 1e-10
    inv_det = 1.0 / np.where(ok, det, 1.0)
    c11 = w0 * s4 - s2 * s2
    c12 = -(w0 * s3 - s1 * s2)
    c22 = w0 * s2 - s1 * s1

    b0x = (c00 * bx0 + c01 * bx1 + c02 * bx2) * inv_det
    b1x = (c01 * bx0 + c11 * bx1 + c12 * bx2) * inv_det
    b2x = (c02 * bx0 + c12 * bx1 + c22 * bx2) * inv_det
    b0y = (c00 * by0 + c01 * by1 + c02 * by2) * inv_det
    b1y = (c01 * by0 + c11 * by1 + c12 * by2) * inv_det
    b2y = (c02 * by0 + c12 * by1 + c22 * by2) * inv_det
    return ok, b0x, b1x, b2x, b0y, b1y, b2y


def _irls_consensus_smooth(
    seg_arr: np.ndarray,
    smoothness: float,
    is_pure_closed_loop: bool = False,
) -> np.ndarray:
    """
    Fits a local consensus quadratic polynomial per window using 2-iteration
    Iteratively Reweighted Least Squares (Tukey biweight outlier rejection).
    Uses a fast vectorized [0.22, 0.56, 0.22] pass on short low-smoothness micro-strokes.
    Uses a fast vectorized [0.18, 0.64, 0.18] pass on short low-smoothness micro-strokes
    and batched sliding-window normal equations on general segments.
    """
    n = len(seg_arr)
    if n < 5 or smoothness <= 0.0:
        return seg_arr.copy()

    if smoothness <= 0.12:
        out = seg_arr.copy()
        if is_pure_closed_loop and n >= 6:
            core = seg_arr[:-1]
            core = 0.18 * np.roll(core, 1, axis=0) + 0.64 * core + 0.18 * np.roll(core, -1, axis=0)
            return np.vstack([core, core[0:1]])
        out[1:-1] = 0.18 * out[:-2] + 0.64 * out[1:-1] + 0.18 * out[2:]
        return out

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

    m_cnt = idx_end - idx_start
    if m_cnt <= 0:
        return np.vstack([out_core, out_core[0:1]]) if is_pure_closed_loop else out_core

    max_drift = max(1.0, 2.5 * smoothness + 0.5)
    ext_x, ext_y = ext[:, 0], ext[:, 1]
    n_ext = len(ext_s)
    idxs_all = np.arange(idx_start, idx_end, dtype=np.intp)
    lo_all = np.searchsorted(ext_s, ext_s[idx_start:idx_end] - radius_s, side="left")
    hi_all = np.searchsorted(ext_s, ext_s[idx_start:idx_end] + radius_s, side="right")

    chunk = 512
    for c0 in range(0, m_cnt, chunk):
        c1 = min(m_cnt, c0 + chunk)
        ic = idxs_all[c0:c1]
        loc = lo_all[c0:c1]
        hic = hi_all[c0:c1]
        enough = (hic - loc) >= 5
        if not np.any(enough):
            continue
        ic = ic[enough]
        loc = loc[enough]
        hic = hic[enough]
        ml = int(np.max(ic - loc))
        mr = int(np.max(hic - ic - 1))
        if ml + mr + 1 > 256:
            for idx_k, lo_k, hi_k in zip(ic.tolist(), loc.tolist(), hic.tolist()):
                ds_k = ext_s[lo_k:hi_k] - ext_s[idx_k]
                px_k, py_k = ext_x[lo_k:hi_k], ext_y[lo_k:hi_k]
                wg = np.exp(inv_2sig2 * (ds_k * ds_k))
                f1 = _solve_3x3_quadratic(wg, ds_k, px_k, py_k)
                if f1 is None:
                    continue
                b0x, b1x, b2x, b0y, b1y, b2y = f1
                r1 = np.hypot(px_k - (b0x + b1x * ds_k + b2x * (ds_k * ds_k)), py_k - (b0y + b1y * ds_k + b2y * (ds_k * ds_k)))
                ur = np.minimum(1.0, r1 * inv_25tau)
                wf = wg * ((1.0 - ur * ur) ** 2)
                pxf, pyf = b0x, b0y
                if np.sum(wf > 1e-4) >= 4:
                    f2 = _solve_3x3_quadratic(wf, ds_k, px_k, py_k)
                    if f2 is not None:
                        pxf, pyf = f2[0], f2[3]
                dx_s, dy_s = pxf - ext_x[idx_k], pyf - ext_y[idx_k]
                sl = math.hypot(dx_s, dy_s)
                if sl > max_drift:
                    sc = max_drift / sl
                    pxf = ext_x[idx_k] + dx_s * sc
                    pyf = ext_y[idx_k] + dy_s * sc
                oi = (idx_k - pad_k) if is_pure_closed_loop else idx_k
                out_core[oi, 0] = pxf
                out_core[oi, 1] = pyf
            continue

        offs = np.arange(-ml, mr + 1, dtype=np.intp)
        g_idx = ic[:, None] + offs[None, :]
        valid = (g_idx >= loc[:, None]) & (g_idx < hic[:, None])
        g_safe = np.clip(g_idx, 0, n_ext - 1)
        ds = ext_s[g_safe] - ext_s[ic][:, None]
        px = ext_x[g_safe]
        py = ext_y[g_safe]
        w_gauss = np.where(valid, np.exp(inv_2sig2 * (ds * ds)), 0.0)

        ok1, b0x, b1x, b2x, b0y, b1y, b2y = _solve_3x3_quadratic_batch(w_gauss, ds, px, py)
        if not np.any(ok1):
            continue
        pred_x = b0x[:, None] + b1x[:, None] * ds + b2x[:, None] * (ds * ds)
        pred_y = b0y[:, None] + b1y[:, None] * ds + b2y[:, None] * (ds * ds)
        res1 = np.hypot(px - pred_x, py - pred_y)

        u_r = np.minimum(1.0, res1 * inv_25tau)
        w_final = np.where(valid, w_gauss * ((1.0 - u_r * u_r) ** 2), 0.0)

        px_fit = b0x.copy()
        py_fit = b0y.copy()
        do2 = np.sum(w_final > 1e-4, axis=1) >= 4
        if np.any(do2):
            ok2, b0x2, _, _, b0y2, _, _ = _solve_3x3_quadratic_batch(w_final[do2], ds[do2], px[do2], py[do2])
            idx_do2 = np.flatnonzero(do2)[ok2]
            px_fit[idx_do2] = b0x2[ok2]
            py_fit[idx_do2] = b0y2[ok2]

        ox = ext_x[ic]
        oy = ext_y[ic]
        dx_s = px_fit - ox
        dy_s = py_fit - oy
        shift_len = np.hypot(dx_s, dy_s)
        over = shift_len > max_drift
        if np.any(over):
            sc = max_drift / shift_len[over]
            px_fit[over] = ox[over] + dx_s[over] * sc
            py_fit[over] = oy[over] + dy_s[over] * sc

        out_idx = (ic[ok1] - pad_k) if is_pure_closed_loop else ic[ok1]
        out_core[out_idx, 0] = px_fit[ok1]
        out_core[out_idx, 1] = py_fit[ok1]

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
    corner_cos_thresh: float = 0.55,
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
            allow_primitive_snap = False
            cos_thresh = corner_cos_thresh
        elif bbox_diag_1x < 34.0 or arc_len_1x < 36.0:
            eff_smooth = min(smoothness, 0.20)
            k_win_override = max(2, min(4, int(round(1.4 * ss_factor))))
            drift_cap = 0.28 if mode == "outline" else 0.48
            allow_primitive_snap = snap_primitives and (arc_len_1x >= 18.0)
            cos_thresh = corner_cos_thresh
        else:
            eff_smooth = smoothness
            k_win_override = None
            drift_cap = 1.8
            allow_primitive_snap = snap_primitives
            cos_thresh = corner_cos_thresh

        corners = _find_macro_corners(pts_arr, is_closed, cos_thresh=cos_thresh, k_win_override=k_win_override)

        def _process_segment(seg: np.ndarray, is_pure_loop: bool) -> np.ndarray:
            seg_1x = seg / ss_factor
            if ss_factor >= 2.0 and len(seg_1x) > 10:
                min_step = 0.55 if bbox_diag_1x >= 20.0 else 0.42
                d_s = np.hypot(np.diff(seg_1x[:, 0]), np.diff(seg_1x[:, 1]))
                keep = [0]
                acc = 0.0
                for ii, dd in enumerate(d_s):
                    acc += float(dd)
                    if acc >= min_step:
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


def _sharpen_1px_crossbar_tips(
    target_ss: np.ndarray,
    fg_1x: np.ndarray,
    bg_1x: np.ndarray,
    ss: int,
    dpi_scale: float,
) -> None:
    """
    Trims Lanczos4 pyramid bloat around 1px horizontal crossbar tips ('t', 'f', '+')
    on glyph-sized components at ss >= 3 so parallel thinning preserves crossbars.
    """
    if ss < 3 or not np.any(target_ss) or not np.any(fg_1x):
        return
    h1, w1 = fg_1x.shape[:2]
    nr1, lr1, sr1, _ = cv2.connectedComponentsWithStats(fg_1x.astype(np.uint8), connectivity=8)
    lim_w = max(60, int(round(65.0 * dpi_scale)))
    lim_h = max(36, int(round(40.0 * dpi_scale)))
    kg1 = (sr1[:, cv2.CC_STAT_WIDTH] <= lim_w) & (sr1[:, cv2.CC_STAT_HEIGHT] <= lim_h)
    kg1[0] = False
    if not np.any(kg1):
        return
    m1_g = kg1[lr1].astype(np.uint8)
    pr = np.pad(m1_g, 1, mode="constant", constant_values=0)
    rc = pr[1:-1, 1:-1]
    ru, rd = pr[:-2, 1:-1], pr[2:, 1:-1]
    rl, rr = pr[1:-1, :-2], pr[1:-1, 2:]
    t_stem = (rc == 1) & (ru == 1) & (rd == 1)
    pt = np.pad(t_stem, 1, mode="constant", constant_values=False)
    ridge_h1 = (rc == 1) & (ru == 0) & (rd == 0) & (((rl == 0) & pt[1:-1, 2:]) | ((rr == 0) & pt[1:-1, :-2]))
    if not np.any(ridge_h1):
        return
    up_rh = cv2.resize(ridge_h1.astype(np.uint8), (w1 * ss, h1 * ss), interpolation=cv2.INTER_NEAREST) > 0
    row_mod = np.arange(h1 * ss, dtype=np.int32)[:, None] % ss
    trim_self = up_rh & ((row_mod == 0) | (row_mod == (ss - 1)))
    above_bloat = np.pad(ridge_h1[1:, :], ((0, 1), (0, 0)), constant_values=False) & bg_1x
    below_bloat = np.pad(ridge_h1[:-1, :], ((1, 0), (0, 0)), constant_values=False) & bg_1x
    up_ab = cv2.resize(above_bloat.astype(np.uint8), (w1 * ss, h1 * ss), interpolation=cv2.INTER_NEAREST) > 0
    up_bl = cv2.resize(below_bloat.astype(np.uint8), (w1 * ss, h1 * ss), interpolation=cv2.INTER_NEAREST) > 0
    target_ss[trim_self | (up_ab & (row_mod == (ss - 1))) | (up_bl & (row_mod == 0))] = 0


def _fill_enclosed_small_holes(mask: np.ndarray, max_hole_area: int) -> np.ndarray:
    """Fills enclosed background holes <= max_hole_area without filling holes touching image borders."""
    if not np.any(mask):
        return mask
    out = mask.copy()
    inv = (1 - mask).astype(np.uint8)
    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    h, w = mask.shape[:2]
    for i in range(1, n_lbl):
        x, y, cw, ch, area = stats[i]
        if x == 0 or y == 0 or (x + cw) >= w or (y + ch) >= h:
            continue
        if area <= max_hole_area:
            out[y : y + ch, x : x + cw][lbl[y : y + ch, x : x + cw] == i] = 1
    return out


def _extract_closed_contours_px(
    mask: np.ndarray,
    min_perim: float,
    min_area: float,
    max_internal_hole: float,
) -> List[List[Tuple[float, float]]]:
    """Extracts hierarchy-aware closed contours from binary mask in pixel coordinates."""
    strokes: List[List[Tuple[float, float]]] = []
    if not np.any(mask):
        return strokes
    padded = cv2.copyMakeBorder(mask.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cnts, hier = cv2.findContours(padded, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None or not cnts:
        return strokes
    h_arr = hier[0]
    for i, c in enumerate(cnts):
        if len(c) < 3:
            continue
        per = cv2.arcLength(c, True)
        ar = cv2.contourArea(c)
        if per < min_perim and ar < min_area:
            continue
        parent = int(h_arr[i][3])
        if parent != -1 and ar < max_internal_hole:
            continue
        pts = [(float(p[0][0] - 1), float(p[0][1] - 1)) for p in c]
        if pts[0] != pts[-1]:
            pts.append(pts[0])
        strokes.append(pts)
    return strokes


def _trace_skeleton_layer(
    mask: np.ndarray,
    guide_gray: np.ndarray,
    is_invert_guide: bool,
    thinning_algorithm: str,
    max_spur_px: float,
    ss_factor: float,
    smoothness: float,
    snap_primitives: bool,
    subpixel_refine: bool,
    extract_bullets: bool = True,
) -> List[List[Tuple[float, float]]]:
    """Runs component-level thinning, graph cleanup, unpinching, and consensus reconstruction."""
    if not np.any(mask):
        return []
    dt_map = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    skeleton, num_lbl, labels_cc, stats_cc = _thin_by_components(mask, thinning_algorithm)
    extra_features: List[List[Tuple[float, float]]] = []
    if extract_bullets:
        skeleton, extra_features = _extract_bullets_and_arrowheads(
            mask, skeleton, dt_map, num_lbl, labels_cc, stats_cc, ss_factor=ss_factor
        )
    G = build_clean_skeleton_graph(skeleton)
    G_pruned = prune_spurs(G, max_spur_length_px=max_spur_px, ss_factor=ss_factor)
    raw = _unpinch_and_decompose_skeleton_graph(G_pruned, dt_map, ss_factor=ss_factor)
    if extra_features:
        raw.extend(extra_features)
    if not raw:
        return []
    return reconstruct_consensus_strokes(
        raw,
        guide_gray,
        is_invert=is_invert_guide,
        mode="centerline",
        smoothness=smoothness,
        snap_primitives=snap_primitives,
        subpixel_refine=subpixel_refine,
        ss_factor=ss_factor,
    )


class ImageVectorizer:
    """
    Dual-mode image vectorization engine for CNC Handwriting Studio.
    Supports Mode B: Centerline Tracing (skeletonization + multi-layer diagram decomposition)
    and Mode A: Outline Tracing (boundary contours).
    """

    def __init__(self, config: Optional[VectorizationConfig] = None):
        self.config = config or VectorizationConfig()

    def _determine_supersample_factor(self, img_bgr: np.ndarray, cfg: VectorizationConfig) -> int:
        """
        Chooses an adaptive integer super-sampling factor (1..4) by quality tier so fine text,
        thin crossbars, and delicate glyphs (< 32 px) thin and contour-trace cleanly.
        """
        h_px, w_px = img_bgr.shape[:2]
        max_dim = max(h_px, w_px)
        area_px = h_px * w_px
        max_allowed_dim = 2400 if cfg.quality == "extra_high" else (2000 if cfg.quality == "high" else 1600)
        if max_dim > max_allowed_dim:
            return 1
        if area_px >= 1_600_000 and cfg.quality != "standard":
            # Large >=1.6 MP slides/scans already have >=20px glyph heights; 1x avoids 12MP memory/latency spikes
            if cfg.quality == "extra_high" and max_dim <= 1650:
                pass
            else:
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
        micro_glyph_boxes = 0
        for lbl in range(1, num_labels):
            cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area >= 6 and 6 <= ch <= 34 and 2 <= cw <= 50 and area < 0.85 * h_px * w_px:
                small_glyph_boxes += 1
                if ch <= 19:
                    micro_glyph_boxes += 1
                if small_glyph_boxes >= 3 and cfg.quality != "extra_high":
                    if cfg.quality == "standard":
                        return 2 if max_dim <= 1250 else 1
                    return 3 if max_dim <= 1350 else 2

        if cfg.quality == "extra_high" and (micro_glyph_boxes >= 4 or small_glyph_boxes >= 3):
            if cfg.dpi >= 240.0:
                return 2 if max_dim <= 1650 else 1
            if micro_glyph_boxes >= 6 and max_dim <= 680:
                return 4
            if max_dim <= 1650:
                return 3
            return 2

        dt = cv2.distanceTransform(b1, cv2.DIST_L2, 3)
        dt_fg = dt[b1 > 0]
        if len(dt_fg) > 20:
            med_dt = float(np.median(dt_fg))
            if med_dt <= 2.3:
                if cfg.dpi >= 240.0:
                    return 2 if max_dim <= 1650 else 1
                if cfg.quality == "extra_high" and max_dim <= 1650:
                    return 3
                if max_dim <= 1350:
                    return 3 if cfg.quality != "standard" else 2
                if max_dim <= max_allowed_dim:
                    return 2
        if cfg.dpi >= 240.0:
            return 2 if (cfg.quality == "extra_high" and max_dim <= 1400) else 1
        return 2 if (cfg.quality == "extra_high" and max_dim <= 1400) else 1

    @staticmethod
    def _estimate_spatial_background_and_noise(
        img_bgr: np.ndarray, invert_hint: Optional[bool] = None
    ) -> Dict[str, Any]:
        """
        Estimates smooth spatial background surface (Lab + BGR + gray), illumination-normalized
        grayscale, polarity, and background high-frequency MAD noise floor sigma_bg.
        Works uniformly across clean digital pages, shadowed scans, tinted/cream paper, and dark mode.
        """
        bgr_1x = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR) if len(img_bgr.shape) == 2 else img_bgr
        h1, w1 = bgr_1x.shape[:2]
        gray_1x = cv2.cvtColor(bgr_1x, cv2.COLOR_BGR2GRAY) if len(img_bgr.shape) == 3 else bgr_1x
        lab_1x = cv2.cvtColor(bgr_1x, cv2.COLOR_BGR2Lab).astype(np.float32)
        chroma_span_1x = np.max(bgr_1x, axis=2).astype(np.int16) - np.min(bgr_1x, axis=2).astype(np.int16)

        med_gray = float(np.median(gray_1x))
        mean_gray = float(np.mean(gray_1x))
        border_vals = np.concatenate([gray_1x[0, :], gray_1x[-1, :], gray_1x[:, 0], gray_1x[:, -1]])
        med_border = float(np.median(border_vals)) if border_vals.size > 0 else med_gray
        if invert_hint is not None:
            is_light_bg = bool(invert_hint)
        else:
            is_light_bg = bool(med_gray >= 115.0 or (mean_gray > 127.0 and med_border >= 100.0))

        max_dim = max(h1, w1)
        if max_dim >= 24:
            scale_c = min(1.0, 96.0 / float(max_dim))
            cw = max(12, int(round(w1 * scale_c)))
            ch = max(12, int(round(h1 * scale_c)))
            lab_c = cv2.resize(lab_1x, (cw, ch), interpolation=cv2.INTER_AREA)
            chr_c = cv2.resize(chroma_span_1x.astype(np.float32), (cw, ch), interpolation=cv2.INTER_AREA)
            L_c = lab_c[:, :, 0]
            k_bg = max(7, int(round(min(cw, ch) * 0.24)) | 1)
            k_morph = np.ones((k_bg, k_bg), np.uint8)
            if is_light_bg:
                L_env = cv2.dilate(L_c, k_morph)
                dist_L = np.maximum(0.0, L_env - L_c)
            else:
                L_env = cv2.erode(L_c, k_morph)
                dist_L = np.maximum(0.0, L_c - L_env)

            env_chr = chr_c[dist_L <= 12.0]
            base_chr = float(np.percentile(env_chr, 25)) if env_chr.size > 16 else float(np.percentile(chr_c, 25))
            w_l = np.where(dist_L <= 10.0, np.exp(-dist_L / 4.5), 1e-5)
            w_bg = w_l * np.exp(-np.maximum(0.0, chr_c - base_chr - 4.0) / 10.0) + 1e-5
            sig_s = max(2.2, float(min(cw, ch)) * 0.08)
            den_s = cv2.GaussianBlur(w_bg, (0, 0), sigmaX=sig_s)
            bg_lab_c = np.empty_like(lab_c)
            for ch_i in range(3):
                bg_lab_c[:, :, ch_i] = cv2.GaussianBlur(lab_c[:, :, ch_i] * w_bg, (0, 0), sigmaX=sig_s) / np.maximum(
                    den_s, 1e-6
                )
            bg_lab_1x = cv2.resize(bg_lab_c, (w1, h1), interpolation=cv2.INTER_LINEAR)
        else:
            bg_ref = np.median(lab_1x.reshape(-1, 3), axis=0)
            bg_lab_1x = np.broadcast_to(bg_ref, (h1, w1, 3)).astype(np.float32).copy()

        bg_bgr_1x = cv2.cvtColor(np.clip(bg_lab_1x, 0, 255).astype(np.uint8), cv2.COLOR_Lab2BGR)
        bg_gray_1x = cv2.cvtColor(bg_bgr_1x, cv2.COLOR_BGR2GRAY)
        diff_bg_1x = lab_1x - bg_lab_1x
        de_bg_1x = np.sqrt(
            diff_bg_1x[:, :, 0] * diff_bg_1x[:, :, 0]
            + diff_bg_1x[:, :, 1] * diff_bg_1x[:, :, 1]
            + diff_bg_1x[:, :, 2] * diff_bg_1x[:, :, 2]
        )
        dL_bg_1x = diff_bg_1x[:, :, 0]

        bg_cut = max(8.0, float(np.percentile(de_bg_1x, 55)))
        flat_bg = de_bg_1x <= bg_cut
        blur3 = cv2.GaussianBlur(gray_1x.astype(np.float32), (3, 3), 0)
        hp_res = np.abs(gray_1x.astype(np.float32) - blur3)
        if int(np.count_nonzero(flat_bg)) > 50:
            sigma_bg = float(np.median(hp_res[flat_bg])) * 2.1
            bg_std = float(np.std(gray_1x[flat_bg]))
        else:
            sigma_bg = float(np.median(hp_res)) * 2.1
            bg_std = 0.0

        bg_range = float(np.percentile(bg_gray_1x, 90) - np.percentile(bg_gray_1x, 10))
        if is_light_bg:
            if bg_range > 18.0 or float(np.median(bg_gray_1x)) < 238.0:
                norm_gray_1x = np.clip(
                    (gray_1x.astype(np.float32) + 8.0) / np.maximum(24.0, bg_gray_1x.astype(np.float32) + 8.0) * 255.0,
                    0.0,
                    255.0,
                ).astype(np.uint8)
            else:
                norm_gray_1x = gray_1x
        else:
            norm_gray_1x = np.clip(
                np.maximum(0.0, gray_1x.astype(np.float32) - bg_gray_1x.astype(np.float32))
                / np.maximum(40.0, 255.0 - bg_gray_1x.astype(np.float32))
                * 255.0,
                0.0,
                255.0,
            ).astype(np.uint8)

        return {
            "bgr_1x": bgr_1x,
            "gray_1x": gray_1x,
            "lab_1x": lab_1x,
            "chroma_span_1x": chroma_span_1x,
            "is_light_bg": is_light_bg,
            "bg_lab_1x": bg_lab_1x,
            "bg_bgr_1x": bg_bgr_1x,
            "bg_gray_1x": bg_gray_1x,
            "de_bg_1x": de_bg_1x,
            "dL_bg_1x": dL_bg_1x,
            "sigma_bg": sigma_bg,
            "bg_std": bg_std,
            "bg_range": bg_range,
            "norm_gray_1x": norm_gray_1x,
        }

    @staticmethod
    def _extract_outline_contours_vectorized(
        binary_ss: np.ndarray,
        w_ss: int,
        h_ss: int,
        ss_factor: int,
        min_hole_area_px: Optional[float] = None,
    ) -> List[List[Tuple[float, float]]]:
        """Vectorized RETR_CCOMP hierarchy-aware outline contour extractor preserving small glyph counters."""
        if not np.any(binary_ss):
            return []
        padded = cv2.copyMakeBorder(binary_ss, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        contours, hierarchy = cv2.findContours(padded, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if hierarchy is None or len(contours) == 0:
            return []
        h_data = hierarchy[0]
        ss_sq = float(ss_factor * ss_factor)
        hole_min = min_hole_area_px if min_hole_area_px is not None else max(1.5, 0.28 * ss_sq)
        out: List[List[Tuple[float, float]]] = []
        w_lim = float(w_ss - 1)
        h_lim = float(h_ss - 1)
        for idx, cnt in enumerate(contours):
            if len(cnt) < 3:
                continue
            area = cv2.contourArea(cnt)
            perim = cv2.arcLength(cnt, True)
            parent_idx = h_data[idx][3]
            if parent_idx == -1 and perim < 3.0 * ss_factor and area < 1.0 * ss_sq:
                continue
            if parent_idx != -1 and area < hole_min:
                continue
            arr = cnt.reshape(-1, 2).astype(np.float64) - 1.0
            np.clip(arr[:, 0], 0.0, w_lim, out=arr[:, 0])
            np.clip(arr[:, 1], 0.0, h_lim, out=arr[:, 1])
            pts = list(zip(arr[:, 0].tolist(), arr[:, 1].tolist()))
            if len(pts) >= 3:
                if pts[0] != pts[-1]:
                    pts.append(pts[0])
                out.append(pts)
        return out

    def _decompose_multilayer_masks(
        self,
        img_bgr: np.ndarray,
        cfg: VectorizationConfig,
        ss_factor: int,
        mode: Literal["centerline", "outline"],
        bg_info: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Universal multi-layer decomposition separating:
        1) Solid 2D filled plates & shaded headers -> crisp perimeter contours
        2) Reversed/lighter text inside darker/saturated plates -> ss-resolution linear Lab + top-hat
        3) Darker interior text & cell dividers inside ANY light/colored/grey plate -> ss-resolution linear Lab
        4) Thin ink, all-hue colored strokes, uneven-scan strokes -> universal background-normalized masks
        Returns None for plain uniform monochrome inputs with no solid plates or chromatic strokes.
        """
        bg = bg_info or self._estimate_spatial_background_and_noise(img_bgr, cfg.invert_polarity)
        bgr_1x = bg["bgr_1x"]
        h1, w1 = bgr_1x.shape[:2]
        gray_1x = bg["gray_1x"]
        norm_gray_1x = bg["norm_gray_1x"]
        lab_1x = bg["lab_1x"]
        chroma_span_1x = bg["chroma_span_1x"]
        is_light_bg = bg["is_light_bg"]
        de_bg_1x = bg["de_bg_1x"]
        dL_bg_1x = bg["dL_bg_1x"]
        sigma_bg = bg["sigma_bg"]

        de_col_thr = max(25.0, 5.0 * sigma_bg)
        de_fg_thr = max(24.0, 5.0 * sigma_bg)
        color_raw_1x = ((de_bg_1x > de_col_thr) & (chroma_span_1x >= 18)).astype(np.uint8)
        neutral_1x = chroma_span_1x < 18
        light_grey_ratio = float(np.mean((norm_gray_1x >= 170) & (norm_gray_1x <= 238) & neutral_1x)) if is_light_bg else 0.0

        otsu_norm_val, _ = cv2.threshold(
            norm_gray_1x, 0, 255, (cv2.THRESH_BINARY_INV if is_light_bg else cv2.THRESH_BINARY) + cv2.THRESH_OTSU
        )
        if is_light_bg:
            dark_cut = max(90.0, min(float(otsu_norm_val) * 0.90, 148.0))
            dark_raw_1x = ((norm_gray_1x < dark_cut) & (dL_bg_1x < -de_fg_thr)).astype(np.uint8)
            shaded_neu_1x = ((norm_gray_1x >= dark_cut) & (dL_bg_1x < -max(32.0, 5.5 * sigma_bg)) & neutral_1x).astype(np.uint8)
        else:
            light_cut = min(165.0, max(float(otsu_norm_val) * 0.90, 95.0))
            dark_raw_1x = ((norm_gray_1x > light_cut) & (dL_bg_1x > de_fg_thr)).astype(np.uint8)
            shaded_neu_1x = ((norm_gray_1x <= light_cut) & (dL_bg_1x > max(32.0, 5.5 * sigma_bg)) & neutral_1x).astype(np.uint8)
        combined_raw_1x = (color_raw_1x | dark_raw_1x | shaded_neu_1x).astype(np.uint8)

        dpi_scale = max(1.0, min(3.5, cfg.dpi / 110.0))
        core_scale = max(1.0, 0.70 * dpi_scale)
        max_hole_1x = int(round(650.0 * dpi_scale * dpi_scale))

        pre_color_1x = cv2.morphologyEx(color_raw_1x, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        pre_dark_1x = cv2.morphologyEx(dark_raw_1x, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        pre_shaded_1x = cv2.morphologyEx(shaded_neu_1x, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        pre_thick_1x = pre_color_1x | pre_dark_1x | pre_shaded_1x
        dt_raw_1x = cv2.distanceTransform(combined_raw_1x, cv2.DIST_L2, 3)

        def _fill_guarded_holes(raw_mask: np.ndarray, thick_mask: np.ndarray) -> np.ndarray:
            """Fill enclosed holes only when bordering thick fill (prevents filling white table cells)."""
            if not np.any(raw_mask) or not np.any(thick_mask):
                return raw_mask
            inv = (1 - raw_mask).astype(np.uint8)
            nh, lh, sh, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
            if nh <= 1:
                return raw_mask
            h_img, w_img = raw_mask.shape
            k3 = np.ones((3, 3), np.uint8)
            thick_dil = cv2.dilate(thick_mask, np.ones((5, 5), np.uint8))
            out = raw_mask.copy()
            tiny_pin = int(round(20.0 * dpi_scale * dpi_scale))
            cell_guard = int(round(120.0 * dpi_scale * dpi_scale))
            for hl in range(1, nh):
                x, y, bw, bh, area = sh[hl]
                if x == 0 or y == 0 or (x + bw) >= w_img or (y + bh) >= h_img or area > max_hole_1x:
                    continue
                comp = (lh[y - 1 : y + bh + 1, x - 1 : x + bw + 1] == hl).astype(np.uint8)
                ring = cv2.dilate(comp, k3) - comp
                r_px = int(np.count_nonzero(ring))
                if r_px == 0:
                    continue
                hits = int(np.count_nonzero(ring & thick_dil[y - 1 : y + bh + 1, x - 1 : x + bw + 1]))
                if area <= tiny_pin and hits >= 0.65 * float(r_px):
                    out[y : y + bh, x : x + bw][lh[y : y + bh, x : x + bw] == hl] = 1
                elif hits >= 0.78 * float(r_px):
                    if area > cell_guard and hits < 0.88 * float(r_px):
                        hole_dt = float(np.max(cv2.distanceTransform(comp, cv2.DIST_L2, 3)))
                        if hole_dt > 2.4 * dpi_scale:
                            continue
                    out[y : y + bh, x : x + bw][lh[y : y + bh, x : x + bw] == hl] = 1
            return out

        pre_color_guard_1x = cv2.morphologyEx(color_raw_1x, cv2.MORPH_OPEN, np.ones((4, 4), np.uint8))
        pre_dark_guard_1x = cv2.morphologyEx((dark_raw_1x | shaded_neu_1x).astype(np.uint8), cv2.MORPH_OPEN, np.ones((4, 4), np.uint8))
        color_fill_1x = _fill_guarded_holes(color_raw_1x, pre_color_guard_1x)
        dark_fill_1x = _fill_guarded_holes((dark_raw_1x | shaded_neu_1x).astype(np.uint8), pre_dark_guard_1x)
        cand_raw_1x = (color_fill_1x | dark_fill_1x).astype(np.uint8)

        dt_cand_1x = cv2.distanceTransform(cand_raw_1x, cv2.DIST_L2, 3)
        core_dt_thresh = 2.4 * core_scale
        k_rec_sz = max(9, int(round(9.0 * core_scale)) | 1)
        pad_r = k_rec_sz // 2
        cand_core_1x = (dt_cand_1x >= core_dt_thresh).astype(np.uint8)
        solid_plate_1x = np.zeros_like(cand_raw_1x)
        if np.any(cand_core_1x):
            n_c, l_c, s_c, _ = cv2.connectedComponentsWithStats(cand_core_1x, connectivity=8)
            k_reconstruct = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_rec_sz, k_rec_sz))
            for lbl in range(1, n_c):
                x, y, cw, ch, area = s_c[lbl]
                min_dim = min(cw, ch)
                max_dim = max(cw, ch)
                is_compact = (
                    cw >= int(round(11 * core_scale))
                    and ch >= int(round(11 * core_scale))
                    and area >= int(round(90 * core_scale * core_scale))
                )
                is_bar_plate = (
                    min_dim >= max(4, int(round(4.0 * core_scale)))
                    and max_dim >= max(24, int(round(24.0 * core_scale)))
                    and max_dim >= 2.2 * max(1, min_dim)
                    and area >= max(55, int(round(55.0 * core_scale * core_scale)))
                )
                if not (is_compact or is_bar_plate):
                    continue
                x0 = max(0, x - pad_r)
                y0 = max(0, y - pad_r)
                x1 = min(w1, x + cw + pad_r)
                y1 = min(h1, y + ch + pad_r)
                core_roi = (l_c[y0:y1, x0:x1] == lbl).astype(np.uint8)
                core_dt_max = float(np.max(dt_cand_1x[y0:y1, x0:x1][core_roi > 0]))
                req_cand_dt = (4.2 * core_scale) if is_bar_plate else (6.2 * core_scale)
                if core_dt_max < req_cand_dt:
                    continue
                plate_roi = cv2.dilate(core_roi, k_reconstruct) & cand_raw_1x[y0:y1, x0:x1]
                plate_open = cv2.morphologyEx(plate_roi, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                if np.any(plate_open):
                    plate_roi = cv2.dilate(plate_open, np.ones((3, 3), np.uint8)) & plate_roi
                plate_mask = plate_roi > 0
                p_area = int(np.sum(plate_mask))
                req_p_area = int(round((140.0 if is_bar_plate else 280.0) * core_scale * core_scale))
                if p_area < req_p_area:
                    continue
                pre_hits = int(np.sum(pre_thick_1x[y0:y1, x0:x1][plate_mask]))
                raw_hits = int(np.sum(combined_raw_1x[y0:y1, x0:x1][plate_mask]))
                holes_filled = p_area - raw_hits
                raw_dt_max = float(np.max(dt_raw_1x[y0:y1, x0:x1][plate_mask]))
                is_color = int(np.sum(pre_color_1x[y0:y1, x0:x1][plate_mask])) >= (20 if is_bar_plate else 35)
                is_shaded_plate = int(np.sum(pre_shaded_1x[y0:y1, x0:x1][plate_mask])) >= (35 if is_bar_plate else 60)
                if not is_color and not is_shaded_plate and holes_filled < 8:
                    continue
                if float(np.median(de_bg_1x[y0:y1, x0:x1][plate_mask])) < 25.0 and holes_filled < 8:
                    continue
                if mode == "outline" and (not is_color) and (not is_shaded_plate):
                    n_hl_c, _, s_hl_c, _ = cv2.connectedComponentsWithStats(
                        (plate_mask & (combined_raw_1x[y0:y1, x0:x1] == 0)).astype(np.uint8), connectivity=8
                    )
                    small_holes = sum(
                        1 for hl_i in range(1, n_hl_c) if 2 <= int(s_hl_c[hl_i, cv2.CC_STAT_AREA]) <= max_hole_1x
                    )
                    if small_holes < 4:
                        continue
                req_pre = (20 if (is_color or is_shaded_plate) else 55) if is_bar_plate else (35 if (is_color or is_shaded_plate) else 85)
                req_raw_dt = (3.8 * core_scale) if is_bar_plate else 4.6
                if pre_hits >= req_pre and (raw_hits / float(p_area)) >= 0.48 and raw_dt_max >= req_raw_dt:
                    solid_plate_1x[y0:y1, x0:x1][plate_mask] = 1

        has_solid = bool(np.any(solid_plate_1x))
        color_px_count = int(np.count_nonzero(color_raw_1x))
        if (not has_solid) and light_grey_ratio <= 0.02 and color_px_count < 25:
            return None

        if w1 * h1 >= 1_600_000 and ss_factor <= 1:
            ss = 1
        else:
            ss_cap = 2 if (w1 * h1 >= 480_000 and cfg.dpi >= 130.0) else ss_factor
            ss = max(2, ss_cap) if (w1 * ss_cap * h1 * ss_cap <= 25_000_000) else max(1, ss_cap)
        if ss > 1:
            bgr_ss = cv2.resize(bgr_1x, (w1 * ss, h1 * ss), interpolation=cv2.INTER_LANCZOS4)
            bgr_lin_ss = cv2.resize(bgr_1x, (w1 * ss, h1 * ss), interpolation=cv2.INTER_LINEAR)
            gray_ss = cv2.cvtColor(bgr_ss, cv2.COLOR_BGR2GRAY)
            gray_lin_ss = cv2.resize(gray_1x, (w1 * ss, h1 * ss), interpolation=cv2.INTER_LINEAR)
            norm_gray_ss = (
                cv2.resize(norm_gray_1x, (w1 * ss, h1 * ss), interpolation=cv2.INTER_CUBIC)
                if norm_gray_1x is not gray_1x
                else cv2.resize(gray_1x, (w1 * ss, h1 * ss), interpolation=cv2.INTER_CUBIC) if not is_light_bg else gray_ss
            )
            lab_ss = cv2.cvtColor(bgr_ss, cv2.COLOR_BGR2Lab).astype(np.float32)
            lab_lin_ss = cv2.cvtColor(bgr_lin_ss, cv2.COLOR_BGR2Lab).astype(np.float32)
            bg_lab_ss = cv2.resize(bg["bg_lab_1x"], (w1 * ss, h1 * ss), interpolation=cv2.INTER_LINEAR)
            chroma_span_ss = np.max(bgr_ss, axis=2).astype(np.int16) - np.min(bgr_ss, axis=2).astype(np.int16)
            chroma_span_lin_ss = np.max(bgr_lin_ss, axis=2).astype(np.int16) - np.min(bgr_lin_ss, axis=2).astype(np.int16)
            _d_ss = lab_ss - bg_lab_ss
            de_bg_ss = np.sqrt(_d_ss[:, :, 0] ** 2 + _d_ss[:, :, 1] ** 2 + _d_ss[:, :, 2] ** 2)
            _dl_ss = lab_lin_ss - bg_lab_ss
            de_bg_lin_ss = np.sqrt(_dl_ss[:, :, 0] ** 2 + _dl_ss[:, :, 1] ** 2 + _dl_ss[:, :, 2] ** 2)
        else:
            bgr_ss = bgr_1x
            bgr_lin_ss = bgr_1x
            gray_ss = gray_1x
            gray_lin_ss = gray_1x
            norm_gray_ss = norm_gray_1x
            lab_ss = lab_1x
            lab_lin_ss = lab_1x
            bg_lab_ss = bg["bg_lab_1x"]
            chroma_span_ss = chroma_span_1x
            chroma_span_lin_ss = chroma_span_1x
            de_bg_ss = de_bg_1x
            de_bg_lin_ss = de_bg_1x

        work_gray_ss = norm_gray_ss if is_light_bg else (255 - norm_gray_ss)
        work_gray_1x = norm_gray_1x if is_light_bg else (255 - norm_gray_1x)
        if sigma_bg <= 8.5:
            blur_g = cv2.GaussianBlur(work_gray_ss, (0, 0), sigmaX=max(0.7, 0.45 * ss))
            gain = (0.35 if is_light_bg else 0.14) if sigma_bg <= 4.0 else 0.16
            gray_sharp = cv2.addWeighted(work_gray_ss, 1.0 + gain, blur_g, -gain, 0)
        else:
            gray_sharp = cv2.GaussianBlur(work_gray_ss, (3, 3), 0)

        h_ss, w_ss = gray_ss.shape[:2]
        solid_ss = np.zeros((h_ss, w_ss), dtype=np.uint8)
        solid_eroded_ss = np.zeros((h_ss, w_ss), dtype=np.uint8)
        solid_rim_suppress_ss = np.zeros((h_ss, w_ss), dtype=np.uint8)
        solid_inner_light_ss = np.zeros((h_ss, w_ss), dtype=np.uint8)
        solid_deep_ss = np.zeros((h_ss, w_ss), dtype=np.uint8)
        rev_text_ss = np.zeros((h_ss, w_ss), dtype=np.uint8)
        rev_halo_ss = np.zeros((h_ss, w_ss), dtype=np.uint8)
        crossing_dark_on_solid = np.zeros((h_ss, w_ss), dtype=np.uint8)
        black_in_plate_ss = np.zeros((h_ss, w_ss), dtype=np.uint8)
        chroma_dots_1x = np.zeros((h1, w1), dtype=np.uint8)
        inner_seams_1x = np.zeros((h1, w1), dtype=np.uint8)

        if has_solid:
            up_plate = cv2.resize(solid_plate_1x, (w_ss, h_ss), interpolation=cv2.INTER_NEAREST) if ss > 1 else solid_plate_1x
            solid_guard_ss = cv2.dilate(up_plate, np.ones((max(3, 2 * ss + 1), max(3, 2 * ss + 1)), np.uint8))
            dL_ss_raw = lab_ss[:, :, 0] - bg_lab_ss[:, :, 0]
            if is_light_bg:
                solid_fg_ss = (
                    ((de_bg_ss > de_col_thr) & (chroma_span_ss >= 18)) | (dL_ss_raw < -max(36.0, 6.0 * sigma_bg))
                ).astype(np.uint8) & solid_guard_ss
            else:
                solid_fg_ss = (
                    ((de_bg_ss > de_col_thr) & (chroma_span_ss >= 18)) | (dL_ss_raw > max(36.0, 6.0 * sigma_bg))
                ).astype(np.uint8) & solid_guard_ss
            solid_ss = _fill_enclosed_small_holes(solid_fg_ss, max_hole_area=int(round(max_hole_1x * 1.2 * ss * ss)))
            k_open_sz = max(3, int(round(1.4 * ss)) | 1)
            k_close_sz = max(3, int(round(2.1 * ss)) | 1)
            solid_ss = cv2.morphologyEx(solid_ss, cv2.MORPH_OPEN, np.ones((k_open_sz, k_open_sz), np.uint8))
            solid_ss = cv2.morphologyEx(solid_ss, cv2.MORPH_CLOSE, np.ones((k_close_sz, k_close_sz), np.uint8))

            solid_eroded_ss = solid_ss
            k_rim = max(3, int(round(1.0 * ss)) | 1)
            solid_rim_suppress_ss = cv2.dilate(solid_ss, np.ones((k_rim, k_rim), np.uint8))
            k_inner = max(3, int(round(1.2 * ss)) | 1)
            solid_inner_light_ss = cv2.erode(solid_ss, np.ones((k_inner, k_inner), np.uint8))
            k_deep = max(5, int(round(5.6 * dpi_scale * ss)) | 1)
            solid_deep_ss = cv2.erode(solid_ss, np.ones((k_deep, k_deep), np.uint8))

            n_pl, l_pl, s_pl, _ = cv2.connectedComponentsWithStats(solid_plate_1x, connectivity=8)
            k_wh_ss = max(5, int(round(6.5 * dpi_scale * ss)) | 1)
            el_wh_ss = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_wh_ss, k_wh_ss))
            wh_ss = np.zeros((h_ss, w_ss), dtype=np.uint8)
            bh_plate_ss = np.zeros((h_ss, w_ss), dtype=np.uint8)
            plate_fill_ss = np.full((h_ss, w_ss), 120, dtype=np.uint8)
            med_lab_ss = np.zeros((h_ss, w_ss, 3), dtype=np.float32)

            k_outer_rim = max(3, int(round(1.6 * dpi_scale * ss)) | 1)
            outer_rim_ss = (solid_ss & (cv2.erode(solid_ss, np.ones((k_outer_rim, k_outer_rim), np.uint8)) == 0)).astype(np.uint8)
            k_tb = max(3, int(round(3.4 * dpi_scale * ss)) | 1)
            solid_text_safe_ss = cv2.erode(solid_ss, np.ones((k_tb, k_tb), np.uint8))

            for pl in range(1, n_pl):
                px, py, pw, ph, _ = s_pl[pl]
                pad_ss = max(8, 6 * ss)
                rx0, ry0 = max(0, px * ss - pad_ss), max(0, py * ss - pad_ss)
                rx1, ry1 = min(w_ss, (px + pw) * ss + pad_ss), min(h_ss, (py + ph) * ss + pad_ss)
                pl_roi_ss = solid_ss[ry0:ry1, rx0:rx1] > 0
                if not np.any(pl_roi_ss):
                    continue
                g_lin_r = gray_lin_ss[ry0:ry1, rx0:rx1]
                g_sharp_r = gray_sharp[ry0:ry1, rx0:rx1]
                lab_lin_r = lab_lin_ss[ry0:ry1, rx0:rx1]

                inner_r = solid_inner_light_ss[ry0:ry1, rx0:rx1] > 0
                sample_r = inner_r if np.count_nonzero(inner_r) > 25 else pl_roi_ss
                g_vals = g_lin_r[sample_r]
                q25, q75 = np.percentile(g_vals, [25, 75])
                mid_sel = sample_r & (g_lin_r >= q25 - 6.0) & (g_lin_r <= q75 + 6.0)
                if np.count_nonzero(mid_sel) < 16:
                    mid_sel = sample_r
                pl_fill_g = int(round(float(np.median(g_lin_r[mid_sel]))))
                pl_lab_med = np.median(lab_lin_r[mid_sel], axis=0).astype(np.float32)

                plate_fill_ss[ry0:ry1, rx0:rx1][pl_roi_ss] = np.uint8(pl_fill_g)

                tophat_src = np.where(pl_roi_ss, g_lin_r, np.uint8(pl_fill_g))
                wh_r = cv2.morphologyEx(tophat_src, cv2.MORPH_TOPHAT, el_wh_ss)
                wh_ss[ry0:ry1, rx0:rx1][pl_roi_ss] = wh_r[pl_roi_ss]

                # Compute low-frequency local fill Lab at 1x resolution inside plate ROI and bilinearly upsample (~16x faster)
                rx0_1, ry0_1 = max(0, rx0 // ss), max(0, ry0 // ss)
                rx1_1, ry1_1 = min(w1, (rx1 + ss - 1) // ss), min(h1, (ry1 + ss - 1) // ss)
                lab_r_1x = lab_1x[ry0_1:ry1_1, rx0_1:rx1_1]
                g_r_1x = gray_1x[ry0_1:ry1_1, rx0_1:rx1_1]
                pl_r_1x = l_pl[ry0_1:ry1_1, rx0_1:rx1_1] == pl
                de_pl_1x = np.linalg.norm(lab_r_1x - pl_lab_med, axis=2)
                valid_1x = (pl_r_1x & (de_pl_1x < 24.0) & (np.abs(g_r_1x.astype(np.int16) - pl_fill_g) < 28)).astype(np.float32)
                if np.count_nonzero(valid_1x) < 12:
                    valid_1x = pl_r_1x.astype(np.float32)
                k_loc_1x = max(7, int(round(14.0 * core_scale)) | 1)
                med_r_1x = np.empty_like(lab_r_1x)
                for c_i in range(3):
                    num_c = cv2.boxFilter(lab_r_1x[:, :, c_i] * valid_1x, -1, (k_loc_1x, k_loc_1x), normalize=False)
                    den_c = cv2.boxFilter(valid_1x, -1, (k_loc_1x, k_loc_1x), normalize=False)
                    med_r_1x[:, :, c_i] = np.where(den_c > 0.5, num_c / np.maximum(den_c, 1e-3), pl_lab_med[c_i])
                med_r_ss = cv2.resize(med_r_1x, (rx1 - rx0, ry1 - ry0), interpolation=cv2.INTER_LINEAR)
                med_lab_ss[ry0:ry1, rx0:rx1][pl_roi_ss] = med_r_ss[pl_roi_ss]

                dL_rev_r = lab_lin_r[:, :, 0] - med_lab_ss[ry0:ry1, rx0:rx1, 0]
                de_rev_r = np.linalg.norm(lab_lin_r - med_lab_ss[ry0:ry1, rx0:rx1], axis=2)
                rev_thr_g = max(pl_fill_g + 34, min(pl_fill_g + 58, 162))
                min_rev_g = min(140, pl_fill_g + 42) if pl_fill_g < 95 else 140
                wh_floor = max(24.0, 4.0 * sigma_bg)
                rev_r = (
                    (solid_inner_light_ss[ry0:ry1, rx0:rx1] > 0)
                    & (wh_r > wh_floor)
                    & (g_sharp_r > min_rev_g)
                    & ((g_lin_r.astype(np.int16) > rev_thr_g) | ((pl_fill_g < 90) & (dL_rev_r > 26.0) & (de_rev_r > 28.0)))
                ).astype(np.uint8)
                rev_text_ss[ry0:ry1, rx0:rx1] |= rev_r

                # Mask out ALL brighter-than-fill text and white anti-aliased fringes BEFORE blackhat
                # so closing never reflects bright text halos back into inter-letter plate gaps.
                bright_fringe_r = (rev_r > 0) | (g_lin_r.astype(np.int16) > (pl_fill_g + 12))
                if np.any(rev_r):
                    bright_fringe_r |= cv2.dilate(rev_r, np.ones((max(3, ss | 1), max(3, ss | 1)), np.uint8)) > 0
                bh_src = np.where(pl_roi_ss, np.where(bright_fringe_r, np.uint8(pl_fill_g), g_lin_r), np.uint8(pl_fill_g))
                bh_r = cv2.morphologyEx(bh_src, cv2.MORPH_BLACKHAT, el_wh_ss)
                bh_plate_ss[ry0:ry1, rx0:rx1][pl_roi_ss] = bh_r[pl_roi_ss]

            wh_1x_mask = (cv2.resize(wh_ss, (w1, h1), interpolation=cv2.INTER_NEAREST) > 22) & (gray_1x > 95)
            pf_1x = cv2.resize(plate_fill_ss, (w1, h1), interpolation=cv2.INTER_NEAREST)
            _sharpen_1px_crossbar_tips(
                rev_text_ss,
                wh_1x_mask,
                gray_1x.astype(np.int16) < (pf_1x.astype(np.int16) + 22),
                ss,
                dpi_scale,
            )
            if np.any(rev_text_ss):
                nr, lr, sr, _ = cv2.connectedComponentsWithStats(rev_text_ss, connectivity=8)
                kr = sr[:, cv2.CC_STAT_AREA] >= max(2, int(round(0.45 * ss * ss)))
                kr[0] = False
                rev_text_ss = kr[lr].astype(np.uint8)
                k_halo = max(3, int(round(2.0 * ss)) | 1)
                rev_halo_ss = cv2.dilate(rev_text_ss, np.ones((k_halo, k_halo), np.uint8))

            rev_bip_guard_ss = (
                cv2.dilate(
                    rev_text_ss,
                    cv2.getStructuringElement(
                        cv2.MORPH_ELLIPSE,
                        (max(5, int(round(3.4 * dpi_scale * ss)) | 1), max(5, int(round(3.4 * dpi_scale * ss)) | 1)),
                    ),
                )
                if np.any(rev_text_ss)
                else rev_halo_ss
            )
            dL_drop_lin_ss = med_lab_ss[:, :, 0] - lab_lin_ss[:, :, 0]
            luma_drop_lin_ss = plate_fill_ss.astype(np.float32) - gray_lin_ss.astype(np.float32)
            bh_thr_dark = max(24.0, 3.8 * sigma_bg)
            dL_thr_dark = max(34.0, 5.4 * sigma_bg)
            prop_dark_ceil = np.minimum(160.0, plate_fill_ss.astype(np.float32) * 0.67)
            sharp_dark_gate = (gray_sharp < np.minimum(prop_dark_ceil + 6.0, plate_fill_ss.astype(np.float32) - 28.0)) if is_light_bg else True
            raw_bip = (
                (rev_bip_guard_ss == 0)
                & (solid_text_safe_ss > 0)
                & (dL_drop_lin_ss > dL_thr_dark)
                & (luma_drop_lin_ss > 34.0)
                & (bh_plate_ss > bh_thr_dark)
                & (gray_lin_ss.astype(np.float32) < prop_dark_ceil)
                & sharp_dark_gate
            ).astype(np.uint8)

            if np.any(raw_bip) and np.any(outer_rim_ss):
                raw_bip_plus_rim = (raw_bip | (outer_rim_ss & (dL_drop_lin_ss > dL_thr_dark))).astype(np.uint8)
                n_br, l_br, s_br, _ = cv2.connectedComponentsWithStats(raw_bip_plus_rim, connectivity=8)
                rim_lbls = np.unique(l_br[outer_rim_ss > 0])
                k_frame = max(3, int(round(3.6 * dpi_scale * ss)) | 1)
                frame_zone = solid_ss & (cv2.erode(solid_ss, np.ones((k_frame, k_frame), np.uint8)) == 0)
                max_div_w = max(5, int(round(4.5 * dpi_scale * ss)))
                strip_lut = np.zeros(n_br, dtype=bool)
                for rlbl in rim_lbls:
                    if rlbl == 0:
                        continue
                    rw = int(s_br[rlbl, cv2.CC_STAT_WIDTH])
                    rh = int(s_br[rlbl, cv2.CC_STAT_HEIGHT])
                    if not ((rw <= max_div_w) and (rh >= 1.8 * max(1, rw))):
                        strip_lut[rlbl] = True
                if np.any(strip_lut):
                    raw_bip[strip_lut[l_br] & frame_zone] = 0

            if np.any(raw_bip):
                nbp, lbp, sbp, _ = cv2.connectedComponentsWithStats(raw_bip, connectivity=8)
                kbp = sbp[:, cv2.CC_STAT_AREA] >= max(3, int(round(0.45 * ss * ss)))
                kbp[0] = False
                black_in_plate_ss = kbp[lbp].astype(np.uint8)

            bip_dil_ss = (
                cv2.dilate(black_in_plate_ss, np.ones((max(3, 2 * ss + 1), max(3, 2 * ss + 1)), np.uint8))
                if np.any(black_in_plate_ss)
                else black_in_plate_ss
            )
            raw_cross = (
                (rev_bip_guard_ss == 0)
                & (bip_dil_ss == 0)
                & (solid_deep_ss > 0)
                & (dL_drop_lin_ss > max(30.0, 5.2 * sigma_bg))
                & (luma_drop_lin_ss > 26.0)
                & ((gray_lin_ss < 142) | ((bh_plate_ss > max(24.0, 4.0 * sigma_bg)) & (gray_lin_ss < 126)))
            ).astype(np.uint8)
            if np.any(raw_cross):
                ncx, lcx, scx, _ = cv2.connectedComponentsWithStats(raw_cross, connectivity=8)
                min_span = max(8, 7 * ss)
                min_area_x = max(8, 6 * ss * ss)
                keep_cx = (
                    (np.maximum(scx[:, cv2.CC_STAT_WIDTH], scx[:, cv2.CC_STAT_HEIGHT]) >= min_span)
                    & (scx[:, cv2.CC_STAT_AREA] >= min_area_x)
                )
                keep_cx[0] = False
                crossing_dark_on_solid = keep_cx[lcx].astype(np.uint8)

            solid_inner_1x = cv2.erode(solid_plate_1x, np.ones((max(5, int(round(5.0 * dpi_scale)) | 1), max(5, int(round(5.0 * dpi_scale)) | 1)), np.uint8))
            k_seam_er = max(9, int(round(9.5 * dpi_scale)) | 1)
            solid_seam_1x = cv2.erode(solid_plate_1x, np.ones((k_seam_er, k_seam_er), np.uint8))
            if np.any(solid_inner_1x) or np.any(solid_seam_1x):
                ys_s, xs_s = np.where((solid_inner_1x > 0) | (solid_seam_1x > 0))
                sy0 = max(0, int(ys_s.min()) - 12)
                sy1 = min(h1, int(ys_s.max()) + 13)
                sx0 = max(0, int(xs_s.min()) - 12)
                sx1 = min(w1, int(xs_s.max()) + 13)
                med_lab_sub = cv2.cvtColor(cv2.medianBlur(bgr_1x[sy0:sy1, sx0:sx1], 19), cv2.COLOR_BGR2Lab).astype(np.float32)
                _dl_loc = lab_1x[sy0:sy1, sx0:sx1, 1:] - med_lab_sub[:, :, 1:]
                de_loc_sub = np.sqrt(_dl_loc[:, :, 0] ** 2 + _dl_loc[:, :, 1] ** 2)
                ab_lut = np.full((max(1, n_pl), 2), 128.0, dtype=np.float32)
                for pl in range(1, n_pl):
                    px, py, pw, ph, _ = s_pl[pl]
                    roi_m = l_pl[py : py + ph, px : px + pw] == pl
                    if np.any(roi_m):
                        ab_lut[pl, 0] = float(np.median(lab_1x[py : py + ph, px : px + pw, 1][roi_m]))
                        ab_lut[pl, 1] = float(np.median(lab_1x[py : py + ph, px : px + pw, 2][roi_m]))
                _dp_sub = lab_1x[sy0:sy1, sx0:sx1, 1:] - ab_lut[l_pl[sy0:sy1, sx0:sx1]]
                de_plate_ab_sub = np.sqrt(_dp_sub[:, :, 0] ** 2 + _dp_sub[:, :, 1] ** 2)
                wh_mask_dots_sub = wh_1x_mask[sy0:sy1, sx0:sx1]
                dots_sub = (
                    (solid_inner_1x[sy0:sy1, sx0:sx1] > 0)
                    & (de_loc_sub > 26.0)
                    & (de_plate_ab_sub > 22.0)
                    & (chroma_span_1x[sy0:sy1, sx0:sx1] >= 28)
                    & (~wh_mask_dots_sub)
                ).astype(np.uint8)
                dots_sub = cv2.morphologyEx(dots_sub, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
                if np.any(dots_sub):
                    ncd, lcd, scd, _ = cv2.connectedComponentsWithStats(dots_sub, connectivity=8)
                    kcd = np.zeros(ncd, dtype=bool)
                    for dl in range(1, ncd):
                        dw = int(scd[dl, cv2.CC_STAT_WIDTH])
                        dh = int(scd[dl, cv2.CC_STAT_HEIGHT])
                        if min(dw, dh) >= 2 and max(dw, dh) <= 3.0 * max(1, min(dw, dh)):
                            kcd[dl] = True
                    chroma_dots_1x[sy0:sy1, sx0:sx1] = kcd[lcd].astype(np.uint8)

                if np.any(solid_seam_1x):
                    sub_lab = lab_1x[sy0:sy1, sx0:sx1]
                    gx = cv2.Sobel(sub_lab[:, :, 0], cv2.CV_32F, 1, 0, ksize=3)
                    gy = cv2.Sobel(sub_lab[:, :, 0], cv2.CV_32F, 0, 1, ksize=3)
                    ga = cv2.Sobel(sub_lab[:, :, 1], cv2.CV_32F, 1, 0, ksize=3)
                    gb = cv2.Sobel(sub_lab[:, :, 2], cv2.CV_32F, 0, 1, ksize=3)
                    g_mag_sub = np.sqrt(gx * gx + gy * gy + ga * ga + gb * gb)

                    rev_1x_sub = (
                        cv2.resize(rev_text_ss, (w1, h1), interpolation=cv2.INTER_NEAREST)[sy0:sy1, sx0:sx1]
                        if ss > 1
                        else rev_text_ss[sy0:sy1, sx0:sx1]
                    )
                    cross_union_ss = ((crossing_dark_on_solid > 0) | (black_in_plate_ss > 0)).astype(np.uint8)
                    cross_1x_sub = (
                        cv2.resize(cross_union_ss, (w1, h1), interpolation=cv2.INTER_NEAREST)[sy0:sy1, sx0:sx1]
                        if ss > 1
                        else cross_union_ss[sy0:sy1, sx0:sx1]
                    )
                    k_tg = max(9, int(round(9.0 * dpi_scale)) | 1)
                    k_cg = max(7, int(round(7.0 * dpi_scale)) | 1)
                    text_dil_sub = cv2.dilate(rev_1x_sub, np.ones((k_tg, k_tg), np.uint8))
                    cross_dil_sub = cv2.dilate(cross_1x_sub, np.ones((k_cg, k_cg), np.uint8))
                    wh_halo_guard_sub = cv2.dilate(wh_mask_dots_sub.astype(np.uint8), np.ones((k_cg, k_cg), np.uint8))

                    chroma_dots_1x[sy0:sy1, sx0:sx1] &= (text_dil_sub == 0).astype(np.uint8) & (cross_dil_sub == 0).astype(np.uint8)
                    seams_sub = (
                        (solid_seam_1x[sy0:sy1, sx0:sx1] > 0)
                        & (g_mag_sub > 120.0)
                        & (text_dil_sub == 0)
                        & (cross_dil_sub == 0)
                        & (wh_halo_guard_sub == 0)
                    ).astype(np.uint8)
                    if np.any(seams_sub):
                        ns, ls, ss_st, _ = cv2.connectedComponentsWithStats(seams_sub, connectivity=8)
                        ks = ss_st[:, cv2.CC_STAT_AREA] >= 12
                        ks[0] = False
                        inner_seams_1x[sy0:sy1, sx0:sx1] = ks[ls].astype(np.uint8)

        dark_t = min(float(otsu_norm_val) * 0.86, 152.0) if light_grey_ratio > 0.04 else min(float(otsu_norm_val) * 0.90, 162.0)
        if not is_light_bg:
            otsu_w, _ = cv2.threshold(work_gray_1x, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            dark_t = min(float(otsu_w) * 0.84, 138.0)

        win = max(15, int(round(11 * ss)) | 1)
        sh_f = gray_sharp.astype(np.float32)
        mf = cv2.boxFilter(sh_f, -1, (win, win), borderType=cv2.BORDER_REPLICATE)
        msq = cv2.boxFilter(sh_f * sh_f, -1, (win, win), borderType=cv2.BORDER_REPLICATE)
        sf = np.sqrt(np.maximum(0.0, msq - mf * mf))
        T_core = mf * (1.0 + 0.22 * (sf / 128.0 - 1.0))
        T_weak = mf * (1.0 + 0.13 * (sf / 128.0 - 1.0))
        lap = cv2.Laplacian(cv2.GaussianBlur(sh_f, (0, 0), 0.9), cv2.CV_32F, ksize=3)

        bh_micro_1x = cv2.morphologyEx(work_gray_1x, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        bh_micro_ss = cv2.resize(bh_micro_1x, (w_ss, h_ss), interpolation=cv2.INTER_CUBIC) if ss > 1 else bh_micro_1x

        sf_thr = max(8.5, 1.8 * sigma_bg)
        ink_sauv_core = (sh_f < T_core) & (sf > sf_thr) & (sh_f < 176.0) & (lap >= -1.5)
        ink_sauv_ridge = (sh_f < T_weak) & (sf > sf_thr) & (sh_f < mf - max(18.0, 2.4 * sigma_bg)) & (sh_f < (186.0 if is_light_bg else 160.0)) & (lap > 1.2)
        ink_micro_box = (
            ((light_grey_ratio > 0.02) & (bh_micro_ss > max(24.0, 4.0 * sigma_bg)) & (gray_sharp < 180.0) & (lap > 0.1))
            | ((bh_micro_ss > max(28.0, 4.5 * sigma_bg)) & (gray_sharp < (170.0 if is_light_bg else 148.0)) & (lap > (0.25 if is_light_bg else 0.6)))
        )
        ink_global = gray_sharp < dark_t

        # Suppress only broad low-contrast pastel header/cell washes not flagged as solid plates (never suppress vivid bars/curves)
        broad_pastel_ss = np.zeros((h_ss, w_ss), dtype=np.uint8)
        if np.any(pre_color_1x):
            nbc, lbc, sbc, _ = cv2.connectedComponentsWithStats(pre_color_1x, connectivity=8)
            kbc = sbc[:, cv2.CC_STAT_AREA] >= max(24, int(round(32.0 * core_scale * core_scale)))
            kbc[0] = False
            if np.any(kbc):
                broad_pastel_1x = cv2.dilate((kbc[lbc] & (de_bg_1x < 42.0)).astype(np.uint8), np.ones((7, 7), np.uint8))
                broad_pastel_ss = cv2.resize(broad_pastel_1x, (w_ss, h_ss), interpolation=cv2.INTER_NEAREST) if ss > 1 else broad_pastel_1x
        de_thin_thr = max(30.0, 5.5 * sigma_bg)
        color_thin_ss = (
            (de_bg_lin_ss > de_thin_thr)
            & (chroma_span_lin_ss >= 24)
            & (solid_eroded_ss == 0)
            & (broad_pastel_ss == 0)
        )

        outside_ink_ss = ((ink_global | ink_sauv_core | ink_sauv_ridge | ink_micro_box | color_thin_ss) & (solid_rim_suppress_ss == 0)).astype(np.uint8)
        # Drop tangential anti-aliased halo / double-border slivers trapped strictly inside ~2px rim around solid plates
        if has_solid and np.any(outside_ink_ss):
            k_shell = max(5, int(round(3.8 * dpi_scale * ss)) | 1)
            rim_shell_ss = cv2.dilate(solid_ss, np.ones((k_shell, k_shell), np.uint8)) > 0
            n_oi, l_oi, _ = cv2.connectedComponentsWithStats(outside_ink_ss, connectivity=8)[:3]
            if n_oi > 1:
                escaped_lbls = np.unique(l_oi[(outside_ink_ss > 0) & (~rim_shell_ss)])
                keep_oi = np.zeros(n_oi, dtype=bool)
                keep_oi[escaped_lbls] = True
                keep_oi[0] = False
                outside_ink_ss = keep_oi[l_oi].astype(np.uint8)

        thin_ink_ss = (
            outside_ink_ss
            | (crossing_dark_on_solid > 0)
            | (black_in_plate_ss > 0)
        ).astype(np.uint8)

        _sharpen_1px_crossbar_tips(
            thin_ink_ss,
            work_gray_1x < min(155.0, float(dark_t) + 12.0),
            work_gray_1x > min(160.0, float(dark_t) + 18.0),
            ss,
            dpi_scale,
        )

        if cfg.min_component_area_px > 0 and np.any(thin_ink_ss):
            min_a = max(2, int(round(0.25 * ss * ss))) if cfg.min_component_area_px <= 2 else int(cfg.min_component_area_px * ss * ss)
            n_cc, l_cc, s_cc, _ = cv2.connectedComponentsWithStats(thin_ink_ss, connectivity=8)
            keep_cc = s_cc[:, cv2.CC_STAT_AREA] >= min_a
            keep_cc[0] = False
            thin_ink_ss = keep_cc[l_cc].astype(np.uint8)

        return {
            "ss": ss,
            "w1": w1,
            "h1": h1,
            "w_ss": w_ss,
            "h_ss": h_ss,
            "dpi_scale": dpi_scale,
            "gray_1x": gray_1x,
            "gray_ss": gray_ss,
            "guide_ss": work_gray_ss,
            "has_solid": has_solid,
            "solid_ss": solid_ss,
            "rev_text_ss": rev_text_ss,
            "thin_ink_ss": thin_ink_ss,
            "chroma_dots_1x": chroma_dots_1x,
            "inner_seams_1x": inner_seams_1x,
            "max_hole_1x": max_hole_1x,
        }

    def _extract_outline_multilayer(
        self,
        img_bgr: np.ndarray,
        cfg: VectorizationConfig,
        ss_factor: int,
        bg_info: Optional[Dict[str, Any]] = None,
    ) -> Optional[List[List[Tuple[float, float]]]]:
        """
        Universal Mode A (Outline) multi-layer decomposition:
        - Solid shaded/colored plates -> crisp outer perimeter contour with 90-degree corner preservation
        - Reversed light text & dark interior text/dividers inside plates -> clean RETR_CCOMP outline contours
        - Outside text, micro-fonts, and all-hue curves/lines -> hierarchy-aware RETR_CCOMP contours
        Returns None when plain monochrome ink without plates can use fast _preprocess_scaled directly.
        """
        dec = self._decompose_multilayer_masks(img_bgr, cfg, ss_factor, mode="outline", bg_info=bg_info)
        if dec is None:
            return None

        ss = dec["ss"]
        w_ss = dec["w_ss"]
        h_ss = dec["h_ss"]
        dpi_scale = dec["dpi_scale"]
        guide_ss = dec["guide_ss"]
        gray_ss = dec["gray_ss"]
        inv_ss = 1.0 / float(ss)
        all_strokes_1x: List[List[Tuple[float, float]]] = []

        if dec["has_solid"]:
            solid_contours_ss = _extract_closed_contours_px(
                dec["solid_ss"],
                min_perim=16.0 * ss,
                min_area=40.0 * ss * ss,
                max_internal_hole=300.0 * (dpi_scale ** 2) * ss * ss,
            )
            if solid_contours_ss:
                rec_solid = reconstruct_consensus_strokes(
                    solid_contours_ss,
                    guide_ss,
                    True,
                    "outline",
                    smoothness=max(cfg.curve_smoothness, 0.55),
                    snap_primitives=cfg.snap_primitives,
                    subpixel_refine=cfg.subpixel_refine,
                    ss_factor=float(ss),
                    corner_cos_thresh=0.42,
                )
                for st in rec_solid:
                    all_strokes_1x.append([(p[0] * inv_ss, p[1] * inv_ss) for p in st])

            if np.any(dec["chroma_dots_1x"]):
                all_strokes_1x.extend(
                    _extract_closed_contours_px(dec["chroma_dots_1x"], min_perim=6.0, min_area=3.0, max_internal_hole=100.0)
                )

            if np.any(dec["inner_seams_1x"]):
                seam_cnts = self._extract_outline_contours_vectorized(
                    dec["inner_seams_1x"], dec["w1"], dec["h1"], 1, min_hole_area_px=2.0
                )
                all_strokes_1x.extend(seam_cnts)

        if np.any(dec["rev_text_ss"]):
            rev_cnts_ss = self._extract_outline_contours_vectorized(
                dec["rev_text_ss"], w_ss, h_ss, ss, min_hole_area_px=max(1.5, 0.25 * ss * ss)
            )
            if rev_cnts_ss:
                rec_rev = reconstruct_consensus_strokes(
                    rev_cnts_ss,
                    gray_ss,
                    False,
                    "outline",
                    smoothness=min(cfg.curve_smoothness, 0.30),
                    snap_primitives=cfg.snap_primitives,
                    subpixel_refine=cfg.subpixel_refine,
                    ss_factor=float(ss),
                )
                for st in rec_rev:
                    all_strokes_1x.append([(p[0] * inv_ss, p[1] * inv_ss) for p in st])

        if np.any(dec["thin_ink_ss"]):
            thin_cnts_ss = self._extract_outline_contours_vectorized(
                dec["thin_ink_ss"], w_ss, h_ss, ss, min_hole_area_px=max(1.5, 0.28 * ss * ss)
            )
            if thin_cnts_ss:
                rec_thin = reconstruct_consensus_strokes(
                    thin_cnts_ss,
                    guide_ss,
                    True,
                    "outline",
                    smoothness=min(cfg.curve_smoothness, 0.35),
                    snap_primitives=cfg.snap_primitives,
                    subpixel_refine=cfg.subpixel_refine,
                    ss_factor=float(ss),
                )
                for st in rec_thin:
                    all_strokes_1x.append([(p[0] * inv_ss, p[1] * inv_ss) for p in st])

        return all_strokes_1x

    def _extract_centerline_multilayer(
        self,
        img_bgr: np.ndarray,
        cfg: VectorizationConfig,
        ss_factor: int,
        bg_info: Optional[Dict[str, Any]] = None,
    ) -> Optional[List[List[Tuple[float, float]]]]:
        """
        Multi-layer centerline decomposition separating:
        1) Solid 2D filled shapes -> crisp boundary contours + internal rings
        2) Reversed white text inside solid shapes -> SS-scale linear MORPH_TOPHAT skeleton centerlines
        3) Internal chroma anomaly dots & color seams -> enclosed dot contours / seam skeleton
        4) Thin ink, micro-text, and crossing dark strokes -> universal Sauvola + valley hysteresis centerline
        Returns None for plain monochrome binary inputs to keep pure thin-stroke baseline untouched.
        """
        dec = self._decompose_multilayer_masks(img_bgr, cfg, ss_factor, mode="centerline", bg_info=bg_info)
        if dec is None:
            return None

        ss = dec["ss"]
        dpi_scale = dec["dpi_scale"]
        gray_1x = dec["gray_1x"]
        gray_ss = dec["gray_ss"]
        guide_ss = dec["guide_ss"]
        has_solid = dec["has_solid"]
        solid_ss = dec["solid_ss"]
        rev_text_ss = dec["rev_text_ss"]
        thin_ink_ss = dec["thin_ink_ss"]
        chroma_dots_1x = dec["chroma_dots_1x"]
        inner_seams_1x = dec["inner_seams_1x"]

        all_strokes_1x: List[List[Tuple[float, float]]] = []
        inv_ss = 1.0 / float(ss)

        if has_solid:
            solid_contours_ss = _extract_closed_contours_px(
                solid_ss, min_perim=16.0 * ss, min_area=40.0 * ss * ss, max_internal_hole=300.0 * (dpi_scale ** 2) * ss * ss
            )
            if solid_contours_ss:
                rec_solid = reconstruct_consensus_strokes(
                    solid_contours_ss,
                    guide_ss,
                    True,
                    "outline",
                    smoothness=max(cfg.curve_smoothness, 0.55),
                    snap_primitives=cfg.snap_primitives,
                    subpixel_refine=cfg.subpixel_refine,
                    ss_factor=float(ss),
                    corner_cos_thresh=0.42,
                )
                for st in rec_solid:
                    all_strokes_1x.append([(p[0] * inv_ss, p[1] * inv_ss) for p in st])

            if np.any(inner_seams_1x):
                seams = _trace_skeleton_layer(
                    inner_seams_1x,
                    gray_1x,
                    is_invert_guide=True,
                    thinning_algorithm=cfg.thinning_algorithm,
                    max_spur_px=0.0 if cfg.max_spur_length_mm == 0.0 else 3.0,
                    ss_factor=1.0,
                    smoothness=min(cfg.curve_smoothness, 0.25),
                    snap_primitives=cfg.snap_primitives,
                    subpixel_refine=False,
                    extract_bullets=False,
                )
                all_strokes_1x.extend([st for st in seams if len(st) >= 2])

            if np.any(chroma_dots_1x):
                all_strokes_1x.extend(_extract_closed_contours_px(chroma_dots_1x, min_perim=6.0, min_area=3.0, max_internal_hole=100.0))

        mm_per_px_ss = 25.4 / (cfg.dpi * ss)
        spur_cfg_ss = (cfg.max_spur_length_mm / mm_per_px_ss) if mm_per_px_ss > 0 else (max(2.2, 0.55 * dpi_scale * ss))
        eff_spur_thin = 0.0 if cfg.max_spur_length_mm == 0.0 else min(spur_cfg_ss, max(2.2, 0.55 * dpi_scale * ss))
        eff_spur_rev = 0.0 if cfg.max_spur_length_mm == 0.0 else min(spur_cfg_ss, max(1.8, 0.35 * dpi_scale * ss))

        thin_strokes = _trace_skeleton_layer(
            thin_ink_ss,
            guide_ss,
            is_invert_guide=True,
            thinning_algorithm=cfg.thinning_algorithm,
            max_spur_px=eff_spur_thin,
            ss_factor=float(ss),
            smoothness=min(cfg.curve_smoothness, 0.10),
            snap_primitives=cfg.snap_primitives,
            subpixel_refine=cfg.subpixel_refine,
            extract_bullets=True,
        )
        for st in thin_strokes:
            all_strokes_1x.append([(p[0] * inv_ss, p[1] * inv_ss) for p in st])

        if np.any(rev_text_ss):
            rev_strokes = _trace_skeleton_layer(
                rev_text_ss,
                255 - gray_ss,
                is_invert_guide=True,
                thinning_algorithm=cfg.thinning_algorithm,
                max_spur_px=eff_spur_rev,
                ss_factor=float(ss),
                smoothness=min(cfg.curve_smoothness, 0.10),
                snap_primitives=cfg.snap_primitives,
                subpixel_refine=cfg.subpixel_refine,
                extract_bullets=True,
            )
            for st in rev_strokes:
                all_strokes_1x.append([(p[0] * inv_ss, p[1] * inv_ss) for p in st])

        return all_strokes_1x

    def _preprocess_scaled(
        self,
        img_bgr: np.ndarray,
        ss_factor: int = 1,
        cfg: Optional[VectorizationConfig] = None,
        bg_info: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, bool]:
        """
        Preprocesses image (optionally upscaled by ss_factor via bicubic interpolation)
        into (binary_01, gray_proc, invert_flag). Uses spatial background normalization
        and perceptual Lab delta-E so all ink hues, uneven scans, and dark mode work universally.
        """
        c = cfg or self.config
        bg = bg_info or self._estimate_spatial_background_and_noise(img_bgr, c.invert_polarity)
        gray_1x = bg["gray_1x"]
        norm_gray_1x = bg["norm_gray_1x"]
        invert = bg["is_light_bg"]
        sigma_bg = bg["sigma_bg"]

        work_1x = norm_gray_1x if invert else (255 - norm_gray_1x) if len(img_bgr.shape) == 3 or bg["bg_range"] > 18.0 else gray_1x
        effective_invert = True if (not invert and work_1x is not gray_1x) else invert

        bh_1x = None
        if effective_invert and c.threshold_method == "otsu":
            bh_kernel_1x = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
            bh_1x = cv2.morphologyEx(work_1x, cv2.MORPH_BLACKHAT, bh_kernel_1x)

        if ss_factor > 1:
            h1, w1 = work_1x.shape
            gray_ss = cv2.resize(work_1x, (w1 * ss_factor, h1 * ss_factor), interpolation=cv2.INTER_CUBIC)
            bgr_lin_ss = (
                cv2.resize(bg["bgr_1x"], (w1 * ss_factor, h1 * ss_factor), interpolation=cv2.INTER_LINEAR)
                if len(img_bgr.shape) == 3
                else gray_ss
            )
            bg_lab_ss = cv2.resize(bg["bg_lab_1x"], (w1 * ss_factor, h1 * ss_factor), interpolation=cv2.INTER_LINEAR)
            bh_ss = (
                cv2.resize(bh_1x, (w1 * ss_factor, h1 * ss_factor), interpolation=cv2.INTER_LINEAR)
                if bh_1x is not None
                else None
            )
        else:
            gray_ss = work_1x.copy()
            bgr_lin_ss = bg["bgr_1x"]
            bg_lab_ss = bg["bg_lab_1x"]
            bh_ss = bh_1x

        ksize = c.blur_kernel_size
        if ss_factor > 1 and c.threshold_method == "otsu":
            if sigma_bg <= 6.0 and ksize > 1:
                blur_u = cv2.GaussianBlur(gray_ss, (0, 0), sigmaX=max(1.0, 0.7 * ss_factor))
                gray_proc = cv2.addWeighted(gray_ss, 1.45, blur_u, -0.45, 0)
            elif sigma_bg <= 8.5 and ksize > 1:
                blur_u = cv2.GaussianBlur(gray_ss, (0, 0), sigmaX=max(0.85, 0.55 * ss_factor))
                gray_proc = cv2.addWeighted(gray_ss, 1.22, blur_u, -0.22, 0)
            elif ksize > 1:
                gray_proc = cv2.GaussianBlur(gray_ss, (3, 3), 0)
            else:
                gray_proc = gray_ss
        elif ksize > 1 and ksize % 2 == 1:
            gray_proc = cv2.GaussianBlur(gray_ss, (ksize, ksize), 0)
        else:
            gray_proc = gray_ss

        thresh_type = cv2.THRESH_BINARY_INV if effective_invert else cv2.THRESH_BINARY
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

        if effective_invert and c.threshold_method == "otsu" and bh_ss is not None:
            bg_p75 = float(np.percentile(gray_ss, 75))
            if bg_p75 > 205.0:
                k_h = max(3, int(round(2 * ss_factor)) | 1)
                halo = cv2.dilate(binary, np.ones((k_h, k_h), dtype=np.uint8)) > 0
                faint_mask = (bh_ss > max(38.0, 5.0 * sigma_bg)) & (~halo) & (gray_ss < min(198.0, bg_p75 - 40.0))
                if np.any(faint_mask):
                    binary = np.bitwise_or(binary, faint_mask.astype(np.uint8))

        if len(img_bgr.shape) == 3 and c.threshold_method == "otsu":
            lab_lin_ss = cv2.cvtColor(bgr_lin_ss, cv2.COLOR_BGR2Lab).astype(np.float32)
            chr_ss = np.max(bgr_lin_ss, axis=2).astype(np.int16) - np.min(bgr_lin_ss, axis=2).astype(np.int16)
            de_ss = np.linalg.norm(lab_lin_ss - bg_lab_ss, axis=2)
            # Rescue saturated chromatic strokes of ALL hues without bloating anti-aliased dark-ink letter fringes
            color_stroke_mask = (de_ss > max(26.0, 5.5 * sigma_bg)) & (chr_ss >= 30) & (gray_ss < 235)
            if np.any(color_stroke_mask):
                binary = np.bitwise_or(binary, color_stroke_mask.astype(np.uint8))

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

        return binary, gray_ss, effective_invert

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

        # Safeguard massive multi-megapixel images (>3200px or >7.5MP) while keeping <=3200px & <=7.5MP inputs at native resolution
        work_img = img_bgr
        work_cfg = cfg
        work_scale_x = 1.0
        work_scale_y = 1.0
        max_dim_in = max(h_px, w_px)
        if max_dim_in > 3200 or (h_px * w_px) > 7_500_000:
            work_scale = min(2800.0 / float(max_dim_in), math.sqrt(6_500_000.0 / float(h_px * w_px)))
            work_w = max(1, int(round(w_px * work_scale)))
            work_h = max(1, int(round(h_px * work_scale)))
            work_img = cv2.resize(img_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
            work_scale_x = float(w_px) / float(work_w)
            work_scale_y = float(h_px) / float(work_h)
            work_cfg = cfg.model_copy(update={"dpi": max(12.0, cfg.dpi * (work_w / float(w_px)))})

        # 2. Adaptive super-sampling + universal spatial background + Mode A / Mode B multi-layer decomposition
        ss_factor = self._determine_supersample_factor(work_img, work_cfg)
        bg_info = self._estimate_spatial_background_and_noise(work_img, work_cfg.invert_polarity)

        raw_strokes_px: List[List[Tuple[float, float]]] = []
        used_multilayer = False

        if (
            work_cfg.threshold_method == "otsu"
            and not work_cfg.adaptive_infill
            and (work_cfg.quality in ("high", "extra_high") or work_cfg.mode == "outline")
        ):
            if work_cfg.mode == "outline":
                ml_strokes_1x = self._extract_outline_multilayer(work_img, work_cfg, ss_factor, bg_info=bg_info)
            else:
                ml_strokes_1x = self._extract_centerline_multilayer(work_img, work_cfg, ss_factor, bg_info=bg_info)
            if ml_strokes_1x is not None:
                used_multilayer = True
                raw_strokes_px = ml_strokes_1x

        if not used_multilayer:
            binary, gray_ss, invert_flag = self._preprocess_scaled(work_img, ss_factor=ss_factor, cfg=work_cfg, bg_info=bg_info)
            h_ss, w_ss = binary.shape[:2]

            if np.sum(binary) > 0:
                if work_cfg.mode == "outline":
                    # Mode A: Vectorized hierarchy-aware Outline Tracing preserving tiny glyph counters
                    raw_strokes_px = self._extract_outline_contours_vectorized(
                        binary, w_ss, h_ss, ss_factor, min_hole_area_px=max(1.5, 0.28 * float(ss_factor * ss_factor))
                    )
                else:
                    # Mode B: Centerline Tracing (Component-level thinning + X-unpinching + graph decomposition)
                    dt_map = cv2.distanceTransform(binary, cv2.DIST_L2, 3)
                    skeleton, num_lbl, labels_cc, stats_cc = _thin_by_components(binary, work_cfg.thinning_algorithm)

                    # Adaptive concentric infill for thick filled shapes (>6px at 1x) when explicitly requested
                    if work_cfg.adaptive_infill:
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
                            for _ in range(work_cfg.max_infill_passes):
                                curr_bin = cv2.erode(curr_bin, elem_infill)
                                if cv2.countNonZero(curr_bin) < 20 * ss_factor * ss_factor:
                                    break
                                sk_p, _, _, _ = _thin_by_components(curr_bin, work_cfg.thinning_algorithm)
                                if np.any(sk_p > 0):
                                    skeleton = cv2.bitwise_or(skeleton, sk_p)

                    skeleton_clean, extra_feature_strokes = _extract_bullets_and_arrowheads(
                        binary, skeleton, dt_map, num_lbl, labels_cc, stats_cc, ss_factor=float(ss_factor)
                    )
                    G = build_clean_skeleton_graph(skeleton_clean)

                    mm_per_px_raw = 25.4 / (work_cfg.dpi * ss_factor)
                    max_spur_px = work_cfg.max_spur_length_mm / mm_per_px_raw if mm_per_px_raw > 0 else 5.0 * ss_factor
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
                        mode=work_cfg.mode,
                        smoothness=work_cfg.curve_smoothness,
                        snap_primitives=work_cfg.snap_primitives,
                        subpixel_refine=work_cfg.subpixel_refine,
                        ss_factor=float(ss_factor),
                    )
                    if ss_factor > 1:
                        inv_ss = 1.0 / float(ss_factor)
                        raw_strokes_px = [[(p[0] * inv_ss, p[1] * inv_ss) for p in st] for st in raw_strokes_px]

        if raw_strokes_px and (work_scale_x != 1.0 or work_scale_y != 1.0):
            raw_strokes_px = [[(p[0] * work_scale_x, p[1] * work_scale_y) for p in st] for st in raw_strokes_px]

        # If image is empty / yields no strokes, return empty result
        if not raw_strokes_px:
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
                x_clamped = round(min(max_x, max(offset_x, x_mm)), 3)
                y_clamped = round(min(max_y, max(offset_y, y_mm)), 3)
                pt_mm = (x_clamped, y_clamped)
                if not pts_mm or pt_mm != pts_mm[-1]:
                    pts_mm.append(pt_mm)
            if not pts_mm and stroke:
                pts_mm = [(round(min(max_x, max(offset_x, offset_x + stroke[0][0] * mm_per_px_x)), 3),
                           round(min(max_y, max(offset_y, offset_y + stroke[0][1] * mm_per_px_y)), 3))]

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
