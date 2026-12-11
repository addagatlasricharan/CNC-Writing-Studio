import sys
import time
import math
from pathlib import Path
sys.path.insert(0, "backend")

import cv2
import numpy as np
from app.document_processor.vectorizer import (
    zhang_suen_thinning,
    rosenfeld_thinning,
    build_clean_skeleton_graph,
    prune_spurs,
    decompose_skeleton_graph,
)

def subpixel_snap_strokes(strokes_px, gray_img, is_invert, mode):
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

    snapped = []
    for st in strokes_px:
        if len(st) < 4:
            snapped.append(list(st))
            continue
        is_closed = math.hypot(st[0][0] - st[-1][0], st[0][1] - st[-1][1]) < 1.5
        out = [st[0]]
        for idx in range(1, len(st) - 1):
            px, py = st[idx]
            ix = min(w - 1, max(0, int(round(px))))
            iy = min(h - 1, max(0, int(round(py))))
            sx = float(np.clip(px + dx_map[iy, ix], 0.0, w - 1.0))
            sy = float(np.clip(py + dy_map[iy, ix], 0.0, h - 1.0))
            out.append((sx, sy))
        if is_closed:
            # Blend endpoint consistently too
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

def find_macro_corners(pts_arr, is_closed, cos_thresh=0.55):
    n = len(pts_arr)
    if n < 7:
        return [0, n - 1]
    k_win = max(3, min(7, n // 5))
    candidates = []

    if is_closed:
        core = pts_arr[:-1]  # unique points
        m = len(core)
        for i in range(m):
            p_prev = core[(i - k_win) % m]
            p_cur = core[i]
            p_next = core[(i + k_win) % m]
            v1 = p_cur - p_prev
            v2 = p_next - p_cur
            l1, l2 = math.hypot(v1[0], v1[1]), math.hypot(v2[0], v2[1])
            if l1 > 0.5 and l2 > 0.5:
                dot = (v1[0]*v2[0] + v1[1]*v2[1]) / (l1 * l2)
                if dot < cos_thresh:
                    candidates.append((i, dot))
        if not candidates:
            return []  # Pure closed curve with zero corners
        # Group circularly and pick sharpest local apex (refined at k=2)
        corners = []
        cur_grp = [candidates[0]]
        for c in candidates[1:]:
            if c[0] - cur_grp[-1][0] <= k_win:
                cur_grp.append(c)
            else:
                best_i = min(cur_grp, key=lambda x: x[1])[0]
                # Local refine with k=2
                best_fine = best_i
                best_fine_dot = 1.0
                for d_idx in range(-2, 3):
                    idx_f = (best_i + d_idx) % m
                    vv1 = core[idx_f] - core[(idx_f - 2) % m]
                    vv2 = core[(idx_f + 2) % m] - core[idx_f]
                    ll1, ll2 = math.hypot(vv1[0], vv1[1]), math.hypot(vv2[0], vv2[1])
                    if ll1 > 0.2 and ll2 > 0.2:
                        dd = (vv1[0]*vv2[0] + vv1[1]*vv2[1]) / (ll1 * ll2)
                        if dd < best_fine_dot:
                            best_fine_dot = dd
                            best_fine = idx_f
                corners.append(best_fine)
                cur_grp = [c]
        if cur_grp:
            best_i = min(cur_grp, key=lambda x: x[1])[0]
            corners.append(best_i)
        # Filter consecutive close corners and wrap-around duplicates
        corners = sorted(set(corners))
        deduped = []
        for c in corners:
            if not deduped or (c - deduped[-1]) > k_win:
                deduped.append(c)
        if len(deduped) >= 2 and (deduped[0] + m - deduped[-1]) <= k_win:
            deduped.pop()
        return deduped
    else:
        for i in range(k_win, n - k_win):
            v1 = pts_arr[i] - pts_arr[i - k_win]
            v2 = pts_arr[i + k_win] - pts_arr[i]
            l1, l2 = math.hypot(v1[0], v1[1]), math.hypot(v2[0], v2[1])
            if l1 > 0.5 and l2 > 0.5:
                dot = (v1[0]*v2[0] + v1[1]*v2[1]) / (l1 * l2)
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
                    # Refine k=2
                    best_fine = best_i
                    best_dot = 1.0
                    for idx_f in range(max(2, best_i - 2), min(n - 2, best_i + 3)):
                        vv1 = pts_arr[idx_f] - pts_arr[idx_f - 2]
                        vv2 = pts_arr[idx_f + 2] - pts_arr[idx_f]
                        ll1, ll2 = math.hypot(vv1[0], vv1[1]), math.hypot(vv2[0], vv2[1])
                        if ll1 > 0.2 and ll2 > 0.2:
                            dd = (vv1[0]*vv2[0] + vv1[1]*vv2[1]) / (ll1 * ll2)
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

def irls_consensus_smooth(seg_arr, smoothness, is_pure_closed_loop=False):
    n = len(seg_arr)
    if n < 5 or smoothness <= 0.0:
        return seg_arr.copy()

    sigma = max(1.8, 1.8 + 6.0 * smoothness)
    tau = max(0.35, 0.35 + 1.25 * smoothness)
    radius_s = 2.6 * sigma

    if is_pure_closed_loop:
        core = seg_arr[:-1]
        m = len(core)
        diffs = np.roll(core, -1, axis=0) - core
        ds_step = np.hypot(diffs[:, 0], diffs[:, 1])
        total_len = float(np.sum(ds_step))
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

    # Sliding window IRLS quadratic consensus fit
    for idx in range(idx_start, idx_end):
        si = ext_s[idx]
        # Window range using searchsorted for O(log N)
        lo = int(np.searchsorted(ext_s, si - radius_s, side="left"))
        hi = int(np.searchsorted(ext_s, si + radius_s, side="right"))
        if hi - lo < 5:
            continue
        ds = ext_s[lo:hi] - si
        pts_w = ext[lo:hi]
        w_gauss = np.exp(-0.5 * (ds / sigma) ** 2)

        # Design matrix [1, ds, ds^2]
        A = np.column_stack([np.ones_like(ds), ds, ds * ds])

        # Pass 1: Gaussian weighted quadratic fit
        Aw = A * w_gauss[:, None]
        ATA = A.T @ Aw
        ATA[0, 0] += 1e-6
        ATA[1, 1] += 1e-6
        ATA[2, 2] += 1e-6
        try:
            beta1 = np.linalg.solve(ATA, Aw.T @ pts_w)
        except np.linalg.LinAlgError:
            continue

        pred1 = A @ beta1
        res1 = np.hypot(pts_w[:, 0] - pred1[:, 0], pts_w[:, 1] - pred1[:, 1])

        # Tukey biweight outlier rejection (User's rule: ignore deviating outlier points!)
        u_r = np.minimum(1.0, res1 / (2.5 * tau))
        w_tukey = (1.0 - u_r * u_r) ** 2
        w_final = w_gauss * w_tukey

        if np.sum(w_final > 1e-4) >= 4:
            Aw2 = A * w_final[:, None]
            ATA2 = A.T @ Aw2
            ATA2[0, 0] += 1e-6
            ATA2[1, 1] += 1e-6
            ATA2[2, 2] += 1e-6
            try:
                beta2 = np.linalg.solve(ATA2, Aw2.T @ pts_w)
                pred_pt = beta2[0]
            except np.linalg.LinAlgError:
                pred_pt = beta1[0]
        else:
            pred_pt = beta1[0]

        # Safety drift cap: never drift further than max(2.2, 3.0 * smoothness) px from raw point
        shift = pred_pt - ext[idx]
        shift_len = math.hypot(shift[0], shift[1])
        max_drift = max(1.0, 2.5 * smoothness + 0.5)
        if shift_len > max_drift:
            pred_pt = ext[idx] + shift * (max_drift / shift_len)

        out_idx = (idx - pad_k) if is_pure_closed_loop else idx
        out_core[out_idx] = pred_pt

    if is_pure_closed_loop:
        return np.vstack([out_core, out_core[0:1]])
    return out_core

def snap_segment_to_primitive(seg_arr, smoothness, is_pure_closed_loop=False):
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

    # Circular Arc / Circle Fit (only if enough span)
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
                        # Check angular ordering / coverage
                        if is_pure_closed_loop:
                            # Ensure points sweep almost full 2*pi
                            angs = np.arctan2(seg_arr[:-1, 1] - cy, seg_arr[:-1, 0] - cx)
                            # Sample clean circle
                            n_circ = max(24, min(180, int(math.ceil(2.0 * math.pi * R / 1.5))))
                            th = np.linspace(0, 2.0 * math.pi, n_circ + 1)
                            circ = np.column_stack([cx + R * np.cos(th), cy + R * np.sin(th)])
                            return circ
                        else:
                            # Check open arc angular sweep
                            a_start = math.atan2(seg_arr[0, 1] - cy, seg_arr[0, 0] - cx)
                            a_mid = math.atan2(seg_arr[n // 2, 1] - cy, seg_arr[n // 2, 0] - cx)
                            a_end = math.atan2(seg_arr[-1, 1] - cy, seg_arr[-1, 0] - cx)
                            # Determine sweep direction via midpoint
                            ccw_mid = (a_mid - a_start) % (2.0 * math.pi)
                            ccw_end = (a_end - a_start) % (2.0 * math.pi)
                            is_ccw = (0 < ccw_mid < ccw_end)
                            sweep = ccw_end if is_ccw else ((a_start - a_end) % (2.0 * math.pi))
                            if 0.05 < sweep < 1.95 * math.pi:
                                n_arc = max(6, min(90, int(math.ceil((R * sweep) / 1.5))))
                                t_vals = np.linspace(0.0, 1.0, n_arc)
                                sign = 1.0 if is_ccw else -1.0
                                thetas = a_start + sign * sweep * t_vals
                                arc_pts = np.column_stack([cx + R * np.cos(thetas), cy + R * np.sin(thetas)])
                                # Anchor exact endpoints
                                arc_pts[0] = seg_arr[0]
                                arc_pts[-1] = seg_arr[-1]
                                return arc_pts
        except np.linalg.LinAlgError:
            pass

    return seg_arr

def reconstruct_consensus_strokes(strokes_px, gray_img, is_invert, mode, smoothness=0.45, snap_primitives=True):
    snapped = subpixel_snap_strokes(strokes_px, gray_img, is_invert, mode)
    if smoothness <= 0.0 and not snap_primitives:
        return snapped

    result_strokes = []
    for st in snapped:
        if len(st) < 5:
            result_strokes.append(st)
            continue
        pts_arr = np.array(st, dtype=np.float64)
        is_closed = math.hypot(pts_arr[0, 0] - pts_arr[-1, 0], pts_arr[0, 1] - pts_arr[-1, 1]) < 1.5 and len(pts_arr) >= 8
        corners = find_macro_corners(pts_arr, is_closed)

        if is_closed and len(corners) == 0:
            # Pure smooth closed curve
            sm = irls_consensus_smooth(pts_arr, smoothness, is_pure_closed_loop=True)
            if snap_primitives:
                sm = snap_segment_to_primitive(sm, smoothness, is_pure_closed_loop=True)
            result_strokes.append([(float(p[0]), float(p[1])) for p in sm])
        elif is_closed and len(corners) >= 1:
            # Rotate closed loop to start at corners[0]
            core = pts_arr[:-1]
            m = len(core)
            c0 = corners[0]
            rot_core = np.vstack([core[c0:], core[:c0], core[c0:c0+1]])
            rel_corners = [0] + [(c - c0) % m for c in corners[1:]] + [m]
            rel_corners = sorted(set(rel_corners))
            assembled = []
            for k in range(len(rel_corners) - 1):
                seg = rot_core[rel_corners[k] : rel_corners[k + 1] + 1]
                sm = irls_consensus_smooth(seg, smoothness, is_pure_closed_loop=False)
                if snap_primitives:
                    sm = snap_segment_to_primitive(sm, smoothness, is_pure_closed_loop=False)
                if k > 0 and assembled:
                    assembled.extend(sm[1:].tolist())
                else:
                    assembled.extend(sm.tolist())
            result_strokes.append([(float(p[0]), float(p[1])) for p in assembled])
        else:
            # Open curve with corners [0, ..., n-1]
            assembled = []
            for k in range(len(corners) - 1):
                seg = pts_arr[corners[k] : corners[k + 1] + 1]
                sm = irls_consensus_smooth(seg, smoothness, is_pure_closed_loop=False)
                if snap_primitives:
                    sm = snap_segment_to_primitive(sm, smoothness, is_pure_closed_loop=False)
                if k > 0 and assembled:
                    assembled.extend(sm[1:].tolist())
                else:
                    assembled.extend(sm.tolist())
            result_strokes.append([(float(p[0]), float(p[1])) for p in assembled])

    return result_strokes

def main():
    img_path = Path(r"C:/Users/addag/.gemini/antigravity/brain/a7fc437a-953d-4699-890f-332fc355d634/.user_uploaded/media_1796917686372_abac25a6.jpg")
    img = cv2.imread(str(img_path))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # Enhanced binarization with thin faint ray boost
    t_otsu, b_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    bg_p75 = float(np.percentile(gray, 75))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    faint = (gray < min(195.0, bg_p75 - 42.0)) & (blackhat > 42)
    binary = ((b_otsu > 0) | faint).astype(np.uint8)

    # Filter dust < 2 px
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    cleaned = np.zeros_like(binary)
    for l in range(1, num_l):
        if stats[l, cv2.CC_STAT_AREA] >= 2:
            cleaned[labels == l] = 1

    # Compare Old Centerline vs New Consensus Centerline, and Old Outline vs New Consensus Outline
    out_dir = Path("scratch/consensus_proto")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Centerline
    skel = zhang_suen_thinning(cleaned)
    G = build_clean_skeleton_graph(skel)
    G_p = prune_spurs(G, 1.0)
    raw_cent = decompose_skeleton_graph(G_p)

    t0 = time.perf_counter()
    new_cent = reconstruct_consensus_strokes(raw_cent, gray, True, "centerline", smoothness=0.5, snap_primitives=True)
    dt_c = (time.perf_counter() - t0) * 1000.0
    print(f"Centerline consensus reconstruction: {len(raw_cent)} strokes in {dt_c:.1f} ms")

    # 2. Outline
    padded = cv2.copyMakeBorder(cleaned, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    contours, hierarchy = cv2.findContours(padded, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    raw_out = []
    if hierarchy is not None:
        hd = hierarchy[0]
        for idx, cnt in enumerate(contours):
            if len(cnt) < 3: continue
            area = cv2.contourArea(cnt)
            if area < 2.0: continue
            pts = [(float(np.clip(p[0][0]-1, 0, w-1)), float(np.clip(p[0][1]-1, 0, h-1))) for p in cnt]
            if pts[0] != pts[-1]: pts.append(pts[0])
            raw_out.append(pts)

    t0 = time.perf_counter()
    new_out = reconstruct_consensus_strokes(raw_out, gray, True, "outline", smoothness=0.5, snap_primitives=True)
    dt_o = (time.perf_counter() - t0) * 1000.0
    print(f"Outline consensus reconstruction: {len(raw_out)} strokes in {dt_o:.1f} ms")

    # Render high-res (3x) comparison panel: Input | Old Centerline | New Consensus Centerline | New Consensus Outline
    scale = 3
    def render_strokes_hi(strokes, thickness=2):
        canvas = np.full((h * scale, w * scale, 3), 255, dtype=np.uint8)
        for st in strokes:
            pts = [[int(round(p[0] * scale)), int(round(p[1] * scale))] for p in st]
            if len(pts) >= 2:
                cv2.polylines(canvas, [np.array(pts, dtype=np.int32).reshape((-1, 1, 2))], False, (2, 132, 199), thickness, cv2.LINE_AA)
        return canvas

    # Also compute baseline old centerline (without blackhat & without consensus)
    skel_old = zhang_suen_thinning((b_otsu > 0).astype(np.uint8))
    raw_old_cent = decompose_skeleton_graph(prune_spurs(build_clean_skeleton_graph(skel_old), 1.0))

    p_in = cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_LINEAR)
    p_old_c = render_strokes_hi(raw_old_cent, 3)
    p_new_c = render_strokes_hi(new_cent, 3)
    p_new_o = render_strokes_hi(new_out, 3)

    def add_hdr(panel, txt):
        hdr = np.full((48, panel.shape[1], 3), 240, dtype=np.uint8)
        cv2.putText(hdr, txt, (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2, cv2.LINE_AA)
        return np.vstack([hdr, panel])

    top_row = np.hstack([add_hdr(p_in, "1. INPUT IMAGE"), add_hdr(p_old_c, "2. PREVIOUS CENTERLINE (Jagged)")])
    bot_row = np.hstack([add_hdr(p_new_c, "3. CONSENSUS CENTERLINE (Smooth + Rays)"), add_hdr(p_new_o, "4. CONSENSUS OUTLINE (Smooth + Arcs)")])
    grid = np.vstack([top_row, bot_row])
    out_file = out_dir / "image2_consensus_comparison.png"
    cv2.imwrite(str(out_file), grid)
    print(f"Saved visual grid: {out_file} ({grid.shape})")

if __name__ == "__main__":
    main()
