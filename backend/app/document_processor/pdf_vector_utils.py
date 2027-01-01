"""
Native PDF Vector, Table, Math Span & Layout Extraction Utilities.

Fast, zero-raster extraction of PyMuPDF drawings (`get_drawings()`),
table cell splitting / dict-based text recovery, matrix tall-bracket
synthesis, and character/span-level math/code positioning.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

from app.document_processor.ocr_helper import OcrService

PT_TO_MM: float = 25.4 / 72.0

# Tall Symbol-font multi-glyph matrix/piecewise bracket PUA codepoints
LEFT_BRACKET_PUA = {
    "\uf0e6": "(",
    "\uf0e7": "(",
    "\uf0e8": "(",
    "\uf0e9": "[",
    "\uf0ea": "[",
    "\uf0eb": "[",
    "\uf0ec": "{",
    "\uf0ed": "{",
    "\uf0ee": "{",
}
RIGHT_BRACKET_PUA = {
    "\uf0f6": ")",
    "\uf0f7": ")",
    "\uf0f8": ")",
    "\uf0f9": "]",
    "\uf0fa": "]",
    "\uf0fb": "]",
    "\uf0fc": "}",
    "\uf0fd": "}",
    "\uf0fe": "}",
}
ALL_TALL_BRACKET_PUA = {**LEFT_BRACKET_PUA, **RIGHT_BRACKET_PUA}


def _is_light_fill_or_bg(rgb: Optional[Tuple[float, ...]], lum_thresh: float = 0.78) -> bool:
    if not rgb:
        return True
    try:
        r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        return lum >= lum_thresh
    except (TypeError, ValueError, IndexError):
        return False


def _eval_cubic_bezier(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    samples: int,
) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    for i in range(samples + 1):
        t = i / samples
        u = 1.0 - t
        uu = u * u
        tt = t * t
        x = (uu * u) * p0[0] + 3.0 * (uu * t) * p1[0] + 3.0 * (u * tt) * p2[0] + (tt * t) * p3[0]
        y = (uu * u) * p0[1] + 3.0 * (uu * t) * p1[1] + 3.0 * (u * tt) * p2[1] + (tt * t) * p3[1]
        pts.append((float(x), float(y)))
    return pts


def _parse_dash_pattern(dashes_str: Optional[str]) -> List[float]:
    if not dashes_str:
        return []
    m = re.search(r"\[\s*([^\]]+)\s*\]", str(dashes_str))
    if not m:
        return []
    vals: List[float] = []
    for tok in m.group(1).split():
        try:
            v = float(tok)
            if v > 0.05:
                vals.append(v)
        except ValueError:
            pass
    if len(vals) == 1:
        vals = [vals[0], vals[0]]
    return vals if len(vals) >= 2 else []


def _apply_dash_pattern(
    poly: List[Tuple[float, float]],
    pattern: List[float],
) -> List[List[Tuple[float, float]]]:
    """Splits a polyline into dashed sub-polylines matching a PDF [on, off] pattern."""
    if len(poly) < 2 or not pattern:
        return [poly] if len(poly) >= 2 else []

    out: List[List[Tuple[float, float]]] = []
    pat_idx = 0
    is_on = True
    rem = pattern[0]
    curr_dash: List[Tuple[float, float]] = [poly[0]] if is_on else []

    for i in range(len(poly) - 1):
        ax, ay = poly[i]
        bx, by = poly[i + 1]
        seg_len = math.hypot(bx - ax, by - ay)
        if seg_len < 1e-6:
            continue
        pos = 0.0
        while pos < seg_len - 1e-6:
            step = min(rem, seg_len - pos)
            t1 = (pos + step) / seg_len
            px = ax + (bx - ax) * t1
            py = ay + (by - ay) * t1
            if is_on:
                if not curr_dash:
                    t0 = pos / seg_len
                    curr_dash.append((ax + (bx - ax) * t0, ay + (by - ay) * t0))
                curr_dash.append((px, py))
            pos += step
            rem -= step
            if rem <= 1e-6:
                if is_on and len(curr_dash) >= 2:
                    out.append(curr_dash)
                    curr_dash = []
                pat_idx = (pat_idx + 1) % len(pattern)
                is_on = (pat_idx % 2 == 0)
                rem = pattern[pat_idx]
                if is_on and pos < seg_len - 1e-6:
                    curr_dash = [(px, py)]

    if is_on and len(curr_dash) >= 2:
        out.append(curr_dash)
    return out


def _append_segment_or_extend(
    polylines: List[List[Tuple[float, float]]],
    pts: List[Tuple[float, float]],
    snap_tol: float = 0.6,
) -> None:
    if len(pts) < 2:
        return
    if polylines:
        last = polylines[-1]
        if math.hypot(last[-1][0] - pts[0][0], last[-1][1] - pts[0][1]) <= snap_tol:
            last.extend(pts[1:])
            return
    polylines.append(list(pts))


def _segment_overlaps_table(
    poly: List[Tuple[float, float]],
    table_bboxes: List[List[float]],
    tol: float = 11.5,
) -> bool:
    """
    Returns True when a simple axis-aligned line or rectangle aligns cleanly
    with a structured table grid already rendered by TableElement.
    Non-axis-aligned paths (curves, diamonds, diagonals) are never suppressed.
    """
    if not table_bboxes or len(poly) < 2:
        return False
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)

    is_horiz = (y1 - y0) <= 1.2
    is_vert = (x1 - x0) <= 1.2
    is_rect = len(poly) in (4, 5) and (x1 - x0) > 1.2 and (y1 - y0) > 1.2 and all(
        abs(poly[i][0] - poly[i + 1][0]) < 1.0 or abs(poly[i][1] - poly[i + 1][1]) < 1.0
        for i in range(len(poly) - 1)
    )
    if not (is_horiz or is_vert or is_rect):
        return False

    for tb in table_bboxes:
        if len(tb) < 4:
            continue
        tx0, ty0, tx1, ty1 = tb[:4]
        if x0 >= tx0 - tol and x1 <= tx1 + tol and y0 >= ty0 - tol and y1 <= ty1 + tol:
            return True
    return False


def _merge_and_extend_page_borders(
    strokes_pt: List[List[Tuple[float, float]]],
    page_w_pt: float,
    page_h_pt: float,
) -> Tuple[List[List[Tuple[float, float]]], List[List[Tuple[float, float]]]]:
    """
    Separates full-page border frames and rules from diagram strokes, snapping
    border corners cleanly where Word exported small corner fill caps separately.
    Returns ``(frame_strokes_pt, body_strokes_pt)``.
    """
    frame_strokes: List[List[Tuple[float, float]]] = []
    body_strokes: List[List[Tuple[float, float]]] = []
    edge_band = 55.0

    for st in strokes_pt:
        if len(st) < 2:
            continue
        xs = [p[0] for p in st]
        ys = [p[1] for p in st]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        w, h = x1 - x0, y1 - y0

        is_border_seg = (
            len(st) <= 5
            and (
                (w > page_w_pt * 0.65 and h < 6.0 and (y0 < edge_band or y1 > page_h_pt - edge_band))
                or (h > page_h_pt * 0.65 and w < 6.0 and (x0 < edge_band or x1 > page_w_pt - edge_band))
                or (w > page_w_pt * 0.72 and h > page_h_pt * 0.72)
            )
        )
        if is_border_seg:
            # Extend horizontal/vertical border bar slightly if Word left <=5pt corner cap gap
            if len(st) == 2 and w > page_w_pt * 0.65 and h < 3.0:
                ym = 0.5 * (st[0][1] + st[1][1])
                lx = x0 - 2.9 if 20.0 <= x0 <= 40.0 else x0
                rx = x1 + 2.9 if page_w_pt - 40.0 <= x1 <= page_w_pt - 20.0 else x1
                frame_strokes.append([(lx, ym), (rx, ym)])
            elif len(st) == 2 and h > page_h_pt * 0.65 and w < 3.0:
                xm = 0.5 * (st[0][0] + st[1][0])
                ty = y0 - 2.9 if 20.0 <= y0 <= 40.0 else y0
                by = y1 + 2.9 if page_h_pt - 40.0 <= y1 <= page_h_pt - 20.0 else y1
                frame_strokes.append([(xm, ty), (xm, by)])
            else:
                frame_strokes.append(st)
        else:
            body_strokes.append(st)

    return frame_strokes, body_strokes


def _deduplicate_strokes_pt(
    strokes: List[List[Tuple[float, float]]],
    tol: float = 0.75,
) -> List[List[Tuple[float, float]]]:
    seen = set()
    out: List[List[Tuple[float, float]]] = []
    q = 1.0 / max(0.1, tol)
    for st in strokes:
        if len(st) < 2:
            continue
        p0 = (round(st[0][0] * q), round(st[0][1] * q))
        p1 = (round(st[-1][0] * q), round(st[-1][1] * q))
        mid = (round(st[len(st) // 2][0] * q), round(st[len(st) // 2][1] * q))
        key = (min(p0, p1), max(p0, p1), mid, len(st))
        if key in seen:
            continue
        seen.add(key)
        out.append(st)
    return out


def extract_pdf_vector_diagrams(
    page: Any,
    page_num: int,
    excluded_table_bboxes: Optional[List[List[float]]] = None,
    extra_bracket_strokes_pt: Optional[List[List[Tuple[float, float]]]] = None,
) -> List[Dict[str, Any]]:
    """
    Converts native PyMuPDF vector paths (`page.get_drawings()`) plus synthesized
    matrix brackets into grouped diagram payloads with mm-unit vector strokes and
    pt-unit bounding boxes.
    """
    drawings = page.get_drawings() or []
    excluded_tbs = excluded_table_bboxes or []
    page_w = float(page.rect.width)
    page_h = float(page.rect.height)

    raw_strokes_pt: List[List[Tuple[float, float]]] = []

    for d in drawings:
        rect = d.get("rect")
        if rect is None:
            continue
        rw, rh = float(rect.width), float(rect.height)

        color = d.get("color")
        fill = d.get("fill")
        s_op = d.get("stroke_opacity")
        f_op = d.get("fill_opacity")
        has_stroke = (
            color is not None
            and (s_op is None or float(s_op) > 0.05)
            and not _is_light_fill_or_bg(color, lum_thresh=0.92)
        )
        has_dark_fill = (
            fill is not None
            and (f_op is None or float(f_op) > 0.05)
            and not _is_light_fill_or_bg(fill, lum_thresh=0.84)
        )

        if not has_stroke and not has_dark_fill:
            continue

        # Skip giant page-spanning background banners or table cell fill highlights, but keep filled chart bars & diagram cards
        if not has_stroke and has_dark_fill and min(rw, rh) > 4.5 and max(rw, rh) > 25.0:
            items_chk = d.get("items") or []
            if len(items_chk) == 1 and items_chk[0][0] == "re":
                r_chk = items_chk[0][1]
                is_page_banner = rw > page_w * 0.72 or rh > page_h * 0.72
                in_table = _segment_overlaps_table([(float(r_chk.x0), float(r_chk.y0)), (float(r_chk.x1), float(r_chk.y1))], excluded_tbs)
                if is_page_banner or in_table:
                    continue

        # Skip tiny isolated dot artifacts/corner caps <= 5pt x 5pt when fill-only
        if not has_stroke and has_dark_fill and rw <= 5.0 and rh <= 5.0:
            continue

        # Thin dark filled rects represent horizontal/vertical rules, underlines, table borders
        items = d.get("items") or []
        if (
            not has_stroke
            and has_dark_fill
            and len(items) == 1
            and items[0][0] == "re"
            and min(rw, rh) <= 4.5
            and max(rw, rh) >= 4.0
        ):
            r = items[0][1]
            if float(r.width) >= float(r.height):
                ym = 0.5 * (float(r.y0) + float(r.y1))
                seg = [(float(r.x0), ym), (float(r.x1), ym)]
            else:
                xm = 0.5 * (float(r.x0) + float(r.x1))
                seg = [(xm, float(r.y0)), (xm, float(r.y1))]
            if not _segment_overlaps_table(seg, excluded_tbs):
                raw_strokes_pt.append(seg)
            continue

        # General path items ('l', 're', 'qu', 'c')
        sub_polys: List[List[Tuple[float, float]]] = []
        for it in items:
            op = it[0]
            if op == "l":
                p1, p2 = it[1], it[2]
                _append_segment_or_extend(
                    sub_polys,
                    [(float(p1.x), float(p1.y)), (float(p2.x), float(p2.y))],
                )
            elif op == "re":
                r = it[1]
                x0, y0, x1, y1 = float(r.x0), float(r.y0), float(r.x1), float(r.y1)
                if min(x1 - x0, y1 - y0) < 0.8 and max(x1 - x0, y1 - y0) >= 4.0:
                    if (x1 - x0) >= (y1 - y0):
                        ym = 0.5 * (y0 + y1)
                        sub_polys.append([(x0, ym), (x1, ym)])
                    else:
                        xm = 0.5 * (x0 + x1)
                        sub_polys.append([(xm, y0), (xm, y1)])
                else:
                    sub_polys.append([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)])
            elif op == "qu":
                q = it[1]
                sub_polys.append([
                    (float(q.ul.x), float(q.ul.y)),
                    (float(q.ur.x), float(q.ur.y)),
                    (float(q.lr.x), float(q.lr.y)),
                    (float(q.ll.x), float(q.ll.y)),
                    (float(q.ul.x), float(q.ul.y)),
                ])
            elif op == "c":
                p0, p1, p2, p3 = it[1], it[2], it[3], it[4]
                chord = math.hypot(float(p3.x) - float(p0.x), float(p3.y) - float(p0.y))
                samples = max(8, min(20, int(chord / 4.0) + 6))
                bez_pts = _eval_cubic_bezier(
                    (float(p0.x), float(p0.y)),
                    (float(p1.x), float(p1.y)),
                    (float(p2.x), float(p2.y)),
                    (float(p3.x), float(p3.y)),
                    samples=samples,
                )
                _append_segment_or_extend(sub_polys, bez_pts)

        if d.get("closePath"):
            for sp in sub_polys:
                if len(sp) >= 3 and math.hypot(sp[-1][0] - sp[0][0], sp[-1][1] - sp[0][1]) > 0.6:
                    sp.append(sp[0])

        dash_pat = _parse_dash_pattern(d.get("dashes"))
        final_polys: List[List[Tuple[float, float]]] = []
        for sp in sub_polys:
            if dash_pat:
                final_polys.extend(_apply_dash_pattern(sp, dash_pat))
            else:
                final_polys.append(sp)

        for fp in final_polys:
            if len(fp) >= 2 and not _segment_overlaps_table(fp, excluded_tbs):
                raw_strokes_pt.append(fp)

    if extra_bracket_strokes_pt:
        raw_strokes_pt.extend(extra_bracket_strokes_pt)

    raw_strokes_pt = _deduplicate_strokes_pt(raw_strokes_pt)
    if not raw_strokes_pt:
        return []

    frame_pt, body_pt = _merge_and_extend_page_borders(raw_strokes_pt, page_w, page_h)
    results: List[Dict[str, Any]] = []

    def _to_mm_payload(strokes: List[List[Tuple[float, float]]], diag_id: str, desc: str) -> Optional[Dict[str, Any]]:
        if not strokes:
            return None
        xs = [p[0] for st in strokes for p in st]
        ys = [p[1] for st in strokes for p in st]
        bx0, by0, bx1, by1 = min(xs), min(ys), max(xs), max(ys)
        strokes_mm = [
            [(round(px * PT_TO_MM, 3), round(py * PT_TO_MM, 3)) for px, py in st]
            for st in strokes
        ]
        return {
            "diagram_id": diag_id,
            "description": desc,
            "bbox": [round(bx0, 2), round(by0, 2), round(bx1, 2), round(by1, 2)],
            "width_mm": round(max(0.5, (bx1 - bx0) * PT_TO_MM), 2),
            "height_mm": round(max(0.5, (by1 - by0) * PT_TO_MM), 2),
            "vector_strokes": strokes_mm,
        }

    # Emit page border frame cleanly as separate overlay object
    if frame_pt:
        item = _to_mm_payload(frame_pt, f"VEC_FRAME_P{page_num}", "Native PDF Page Border")
        if item:
            results.append(item)

    # Cluster body strokes by proximity (Union-Find on bbox expanded by 8pt)
    if body_pt:
        n = len(body_pt)
        boxes = []
        for st in body_pt:
            xs = [p[0] for p in st]
            ys = [p[1] for p in st]
            boxes.append((min(xs) - 8.0, min(ys) - 8.0, max(xs) + 8.0, max(ys) + 8.0))

        parent = list(range(n))

        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for i in range(n):
            ax0, ay0, ax1, ay1 = boxes[i]
            for j in range(i + 1, n):
                bx0, by0, bx1, by1 = boxes[j]
                if not (ax1 < bx0 or bx1 < ax0 or ay1 < by0 or by1 < ay0):
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[rj] = ri

        groups: Dict[int, List[List[Tuple[float, float]]]] = {}
        for i, st in enumerate(body_pt):
            root = find(i)
            groups.setdefault(root, []).append(st)

        # Sort clusters top-to-bottom
        ordered_groups = sorted(
            groups.values(),
            key=lambda sts: (min(p[1] for st in sts for p in st), min(p[0] for st in sts for p in st)),
        )
        for idx, grp in enumerate(ordered_groups, start=1):
            item = _to_mm_payload(grp, f"VEC_P{page_num}_{idx}", "Native PDF Vector Graphic")
            if item:
                results.append(item)

    return results


def _collect_cell_text_from_rawdict(
    raw_blocks: List[Dict[str, Any]],
    cell_rect: Tuple[float, float, float, float],
    tol: float = 2.5,
) -> str:
    """
    Reconstructs clean cell text directly from rawdict character centroids falling
    within a PDF table cell rectangle, preventing PyMuPDF extract() mid-word breaks.
    """
    cx0, cy0, cx1, cy1 = cell_rect
    chars: List[Tuple[float, float, float, float, str, str]] = []

    for b in raw_blocks:
        if b.get("type") != 0:
            continue
        bx0, by0, bx1, by1 = b.get("bbox", (0, 0, 0, 0))
        if bx1 < cx0 - tol or bx0 > cx1 + tol or by1 < cy0 - tol or by0 > cy1 + tol:
            continue
        for l in b.get("lines", []):
            lx0, ly0, lx1, ly1 = l.get("bbox", (0, 0, 0, 0))
            if lx1 < cx0 - tol or lx0 > cx1 + tol or ly1 < cy0 - tol or ly0 > cy1 + tol:
                continue
            for s in l.get("spans", []):
                font = s.get("font", "")
                sz = float(s.get("size", 11.0) or 11.0)
                if "chars" in s and s["chars"]:
                    for ch in s["chars"]:
                        cb = ch.get("bbox", (0, 0, 0, 0))
                        mx = 0.5 * (cb[0] + cb[2])
                        my = 0.5 * (cb[1] + cb[3])
                        if (cx0 - tol <= mx <= cx1 + tol) and (cy0 - tol <= my <= cy1 + tol):
                            txt = OcrService.normalize_pua_and_symbols(ch.get("c", ""), font)
                            if txt:
                                chars.append((my, float(cb[0]), float(cb[2]), sz, txt, font))
                else:
                    sb = s.get("bbox", (0, 0, 0, 0))
                    mx = 0.5 * (sb[0] + sb[2])
                    my = 0.5 * (sb[1] + sb[3])
                    if (cx0 - tol <= mx <= cx1 + tol) and (cy0 - tol <= my <= cy1 + tol):
                        txt = OcrService.normalize_pua_and_symbols(s.get("text", ""), font)
                        if txt.strip():
                            chars.append((my, float(sb[0]), float(sb[2]), sz, txt, font))

    if not chars:
        return ""

    # Group characters into horizontal visual rows within cell
    chars.sort(key=lambda item: (round(item[0] / 3.0), item[1]))
    lines: List[List[Tuple[float, float, float, float, str, str]]] = []
    for ch in chars:
        if not lines:
            lines.append([ch])
        else:
            prev_y = sum(item[0] for item in lines[-1]) / len(lines[-1])
            avg_sz = sum(item[3] for item in lines[-1]) / len(lines[-1])
            if abs(ch[0] - prev_y) <= max(4.0, avg_sz * 0.45):
                lines[-1].append(ch)
            else:
                lines.append([ch])

    rendered_lines: List[str] = []
    for ln in lines:
        ln.sort(key=lambda item: item[1])
        parts: List[str] = []
        prev_x1: Optional[float] = None
        for _, sx0, sx1, sz, txt, _ in ln:
            if prev_x1 is not None and (sx0 - prev_x1) > max(1.8, sz * 0.22):
                if not (parts and parts[-1].endswith(" ")) and not txt.startswith(" "):
                    parts.append(" ")
            parts.append(txt)
            prev_x1 = sx1
        line_str = re.sub(r"\s+", " ", "".join(parts)).strip()
        if line_str:
            rendered_lines.append(line_str)

    return "\n".join(rendered_lines)


def clean_and_split_tables(
    raw_tables: List[Any],
    raw_blocks: List[Dict[str, Any]],
    page_drawings: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """
    Re-extracts clean cell contents using `rawdict` spans, rejects borderless
    multi-column prose misclassified as tables, splits multi-table merges at
    completely empty separator columns, and filters isolated single-column callouts.
    """
    # Collect drawn horizontal/vertical rule rects for table-vs-prose gating
    rule_rects: List[Tuple[float, float, float, float]] = []
    if page_drawings:
        for d in page_drawings:
            r = d.get("rect")
            if r is not None:
                rw = float(r.x1 - r.x0)
                rh = float(r.y1 - r.y0)
                if (rw >= 15.0 and rh <= 4.0) or (rh >= 10.0 and rw <= 4.0):
                    rule_rects.append((float(r.x0), float(r.y0), float(r.x1), float(r.y1)))
            for item in (d.get("items") or []):
                if item and item[0] == "l":
                    p1, p2 = item[1], item[2]
                    if abs(p1.y - p2.y) <= 1.5 and abs(p1.x - p2.x) >= 15.0:
                        rule_rects.append((float(min(p1.x, p2.x)), float(p1.y - 1), float(max(p1.x, p2.x)), float(p1.y + 1)))
                    elif abs(p1.x - p2.x) <= 1.5 and abs(p1.y - p2.y) >= 10.0:
                        rule_rects.append((float(p1.x - 1), float(min(p1.y, p2.y)), float(p1.x + 1), float(max(p1.y, p2.y))))
                elif item and item[0] == "re":
                    rr = item[1]
                    if (rr.width >= 15.0 and rr.height >= 10.0) or (rr.width >= 15.0 and rr.height <= 4.0) or (rr.height >= 10.0 and rr.width <= 4.0):
                        rule_rects.append((float(rr.x0), float(rr.y0), float(rr.x1), float(rr.y1)))

    cleaned_tables: List[Dict[str, Any]] = []

    for tbl in raw_tables:
        raw_grid = tbl.extract() or []
        if not raw_grid:
            continue

        row_count = len(raw_grid)
        col_count = max(len(r) for r in raw_grid)

        # Build matrix of cell bboxes and rawdict text
        cell_boxes: List[List[Optional[Tuple[float, float, float, float]]]] = []
        text_grid: List[List[str]] = []

        tbl_rows = getattr(tbl, "rows", None)
        for r_idx in range(row_count):
            row_boxes: List[Optional[Tuple[float, float, float, float]]] = []
            row_texts: List[str] = []
            pymupdf_row_cells = tbl_rows[r_idx].cells if (tbl_rows and r_idx < len(tbl_rows)) else None
            for c_idx in range(col_count):
                c_rect = None
                if pymupdf_row_cells and c_idx < len(pymupdf_row_cells) and pymupdf_row_cells[c_idx]:
                    c_rect = tuple(float(v) for v in pymupdf_row_cells[c_idx][:4])
                row_boxes.append(c_rect)

                txt = ""
                if c_rect:
                    txt = _collect_cell_text_from_rawdict(raw_blocks, c_rect)
                if not txt and c_idx < len(raw_grid[r_idx]):
                    raw_val = raw_grid[r_idx][c_idx]
                    if raw_val:
                        txt = OcrService.normalize_text(str(raw_val)).strip()
                row_texts.append(txt)
            cell_boxes.append(row_boxes)
            text_grid.append(row_texts)

        # Determine empty columns vs narrow border-gap columns (< 14pt) vs wide table-split gaps (>= 14pt)
        col_widths_raw: List[float] = []
        for c in range(col_count):
            ws = [cell_boxes[r][c][2] - cell_boxes[r][c][0] for r in range(row_count) if cell_boxes[r][c]]
            col_widths_raw.append(max(ws) if ws else 0.0)

        non_empty_cols = [
            any(bool(text_grid[r][c].strip()) for r in range(row_count))
            for c in range(col_count)
        ]

        # Split at wide empty columns (>= 14pt) which separate independent side-by-side tables;
        # drop narrow empty columns (< 14pt) which are just double-rule padding inside one table.
        col_groups: List[List[int]] = []
        curr_grp: List[int] = []
        for c_idx, has_data in enumerate(non_empty_cols):
            if has_data:
                curr_grp.append(c_idx)
            elif col_widths_raw[c_idx] >= 14.0:
                if curr_grp:
                    col_groups.append(curr_grp)
                    curr_grp = []
            # else: narrow empty padding column -> ignore without splitting the table
        if curr_grp:
            col_groups.append(curr_grp)

        for grp in col_groups:
            # Drop fake 1-col callouts attached by whitespace/arrows (e.g. DBMS p9 right callout)
            non_empty_cells_in_grp = sum(
                1 for r in range(row_count) for c in grp if text_grid[r][c].strip()
            )
            if len(grp) <= 1 and non_empty_cells_in_grp <= 2 and len(col_groups) > 1:
                continue

            # Trim trailing empty rows within this sub-table (important for mismatched side-by-side heights)
            sub_rows: List[List[str]] = []
            valid_row_indices: List[int] = []
            for r_idx in range(row_count):
                r_vals = [text_grid[r_idx][c] for c in grp]
                if any(v.strip() for v in r_vals) or not sub_rows:
                    sub_rows.append(r_vals)
                    valid_row_indices.append(r_idx)
            # Remove trailing completely empty rows after valid rows
            while len(sub_rows) > 1 and not any(v.strip() for v in sub_rows[-1]):
                sub_rows.pop()
                valid_row_indices.pop()

            if len(sub_rows) < 2 and len(grp) < 2:
                continue

            # Compute exact sub-table bbox & per-column widths / row heights
            xs0, ys0, xs1, ys1 = [], [], [], []
            for r_idx in valid_row_indices:
                for c in grp:
                    cb = cell_boxes[r_idx][c]
                    if cb:
                        xs0.append(cb[0])
                        ys0.append(cb[1])
                        xs1.append(cb[2])
                        ys1.append(cb[3])
            if xs0:
                sub_bbox = [round(min(xs0), 2), round(min(ys0), 2), round(max(xs1), 2), round(max(ys1), 2)]
            else:
                tb = [float(v) for v in tbl.bbox[:4]]
                sub_bbox = [round(tb[0], 2), round(tb[1], 2), round(tb[2], 2), round(tb[3], 2)]

            col_widths: List[float] = []
            for c in grp:
                widths_c = [cell_boxes[r][c][2] - cell_boxes[r][c][0] for r in valid_row_indices if cell_boxes[r][c]]
                col_widths.append(round(max(widths_c) if widths_c else (sub_bbox[2] - sub_bbox[0]) / max(1, len(grp)), 2))

            row_heights: List[float] = []
            for r_idx in valid_row_indices:
                heights_r = [cell_boxes[r_idx][c][3] - cell_boxes[r_idx][c][1] for c in grp if cell_boxes[r_idx][c]]
                row_heights.append(round(max(heights_r) if heights_r else 14.0, 2))

            # Reject borderless multi-column prose misclassified by PyMuPDF as a table
            if page_drawings is not None:
                has_grid_rules = sum(
                    1 for rx0, ry0, rx1, ry1 in rule_rects
                    if rx1 >= sub_bbox[0] - 4.0 and rx0 <= sub_bbox[2] + 4.0
                    and ry1 >= sub_bbox[1] - 4.0 and ry0 <= sub_bbox[3] + 4.0
                ) >= 2
                if not has_grid_rules:
                    all_cells = [c.strip() for r in sub_rows for c in r if c.strip()]
                    if all_cells:
                        long_prose_cells = sum(1 for c in all_cells if len(c.split()) >= 4)
                        # Real borderless data tables are compact key/value/number grids; multi-column prose has repeated Line/sentence phrasing
                        same_prefix_cols = sum(
                            1 for ci in range(len(grp))
                            if len(sub_rows) >= 2
                            and all(len(sub_rows[ri][ci].split()) >= 2 for ri in range(len(sub_rows)))
                            and len({sub_rows[ri][ci].split()[0].lower() for ri in range(len(sub_rows))}) == 1
                        )
                        if (long_prose_cells / len(all_cells)) > 0.30 or same_prefix_cols >= max(2, len(grp)):
                            continue

            cleaned_tables.append({
                "headers": sub_rows[0],
                "rows": sub_rows[1:],
                "bbox": sub_bbox,
                "col_widths_pt": col_widths,
                "row_heights_pt": row_heights,
            })

    return cleaned_tables


def split_rawdict_span_runs(
    raw_line: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Inspects PyMuPDF `rawdict` characters in a line to:
    1. Separate tall Symbol-font matrix brackets (`bracket_pieces`),
    2. Split wide kerning gaps in Symbol/math spans (e.g. `'()'` around `'x'`,
       `'c e'` around subscript `'1'`, `'\\uf03d\\uf0ea'`),
    3. Compute accurate visible non-whitespace runs (`spans_out`) with font size,
       bold/italic flags, and baseline coordinates.
    Returns ``(spans_out, bracket_pieces)``.
    """
    spans_out: List[Dict[str, Any]] = []
    bracket_pieces: List[Dict[str, Any]] = []
    line_dir = raw_line.get("dir", (1, 0))

    for s in raw_line.get("spans", []):
        font = s.get("font", "")
        flags = int(s.get("flags", 0) or 0)
        sz = float(s.get("size", 11.0) or 11.0)
        is_bold = bool(flags & 16) or "bold" in font.lower() or "black" in font.lower()
        is_italic = bool(flags & 2) or "italic" in font.lower() or "oblique" in font.lower()
        is_symbol = "symbol" in font.lower() or "wingding" in font.lower()
        origin_y = float(s.get("origin", (0.0, s.get("bbox", (0, 0, 0, 0))[3] - sz * 0.2))[1])

        chars = s.get("chars")
        if not chars:
            txt = OcrService.normalize_pua_and_symbols(s.get("text", ""), font)
            if txt.strip():
                sb = [float(v) for v in s.get("bbox", (0, 0, 0, 0))]
                spans_out.append({
                    "text": txt,
                    "x0_pt": sb[0],
                    "y0_pt": sb[1],
                    "x1_pt": sb[2],
                    "y1_pt": sb[3],
                    "baseline_pt": origin_y,
                    "font_size_pt": sz,
                    "bold": is_bold,
                    "italic": is_italic,
                    "font_name": font or None,
                })
            continue

        # Walk individual chars to isolate tall matrix brackets & wide intra-span gaps
        curr_chars: List[Dict[str, Any]] = []

        def _flush_curr() -> None:
            if not curr_chars:
                return
            # Trim leading and trailing pure space chars from span geometry while keeping inner spaces
            first_i = 0
            while first_i < len(curr_chars) and curr_chars[first_i]["c"] == " ":
                first_i += 1
            last_i = len(curr_chars) - 1
            while last_i >= first_i and curr_chars[last_i]["c"] == " ":
                last_i -= 1
            if first_i > last_i:
                curr_chars.clear()
                return
            vis = curr_chars[first_i:last_i + 1]
            txt = "".join(ch["c"] for ch in vis).replace("\xa0", " ").replace("\xad", "-")
            norm = OcrService.normalize_pua_and_symbols(txt, font)
            spans_out.append({
                "text": norm,
                "x0_pt": min(ch["x0"] for ch in vis),
                "y0_pt": min(ch["y0"] for ch in vis),
                "x1_pt": max(ch["x1"] for ch in vis),
                "y1_pt": max(ch["y1"] for ch in vis),
                "baseline_pt": origin_y,
                "font_size_pt": sz,
                "bold": is_bold,
                "italic": is_italic,
                "font_name": font or None,
            })
            curr_chars.clear()

        for ch in chars:
            raw_c = ch.get("c", "")
            cb = ch.get("bbox", (0, 0, 0, 0))
            cx0, cy0, cx1, cy1 = float(cb[0]), float(cb[1]), float(cb[2]), float(cb[3])

            if raw_c in ALL_TALL_BRACKET_PUA and is_symbol:
                _flush_curr()
                bracket_pieces.append({
                    "kind": ALL_TALL_BRACKET_PUA[raw_c],
                    "x0": cx0,
                    "y0": cy0,
                    "x1": cx1,
                    "y1": cy1,
                })
                continue

            if curr_chars:
                prev_x1 = curr_chars[-1]["x1"]
                gap = cx0 - prev_x1
                # Split on large horizontal jump (e.g. '()' enclosing 'x', or 'c e' around subscript)
                gap_thresh = sz * (0.18 if is_symbol else 0.42)
                if raw_c != " " and curr_chars[-1]["c"] != " " and gap > gap_thresh:
                    _flush_curr()
                elif (
                    raw_c != " "
                    and len(curr_chars) >= 2
                    and curr_chars[-1]["c"] == " "
                    and is_italic
                    and (cx0 - curr_chars[-2]["x1"]) > sz * 0.14
                ):
                    # Italic math variables with gap reserved for inline subscript (e.g. 'c 1 e')
                    _flush_curr()

            curr_chars.append({"c": raw_c, "x0": cx0, "y0": cy0, "x1": cx1, "y1": cy1})

        _flush_curr()

    return spans_out, bracket_pieces


def synthesize_matrix_bracket_strokes(
    bracket_pieces: List[Dict[str, Any]],
) -> List[List[Tuple[float, float]]]:
    """
    Merges vertically stacked Symbol tall-bracket pieces (`[` `]` `(` `)` `{` `}`)
    at matching X coordinates into crisp continuous single vector strokes.
    """
    if not bracket_pieces:
        return []

    by_kind: Dict[str, List[Dict[str, Any]]] = {}
    for bp in bracket_pieces:
        by_kind.setdefault(bp["kind"], []).append(bp)

    strokes_pt: List[List[Tuple[float, float]]] = []
    for kind, pieces in by_kind.items():
        # Cluster pieces horizontally within 5pt
        pieces.sort(key=lambda p: (p["x0"], p["y0"]))
        cols: List[List[Dict[str, Any]]] = []
        for p in pieces:
            if not cols or abs(p["x0"] - cols[-1][0]["x0"]) > 5.0:
                cols.append([p])
            else:
                cols[-1].append(p)

        for col in cols:
            # Also split vertically if two matrices sit at same X on page
            col.sort(key=lambda p: p["y0"])
            stacks: List[List[Dict[str, Any]]] = [[col[0]]]
            for p in col[1:]:
                if p["y0"] - stacks[-1][-1]["y1"] <= 14.0:
                    stacks[-1].append(p)
                else:
                    stacks.append([p])

            for st in stacks:
                x0 = min(p["x0"] for p in st)
                x1 = max(p["x1"] for p in st)
                y0 = min(p["y0"] for p in st) + 1.5
                y1 = max(p["y1"] for p in st) - 1.5
                xm = 0.5 * (x0 + x1)
                hook = max(2.2, min(4.2, (x1 - x0) * 0.7))

                if kind == "[":
                    strokes_pt.append([(xm + hook, y0), (xm, y0), (xm, y1), (xm + hook, y1)])
                elif kind == "]":
                    strokes_pt.append([(xm - hook, y0), (xm, y0), (xm, y1), (xm - hook, y1)])
                elif kind == "(":
                    ym = 0.5 * (y0 + y1)
                    strokes_pt.append([
                        (xm + hook, y0),
                        (xm, y0 + 0.22 * (y1 - y0)),
                        (xm - hook * 0.35, ym),
                        (xm, y1 - 0.22 * (y1 - y0)),
                        (xm + hook, y1),
                    ])
                elif kind == ")":
                    ym = 0.5 * (y0 + y1)
                    strokes_pt.append([
                        (xm - hook, y0),
                        (xm, y0 + 0.22 * (y1 - y0)),
                        (xm + hook * 0.35, ym),
                        (xm, y1 - 0.22 * (y1 - y0)),
                        (xm - hook, y1),
                    ])
                elif kind in ("{", "}"):
                    ym = 0.5 * (y0 + y1)
                    sign = 1.0 if kind == "{" else -1.0
                    strokes_pt.append([
                        (xm + sign * hook, y0),
                        (xm, y0 + 3.0),
                        (xm, ym - 2.0),
                        (xm - sign * hook * 0.8, ym),
                        (xm, ym + 2.0),
                        (xm, y1 - 3.0),
                        (xm + sign * hook, y1),
                    ])

    return strokes_pt


def _spans_to_readable_text(spans: List[Dict[str, Any]]) -> str:
    """
    Formats a list of positioned spans (potentially containing superscripts/subscripts)
    into clean left-to-right linear text for intermediate JSON / UI display.
    """
    if not spans:
        return ""
    ordered = sorted(spans, key=lambda s: (s["x0_pt"], s["baseline_pt"]))
    sizes = [s["font_size_pt"] for s in ordered]
    main_sz = max(sizes) if sizes else 11.0

    # Group distinct baseline rows (e.g. matrix row 1 vs row 2) if vertical diff >= 0.75 * main_sz
    # Exception: fraction numerator/denominator (narrow stack) stays inline with "/"
    parts: List[str] = []
    prev_x1: Optional[float] = None
    prev_base: Optional[float] = None
    for s in ordered:
        txt = s["text"]
        if not txt:
            continue
        if prev_x1 is not None:
            dx = s["x0_pt"] - prev_x1
            dy = abs(s["baseline_pt"] - prev_base) if prev_base is not None else 0.0
            if dx > max(1.6, s["font_size_pt"] * 0.18) or (dy > main_sz * 0.7 and dx > -2.0):
                if not (parts and parts[-1].endswith(" ")) and not txt.startswith(" "):
                    parts.append(" ")
        parts.append(txt)
        prev_x1 = max(prev_x1 or s["x1_pt"], s["x1_pt"])
        if prev_base is None or s["font_size_pt"] >= main_sz * 0.82:
            prev_base = s["baseline_pt"]
    return re.sub(r"\s+", " ", "".join(parts)).strip()


def extract_positioned_lines_from_raw_block(
    raw_block: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], float, float, bool]:
    """
    Extracts structured, vertically-clustered `PositionedLine` dicts and
    tall-matrix `bracket_pieces` from a PyMuPDF `rawdict` text block.
    Returns ``(pos_lines, bracket_pieces, dominant_font_size_pt, first_line_x0_pt, is_bold_block)``.
    """
    raw_lines = raw_block.get("lines", [])
    per_line_spans: List[Dict[str, Any]] = []
    all_brackets: List[Dict[str, Any]] = []

    for rl in raw_lines:
        spans_out, br = split_rawdict_span_runs(rl)
        all_brackets.extend(br)
        if not spans_out:
            continue
        x0 = min(s["x0_pt"] for s in spans_out)
        y0 = min(s["y0_pt"] for s in spans_out)
        x1 = max(s["x1_pt"] for s in spans_out)
        y1 = max(s["y1_pt"] for s in spans_out)
        max_sz = max(s["font_size_pt"] for s in spans_out)
        # Main baseline = mode/average baseline of normal-size spans on line
        normal_bases = [s["baseline_pt"] for s in spans_out if s["font_size_pt"] >= max_sz * 0.82]
        base_y = (sum(normal_bases) / len(normal_bases)) if normal_bases else spans_out[0]["baseline_pt"]
        is_bold_ln = any(s["bold"] for s in spans_out if len(s["text"].strip()) > 0) and all(
            s["bold"] or len(s["text"].strip()) <= 2 for s in spans_out
        )
        per_line_spans.append({
            "x0": x0,
            "y0": y0,
            "x1": x1,
            "y1": y1,
            "base": base_y,
            "sz": max_sz,
            "bold": is_bold_ln,
            "spans": spans_out,
        })

    if not per_line_spans:
        return [], all_brackets, 11.0, float(raw_block.get("bbox", (0, 0, 0, 0))[0]), False

    # Cluster vertically overlapping math/superscript lines (only when X does not represent stacked matrix rows at exact same X)
    per_line_spans.sort(key=lambda item: (item["y0"], item["x0"]))
    merged_clusters: List[Dict[str, Any]] = []
    for item in per_line_spans:
        if not merged_clusters:
            merged_clusters.append(item)
            continue
        prev = merged_clusters[-1]
        y_overlap = min(prev["y1"], item["y1"]) - max(prev["y0"], item["y0"])
        base_diff = abs(item["base"] - prev["base"])
        # Merge if strong vertical overlap >= 2.5pt AND baseline shift is sub/superscript or inline operator
        min_h = max(1.0, min(prev["y1"] - prev["y0"], item["y1"] - item["y0"]))
        has_small_span = any(s["font_size_pt"] < max(prev["sz"], item["sz"]) * 0.82 for s in (prev["spans"] + item["spans"]))
        horiz_disjoint = item["x0"] >= prev["x1"] - 2.0 or prev["x0"] >= item["x1"] - 2.0
        same_visual_band = (
            y_overlap >= 2.2 and (
                base_diff <= max(prev["sz"], item["sz"]) * 0.65
                or (has_small_span and y_overlap >= min(3.0, min_h * 0.25))
                or horiz_disjoint
            )
        )
        if same_visual_band:
            prev["spans"].extend(item["spans"])
            prev["x0"] = min(prev["x0"], item["x0"])
            prev["y0"] = min(prev["y0"], item["y0"])
            prev["x1"] = max(prev["x1"], item["x1"])
            prev["y1"] = max(prev["y1"], item["y1"])
            prev["sz"] = max(prev["sz"], item["sz"])
            normal_bases = [s["baseline_pt"] for s in prev["spans"] if s["font_size_pt"] >= prev["sz"] * 0.82]
            if normal_bases:
                prev["base"] = sum(normal_bases) / len(normal_bases)
            prev["bold"] = prev["bold"] and item["bold"]
        else:
            merged_clusters.append(item)

    pos_lines: List[Dict[str, Any]] = []
    for cl in merged_clusters:
        cl["spans"].sort(key=lambda s: (s["x0_pt"], s["baseline_pt"]))
        txt = _spans_to_readable_text(cl["spans"])
        if not txt:
            continue
        pos_lines.append({
            "text": txt,
            "bbox": [round(cl["x0"], 2), round(cl["y0"], 2), round(cl["x1"], 2), round(cl["y1"], 2)],
            "baseline_pt": round(cl["base"], 2),
            "font_size_pt": round(cl["sz"], 2),
            "bold": bool(cl["bold"]),
            "spans": cl["spans"],
        })

    if not pos_lines:
        return [], all_brackets, 11.0, float(raw_block.get("bbox", (0, 0, 0, 0))[0]), False

    sizes = [pl["font_size_pt"] for pl in pos_lines if pl["font_size_pt"]]
    dom_sz = max(sizes) if sizes else 11.0
    first_x0 = pos_lines[0]["bbox"][0]
    is_bold_blk = all(pl["bold"] for pl in pos_lines)
    return pos_lines, all_brackets, dom_sz, first_x0, is_bold_blk

