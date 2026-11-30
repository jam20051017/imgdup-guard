"""可视化：匹配连线图、重叠区域对照、差异热图。

差异热图是本工具相对 ReFig / Figcheck 新增的一环：
两张图重叠区对齐后做逐像素差分，能直接看出"重复区域里被改过哪里"
（局部涂改、条带拼接、亮度拉伸），而不只是给出"像不像"的结论。
"""
from __future__ import annotations

import cv2
import numpy as np

LINE_LIMIT = 80       # 与 ReFig 的 line_cap=80 对齐
GRID_COLS = 10
GRID_ROWS = 8


def _fit(img: np.ndarray, max_w: int = 520, max_h: int = 520) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(max_w / w, max_h / h, 1.0)
    if s < 1.0:
        return cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    return img


def _pick_lines(idx, pts, w, h, cap=LINE_LIMIT, cols=GRID_COLS, rows=GRID_ROWS):
    """网格分层抽样：每个网格单元先取一条，保证连线铺满画面。

    ReFig 的 select_preview_match_indices(line_cap=80, grid_cols=10, grid_rows=8)
    就是这个做法；按步长等距抽会把线挤在一处，看不出整体位移。
    """
    if len(idx) <= cap:
        return list(range(len(idx)))
    chosen, used, cells = [], set(), set()
    for k in range(len(idx)):
        x = float(pts[int(idx[k, 0])][0])
        y = float(pts[int(idx[k, 0])][1])
        c = (min(cols - 1, int(x / max(w, 1) * cols)),
             min(rows - 1, int(y / max(h, 1) * rows)))
        if c not in cells:
            cells.add(c)
            chosen.append(k)
            used.add(k)
        if len(chosen) >= cap:
            return chosen
    step = max(1, len(idx) // max(cap - len(chosen), 1))
    for k in range(0, len(idx), step):
        if k in used:
            continue
        chosen.append(k)
        if len(chosen) >= cap:
            break
    return chosen


def clip_poly(poly, w: int, h: int):
    """把多边形裁到 w×h 的矩形内，返回 (N,2) 或 None。"""
    if poly is None:
        return None
    rect = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    try:
        area, out = cv2.intersectConvexConvex(
            np.asarray(poly, np.float32).reshape(-1, 1, 2), rect)
    except cv2.error:
        return None
    if out is None or area <= 0:
        return None
    return out.reshape(-1, 2)


def render_match(fs1, fs2, idx, quad, img1, img2, color_bg=(250, 250, 250),
                 quad_a=None) -> np.ndarray:
    """左图 + 右图 + 内点连线。"""
    H_TARGET = 460
    def prep(im):
        h, w = im.shape[:2]
        s = H_TARGET / float(h)
        return cv2.resize(im, (max(1, int(w * s)), H_TARGET), interpolation=cv2.INTER_AREA), s

    a, sa = prep(img1)
    b, sb = prep(img2)
    gap = 18
    canvas = np.full((H_TARGET, a.shape[1] + b.shape[1] + gap, 3), color_bg, np.uint8)
    canvas[:, :a.shape[1]] = a
    canvas[:, a.shape[1] + gap:] = b

    if quad is not None and len(quad) >= 3:
        # quad 是"图 A 映射到图 B 的坐标"，可能大部分落在 B 之外。
        # 直接整块画会在画布上跨到左图，看起来像框错了；
        # 这里只取它与 B 的矩形交集——那才是真正的"重叠区域"。
        h2, w2 = img2.shape[:2]
        rect = np.float32([[0, 0], [w2, 0], [w2, h2], [0, h2]]).reshape(-1, 1, 2)
        try:
            area, poly = cv2.intersectConvexConvex(
                np.asarray(quad, np.float32).reshape(-1, 1, 2), rect)
        except cv2.error:
            area, poly = 0.0, None
        if poly is not None and area > 0:
            ip = poly.reshape(-1, 2) * sb
            ip[:, 0] += a.shape[1] + gap
            ip = ip.astype(np.int32)
            tint = canvas.copy()
            cv2.fillPoly(tint, [ip], (70, 70, 235))
            canvas = cv2.addWeighted(tint, 0.16, canvas, 0.84, 0)
            cv2.polylines(canvas, [ip], True, (45, 45, 210), 2, cv2.LINE_AA)

    # 左图也框出"参与重叠的那一块"，否则只看右图不知道对应的是哪儿
    if quad_a is not None and len(quad_a) >= 3:
        pa = (np.asarray(quad_a, np.float32) * sa).astype(np.int32)
        tint = canvas.copy()
        cv2.fillPoly(tint, [pa], (70, 70, 235))
        canvas = cv2.addWeighted(tint, 0.16, canvas, 0.84, 0)
        cv2.polylines(canvas, [pa], True, (45, 45, 210), 2, cv2.LINE_AA)

    if idx is not None and len(idx) > 0:
        picks = _pick_lines(idx, fs1.pts, img1.shape[1], img1.shape[0])
        overlay = canvas.copy()
        for k in picks:
            i1, i2 = int(idx[k, 0]), int(idx[k, 1])
            p1 = (int(fs1.pts[i1][0] * sa), int(fs1.pts[i1][1] * sa))
            p2 = (int(fs2.pts[i2][0] * sb) + a.shape[1] + gap, int(fs2.pts[i2][1] * sb))
            cv2.line(overlay, p1, p2, (90, 190, 90), 1, cv2.LINE_AA)
        canvas = cv2.addWeighted(overlay, 0.7, canvas, 0.3, 0)
        for k in picks:
            i1, i2 = int(idx[k, 0]), int(idx[k, 1])
            p1 = (int(fs1.pts[i1][0] * sa), int(fs1.pts[i1][1] * sa))
            p2 = (int(fs2.pts[i2][0] * sb) + a.shape[1] + gap, int(fs2.pts[i2][1] * sb))
            cv2.circle(canvas, p1, 2, (40, 140, 240), -1)
            cv2.circle(canvas, p2, 2, (40, 140, 240), -1)
    return canvas


def render_overlap(src_img: np.ndarray, dst_img: np.ndarray, H: np.ndarray,
                   max_w: int = 720):
    """把 src 按 H 投到 dst 坐标系，裁出共同区域。返回 dict。"""
    h2, w2 = dst_img.shape[:2]
    warped = cv2.warpPerspective(src_img, H, (w2, h2), flags=cv2.INTER_LINEAR,
                                 borderValue=(255, 255, 255))
    ones = np.ones(src_img.shape[:2], np.uint8) * 255
    valid = cv2.warpPerspective(ones, H, (w2, h2), flags=cv2.INTER_NEAREST, borderValue=0)

    ys, xs = np.where(valid > 0)
    if len(xs) == 0:
        return {}
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    if x1 - x0 < 12 or y1 - y0 < 12:
        return {}

    dst_crop = dst_img[y0:y1, x0:x1]
    src_crop = warped[y0:y1, x0:x1]
    m = valid[y0:y1, x0:x1] > 0

    g1 = cv2.cvtColor(src_crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g2 = cv2.cvtColor(dst_crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    diff = np.abs(g1 - g2)
    diff[~m] = 0

    # 亮度差异不应主导"内容差异"，先做均值补偿
    if m.sum() > 0:
        bias = float((g2[m] - g1[m]).mean())
        diff = np.abs((g1 + bias) - g2)
        diff[~m] = 0
    dmax = float(np.percentile(diff[m], 98)) if m.sum() > 0 else 1.0
    dmax = max(dmax, 1.0)
    norm = np.clip(diff / dmax * 255, 0, 255).astype(np.uint8)

    heat = _diff_overlay(dst_crop, norm, m)
    blend = cv2.addWeighted(src_crop, 0.5, dst_crop, 0.5, 0)
    checker = _checker_overlay(src_crop, dst_crop, m)

    return {
        "dst": _fit(dst_crop, max_w, 900),
        "src": _fit(src_crop, max_w, 900),
        "diff": _fit(heat, max_w, 900),
        "blend": _fit(blend, max_w, 900),
        "checker": _fit(checker, max_w, 900),
        "diff_mean": round(float(diff[m].mean()) if m.sum() else 0.0, 2),
        "diff_p95": round(float(np.percentile(diff[m], 95)) if m.sum() else 0.0, 2),
        "area_px": int(m.sum()),
        "bbox": [x0, y0, x1, y1],
    }


def _diff_overlay(dst_crop: np.ndarray, norm: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """灰度底图 + 差异高亮。

    直接用伪彩色铺满整张图会让"零差异"的空白区变成深紫，反而看不出重点；
    这里把底图压暗成灰阶，只让真正有差异的像素染色，
    形成"重复区域里哪一块被改过"的直观效果。
    """
    gray = cv2.cvtColor(dst_crop, cv2.COLOR_BGR2GRAY)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    base = np.clip(base.astype(np.float32) * 0.55 + 60, 0, 255).astype(np.uint8)

    color = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    alpha = np.clip((norm.astype(np.float32) - 28.0) / 55.0, 0, 1)[..., None]
    out = (base.astype(np.float32) * (1 - alpha) + color.astype(np.float32) * alpha)
    out = np.clip(out, 0, 255).astype(np.uint8)
    out[~mask] = (245, 245, 245)   # 非重叠区留白，避免误导
    return out


def _checker_overlay(src, dst, mask):
    """棋盘格交错：左半看 src，右半看 dst，快速判断是否镜像/位移。"""
    out = src.copy()
    h, w = out.shape[:2]
    cell = max(16, min(h, w) // 16)
    for y in range(0, h, cell):
        for x in range(0, w, cell):
            if ((x // cell) + (y // cell)) % 2 == 0:
                out[y:y + cell, x:x + cell] = dst[y:y + cell, x:x + cell]
    out[~mask] = 255
    return out


def encode(img: np.ndarray, ext: str = ".jpg", quality: int = 88) -> bytes:
    params = [int(cv2.IMWRITE_JPEG_QUALITY), quality] if ext.lower() in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


# ---------------------------------------------------------------- 对照版报告用
def render_stitch(fs1, fs2, idx, img1, img2, half_w: int = 900, cap: int = 80) -> np.ndarray:
    """左图 | 右图 紧贴拼接 + 内点连线，复刻"特征点匹配分析"那张图。

    - 两图各自等比缩放进同样大小的格子，居中，空白补黑；
    - 连线用纯绿 (0,255,0)，粗细随尺寸缩放，肉眼看着是"一束绿线"；
    - 左上角钉一个 "Preview lines: 画了几条/共几条" 的深色徽标。
    """
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    aspect = max(h1 / float(w1), h2 / float(w2))
    cell_h = int(round(half_w * aspect))
    cell_h = max(120, min(cell_h, int(half_w * 1.6)))

    canvas = np.zeros((cell_h, half_w * 2, 3), np.uint8)

    def place(im: np.ndarray, ox: int):
        h, w = im.shape[:2]
        s = min(half_w / float(w), cell_h / float(h))
        nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
        resized = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
        x = ox + (half_w - nw) // 2
        y = (cell_h - nh) // 2
        canvas[y:y + nh, x:x + nw] = resized
        return s, x, y

    s1, x1, y1 = place(img1, 0)
    s2, x2, y2 = place(img2, half_w)

    picks = idx[:cap] if idx is not None and len(idx) else []
    th = max(2, int(round(half_w / 130.0)))
    for i, j in picks:
        k1 = fs1.pts[int(i)]
        k2 = fs2.pts[int(j)]
        p1 = (int(round(k1[0] * s1 + x1)), int(round(k1[1] * s1 + y1)))
        p2 = (int(round(k2[0] * s2 + x2)), int(round(k2[1] * s2 + y2)))
        cv2.line(canvas, p1, p2, (0, 255, 0), th, cv2.LINE_AA)

    # 徽标
    total = len(idx) if idx is not None else 0
    label = f"Preview lines: {len(picks)}/{total}"
    scale = max(0.4, cell_h / 205.0 * 0.42)
    (tw, txt_h), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    pad = max(4, int(round(cell_h / 205.0 * 5)))
    x0, y0 = pad, pad
    box = canvas[y0:y0 + txt_h + pad * 2, x0:x0 + tw + pad * 2]
    if box.size:
        box[:] = (box.astype(np.float32) * 0.25 + 12).astype(np.uint8)
    cv2.putText(canvas, label, (x0 + pad, y0 + pad + txt_h),
                cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def render_proj(img: np.ndarray, quad, color, thickness: int | None = None) -> np.ndarray:
    """在图上画"另一张图投影过来"的矩形框（轴对齐包围盒，裁到图内）。"""
    out = img.copy()
    h, w = out.shape[:2]
    if quad is None or len(quad) < 3:
        return out
    pts = np.asarray(quad, np.float32).reshape(-1, 2)
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    x0 = int(max(0, np.floor(x0)))
    y0 = int(max(0, np.floor(y0)))
    x1 = int(min(w - 1, np.ceil(x1)))
    y1 = int(min(h - 1, np.ceil(y1)))
    if x1 <= x0 or y1 <= y0:
        return out
    if x1 - x0 < 12 or y1 - y0 < 12:
        # 重叠区极小，画个最小可见框，否则报告上等于没画
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        half = max(18, int(round(w / 40)))
        x0, x1 = max(0, cx - half), min(w - 1, cx + half)
        y0, y1 = max(0, cy - half), min(h - 1, cy + half)
    th = thickness or max(2, int(round(w / 200.0)))
    cv2.rectangle(out, (x0, y0), (x1, y1), color, th, cv2.LINE_AA)
    return out
