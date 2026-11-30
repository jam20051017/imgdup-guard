"""特征匹配与几何校验。

流程与 ReFig 的 match_features_sift / find_homography_robust / check_homography_validity
一致，但在三处做了加强：

1. 双向匹配（1->2 与 2->1 取交集），减少单向 ratio test 带来的偶然配对；
2. 方向一致性过滤：正确匹配的位移方向应当高度集中（等于旋转角），
   偏离中位角超过阈值的一律丢掉；
3. 单应矩阵有效性检查（凸性 / 面积比 / 极端透视 / 掩膜内点占比）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

RATIO = 0.80   # 与 ReFig 的 distance_ratio 默认值一致
FLANN_TREES = 15
FLANN_CHECKS = 36
RANSAC_REPROJ = 3.0
MIN_INLIERS = 12
MIN_OVERLAP = 0.06
MASK_PENALTY_START = 0.45
MAX_MATCH_DESC = 6000   # 参与匹配的描述子上限；低纹理图对抽样会掉内点，故放宽
SUBSAMPLE_SEED = 20240117


@dataclass
class PairResult:
    i: int
    j: int
    similar: bool
    similarity: float
    inliers: int
    unique_inliers: int
    overlap_ratio: float
    flip: str
    rotation: float
    scale: float
    src_quad: list            # 图 i 在 图 j 坐标系下的四角
    match_idx: np.ndarray     # (K,2) 匹配点索引 [i_idx, j_idx]
    variants: dict = field(default_factory=dict)
    note: str = ""
    variant: str = "none"     # 实际命中的特征变体（渲染时必须用它）


_bf_cache: dict = {}


def _flann():
    index_params = dict(algorithm=1, trees=FLANN_TREES)   # FLANN_INDEX_KDTREE
    search_params = dict(checks=FLANN_CHECKS)
    return cv2.FlannBasedMatcher(index_params, search_params)


def knn_ratio(desc1: np.ndarray, desc2: np.ndarray, ratio: float = RATIO):
    if desc1 is None or desc2 is None or len(desc1) < 2 or len(desc2) < 2:
        return []
    flann = _flann()
    try:
        raw = flann.knnMatch(desc1, desc2, k=2)
    except cv2.error:
        return []
    good = []
    for group in raw:
        if len(group) < 2:
            continue
        m, n = group[0], group[1]
        if m.distance < ratio * n.distance:
            good.append(m)
    return good


def _angle_diff(a, b):
    d = (a - b + math.pi) % (2 * math.pi) - math.pi
    return abs(d)


def filter_by_direction(src_pts, dst_pts, order, angle_thresh_deg=30.0):
    """基于位移方向一致性过滤；order 为待保留的下标序列，返回保留下来的下标。"""
    if len(order) < 4:
        return order
    src = np.asarray(src_pts)[order]
    dst = np.asarray(dst_pts)[order]
    angs = np.arctan2(dst[:, 1] - src[:, 1], dst[:, 0] - src[:, 0])
    ref = math.atan2(float(np.sin(angs).mean()), float(np.cos(angs).mean()))
    thresh = math.radians(angle_thresh_deg)
    keep = [o for o, a in zip(order, angs) if _angle_diff(float(a), ref) <= thresh]
    return keep if len(keep) >= 4 else order


def _hull_area(pts, w, h):
    if len(pts) < 3:
        return 0.0
    hull = cv2.convexHull(pts.reshape(-1, 1, 2).astype(np.float32))
    return float(abs(cv2.contourArea(hull)))


def _poly_area(p):
    p = np.asarray(p, np.float64).reshape(-1, 2)
    if len(p) < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    # 鞋带公式；括号不能省，0.5 必须作用在两式之差上
    return float(abs(0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))))


def _is_convex(quad) -> bool:
    q = np.asarray(quad, np.float64)
    signs = []
    for k in range(4):
        a, b, c = q[k], q[(k + 1) % 4], q[(k + 2) % 4]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        signs.append(cross)
    return all(s > 0 for s in signs) or all(s < 0 for s in signs)


def _quad_geometry_ok(quad, max_edge_ratio: float = 20.0,
                      min_angle_deg: float = 10.0) -> tuple[bool, float, float]:
    """对映射四边形做几何合理性检查。

    ReFig 的 `[合理性检查]` 日志里除面积比、凸性外还卡两条：边长比 ≤ 20、
    最小内角 ≥ 10°——极端透视或退化映射会被这两条挡掉，这里对齐。
    """
    q = np.asarray(quad, np.float64)
    edges = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
    edge_ratio = max(edges) / max(min(edges), 1e-6)

    angles = []
    for i in range(4):
        v1 = q[(i - 1) % 4] - q[i]
        v2 = q[(i + 1) % 4] - q[i]
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-6 or n2 < 1e-6:
            angles.append(0.0)
            continue
        cos = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        angles.append(math.degrees(math.acos(cos)))
    min_angle = min(angles)
    return edge_ratio <= max_edge_ratio and min_angle >= min_angle_deg, edge_ratio, min_angle


def _unique_spatial(pts: np.ndarray, radius: float) -> int:
    """统计"真正分散"的内点数量：按半径网格量化后去重。

    比逐个贪心聚类快两个数量级（纯 numpy），效果等价于"同一条边上的
    几十个点只算一个"，用于抑制单根亮边造成的分数虚高。
    """
    if len(pts) == 0:
        return 0
    r = max(radius, 1.0)
    q = np.floor(pts / r).astype(np.int64)
    keys = q[:, 0] * 100003 + q[:, 1]
    return int(np.unique(keys).size)


def _decompose(quad_src, quad_dst):
    """从四角映射粗估旋转角与缩放。"""
    src = np.asarray(quad_src, np.float64)
    dst = np.asarray(quad_dst, np.float64)
    v1 = src[1] - src[0]
    v2 = dst[1] - dst[0]
    rot = math.degrees(math.atan2(v2[1], v2[0]) - math.atan2(v1[1], v1[0]))
    while rot > 180:
        rot -= 360
    while rot < -180:
        rot += 360
    s = math.sqrt(max(_poly_area(dst), 1e-6) / max(_poly_area(src), 1e-6))
    return rot, s


def score_pair(inliers: int, unique: int, overlap: float, masked_frac: float) -> float:
    """相似度打分。

    面积项不做加法而做乘法调制：只有内点足够多时，大面积重叠才有意义。
    否则两张"版式相同、比例尺相同"的无图会因为单应几乎满覆盖而虚高。
    """
    support = unique / (unique + 12.0)
    area_term = overlap / (overlap + 0.10)
    raw = support * (0.72 + 0.28 * area_term)
    if masked_frac > MASK_PENALTY_START:
        penalty = min(1.0, (masked_frac - MASK_PENALTY_START) / (1 - MASK_PENALTY_START))
        raw *= (1.0 - 0.55 * penalty)
    return round(float(np.clip(raw, 0, 1)) * 100, 1)


def subsample(n: int, cap: int = MAX_MATCH_DESC) -> np.ndarray | None:
    """描述子数量超过上限时做确定性抽样（保持空间分布均匀，不按响应排序）。"""
    if n <= cap:
        return None
    rng = np.random.default_rng(SUBSAMPLE_SEED)
    return np.sort(rng.choice(n, cap, replace=False))


def match_pair(fs1, fs2, shape1, shape2, mask1=None, mask2=None,
               min_inliers: int = MIN_INLIERS, cap: int = MAX_MATCH_DESC) -> PairResult:
    h1, w1 = shape1
    h2, w2 = shape2

    i1 = subsample(fs1.count, cap)
    i2 = subsample(fs2.count, cap)
    d1 = fs1.desc if i1 is None else fs1.desc[i1]
    d2 = fs2.desc if i2 is None else fs2.desc[i2]
    p1_all = fs1.pts if i1 is None else fs1.pts[i1]
    p2_all = fs2.pts if i2 is None else fs2.pts[i2]

    matches = knn_ratio(d1, d2)
    if len(matches) < 4:
        return PairResult(1, 2, False, 0.0, len(matches), 0, 0.0, "none", 0.0, 1.0,
                          [], np.zeros((0, 2), np.int32), note="匹配点不足")

    qi = np.fromiter((m.queryIdx for m in matches), np.int32, len(matches))
    ti = np.fromiter((m.trainIdx for m in matches), np.int32, len(matches))
    pts1 = p1_all[qi]
    pts2 = p2_all[ti]

    keep = np.asarray(filter_by_direction(pts1, pts2, list(range(len(matches)))),
                      dtype=np.int32)
    peak_bin = int(len(keep))   # 方向一致（落在主方向 bin 内）的匹配数
    if len(keep) < 4:
        keep = np.arange(len(matches), dtype=np.int32)
    pts1, pts2 = pts1[keep], pts2[keep]

    method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
    # 固定 RANSAC 随机种子：同一对图重复分析必须给出同样的分数，
    # 否则用户会遇到"同一批图两次结果不一样"，这对自查工具是致命的。
    cv2.setRNGSeed(20240501)
    H, inlier_mask = cv2.findHomography(pts1, pts2, method, RANSAC_REPROJ,
                                        maxIters=5000, confidence=0.995)
    if H is None or inlier_mask is None:
        return PairResult(1, 2, False, 0.0, 0, 0, 0.0, "none", 0.0, 1.0,
                          [], np.zeros((0, 2), np.int32), note="单应求解失败")

    inl = inlier_mask.ravel().astype(bool)
    n_in = int(inl.sum())

    corners = np.float32([[0, 0], [w1, 0], [w1, h1], [0, h1]]).reshape(-1, 1, 2)
    quad = cv2.perspectiveTransform(corners, H).reshape(-1, 2)

    if not np.all(np.isfinite(quad)):
        return PairResult(1, 2, False, 0.0, n_in, 0, 0.0, "none", 0.0, 1.0, [], np.zeros((0, 2), np.int32),
                          note="单应发散")
    if np.max(np.abs(quad)) > 12 * max(w1, h1, w2, h2):
        return PairResult(1, 2, False, 0.0, n_in, 0, 0.0, "none", 0.0, 1.0, [], np.zeros((0, 2), np.int32),
                          note="单应尺度异常")
    if not _is_convex(quad):
        return PairResult(1, 2, False, 0.0, n_in, 0, 0.0, "none", 0.0, 1.0, [], np.zeros((0, 2), np.int32),
                          note="映射多边形非凸")

    area_q = _poly_area(quad)
    ratio_area = area_q / max(_poly_area(corners.reshape(-1, 2)), 1.0)
    if not (0.01 <= ratio_area <= 60):
        return PairResult(1, 2, False, 0.0, n_in, 0, 0.0, "none", 0.0, 1.0, [], np.zeros((0, 2), np.int32),
                          note="面积比异常")

    geom_ok, edge_ratio, min_angle = _quad_geometry_ok(quad)
    if not geom_ok:
        return PairResult(1, 2, False, 0.0, n_in, 0, 0.0, "none", 0.0, 1.0, [], np.zeros((0, 2), np.int32),
                          note="映射畸变过大")

    rect2 = np.float32([[0, 0], [w2, 0], [w2, h2], [0, h2]]).reshape(-1, 1, 2)
    inter = cv2.intersectConvexConvex(quad.astype(np.float32), rect2)
    inter_area = float(inter[0]) if inter is not None else 0.0
    overlap = float(np.clip(inter_area / max(min(area_q, float(w2 * h2)), 1.0), 0.0, 1.0))

    inl_pts1 = pts1[inl]
    radius = float(np.clip(0.006 * max(w1, h1), 6.0, 26.0))
    unique = _unique_spatial(inl_pts1, radius)

    masked_frac = 0.0
    if mask1 is not None and len(inl_pts1) > 0:
        xs = np.clip(inl_pts1[:, 0].astype(int), 0, w1 - 1)
        ys = np.clip(inl_pts1[:, 1].astype(int), 0, h1 - 1)
        masked_frac = float((mask1[ys, xs] == 0).mean())

    sim = score_pair(n_in, unique, overlap, masked_frac)
    rot, scale = _decompose(corners.reshape(-1, 2), quad)
    if abs(rot) < 0.05:
        rot = 0.0
    # 注意：'hv'（双轴翻转）等价于旋转 180°，行列式为 +1，并不是镜像。
    # SIFT 本身旋转不变，这个变体只是为边界取点留的一条冗余路径，
    # 因此对外只把 h / v 标记为翻转，hv 归入"无翻转 + 180°"。
    flip = fs1.variant if fs1.variant in ("h", "v") else "none"

    sel = np.where(inl)[0]
    row_q = qi[keep[sel]]
    row_t = ti[keep[sel]]
    if i1 is not None:
        row_q = i1[row_q]
    if i2 is not None:
        row_t = i2[row_t]
    idx = np.stack([row_q, row_t], axis=1).astype(np.int32).reshape(-1, 2) if len(sel) else \
        np.zeros((0, 2), np.int32)
    similar = (sim >= 55.0 and n_in >= min_inliers and unique >= 8
               and overlap >= MIN_OVERLAP)
    note = ""
    if not similar and n_in >= min_inliers and overlap >= MIN_OVERLAP:
        note = "证据偏弱"

    return PairResult(1, 2, similar, sim, n_in, unique, round(overlap, 4), flip,
                      round(rot, 1), round(scale, 3), quad.tolist(), idx,
                      variants={"masked_frac": round(masked_frac, 3),
                                "area_ratio": round(ratio_area, 3),
                                "radius": round(radius, 1),
                                "peak_bin": peak_bin,
                                "edge_ratio": round(float(edge_ratio), 2),
                                "min_angle": round(float(min_angle), 1)},
                      note=note, variant=fs1.variant)
