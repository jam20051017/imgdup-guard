"""特征点掩膜：抑制"结构性伪重复"。

科研图里最常见的假阳性来源不是图片本身重复，而是：
1. 相同的比例尺（scale bar）、坐标轴、图例框 —— 结构完全一致；
2. 大块纯白/纯黑背景 —— JPEG 块效应也能凑出少量匹配点。

ReFig 里有 create_scale_bar_mask / compute_mask_coverage_ratio 等模块做同样的事，
这里用形态学长直线检测 + 局部方差做一套轻量替代实现。
"""
from __future__ import annotations

import cv2
import numpy as np

FLAT_STD = 3.0        # 局部方差低于该值视为平坦区域
LINE_RESP = 22        # 长直线响应阈值
MAX_MASK_RATIO = 0.28  # 掩膜覆盖率上限，超过则放弃掩膜，避免误杀


def _long_line_mask(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape[:2]
    kw = max(18, int(w * 0.10))
    kh = max(18, int(h * 0.10))
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, kh))

    # 同时抓"亮线"与"暗线"：坐标轴多为深色细线，比例尺多为高对比粗线
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, hk)
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, hk)
    bv = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, vk)
    tv = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, vk)

    resp = cv2.max(cv2.max(bh, th), cv2.max(bv, tv))
    bins = (resp > LINE_RESP).astype(np.uint8) * 255
    bins = cv2.morphologyEx(bins, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    bins = cv2.dilate(bins, np.ones((5, 5), np.uint8), iterations=1)

    # 只保留细长连通域
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bins, connectivity=8)
    keep = np.zeros_like(bins)
    for i in range(1, n):
        x, y, bw, bh_, area = stats[i]
        long_side = max(bw, bh_)
        short_side = max(1, min(bw, bh_))
        if long_side < 0.12 * max(w, h):
            continue
        if long_side / short_side < 6:
            continue
        if area < 0.0002 * w * h:
            continue
        keep[labels == i] = 255
    return keep


def _flat_mask(gray: np.ndarray) -> np.ndarray:
    f = gray.astype(np.float32)
    k = 7
    mean = cv2.blur(f, (k, k))
    sq = cv2.blur(f * f, (k, k))
    std = np.sqrt(np.maximum(sq - mean * mean, 0))
    flat = (std < FLAT_STD).astype(np.uint8) * 255
    return cv2.dilate(flat, np.ones((3, 3), np.uint8))


def build_mask(gray: np.ndarray, use_line_mask: bool = True,
               use_flat_mask: bool = True) -> tuple[np.ndarray | None, dict]:
    """返回 (keep_mask, stats)。keep_mask 为 None 表示不启用掩膜。

    覆盖率超过上限时不是一撤了之，而是退化成"只掩长直线"：大块白底的图
    （荧光图、条带图常见）平坦区占比会轻易过半，但比例尺、坐标轴仍然该抑制。
    """
    h, w = gray.shape[:2]
    stats = {"line_ratio": 0.0, "flat_ratio": 0.0, "mask_ratio": 0.0,
             "applied": False, "mode": "off"}

    lm = _long_line_mask(gray) if use_line_mask else None
    fm = _flat_mask(gray) if use_flat_mask else None
    if lm is not None:
        stats["line_ratio"] = float((lm > 0).mean())
    if fm is not None:
        stats["flat_ratio"] = float((fm > 0).mean())

    blocked = np.zeros((h, w), np.uint8)
    for part in (lm, fm):
        if part is not None:
            blocked = cv2.max(blocked, part)
    ratio = float((blocked > 0).mean())
    stats["mask_ratio"] = ratio

    if ratio > MAX_MASK_RATIO:
        # 退化：只保留长直线（比例尺/坐标轴），丢掉平坦区
        if lm is not None and stats["line_ratio"] <= MAX_MASK_RATIO:
            blocked = lm
            stats["mask_ratio"] = float((blocked > 0).mean())
            stats["mode"] = "line-only"
        else:
            stats["mode"] = "off"
            return None, stats
    else:
        stats["mode"] = "full"

    if stats["mask_ratio"] < 0.002:      # 几乎没掩掉东西，等同于不掩膜
        stats["mode"] = "off"
        return None, stats

    keep = np.full((h, w), 255, np.uint8)
    keep[blocked > 0] = 0
    stats["applied"] = True
    return keep, stats


def mask_debug_overlay(bgr: np.ndarray, mask: np.ndarray | None,
                       stats: dict | None = None, max_side: int = 900) -> np.ndarray:
    """把"被排除的区域"画出来。

    对应 ReFig 的 create_mask_debug_overlay / export_mask_debug：
    红色半透明覆盖被掩掉的像素，便于确认有没有把关键内容（细胞、条带）误掩。
    """
    stats = stats or {}
    h, w = bgr.shape[:2]
    out = bgr.copy()
    if mask is None:
        rate = float(stats.get("mask_ratio", 0.0))
    else:
        blocked = mask == 0
        rate = float(blocked.mean())
        tint = np.zeros_like(out)
        tint[:] = (48, 48, 255)
        alpha = 0.38
        out[blocked] = (out[blocked].astype(np.float32) * (1 - alpha)
                        + tint[blocked].astype(np.float32) * alpha).astype(np.uint8)
        cs, _ = cv2.findContours(blocked.astype(np.uint8), cv2.RETR_EXTERNAL,
                                 cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cs, -1, (0, 220, 255), 1, cv2.LINE_AA)

    s = min(1.0, max_side / float(max(h, w)))
    if s < 1.0:
        out = cv2.resize(out, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    mode = stats.get("mode", "full" if mask is not None else "off")
    if mask is None:
        label = f"mask off (would cover {rate * 100:.0f}%)"
    elif mode == "line-only":
        label = f"line mask only {rate * 100:.1f}%"
    else:
        label = f"masked {rate * 100:.1f}%"
    cv2.rectangle(out, (6, 6), (10 + 10 * len(label), 32), (255, 255, 255), -1)
    cv2.putText(out, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
    return out
