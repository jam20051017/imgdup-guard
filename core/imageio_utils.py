"""图像加载与预处理。

对齐 ReFig 12.6 的预处理策略：EXIF 矫正 -> 统一色彩空间 -> 长边缩放；
在此基础上补充了灰度归一化（抑制曝光差异）与大图内存保护。
"""
from __future__ import annotations

import io
import os
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageOps

# 送进 SIFT 之前的长边上限。ReFig 的 load_and_preprocess 默认 4000，
# 实测在 2600 已能吃到绝大部分收益，耗时约为 4000 的一半。
MAX_SIDE_FAST = 1200
MAX_SIDE_FINE = 2600   # ReFig 用 4000；2600 在耗时与微小拼接召回之间更平衡
MIN_SIDE = 64

SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".gif"}


@dataclass
class LoadedImage:
    bgr: np.ndarray
    gray: np.ndarray
    path: str
    name: str
    orig_size: tuple[int, int]  # (w, h)
    scale: float = 1.0          # 缩放比：bgr 坐标 / 原图坐标
    warnings: list[str] = field(default_factory=list)


def _pil_to_bgr(im: Image.Image) -> np.ndarray:
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        im = bg
    else:
        im = im.convert("RGB")
    arr = np.array(im)[:, :, ::-1]
    return np.ascontiguousarray(arr)


def load_image(path: str, max_side: int = MAX_SIDE_FINE) -> LoadedImage:
    ext = os.path.splitext(path)[1].lower()
    if ext not in SUPPORTED_EXT:
        raise ValueError(f"不支持的格式: {ext}")

    warnings: list[str] = []
    try:
        im = Image.open(path)
        im = ImageOps.exif_transpose(im)
        if ext == ".gif":
            im.seek(0)
        bgr = _pil_to_bgr(im)
    except Exception:
        # 中文路径 / 特殊编码时用二进制流兜底
        with open(path, "rb") as f:
            buf = np.frombuffer(f.read(), np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("图片解码失败")

    h, w = bgr.shape[:2]
    orig = (w, h)

    if max(w, h) > max_side:
        s = max_side / float(max(w, h))
        bgr = cv2.resize(bgr, (max(1, int(round(w * s))), max(1, int(round(h * s)))),
                         interpolation=cv2.INTER_AREA)
    elif max(w, h) < MIN_SIDE:
        warnings.append("图片尺寸过小，特征点可能不足")

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # 轻量局部对比度归一化，能显著稳住低对比荧光图的特征点数量
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)

    h2, w2 = bgr.shape[:2]
    return LoadedImage(
        bgr=bgr, gray=gray, path=path, name=os.path.basename(path),
        orig_size=orig, scale=w2 / float(orig[0]), warnings=warnings,
    )


def load_from_bytes(data: bytes, name: str, max_side: int = MAX_SIDE_FINE) -> LoadedImage:
    ext = os.path.splitext(name)[1].lower()
    if ext not in SUPPORTED_EXT:
        raise ValueError(f"不支持的格式: {ext}")
    try:
        im = Image.open(io.BytesIO(data))
        im = ImageOps.exif_transpose(im)
        bgr = _pil_to_bgr(im)
    except Exception:
        buf = np.frombuffer(data, np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("图片解码失败")

    h, w = bgr.shape[:2]
    orig = (w, h)
    if max(w, h) > max_side:
        s = max_side / float(max(w, h))
        bgr = cv2.resize(bgr, (max(1, int(round(w * s))), max(1, int(round(h * s)))),
                         interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    h2, w2 = bgr.shape[:2]
    return LoadedImage(bgr=bgr, gray=gray, path="", name=name,
                       orig_size=orig, scale=w2 / float(orig[0]))


def to_thumb_bgr(img: np.ndarray, max_side: int = 360) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(1.0, max_side / float(max(h, w)))
    if s < 1.0:
        return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img
