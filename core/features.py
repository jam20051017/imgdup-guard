"""特征提取：SIFT 主体 + ORB 快速预筛 + 翻转变体 + 磁盘缓存。

SIFT 参数取自 ReFig 12.6 的 `detect_and_describe_sift_tuned`：
    nfeatures=15000, contrastThreshold=0.001, edgeThreshold=20
这三个值与 OpenCV 默认值（0 / 0.04 / 10）差别很大，直接决定了小目标、
低对比荧光图能不能出点，因此保留。
"""
from __future__ import annotations

import hashlib
import os
import threading
from dataclasses import dataclass

import cv2
import numpy as np

SIFT_PARAMS = dict(nfeatures=15000, contrastThreshold=0.001,
                   edgeThreshold=20, sigma=1.6)

ORB_FEATURES = 700
FLIP_VARIANTS = ("none", "h", "v", "hv")


@dataclass
class FeatureSet:
    pts: np.ndarray        # (N,2) float32
    sizes: np.ndarray      # (N,)
    angles: np.ndarray     # (N,)
    desc: np.ndarray       # (N,128) float32
    variant: str = "none"

    @property
    def count(self) -> int:
        return int(self.pts.shape[0]) if self.pts is not None else 0


def _make_sift():
    params = dict(SIFT_PARAMS)
    try:
        return cv2.SIFT_create(**params)
    except TypeError:  # 老版本 OpenCV 不支持 sigma 关键字
        params.pop("sigma", None)
        return cv2.SIFT_create(**params)


_local = threading.local()


def sift():
    """每个线程一个 SIFT 实例，避免并行匹配时的竞争。"""
    inst = getattr(_local, "sift", None)
    if inst is None:
        inst = _make_sift()
        _local.sift = inst
    return inst


def flip_image(img: np.ndarray, variant: str) -> np.ndarray:
    if variant == "none":
        return img
    if variant == "h":
        return cv2.flip(img, 1)
    if variant == "v":
        return cv2.flip(img, 0)
    if variant == "hv":
        return cv2.flip(img, -1)
    raise ValueError(variant)


def extract(gray: np.ndarray, mask: np.ndarray | None = None,
            variant: str = "none") -> FeatureSet:
    src = flip_image(gray, variant)
    kp, desc = sift().detectAndCompute(src, mask)
    if desc is None or len(kp) == 0:
        return FeatureSet(np.zeros((0, 2), np.float32), np.zeros(0, np.float32),
                          np.zeros(0, np.float32), np.zeros((0, 128), np.float32), variant)
    pts = np.array([k.pt for k in kp], np.float32)
    sizes = np.array([k.size for k in kp], np.float32)
    angles = np.array([k.angle for k in kp], np.float32)
    return FeatureSet(pts, sizes, angles, desc.astype(np.float32), variant)


def extract_gate(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ORB 描述子，仅用于「这对图值不值得跑 SIFT」的快速判断。"""
    orb = cv2.ORB_create(nfeatures=ORB_FEATURES, fastThreshold=12)
    kp, desc = orb.detectAndCompute(gray, None)
    if desc is None or len(kp) == 0:
        return np.zeros((0, 2), np.float32), np.zeros((0, 32), np.uint8)
    return np.array([k.pt for k in kp], np.float32), desc


def keypoints(fs: FeatureSet) -> list:
    return [cv2.KeyPoint(float(x), float(y), float(s), float(a))
            for (x, y), s, a in zip(fs.pts, fs.sizes, fs.angles)]


# ---------------------------------------------------------------- 缓存
class FeatureCache:
    """特征磁盘缓存。

    - 描述子按 float16 落盘（SIFT 取值 0~255，float16 精度足够，体积减半）；
    - 超过容量上限时按最后访问时间淘汰，避免长期使用把磁盘塞满。
    """

    MAX_BYTES = 800 * 1024 * 1024

    def __init__(self, cache_dir: str):
        self.dir = cache_dir
        os.makedirs(self.dir, exist_ok=True)
        self._prune()

    @staticmethod
    def _key(path: str, variant: str, extra: str) -> str:
        h = hashlib.sha1()
        st = os.stat(path)
        h.update(f"{os.path.abspath(path)}|{st.st_size}|{int(st.st_mtime)}|{variant}|{extra}".encode())
        return h.hexdigest()

    def get(self, path: str, variant: str, extra: str = "") -> FeatureSet | None:
        f = os.path.join(self.dir, self._key(path, variant, extra) + ".npz")
        if not os.path.exists(f):
            return None
        try:
            z = np.load(f)
            return FeatureSet(z["pts"], z["sizes"], z["angles"],
                              z["desc"].astype(np.float32), variant)
        except Exception:
            return None

    def put(self, path: str, fs: FeatureSet, extra: str = "") -> None:
        if fs.variant != "none":
            # 翻转变体只在开启翻转检测时用到，缓存收益低、体积大，不落盘
            return
        f = os.path.join(self.dir, self._key(path, fs.variant, extra) + ".npz")
        tmp = f + ".tmp.npz"
        np.savez_compressed(tmp, pts=fs.pts, sizes=fs.sizes, angles=fs.angles,
                            desc=fs.desc.astype(np.float16))
        os.replace(tmp, f)

    def _prune(self) -> None:
        try:
            files = [os.path.join(self.dir, n) for n in os.listdir(self.dir)
                     if n.endswith(".npz")]
        except OSError:
            return
        total = sum(os.path.getsize(f) for f in files)
        if total <= self.MAX_BYTES:
            return
        files.sort(key=lambda p: os.path.getmtime(p))
        for f in files:
            if total <= self.MAX_BYTES * 0.7:
                break
            try:
                total -= os.path.getsize(f)
                os.remove(f)
            except OSError:
                pass
