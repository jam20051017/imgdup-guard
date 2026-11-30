"""生成合成测试图：阳性样本（裁剪/缩放/翻转/旋转/调亮）与阴性样本。"""
from __future__ import annotations

import os
import random

import cv2
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests", "fixtures")


def save(path, img, quality=95):
    """cv2.imwrite 在中文路径下会静默失败，统一用 imencode + 字节写入。"""
    ext = os.path.splitext(path)[1].lower()
    params = [int(cv2.IMWRITE_JPEG_QUALITY), quality] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    assert ok, path
    with open(path, "wb") as f:
        f.write(buf.tobytes())


def _panel(w, h, seed):
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 250, np.uint8)
    for _ in range(26):
        cx, cy = rng.integers(0, w), rng.integers(0, h)
        r = int(rng.integers(6, max(8, min(w, h) // 5)))
        color = tuple(int(c) for c in rng.integers(30, 235, 3))
        thick = int(rng.integers(-1, 2))
        cv2.circle(img, (int(cx), int(cy)), r, color, thick, cv2.LINE_AA)
    for _ in range(40):
        p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        p2 = (p1[0] + int(rng.integers(-90, 90)), p1[1] + int(rng.integers(-90, 90)))
        cv2.line(img, p1, p2, tuple(int(c) for c in rng.integers(60, 200, 3)), 1, cv2.LINE_AA)
    noise = rng.normal(0, 6, (h, w, 3))
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img


def make_figure(seed, w=1400, h=1000, label="Figure"):
    fig = np.full((h, w, 3), 255, np.uint8)
    pw, ph = w // 2 - 40, h // 2 - 40
    for idx, (r, c) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        y = 30 + r * (ph + 20)
        x = 30 + c * (pw + 20)
        fig[y:y + ph, x:x + pw] = _panel(pw, ph, seed * 10 + idx)
        cv2.putText(fig, chr(65 + idx), (x + 8, y + 34), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(fig, f"{label} seed={seed}", (30, h - 18), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (60, 60, 60), 2, cv2.LINE_AA)
    # 比例尺
    cv2.rectangle(fig, (w - 220, h - 46), (w - 220, h - 40), (0, 0, 0), -1)
    cv2.putText(fig, "50 um", (w - 220, h - 54), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return fig


def main():
    os.makedirs(OUT, exist_ok=True)
    for f in os.listdir(OUT):
        os.remove(os.path.join(OUT, f))
    random.seed(0)

    figs = [make_figure(s, label=["Control", "Treatment", "Reviewer"][i])
            for i, s in enumerate([1, 2, 3])]
    names = ["figA_control.png", "figB_treatment.png", "figC_unrelated.png"]
    for f, n in zip(figs, names):
        save(os.path.join(OUT, n), f)

    base = figs[0]
    h, w = base.shape[:2]

    # 1) 裁剪 + 缩放（同一张图，只保留了左上一块）
    crop = base[0:int(h * 0.72), 0:int(w * 0.72)]
    crop = cv2.resize(crop, (int(crop.shape[1] * 0.85), int(crop.shape[0] * 0.85)))
    save(os.path.join(OUT, "dupA_crop_scale.png"), crop)

    # 2) 水平翻转 + 旋转 3 度
    flip = cv2.flip(base, 1)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 3, 1.0)
    flip = cv2.warpAffine(flip, M, (w, h), borderValue=(255, 255, 255))
    save(os.path.join(OUT, "dupA_hflip_rot3.png"), flip)

    # 3) 旋转 90 度 + 提亮
    rot = cv2.rotate(figs[1], cv2.ROTATE_90_CLOCKWISE)
    rot = np.clip(rot.astype(np.float32) * 1.12 + 12, 0, 255).astype(np.uint8)
    save(os.path.join(OUT, "dupB_rot90_bright.jpg"), rot, 82)

    # 4) 局部篡改：把 B 图右上角换掉一块
    tamper = base.copy()
    tamper[40:340, int(w * 0.55):int(w * 0.55) + 380] = _panel(380, 300, 999)
    save(os.path.join(OUT, "dupA_tampered.png"), tamper)

    # 5) 小图：只取了 A 图的一个 400x300 局部
    patch = base[200:500, 300:700]
    save(os.path.join(OUT, "dupA_small_patch.png"), patch)

    # 6) 阴性：完全不同的图 + 纯噪声
    noise = (np.random.default_rng(7).random((900, 1200, 3)) * 255).astype(np.uint8)
    save(os.path.join(OUT, "neg_noise.png"), noise)

    # 7) 只有相同比例尺的两张不同图（假阳性陷阱）
    t1 = make_figure(11, label="Trap1")
    t2 = make_figure(12, label="Trap2")
    save(os.path.join(OUT, "neg_samescale_1.png"), t1)
    save(os.path.join(OUT, "neg_samescale_2.png"), t2)

    # 8) 跨图局部挪用：把 A 图左上角那块 panel 贴进 C 图右下角
    splice = figs[2].copy()
    block = base[30:30 + 460, 30:30 + 660]
    splice[500:960, 700:1360] = block
    save(os.path.join(OUT, "dupC_pasted_panel.png"), splice)

    for f in sorted(os.listdir(OUT)):
        p = os.path.join(OUT, f)
        print(f, os.path.getsize(p) // 1024, "KB")


if __name__ == "__main__":
    main()
