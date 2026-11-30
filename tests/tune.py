"""参数敏感性实验：Lowe ratio 与处理分辨率对召回/误报/耗时的影响。

ReFig 实测默认 distance_ratio=0.8、load_and_preprocess(max_dimension=4000)，
这里验证在自己的实现上跟到什么程度最划算。
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import core.matching as M                      # noqa: E402
from core.imageio_utils import load_image      # noqa: E402
from core.pipeline import Analyzer, Item, Options  # noqa: E402

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
TRUTH = [
    ("figA_control.png", "dupA_crop_scale.png"),
    ("figA_control.png", "dupA_hflip_rot3.png"),
    ("figA_control.png", "dupA_tampered.png"),
    ("figA_control.png", "dupA_small_patch.png"),
    ("figB_treatment.png", "dupB_rot90_bright.jpg"),
    ("dupA_crop_scale.png", "dupA_hflip_rot3.png"),
    ("dupA_crop_scale.png", "dupA_tampered.png"),
    ("dupA_hflip_rot3.png", "dupA_tampered.png"),
    ("dupA_small_patch.png", "dupA_tampered.png"),
    ("dupA_crop_scale.png", "dupA_small_patch.png"),
    ("figA_control.png", "dupC_pasted_panel.png"),
]
NEG_BASE = ["figA_control.png", "figB_treatment.png", "figC_unrelated.png",
            "neg_samescale_1.png", "neg_samescale_2.png", "neg_noise.png"]


def run(ratio: float, max_side: int, flip: bool = True):
    M.RATIO = ratio
    files = sorted(f for f in os.listdir(FIX)
                   if os.path.splitext(f)[1].lower() in (".png", ".jpg"))
    items = []
    for f in files:
        li = load_image(os.path.join(FIX, f), max_side)
        items.append(Item(id=f, name=f, bgr=li.bgr, gray=li.gray))
    an = Analyzer(Options(threshold=45, flip=flip, mask=True, fast=False,
                          gate=False, workers=8, cache_dir=""))
    t = time.time()
    res = an.run(items, [], None)
    el = time.time() - t
    got = {frozenset((items[r.i].name, items[r.j].name)): r for r in res["candidates"]}
    hit = sum(1 for a, b in TRUTH if got.get(frozenset((a, b)))
              and got[frozenset((a, b))].similarity >= 70)
    negs = [got[frozenset((x, y))].similarity for i, x in enumerate(NEG_BASE)
            for y in NEG_BASE[i + 1:] if got.get(frozenset((x, y)))]
    return hit, max(negs) if negs else 0.0, el


if __name__ == "__main__":
    for ratio in (0.75, 0.80):
        for side in (1800, 2600):
            hit, neg, el = run(ratio, side)
            print(f"ratio={ratio}  max_side={side}  召回 {hit}/11  阴性最高 {neg:5.1f}  {el:6.2f}s")
