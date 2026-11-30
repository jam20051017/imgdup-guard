"""对合成测试集跑一遍完整流水线，输出配对矩阵并计算召回/误报。"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.imageio_utils import load_image          # noqa: E402
from core.pipeline import Analyzer, Item, Options  # noqa: E402

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")

# 期望的重复关系（阳性）。figA 的各个派生版本之间也互为重复。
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
    # 跨图挪用：C 图里贴了 A 图的一块
    ("figA_control.png", "dupC_pasted_panel.png"),
]


def main():
    files = sorted(f for f in os.listdir(FIX) if os.path.splitext(f)[1].lower() in
                   {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"})
    items = []
    for f in files:
        li = load_image(os.path.join(FIX, f), 1800)
        items.append(Item(id=f, name=f, bgr=li.bgr, gray=li.gray))

    opt = Options(threshold=45, flip=True, mask=True, fast=False, workers=8,
                  cache_dir=os.path.join(FIX, "..", "_cache"), gate=False)
    an = Analyzer(opt)
    res = an.run(items, [], lambda d, t, m: None)

    print(f"\n比对 {res['pair_count']} 对，用时 {res['elapsed']}s\n")
    print(f"{'图A':28s} {'图B':28s} {'分':>5} {'内点':>5} {'有效':>4} {'重叠':>6} {'翻转':>5} {'旋转':>6}")
    print("-" * 96)
    got = {}
    for r in res["candidates"]:
        a, b = items[r.i].name, items[r.j].name
        got[frozenset((a, b))] = r
        print(f"{a:28s} {b:28s} {r.similarity:5.1f} {r.inliers:5d} {r.unique_inliers:4d} "
              f"{r.overlap_ratio*100:5.1f}% {r.flip:>5} {r.rotation:6.1f}")

    print("\n判定（阈值 70）:")
    tp = fn = 0
    for a, b in TRUTH:
        r = got.get(frozenset((a, b)))
        ok = bool(r and r.similarity >= 70)
        print(f"  {'✔' if ok else '✘'} {a} ↔ {b}  {(r.similarity if r else 0):.1f}")
        tp += ok
        fn += (not ok)

    # 明确的阴性对：跨图无关 / 同比例尺陷阱 / 纯噪声
    neg_pairs = []
    others = [f for f in files if f.startswith(("fig", "neg_")) and "dup" not in f]
    for x in range(len(others)):
        for y in range(x + 1, len(others)):
            neg_pairs.append((others[x], others[y]))
    neg_pairs.append(("figC_unrelated.png", "neg_samescale_1.png"))

    fp = 0
    max_neg = 0.0
    for a, b in neg_pairs:
        r = got.get(frozenset((a, b)))
        if not r:
            continue
        max_neg = max(max_neg, r.similarity)
        if r.similarity >= 70:
            fp += 1
            print(f"  ✘ 误报 {a} ↔ {b} {r.similarity:.1f}")

    print(f"\n召回 {tp}/{len(TRUTH)}   阴性对 {len(neg_pairs)} 组，最高分 {max_neg:.1f}，误报 {fp}")
    return 0 if fn == 0 and fp == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
