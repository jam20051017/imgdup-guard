"""查重流水线：预筛 → 匹配 → 判定 → 分组。"""
from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import features as F
from .masking import build_mask
from .matching import (MAX_MATCH_DESC, MIN_INLIERS, PairResult, match_pair,
                       knn_ratio)

GATE_MIN = 8         # ORB 预筛命中数下限：低于此值只做单变体的轻量匹配
GATE_STRONG = 20     # 预筛明显有信号：首轮无结果时也允许全量复核

# 小图去掩膜回退（对齐 ReFig 的 should_try_small_image_unmasked_recovery）
RECOVERY_MAX_DIM = 640      # 短边不超过该值才考虑回退
RECOVERY_MIN_COVER = 0.10   # 掩膜覆盖超过 10% 才值得回退
RECOVERY_MIN_INLIERS = 15   # 回退结果至少要有这么多内点才被接受
GATE_DIST = 48


@dataclass
class Item:
    id: str
    name: str
    bgr: np.ndarray
    gray: np.ndarray
    path: str | None = None
    source: str = "batch"
    mask: np.ndarray | None = None
    mask_stats: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def shape(self):
        return self.gray.shape[:2]


class AnalysisCancelled(RuntimeError):
    """用户主动取消。"""


@dataclass
class Options:
    threshold: float = 70.0
    flip: bool = True
    mask: bool = True
    fast: bool = True
    gate: bool = True
    recovery: bool = True      # 小图去掩膜回退（对齐 ReFig 的同名机制）
    workers: int = 0
    cache_dir: str = ""
    library_dir: str = ""
    cancel: threading.Event | None = None


class Analyzer:
    def __init__(self, opt: Options):
        self.opt = opt
        self.cache = F.FeatureCache(opt.cache_dir) if opt.cache_dir else None
        self._feat: dict = {}
        self._orb: dict = {}
        self._bf = None

    # ------------------------------------------------------------ 特征
    def _mask_for(self, item: Item):
        if not self.opt.mask:
            return None, {}
        if item.mask is None and not item.mask_stats:
            m, st = build_mask(item.gray)
            item.mask, item.mask_stats = m, st
        return item.mask, item.mask_stats

    def feat(self, item: Item, variant: str = "none"):
        key = (item.id, variant)
        if key not in self._feat:
            fs = None
            # 缓存键带上分辨率，避免 fast/fine 两种模式下互相复用错的特征
            tag = f"sift-v1@{max(item.shape)}"
            if self.cache and item.path:
                fs = self.cache.get(item.path, variant, tag)
            if fs is None:
                mask = None
                if variant == "none":
                    mask, _ = self._mask_for(item)
                fs = F.extract(item.gray, mask, variant)
                if self.cache and item.path:
                    try:
                        self.cache.put(item.path, fs, tag)
                    except Exception:
                        pass
            self._feat[key] = fs
        return self._feat[key]

    def feat_nomask(self, item: Item, variant: str = "none"):
        """不带掩膜的特征，供小图回退使用。只放内存，不落盘。"""
        key = (item.id, variant, "nomask")
        if key not in self._feat:
            self._feat[key] = F.extract(item.gray, None, variant)
        return self._feat[key]

    def orb(self, item: Item):
        if item.id not in self._orb:
            variants = F.FLIP_VARIANTS if self.opt.flip else ("none",)
            self._orb[item.id] = {v: F.extract_gate(F.flip_image(item.gray, v))
                                  for v in variants}
        return self._orb[item.id]

    def gate(self, a: Item, b: Item) -> tuple[int, str, dict]:
        """ORB 预筛：返回 (最优命中数, 最优翻转变体, 各变体命中数)。

        ORB 的绝对命中数并不完全可靠（纹理丰富但无关的图也能凑出上百个），
        但用特征总数归一化后就有区分度；"某个变体明显优于其他变体"
        本身也是翻转关系的强信号。
        """
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        best, best_v = 0, "none"
        counts: dict = {}
        desc_b = self.orb(b).get("none", (None, None))[1]
        if desc_b is None or len(desc_b) == 0:
            return 0, "none", counts
        for v, (_, desc_a) in self.orb(a).items():
            if desc_a is None or len(desc_a) == 0:
                counts[v] = 0
                continue
            try:
                ms = bf.match(desc_a, desc_b)
            except cv2.error:
                counts[v] = 0
                continue
            cnt = sum(1 for m in ms if m.distance < GATE_DIST)
            counts[v] = cnt
            if cnt > best:
                best, best_v = cnt, v
        return best, best_v, counts

    def orb_total(self, it: Item) -> int:
        o = self.orb(it).get("none", (None, None))
        return int(len(o[1])) if o[1] is not None else 0

    # ------------------------------------------------------------ 单对
    def compare(self, a: Item, b: Item, gate_hint: str = "none",
                single_variant: bool = False, gate_count: int = 0) -> PairResult | None:
        ma, _ = self._mask_for(a)
        mb, _ = self._mask_for(b)
        # ORB 预筛已经告诉我们哪个翻转变体最像，直接从它开始试，省掉无效匹配
        order = [gate_hint] + [v for v in F.FLIP_VARIANTS if v != gate_hint]
        if not self.opt.flip or single_variant:
            order = ["none"]

        min_kp = min(self.feat(a, "none").count, self.feat(b, "none").count)
        min_inl = 12 if min_kp >= 80 else max(6, int(round(min_kp * 0.15)))

        best: PairResult | None = None
        for n_try, v in enumerate(order):
            fs1 = self.feat(a, v)
            fs2 = self.feat(b, "none")
            if fs1.count < 6 or fs2.count < 6:
                continue
            # 首个变体用完整描述子；后续变体为了省时间会缩减规模，
            # 但 "none" 必须始终用完整描述子——否则预筛一旦提示错方向，
            # 正确变体会被降采样，实测会把 75 分打成 59 分。
            cap = MAX_MATCH_DESC if (n_try == 0 or v == "none") else 2200
            r = match_pair(fs1, fs2, a.shape, b.shape, ma, mb,
                           min_inliers=min_inl, cap=cap)
            if r.note and not r.match_idx.size:
                continue
            if best is None or r.similarity > best.similarity:
                best = r
            if best.similarity >= 78:
                break

        # 证据不足但并非无迹可循时，用"全量描述子"再匹配一次。
        # 低纹理/低对比的图（相差显微镜、条带图）里真正有区分度的匹配本来就少，
        # 抽样到 6000 会把它们抽掉——实测同一对图 12 内点(3800) vs 84 内点(全量)。
        weak_first = (best is None) or (best.similarity < self.opt.threshold
                                        and best.inliers >= 6)
        # 首轮完全没结果时，只要 ORB 预筛还有一点信号，也值得用全量描述子试一次
        if weak_first and (best is not None or gate_count >= GATE_STRONG):
            v = best.variant if best is not None else gate_hint
            fs1 = self.feat(a, v)
            fs2 = self.feat(b, "none")
            full = match_pair(fs1, fs2, a.shape, b.shape, ma, mb,
                              min_inliers=min_inl, cap=10 ** 9)
            if best is None or full.similarity > best.similarity:
                full.variants["escalated"] = True
                best = full

        # 小图去掩膜回退：小图上掩膜容易把真信号一起吃掉（ReFig 同款机制）
        if self.opt.recovery and ma is not None:
            best = self._try_unmasked_recovery(a, b, best, gate_hint)

        if best is not None:
            best.i, best.j = 0, 0
        return best

    def _coverage(self, it: Item) -> float:
        return float(it.mask_stats.get("mask_ratio", 0.0))

    def _try_unmasked_recovery(self, a: Item, b: Item, best: PairResult | None,
                               hint: str) -> PairResult | None:
        """窄条件回退：仅在小图 + 掩膜较狠 + 结果不满意时，去掉掩膜重试一次。

        只接受"明显更好且证据足够"的结果，避免把本来干净的判定搅浑。
        """
        small = min(a.shape + b.shape)
        cov = max(self._coverage(a), self._coverage(b))
        if small > RECOVERY_MAX_DIM or cov < RECOVERY_MIN_COVER:
            return best
        baseline = best.similarity if best else 0.0
        if baseline >= self.opt.threshold:
            return best
        cap = MAX_MATCH_DESC
        for v in ([hint] + [x for x in F.FLIP_VARIANTS if x != hint]) if self.opt.flip else ["none"]:
            fs1 = self.feat_nomask(a, v)
            fs2 = self.feat_nomask(b, "none")
            if fs1.count < 6 or fs2.count < 6:
                continue
            r = match_pair(fs1, fs2, a.shape, b.shape, None, None,
                           min_inliers=MIN_INLIERS, cap=cap)
            if (r.similarity >= max(60.0, baseline + 5.0)
                    and r.inliers >= RECOVERY_MIN_INLIERS
                    and r.overlap_ratio >= 0.06):
                r.variants["recovered"] = True
                r.note = (r.note or "") + "（去掩膜恢复）"
                return r
        return best

    # ------------------------------------------------------------ 批量
    def run(self, batch: list[Item], library: list[Item] | None = None,
            progress=None) -> dict:
        library = library or []
        t0 = time.time()
        items = batch + library
        workers = self.opt.workers or max(2, min(8, (os.cpu_count() or 4)))
        total_steps = len(items) + 1
        done = {"n": 0}

        def tick(msg):
            done["n"] += 1
            if progress:
                progress(done["n"], total_steps, msg)

        # 特征/掩膜预计算（并行）
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(lambda it: (self._mask_for(it), self.feat(it, "none"), self.orb(it)), items))
        tick(f"已提取 {len(items)} 张图片的特征")

        pairs = []
        for i in range(len(batch)):
            for j in range(i + 1, len(batch)):
                pairs.append((i, j, "batch"))
        for i in range(len(batch)):
            for k in range(len(library)):
                pairs.append((i, len(batch) + k, "library"))

        results: list[PairResult] = []
        records: list[dict] = []      # 全部图对的比对比分（含未命中），用于"无重叠清单"
        skipped = {"weak_gate": 0, "no_match": 0}

        def check_cancel():
            if self.opt.cancel is not None and self.opt.cancel.is_set():
                raise AnalysisCancelled("用户取消")

        def work(p):
            check_cancel()
            i, j, scope = p
            cnt, v, _counts = self.gate(items[i], items[j]) if self.opt.gate else (0, "none", {})
            # 预筛只用来选翻转变体，**不再决定是否跳过**：
            # 实测低纹理/模糊的小图（荧光图、截图）ORB 只能匹配出个位数，
            # 而 SIFT 仍有几十个内点，硬过滤会把真重复直接丢掉。
            # 命中数很少时只做一次轻量匹配（单变体 + 小描述子集），代价可控。
            weak = self.opt.gate and cnt < GATE_MIN
            if weak:
                skipped["weak_gate"] += 1
            r = self.compare(items[i], items[j], "none" if weak else v,
                             single_variant=weak, gate_count=cnt)
            if r is not None:
                r.variants["scope"] = scope
                r.variants["gate"] = cnt
            return (i, j, r, cnt, scope)

        with ThreadPoolExecutor(max_workers=workers) as ex:
            for idx, out in enumerate(ex.map(work, pairs), 1):
                if out:
                    i, j, r, cnt, scope = out
                    if r is None:
                        skipped["no_match"] += 1
                    else:
                        r.i, r.j = i, j
                        records.append({
                            "i": i, "j": j, "scope": scope,
                            "sim": r.similarity, "inliers": r.inliers,
                            "unique": r.unique_inliers, "overlap": r.overlap_ratio,
                            "flip": r.flip, "rot": r.rotation, "scale": r.scale,
                            "note": r.note,
                        })
                        if r.similarity >= 45 and r.inliers >= 6:
                            results.append(r)
                if idx % 8 == 0 or idx == len(pairs):
                    if progress:
                        progress(len(items) + idx, len(items) + len(pairs),
                                 f"比对中 {idx}/{len(pairs)}")
                if idx % 16 == 0:
                    check_cancel()

        results.sort(key=lambda r: -r.similarity)
        # 重叠门槛放到 2%：局部小面板复用可能只占几个百分点，
        # 但内点很多（实测 217 个内点/5.3% 重叠）——按 6% 会直接扔掉。
        kept = [r for r in results if r.similarity >= self.opt.threshold
                and r.overlap_ratio >= 0.02]
        groups = _group(kept)
        elapsed = round(time.time() - t0, 2)
        return {
            "pairs": kept,
            "candidates": results,
            "records": records,
            "skipped": skipped,
            "groups": groups,
            "elapsed": elapsed,
            "pair_count": len(pairs),
            "items": items,
        }


def _group(pairs: list[PairResult]) -> list[list[int]]:
    parent: dict = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p in pairs:
        a, b = find(p.i), find(p.j)
        if a != b:
            parent[a] = b
    buckets: dict = {}
    for p in pairs:
        buckets.setdefault(find(p.i), set()).update([p.i, p.j])
    groups = [sorted(v) for v in buckets.values()]
    groups.sort(key=len, reverse=True)
    return groups
