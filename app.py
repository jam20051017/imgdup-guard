"""ImgDupGuard —— 本地科研图片查重。

后端：FastAPI + OpenCV（SIFT/FLANN/RANSAC），全部本地运行，不上传任何图片。
"""
from __future__ import annotations

import json
import os
import sys
import shutil
import threading
import time
import uuid
from typing import Optional

import cv2
import numpy as np
from fastapi import File, FastAPI, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from core import features as F
from core import render as R
from core import report as RP
from core import report_ref as RR
from core.imageio_utils import (MAX_SIDE_FAST, MAX_SIDE_FINE, SUPPORTED_EXT,
                                load_from_bytes, load_image)
from core.masking import build_mask, mask_debug_overlay
from core.matching import PairResult
from core.pipeline import AnalysisCancelled, Analyzer, Item, Options

def _frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def _app_dir() -> str:
    """程序所在目录：打包后是 exe 所在目录，开发时是源码目录。"""
    if _frozen():
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def _res_dir() -> str:
    """只读资源目录：打包后是 PyInstaller 的解包目录。"""
    if _frozen():
        return getattr(sys, "_MEIPASS", _app_dir())
    return os.path.dirname(os.path.abspath(__file__))


def _data_dir(root: str) -> str:
    """数据目录优先放在程序旁边（绿色版），不可写时退回用户目录。"""
    preferred = os.path.join(root, "data")
    try:
        os.makedirs(preferred, exist_ok=True)
        probe = os.path.join(preferred, ".w")
        with open(probe, "w") as f:
            f.write("ok")
        os.remove(probe)
        return preferred
    except OSError:
        fallback = os.path.join(
            os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "ImgDupGuard")
        os.makedirs(fallback, exist_ok=True)
        return fallback


APP_DIR = _app_dir()
RES_DIR = _res_dir()
DATA = _data_dir(APP_DIR)
UP = os.path.join(DATA, "uploads")
LIBROOT = os.path.join(DATA, "library")
CACHE = os.path.join(DATA, "cache")
JOBS_DIR = os.path.join(DATA, "jobs")
for d in (UP, LIBROOT, CACHE, JOBS_DIR):
    os.makedirs(d, exist_ok=True)

# 对照版报告的标题（要换成机构名就改这里，或用 IMGDUP_REPORT_TITLE 环境变量）
REPORT_TITLE = os.environ.get("IMGDUP_REPORT_TITLE", "科研图片检测报告")

app = FastAPI(title="ImgDupGuard", version="1.1")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                   allow_headers=["*"])


@app.middleware("http")
async def no_cache_html(request, call_next):
    """页面与脚本不缓存：本地工具改完代码刷新即生效，也避免旧页面残留。"""
    resp = await call_next(request)
    if request.url.path in ("/", "/index.html") or request.url.path.endswith((".js", ".css")):
        resp.headers["Cache-Control"] = "no-store, must-revalidate"
        resp.headers["Pragma"] = "no-cache"
    return resp

ITEMS: dict[str, Item] = {}
LIBS: dict[str, dict] = {}        # lid -> {id, name, dir, items: {iid: Item}}
LIB_INDEX = os.path.join(LIBROOT, "index.json")
JOBS: dict[str, dict] = {}
LOCK = threading.Lock()


# ------------------------------------------------------------------ 通用
def _imwrite(path: str, img: np.ndarray, quality: int = 90) -> None:
    """cv2.imwrite 在含中文的路径下会静默失败，这里统一走 imencode。"""
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("图像编码失败")
    with open(path, "wb") as f:
        f.write(buf.tobytes())


def _remove(path: str) -> bool:
    """删除单个文件。

    某些环境会把 os.remove 劫持成"移到回收站"，失败时抛 SystemExit/OSError；
    这里统一兜住，删不掉也不影响业务流程（索引已更新）。
    """
    if not path or not os.path.exists(path):
        return True
    try:
        os.remove(path)
        return True
    except (OSError, SystemExit):
        return False


def _remove_tree(path: str) -> bool:
    try:
        shutil.rmtree(path, ignore_errors=True)
        return True
    except (OSError, SystemExit):
        return False


def _thumb(item: Item, size: int = 420) -> bytes:
    h, w = item.bgr.shape[:2]
    s = min(1.0, size / float(max(h, w)))
    img = cv2.resize(item.bgr, (max(1, int(w * s)), max(1, int(h * s))),
                     interpolation=cv2.INTER_AREA) if s < 1 else item.bgr
    return R.encode(img)


def _item_meta(it: Item) -> dict:
    h, w = it.bgr.shape[:2]
    return {"id": it.id, "name": it.name, "w": w, "h": h,
            "source": it.source, "warnings": it.warnings,
            "path": it.path or "",
            "mask_ratio": round(float(it.mask_stats.get("mask_ratio", 0.0)), 3)}


def _upload_index_path() -> str:
    return os.path.join(UP, "_names.json")


def _read_json(path: str, default):
    if os.path.exists(path):
        try:
            return json.load(open(path, encoding="utf-8"))
        except Exception:
            return default
    return default


def _write_json(path: str, data) -> None:
    try:
        json.dump(data, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    except OSError:
        pass


# ------------------------------------------------------------------ 图库
def _load_libs() -> None:
    """图库索引：data/library/index.json = [{id,name,created}, ...]"""
    meta = _read_json(LIB_INDEX, [])
    # 兼容旧版扁平结构（data/library/*.png）
    legacy = [f for f in os.listdir(LIBROOT)
              if os.path.splitext(f)[1].lower() in SUPPORTED_EXT]
    if legacy and not meta:
        lid = "lib_" + uuid.uuid4().hex[:8]
        d = os.path.join(LIBROOT, lid)
        os.makedirs(d, exist_ok=True)
        for f in legacy:
            shutil.move(os.path.join(LIBROOT, f), os.path.join(d, f))
        meta = [{"id": lid, "name": "默认图库", "created": time.strftime("%Y-%m-%d %H:%M")}]
        _write_json(LIB_INDEX, meta)
    valid = {m["id"] for m in meta}
    for entry in os.listdir(LIBROOT):
        d = os.path.join(LIBROOT, entry)
        if os.path.isdir(d) and entry not in valid:
            _remove_tree(d)      # 索引里没有的目录就是历史残留
    valid = {m["id"] for m in meta}
    for entry in os.listdir(LIBROOT):
        d = os.path.join(LIBROOT, entry)
        if os.path.isdir(d) and entry not in valid:
            _remove_tree(d)      # 索引里没有的目录就是历史残留
    for m in meta:
        d = os.path.join(LIBROOT, m["id"])
        os.makedirs(d, exist_ok=True)
        LIBS[m["id"]] = {"id": m["id"], "name": m.get("name", m["id"]),
                         "created": m.get("created", ""), "dir": d,
                         "items": {}, "loaded": False}


def _lib_items(lid: str, load: bool = True, cap: int | None = None) -> dict[str, Item]:
    """读取图库条目。

    图库图必须与批图用同一分辨率上限，否则同一张图会因缩放差异被算成
    "缩放 1.17×" 之类，白白损失内点。切换模式时就地重载。
    """
    lib = LIBS.get(lid)
    if not lib:
        return {}
    if load and cap and lib.get("cap") not in (None, cap):
        lib["items"] = {}
        lib["loaded"] = False
    if load and cap:
        lib["cap"] = cap
    if lib["loaded"] or not load:
        return lib["items"]
    cap = cap or lib.get("cap") or MAX_SIDE_FINE
    names = _read_json(os.path.join(lib["dir"], "_names.json"), {})
    for fn in sorted(os.listdir(lib["dir"])):
        if os.path.splitext(fn)[1].lower() not in SUPPORTED_EXT:
            continue
        iid = "li_" + os.path.splitext(fn)[0]
        try:
            loaded = load_image(os.path.join(lib["dir"], fn), cap)
        except Exception:
            continue
        it = Item(id=iid, name=names.get(fn, fn), bgr=loaded.bgr,
                  gray=loaded.gray, path=os.path.join(lib["dir"], fn),
                  source="library")
        it.mask, it.mask_stats = build_mask(it.gray)
        lib["items"][iid] = it
    lib["loaded"] = True
    return lib["items"]


def _save_lib_index() -> None:
    _write_json(LIB_INDEX, [{"id": l["id"], "name": l["name"], "created": l["created"]}
                            for l in LIBS.values()])


_load_libs()


def _load_uploads() -> None:
    """启动时恢复上次上传的图片，刷新/重启后列表与缩略图仍然可用。"""
    names = _read_json(_upload_index_path(), {})
    for fn in sorted(os.listdir(UP)):
        ext = os.path.splitext(fn)[1].lower()
        if ext not in SUPPORTED_EXT:
            continue
        iid = os.path.splitext(fn)[0]
        try:
            loaded = load_image(os.path.join(UP, fn), MAX_SIDE_FINE)
        except Exception:
            continue
        it = Item(id=iid, name=names.get(fn, fn), bgr=loaded.bgr,
                  gray=loaded.gray, path=os.path.join(UP, fn), source="batch")
        it.mask, it.mask_stats = build_mask(it.gray)
        ITEMS[iid] = it


_load_uploads()
LAST_JOB: dict = {"id": None}


def _load_last_job() -> None:
    """重启后恢复"上次结果"（只读：图对与指标来自 JSON，图片产物按需读盘）。"""
    p = os.path.join(JOBS_DIR, "last_job.txt")
    if not os.path.exists(p):
        return
    try:
        jid = open(p, encoding="utf-8").read().strip()
    except OSError:
        return
    js = os.path.join(JOBS_DIR, f"{jid}.json")
    data = _read_json(js, None)
    if not jid or not data:
        return
    LAST_JOB["id"] = jid
    JOBS[jid] = {"id": jid, "status": "done", "progress": 100,
                 "message": "已恢复上次结果", "created": data.get("created", ""),
                 "items": [], "batch_n": len(data.get("items", [])), "lib_n": 0,
                 "options": data.get("options", {}), "cancel": None,
                 "result": None, "analyzer": None, "restored": data}


_load_last_job()


def _find_item(iid: str) -> Item | None:
    if iid in ITEMS:
        return ITEMS[iid]
    for lib in LIBS.values():
        it = _lib_items(lib["id"]).get(iid)
        if it:
            return it
    return None


# ------------------------------------------------------------------ 上传
def _new_item(data: bytes, name: str, fast: bool) -> Item:
    iid = uuid.uuid4().hex[:12]
    ext = os.path.splitext(name)[1].lower() or ".png"
    path = os.path.join(UP, f"{iid}{ext}")
    with open(path, "wb") as f:
        f.write(data)
    meta = _read_json(_upload_index_path(), {})
    meta[f"{iid}{ext}"] = name
    _write_json(_upload_index_path(), meta)

    loaded = load_from_bytes(data, name, MAX_SIDE_FAST if fast else MAX_SIDE_FINE)
    if not loaded.warnings and max(loaded.orig_size) < 200:
        loaded.warnings.append("分辨率较低，可能漏检")
    it = Item(id=iid, name=name, bgr=loaded.bgr, gray=loaded.gray,
              path=path, source="batch", warnings=list(loaded.warnings))
    # 上传时就算好掩膜，界面上能直接看到覆盖率
    it.mask, it.mask_stats = build_mask(it.gray)
    return it


@app.post("/api/upload")
async def upload(files: list[UploadFile] = File(...), fast: bool = Form(True)):
    out, errors = [], []
    for uf in files:
        raw = await uf.read()
        name = uf.filename or "unnamed.png"
        if os.path.splitext(name)[1].lower() not in SUPPORTED_EXT:
            errors.append(f"{name}: 不支持的格式")
            continue
        try:
            it = _new_item(raw, name, fast)
            ITEMS[it.id] = it
            out.append(_item_meta(it))
        except Exception as e:  # noqa: BLE001
            errors.append(f"{name}: {e}")
    return {"items": out, "errors": errors}


@app.delete("/api/item/{iid}")
def drop_item(iid: str):
    it = ITEMS.pop(iid, None)
    if it and it.path and UP in it.path:
        _remove(it.path)
    return {"ok": True}


@app.post("/api/clear")
def clear_all():
    for it in list(ITEMS.values()):
        if it.path and UP in it.path:
            _remove(it.path)
    ITEMS.clear()
    _write_json(_upload_index_path(), {})
    return {"ok": True}


@app.get("/api/items")
def list_items():
    return {"items": [_item_meta(i) for i in ITEMS.values()]}


@app.get("/api/thumb/{iid}")
def thumb(iid: str, size: int = 420):
    it = _find_item(iid)
    if not it:
        raise HTTPException(404)
    return Response(_thumb(it, size), media_type="image/jpeg")


@app.get("/api/mask/{iid}")
def mask_preview(iid: str, size: int = 900):
    """掩膜调试图：红色为被排除的区域。对应 ReFig 的 export_mask_debug。"""
    it = _find_item(iid)
    if not it:
        raise HTTPException(404)
    cache_dir = os.path.join(DATA, "mask")
    os.makedirs(cache_dir, exist_ok=True)
    p = os.path.join(cache_dir, f"{iid}_{size}.jpg")
    if not os.path.exists(p):
        from core.masking import build_mask
        m, st = (it.mask, it.mask_stats) if it.mask is not None else (None, {})
        if m is None and not st:
            m, st = build_mask(it.gray)
            it.mask, it.mask_stats = m, st
        _imwrite(p, mask_debug_overlay(it.bgr, m, st, size))
    return FileResponse(p, media_type="image/jpeg")


# ------------------------------------------------------------------ 分析
class AnalyzeReq(BaseModel):
    ids: Optional[list[str]] = None
    threshold: float = 70.0
    flip: bool = True
    mask: bool = True
    fast: bool = True
    recovery: bool = True
    library_ids: Optional[list[str]] = None


def _run_job(jid: str, batch: list[Item], lib: list[Item], opt: Options):
    job = JOBS[jid]
    try:
        def progress(done, total, msg):
            job.update(progress=int(min(99, done / max(total, 1) * 100)), message=msg)

        an = Analyzer(opt)
        res = an.run(batch, lib, progress)
        job["analyzer"] = an
        job["result"] = res
        job["status"] = "done"
        job["progress"] = 100
        job["message"] = f"完成，用时 {res['elapsed']}s"
        LAST_JOB["id"] = jid
        _save_job_json(jid)
        threading.Thread(target=_prewarm, args=(jid,), daemon=True).start()
        try:
            with open(os.path.join(JOBS_DIR, "last_job.txt"), "w", encoding="utf-8") as f:
                f.write(jid)
        except OSError:
            pass
    except AnalysisCancelled:
        job["status"] = "cancelled"
        job["message"] = "已取消"
    except Exception as e:  # noqa: BLE001
        job["status"] = "error"
        job["message"] = f"分析失败: {e}"
        import traceback
        traceback.print_exc()


def _prewarm(jid: str, limit: int = 60) -> None:
    """后台预渲染前若干对，重启后恢复的结果也能直接看图。"""
    job = JOBS.get(jid)
    if not job or not job.get("result"):
        return
    for k in range(min(limit, len(job["result"]["pairs"]))):
        try:
            _render_pair(jid, k)
        except Exception:  # noqa: BLE001
            pass


def _save_job_json(jid: str) -> None:
    job = JOBS[jid]
    res = job.get("result") or {}
    payload = {
        "created": job["created"],
        "options": job["options"],
        "items": [_item_meta(i) for i in job["items"]],
        "pairs": [_pair_json(job, k, r) for k, r in enumerate(res.get("pairs", []))],
        "negatives": _negatives(job),
        "groups": res.get("groups", []),
        "elapsed": res.get("elapsed"),
        "pair_count": res.get("pair_count", 0),
        "skipped": res.get("skipped", {}),
    }
    _write_json(os.path.join(JOBS_DIR, f"{jid}.json"), payload)


@app.post("/api/analyze")
def analyze(req: AnalyzeReq):
    ids = req.ids or list(ITEMS.keys())
    batch = [ITEMS[i] for i in ids if i in ITEMS]
    if not batch:
        raise HTTPException(400, "请先上传图片")
    cap = MAX_SIDE_FAST if req.fast else MAX_SIDE_FINE

    def normalize(it: Item) -> Item:
        """把图片统一到本次分析的分辨率上限。

        载入时可能是 2600（重启后从磁盘恢复），而用户勾了"快速模式"要 1200；
        如果不在这里统一，fast 开关就形同虚设，而且同一张图在不同次运行里
        会得到不同分数。分析用的副本单独构造，不改动全局 ITEMS。
        """
        h, w = it.shape
        if max(h, w) <= cap:
            return it
        s = cap / float(max(h, w))
        bgr = cv2.resize(it.bgr, (max(1, int(w * s)), max(1, int(h * s))),
                         interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        m, st = build_mask(gray)
        return Item(id=it.id, name=it.name, bgr=bgr, gray=gray, path=it.path,
                    source=it.source, warnings=list(it.warnings), mask=m, mask_stats=st)

    batch = [normalize(it) for it in batch]
    lib: list[Item] = []
    for lid in (req.library_ids or []):
        lib.extend(normalize(it) for it in _lib_items(lid, cap=cap).values())
    if len(batch) == 1 and not lib:
        raise HTTPException(400, "至少需要 2 张图片才能分析")

    jid = uuid.uuid4().hex[:12]
    opt = Options(threshold=req.threshold, flip=req.flip, mask=req.mask,
                  fast=req.fast, recovery=req.recovery, cache_dir=CACHE,
                  cancel=threading.Event())
    os.makedirs(os.path.join(JOBS_DIR, jid), exist_ok=True)
    JOBS[jid] = {"id": jid, "status": "running", "progress": 0, "message": "准备中",
                 "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "items": batch + lib, "batch_n": len(batch),
                 "lib_n": len(lib), "options": req.model_dump(),
                 "cancel": opt.cancel, "result": None, "analyzer": None}
    threading.Thread(target=_run_job, args=(jid, batch, lib, opt), daemon=True).start()
    return {"job": jid}


@app.post("/api/job/{jid}/cancel")
def cancel_job(jid: str):
    job = JOBS.get(jid)
    if not job:
        raise HTTPException(404)
    ev = job.get("cancel")
    if ev is not None:
        ev.set()
    return {"ok": True}


@app.get("/api/job/{jid}")
def job_status(jid: str):
    job = JOBS.get(jid)
    if not job:
        raise HTTPException(404)
    return {"status": job["status"], "progress": job["progress"], "message": job["message"]}


def _pair_json(job: dict, k: int, r: PairResult) -> dict:
    items = job["items"]
    a, b = items[r.i], items[r.j]
    return {
        "k": k, "i": r.i, "j": r.j,
        "a_id": a.id, "b_id": b.id, "a": a.name, "b": b.name,
        "a_src": a.source, "b_src": b.source,
        "sim": r.similarity, "inliers": r.inliers, "unique": r.unique_inliers,
        "overlap": r.overlap_ratio, "flip": r.flip, "rot": r.rotation, "scale": r.scale,
        "note": r.note, "scope": r.variants.get("scope", "batch"),
        "masked_frac": r.variants.get("masked_frac"),
        "recovered": bool(r.variants.get("recovered")),
    }


def _negatives(job: dict) -> list[dict]:
    """未判为重复、但确实算过分的图对（按分数降序）。"""
    res = job.get("result") or {}
    items = job["items"]
    kept = {(r.i, r.j) for r in res.get("pairs", [])}
    out = []
    for rec in sorted(res.get("records", []), key=lambda x: -x["sim"]):
        if (rec["i"], rec["j"]) in kept:
            continue
        if rec["sim"] < 5:
            continue
        out.append({
            "a": items[rec["i"]].name, "b": items[rec["j"]].name,
            "sim": rec["sim"], "inliers": rec["inliers"],
            "unique": rec.get("unique", 0), "overlap": rec["overlap"],
            "flip": rec.get("flip", "none"), "rot": rec.get("rot", 0.0),
            "scale": rec.get("scale", 1.0), "note": rec["note"],
        })
    return out


@app.get("/api/latest")
def latest():
    """返回最近一次完成的任务，供页面刷新后恢复结果。"""
    jid = LAST_JOB.get("id")
    job = JOBS.get(jid) if jid else None
    if not job or job["status"] != "done":
        return {"job": None}
    data = job_result(jid)
    data["restored"] = True
    return data


@app.get("/api/result/{jid}")
def job_result(jid: str):
    job = JOBS.get(jid)
    if not job or job["status"] != "done":
        raise HTTPException(404, "结果未就绪")
    if job.get("restored"):
        data = dict(job["restored"])
        data.update({"job": jid, "restored": True,
                     "batch_n": len(data.get("items", [])), "lib_n": 0,
                     "skipped": data.get("skipped", {})})
        return data
    res = job["result"]
    return {
        "job": jid,
        "items": [_item_meta(i) for i in job["items"]],
        "batch_n": job["batch_n"], "lib_n": job.get("lib_n", 0),
        "pairs": [_pair_json(job, k, r) for k, r in enumerate(res["pairs"])],
        "negatives": _negatives(job),
        "groups": res["groups"],
        "elapsed": res["elapsed"],
        "pair_count": res["pair_count"],
        "skipped": res.get("skipped", {}),
        "options": job["options"],
    }


def _render_pair(jid: str, k: int) -> dict:
    job = JOBS[jid]
    res = job["result"]
    r = res["pairs"][k]
    items = job["items"]
    a, b = items[r.i], items[r.j]
    an: Analyzer = job["analyzer"]
    # 渲染必须用"实际命中的变体"，而不是展示用的翻转标签
    variant = r.variant if an.opt.flip else "none"
    fs1 = an.feat(a, variant)
    fs2 = an.feat(b, "none")
    img1 = F.flip_image(a.bgr, variant)

    cache_dir = os.path.join(JOBS_DIR, jid, f"p{k}")
    os.makedirs(cache_dir, exist_ok=True)

    paths = {}

    def save(name, img):
        p = os.path.join(cache_dir, name)
        _imwrite(p, img, 90)
        paths[name] = p
        return p

    H = None
    if r.match_idx.size >= 4:
        pts1 = np.float32([fs1.pts[int(x)] for x in r.match_idx[:, 0]])
        pts2 = np.float32([fs2.pts[int(x)] for x in r.match_idx[:, 1]])
        H, _ = cv2.findHomography(pts1, pts2, cv2.RANSAC, 3.0, maxIters=3000,
                                  confidence=0.995)

    # 重叠框：右侧画"落在 B 内"的交集，左侧画它在 A 中的对应区域（两者对称）
    poly_b = R.clip_poly(r.src_quad, b.bgr.shape[1], b.bgr.shape[0])
    poly_a = None
    if poly_b is not None and H is not None:
        try:
            inv = np.linalg.inv(H)
            pa = cv2.perspectiveTransform(poly_b.reshape(-1, 1, 2).astype(np.float32), inv)
            poly_a = R.clip_poly(pa, img1.shape[1], img1.shape[0])
        except (np.linalg.LinAlgError, cv2.error):
            poly_a = None

    match_img = R.render_match(fs1, fs2, r.match_idx, poly_b, img1, b.bgr, quad_a=poly_a)
    save("match.jpg", match_img)

    # 对照版报告要的三张图
    try:
        save("stitch.jpg", R.render_stitch(fs1, fs2, r.match_idx, img1, b.bgr))
        h1, w1 = img1.shape[:2]
        h2, w2 = b.bgr.shape[:2]
        quad_ab = r.src_quad
        if H is not None:
            corners = np.float32([[0, 0], [w1, 0], [w1, h1], [0, h1]]).reshape(-1, 1, 2)
            quad_ab = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
        save("proj_ab.jpg", R.render_proj(b.bgr, quad_ab, (0, 255, 0)))
        if H is not None:
            inv2 = np.linalg.inv(H)
            corners_b = np.float32([[0, 0], [w2, 0], [w2, h2], [0, h2]]).reshape(-1, 1, 2)
            quad_ba = cv2.perspectiveTransform(corners_b, inv2).reshape(-1, 2)
            save("proj_ba.jpg", R.render_proj(img1, quad_ba, (0, 0, 255)))
    except (cv2.error, np.linalg.LinAlgError):
        pass
    ov = {}
    if H is not None:
        ov = R.render_overlap(img1, b.bgr, H)
        for key in ("dst", "src", "diff", "blend", "checker"):
            if key in ov:
                save(f"{key}.jpg", ov[key])
    metrics = {k2: ov[k2] for k2 in ("diff_mean", "diff_p95", "area_px") if k2 in ov}
    return {"paths": paths, "overlap": metrics}


def _placeholder(kind: str) -> bytes:
    """缓存缺失时的占位图（中文用 OpenCV 画不出来，这里只给英文提示）。"""
    img = np.full((360, 900, 3), 245, np.uint8)
    cv2.rectangle(img, (0, 0), (899, 359), (225, 228, 235), 2)
    cv2.putText(img, "view not cached", (300, 165), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (120, 128, 145), 2, cv2.LINE_AA)
    cv2.putText(img, "re-run the analysis to regenerate " + kind, (250, 205),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 158, 172), 1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", img)
    return buf.tobytes()


@app.get("/api/asset/{jid}/{k}/{kind}")
def asset(jid: str, k: int, kind: str):
    job = JOBS.get(jid)
    if not job or not job.get("result"):
        raise HTTPException(404)
    d = os.path.join(JOBS_DIR, jid, f"p{k}")
    p = os.path.join(d, f"{kind}.jpg")
    if not os.path.exists(p) and job.get("result"):
        try:
            _render_pair(jid, k)
        except Exception:  # noqa: BLE001
            pass
    if not os.path.exists(p):
        return Response(_placeholder(kind), media_type="image/jpeg")
    return FileResponse(p, media_type="image/jpeg")


@app.get("/api/metrics/{jid}/{k}")
def pair_metrics(jid: str, k: int):
    job = JOBS.get(jid)
    if not job or not job.get("result"):
        raise HTTPException(404)
    if k < 0 or k >= len(job["result"]["pairs"]):
        return {}
    info = _render_pair(jid, k)
    return info["overlap"]


# ------------------------------------------------------------------ 图库 API
@app.get("/api/library")
def lib_list():
    out = []
    for lib in LIBS.values():
        items = _lib_items(lib["id"], load=False)
        n = len(items) if lib["loaded"] else len(
            [f for f in os.listdir(lib["dir"])
             if os.path.splitext(f)[1].lower() in SUPPORTED_EXT])
        out.append({"id": lib["id"], "name": lib["name"], "created": lib["created"],
                    "count": n})
    return {"libs": out}


class LibCreate(BaseModel):
    name: str = ""


@app.post("/api/library")
def lib_create(req: LibCreate):
    name = (req.name or "").strip() or f"图库 {len(LIBS) + 1}"
    lid = "lib_" + uuid.uuid4().hex[:8]
    d = os.path.join(LIBROOT, lid)
    os.makedirs(d, exist_ok=True)
    LIBS[lid] = {"id": lid, "name": name, "created": time.strftime("%Y-%m-%d %H:%M"),
                 "dir": d, "items": {}, "loaded": True, "cap": MAX_SIDE_FINE}
    _save_lib_index()
    return {"id": lid, "name": name}


@app.delete("/api/library/{lid}")
def lib_delete(lid: str):
    lib = LIBS.pop(lid, None)
    if not lib:
        raise HTTPException(404)
    _remove_tree(lib["dir"])
    _save_lib_index()
    return {"ok": True}


@app.get("/api/library/{lid}/items")
def lib_items(lid: str):
    if lid not in LIBS:
        raise HTTPException(404)
    return {"items": [_item_meta(i) for i in _lib_items(lid).values()]}


@app.post("/api/library/{lid}/add")
def lib_add(lid: str, ids: list[str]):
    if lid not in LIBS:
        raise HTTPException(404)
    lib = LIBS[lid]
    names = _read_json(os.path.join(lib["dir"], "_names.json"), {})
    added = 0
    for iid in ids:
        it = ITEMS.get(iid) or _find_item(iid)
        if not it or not it.path or not os.path.exists(it.path):
            continue
        stem, ext = os.path.splitext(it.name)
        slug = "".join(c if (c.isalnum() or c in "._-") else "_" for c in stem)[:60] or "img"
        fn = f"{slug}{ext or '.png'}"
        n = 2
        while os.path.exists(os.path.join(lib["dir"], fn)):
            fn = f"{slug}_{n}{ext or '.png'}"
            n += 1
        try:
            shutil.copy2(it.path, os.path.join(lib["dir"], fn))
        except OSError:
            continue
        names[fn] = it.name
        added += 1
    _write_json(os.path.join(lib["dir"], "_names.json"), names)
    lib["loaded"] = False
    lib["items"] = {}
    _lib_items(lid)
    return {"added": added, "count": len(lib["items"])}


@app.delete("/api/library/{lid}/item/{iid}")
def lib_del_item(lid: str, iid: str):
    lib = LIBS.get(lid)
    if not lib:
        raise HTTPException(404)
    it = _lib_items(lid).pop(iid, None)
    if not it:
        raise HTTPException(404)
    if it.path:
        fn = os.path.basename(it.path)
        _remove(it.path)
        names = _read_json(os.path.join(lib["dir"], "_names.json"), {})
        names.pop(fn, None)
        _write_json(os.path.join(lib["dir"], "_names.json"), names)
    return {"ok": True}


# ------------------------------------------------------------------ 导出
def _report_ctx(jid: str, mask_debug: bool) -> RP.ReportCtx:
    job = JOBS[jid]

    if job.get("restored"):
        # 恢复态：图对与指标来自 JSON，图片产物按需读盘（重启前导出过就有）
        data = job["restored"]

        def getter_r(k: int, kind: str) -> str | None:
            p = os.path.join(JOBS_DIR, jid, f"p{k}", f"{kind}.jpg")
            return p if os.path.exists(p) else None

        mask_paths = {}
        if mask_debug:
            for it in data.get("items", []):
                p = os.path.join(DATA, "mask", f"{it['id']}_900.jpg")
                if os.path.exists(p):
                    mask_paths[it["name"]] = p
        return RP.ReportCtx(
            created=data.get("created", ""), items=data.get("items", []),
            pairs=data.get("pairs", []), negatives=data.get("negatives", []),
            groups=data.get("groups", []), elapsed=data.get("elapsed", 0),
            pair_count=data.get("pair_count", 0), options=data.get("options", {}),
            image_getter=getter_r, mask_paths=mask_paths,
            skipped=data.get("skipped", {}))

    res = job["result"]
    pairs = [_pair_json(job, k, r) for k, r in enumerate(res["pairs"])]

    def getter(k: int, kind: str) -> str | None:
        try:
            info = _render_pair(jid, k)
        except Exception:
            return None
        return info["paths"].get(f"{kind}.jpg")

    mask_paths = {}
    if mask_debug:
        md = os.path.join(JOBS_DIR, jid, "masks")
        os.makedirs(md, exist_ok=True)
        seen = set()
        for it in job["items"]:
            if it.id in seen:
                continue
            seen.add(it.id)
            if it.source != "batch":
                continue
            it_i = _find_item(it.id)
            if it_i is None:
                continue
            if it_i.mask is None and not it_i.mask_stats:
                from core.masking import build_mask
                it_i.mask, it_i.mask_stats = build_mask(it_i.gray)
            p = os.path.join(md, f"{it.id}.jpg")
            if not os.path.exists(p):
                _imwrite(p, mask_debug_overlay(it_i.bgr, it_i.mask, it_i.mask_stats, 900))
            mask_paths[it_i.name] = p

    return RP.ReportCtx(
        created=job["created"],
        items=[_item_meta(i) for i in job["items"]],
        pairs=pairs,
        negatives=_negatives(job),
        groups=res["groups"],
        elapsed=res["elapsed"],
        pair_count=res["pair_count"],
        options=job["options"],
        image_getter=getter,
        mask_paths=mask_paths,
        skipped=res.get("skipped", {}),
    )


@app.post("/api/export/{jid}")
def export(jid: str, fmt: str = "html", include_negatives: bool = True,
           mask_debug: bool = False, style: str = "consure",
           metrics: bool = True):
    job = JOBS.get(jid)
    if not job or job["status"] != "done":
        raise HTTPException(404, "结果未就绪")
    ctx = _report_ctx(jid, mask_debug)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(JOBS_DIR, jid)
    if fmt == "pdf":
        if style == "full":
            p = os.path.join(out_dir, f"imgdupguard_{stamp}.pdf")
            RP.build_pdf(ctx, p)
        else:
            # 对照版：横向 A4，每对图两页，版式与常见"图片间比对"报告一致
            p = os.path.join(out_dir, f"分析报告_{time.strftime('%Y-%m-%d_%H-%M-%S')}.pdf")
            RR.build_pdf(ctx, p, title=REPORT_TITLE, metrics=metrics)
    elif fmt == "csv":
        p = os.path.join(out_dir, f"imgdupguard_{stamp}.csv")
        RP.build_csv(ctx, p, include_negatives)
    elif fmt == "json":
        p = os.path.join(out_dir, f"imgdupguard_{stamp}.json")
        shutil.copy2(os.path.join(JOBS_DIR, f"{jid}.json"), p)
    else:
        p = os.path.join(out_dir, f"imgdupguard_{stamp}.html")
        with open(p, "w", encoding="utf-8") as f:
            f.write(RP.build_html(ctx))
    return {"path": p, "url": f"/api/download?p={p}", "size": os.path.getsize(p)}


@app.get("/api/download")
def download(p: str):
    if not os.path.exists(p):
        raise HTTPException(404)
    return FileResponse(p, filename=os.path.basename(p))


# ------------------------------------------------------------------ 静态
app.mount("/", StaticFiles(directory=os.path.join(RES_DIR, "web"), html=True), name="web")


def _already_running(port: int) -> bool:
    """端口上跑的是不是本工具（而不是别的程序）。"""
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/items", timeout=1.2) as r:
            return r.status == 200 and b"items" in r.read(200)
    except Exception:
        return False


def _port_free(port: int) -> bool:
    """端口是否可用来监听。

    注意不能给探测 socket 设 SO_REUSEADDR：Windows 下它会允许绑定到
    已被监听的端口，探测结果就永远是"空闲"，真正监听时才报 10048。
    """
    import socket
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.settimeout(0.35)
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            return False          # 已有程序在监听
    finally:
        probe.close()
    test = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        test.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        test.close()

def _serve() -> None:
    import webbrowser

    import uvicorn

    base = int(os.environ.get("IMGDUP_PORT", "8770"))
    if _already_running(base):
        url = f"http://127.0.0.1:{base}"
        print()
        print(f"ImgDupGuard 已经在运行：{url}", flush=True)
        print("直接打开这个地址即可；要重启请先关掉原来那个窗口。", flush=True)
        print()
        webbrowser.open(url)
        return

    port = next((p for p in range(base, base + 10) if _port_free(p)), None)
    if port is None:
        print(f"端口 {base}–{base + 9} 都被占用，请先关闭占用它们的程序。", flush=True)
        return

    url = f"http://127.0.0.1:{port}"
    if port != base:
        print(f"端口 {base} 被占用，已改用 {port}", flush=True)
    print()
    print(f"ImgDupGuard 已启动：{url}", flush=True)
    print("（按 Ctrl+C 停止）", flush=True)
    print()
    threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    try:
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")
    except OSError as e:
        print(f"启动失败：{e}", flush=True)
        print("如果是端口冲突，请关掉占用程序后重试。")


if __name__ == "__main__":
    _serve()
