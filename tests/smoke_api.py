"""端到端 API 冒烟测试：上传 → 分析 → 取消 → 掩膜 → 图库 → 三种导出。

用法：先启动服务，再执行
    .venv/Scripts/python.exe tests/smoke_api.py
"""
from __future__ import annotations

import io
import json
import mimetypes
import os
import sys
import time
import urllib.error
import urllib.request
import uuid

BASE = os.environ.get("IMGDUP_BASE", "http://127.0.0.1:8770")
FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
FILES = ["figA_control.png", "dupA_crop_scale.png", "dupA_hflip_rot3.png",
         "dupA_tampered.png", "dupB_rot90_bright.jpg", "figB_treatment.png",
         "figC_unrelated.png", "dupC_pasted_panel.png"]

FAILS: list[str] = []


def check(cond: bool, msg: str):
    print(("   ✅ " if cond else "   ❌ ") + msg)
    if not cond:
        FAILS.append(msg)


def _req(path, data=None, method=None, headers=None, timeout=180):
    req = urllib.request.Request(BASE + path, data=data, method=method,
                                 headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def get(path, raw=False):
    body = _req(path)
    return body if raw else json.loads(body)


def post_json(path, payload):
    return json.loads(_req(path, json.dumps(payload).encode(),
                           headers={"Content-Type": "application/json"}))


def upload(files):
    boundary = uuid.uuid4().hex
    body = io.BytesIO()
    for name in files:
        p = os.path.join(FIX, name)
        ctype = mimetypes.guess_type(p)[0] or "application/octet-stream"
        body.write(f"--{boundary}\r\n".encode())
        body.write(f'Content-Disposition: form-data; name="files"; filename="{name}"\r\n'.encode())
        body.write(f"Content-Type: {ctype}\r\n\r\n".encode())
        body.write(open(p, "rb").read())
        body.write(b"\r\n")
    body.write(f"--{boundary}\r\n".encode())
    body.write(b'Content-Disposition: form-data; name="fast"\r\n\r\ntrue\r\n')
    body.write(f"--{boundary}--\r\n".encode())
    return json.loads(_req("/api/upload", body.getvalue(),
                           headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                           timeout=300))


def wait_job(job, timeout=300):
    t0 = time.time()
    while True:
        st = get("/api/job/" + job)
        if st["status"] in ("done", "error", "cancelled"):
            return st
        if time.time() - t0 > timeout:
            return {"status": "timeout", "message": "超时"}
        time.sleep(0.8)


def main():
    print("1) 清空 + 上传")
    post_json("/api/clear", {})
    up = upload(FILES)
    for it in up["items"]:
        print(f"   {it['name']:26s} {it['w']}x{it['h']}  掩膜 {it.get('mask_ratio', 0) * 100:.1f}%")
    ids = [i["id"] for i in up["items"]]
    check(len(ids) == len(FILES), f"上传 {len(ids)}/{len(FILES)} 张")

    print("2) 掩膜调试图")
    mask = get(f"/api/mask/{ids[0]}", raw=True)
    check(mask[:2] == b"\xff\xd8", f"掩膜图返回 JPEG（{len(mask) // 1024} KB）")

    print("3) 分析（含小图回退）")
    job = post_json("/api/analyze", {"ids": ids, "threshold": 70, "flip": True,
                                     "mask": True, "fast": True, "recovery": True})["job"]
    st = wait_job(job)
    check(st["status"] == "done", f"任务状态 {st['status']} · {st['message']}")
    if st["status"] != "done":
        return 1

    res = get("/api/result/" + job)
    print(f"   重复 {len(res['pairs'])} 对 · 负样本 {len(res['negatives'])} 对 · {res['elapsed']}s")
    for p in res["pairs"][:5]:
        print(f"   {p['sim']:5.1f}% {p['flip']:4s} inl={p['inliers']:5d} "
              f"ov={p['overlap'] * 100:5.1f}%  {p['a']} ↔ {p['b']}"
              + ("  [去掩膜恢复]" if p.get("recovered") else ""))
    check(len(res["pairs"]) > 0, "至少命中一对")
    check(all("recovered" in p for p in res["pairs"]), "结果包含 recovered 标记")
    check(len(res["negatives"]) > 0, "无重叠清单非空")

    print("4) 图库（多库）")
    for old in get("/api/library")["libs"]:
        _req(f"/api/library/{old['id']}", method="DELETE")
    lib1 = post_json("/api/library", {"name": "对照库"})
    lib2 = post_json("/api/library", {"name": "历史库"})
    add1 = post_json(f"/api/library/{lib1['id']}/add", ids[:2])
    add2 = post_json(f"/api/library/{lib2['id']}/add", ids[2:4])
    check(add1["added"] == 2 and add2["added"] == 2, "两个库各加入 2 张")
    libs = get("/api/library")["libs"]
    check(len(libs) == 2 and {l["id"] for l in libs} == {lib1["id"], lib2["id"]},
          f"库列表 {[l['name'] + ':' + str(l['count']) for l in libs]}")
    items1 = get(f"/api/library/{lib1['id']}/items")["items"]
    check(len(items1) == 2, "库内条目可读")
    _req(f"/api/library/{lib1['id']}/item/{items1[0]['id']}", method="DELETE")
    check(len(get(f"/api/library/{lib1['id']}/items")["items"]) == 1, "库内删除生效")

    print("5) 与图库比对")
    job2 = post_json("/api/analyze", {"ids": ids[:2], "threshold": 60, "flip": False,
                                      "mask": True, "fast": True,
                                      "library_ids": [lib1["id"], lib2["id"]]})["job"]
    st2 = wait_job(job2)
    check(st2["status"] == "done", f"库比对任务 {st2['status']}")
    if st2["status"] == "done":
        r2 = get("/api/result/" + job2)
        libpairs = [p for p in r2["pairs"] if p["scope"] == "library"]
        print(f"   库比对命中 {len(libpairs)} 对，库内图片 {r2.get('lib_n')} 张")
        check(r2.get("lib_n", 0) > 0, "结果标注了库图片数")

    print("6) 取消分析")
    job3 = post_json("/api/analyze", {"ids": ids, "threshold": 70, "flip": True,
                                      "mask": True, "fast": False})["job"]
    time.sleep(1.0)
    post_json(f"/api/job/{job3}/cancel", {})
    st3 = wait_job(job3, timeout=120)
    check(st3["status"] in ("cancelled", "done"), f"取消后状态 = {st3['status']}")

    print("7) 导出 PDF（对照版 / 详细版）/ HTML / CSV")
    out = {}
    for fmt in ("pdf", "html", "csv"):
        d = post_json(f"/api/export/{job}?fmt={fmt}&include_negatives=true&mask_debug=true", {})
        out[fmt] = d
        print(f"   {fmt:8s} {d['size'] // 1024:6d} KB  {os.path.basename(d['path'])}")
        check(d["size"] > 1000, f"{fmt} 体积合理")

    out["full"] = post_json(
        f"/api/export/{job}?fmt=pdf&style=full&include_negatives=true&mask_debug=true", {})
    print(f"   详细版   {out['full']['size'] // 1024:6d} KB  "
          f"{os.path.basename(out['full']['path'])}")

    try:
        from pypdf import PdfReader

        ref = PdfReader(out["pdf"]["path"])
        n_pairs = res["pairs"]
        ref_text = "".join((p.extract_text() or "") for p in ref.pages[:3])
        print(f"   对照版页数 {len(ref.pages)}（应为 1+2×{len(n_pairs)}）")
        check(len(ref.pages) == 1 + 2 * len(n_pairs), "对照版每对图两页")
        check("图片间比对 (结果 1/" in ref_text, "对照版含结果页标题")
        check("重叠区域检测结果" in "".join((p.extract_text() or "") for p in ref.pages),
              "对照版含重叠区域页")
        check(os.path.basename(out["pdf"]["path"]).startswith("分析报告_"),
              "对照版文件名与原报告一致")

        full = PdfReader(out["full"]["path"])
        full_text = "".join((p.extract_text() or "") for p in full.pages)
        check(len(full.pages) >= 3 and "科研图片查重报告" in full_text,
              "详细版中文可提取（字体嵌入正常）")
        check("附录" in full_text, "详细版含无重叠附录")
    except Exception as e:  # noqa: BLE001
        check(False, f"PDF 解析失败: {e}")

    print("\n" + ("全部通过 ✅" if not FAILS else f"{len(FAILS)} 项失败 ❌"))
    for f in FAILS:
        print("   -", f)
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
