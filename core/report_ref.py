"""对照版 PDF：横向 A4，封面 + 每对图两页（特征点匹配 / 重叠区域投影）。

版式照着"图片间比对"类检测报告做的，尺寸单位是 pt，坐标从页面左下角算起：

    封面          标题 / 副标题 / 结果数 / 分隔线 / 说明
    结果页(第 1)   标题 / 分析时间 / 图片1+路径 / 图片2+路径 / 分隔线 /
                   "特征点匹配分析" / 拼接图（绿线 + Preview lines 徽标）
    结果页(第 2)   "重叠区域检测结果" / 分隔线 / 标签 + 图（绿框）/ 分隔线 /
                   标签 + 图（红框）
"""
from __future__ import annotations

import os

from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas as pdfcanvas

from .report import _register_fonts

PAGE_W, PAGE_H = landscape(A4)          # 841.89 x 595.28
MX = 20 * mm                            # 左右页边距 56.69
CW = PAGE_W - 2 * MX                    # 内容宽度 728.51
GREY = 0.5


def _fit(c, text: str, font: str, size: float, max_w: float) -> str:
    """超宽就截断加省略号——长路径不能顶出页面。"""
    if c.stringWidth(text, font, size) <= max_w:
        return text
    ell = "…"
    cut = text
    while cut and c.stringWidth(cut + ell, font, size) > max_w:
        cut = cut[:-1]
    return cut + ell if cut else ""


def _rule(c, y: float, width: float = 1.0) -> None:
    c.setLineWidth(width)
    c.setStrokeGray(0)
    c.line(MX, y, MX + CW, y)


def _aspect(path: str | None) -> float:
    """返回 宽/高；文件缺失时返回 0。"""
    if not path or not os.path.exists(path):
        return 0.0
    try:
        iw, ih = ImageReader(path).getSize()
        return float(iw) / float(ih) if ih else 0.0
    except Exception:  # noqa: BLE001
        return 0.0


def _image(c, path: str | None, box_w: float, box_h: float,
           top: float, note: str = "") -> None:
    """按"限制在 box 内、等比、水平居中、顶部对齐 top"放图。"""
    if not path or not os.path.exists(path):
        c.setStrokeGray(0.85)
        c.setFillGray(0.97)
        h = min(box_h, 90)
        c.rect(MX, top - h, box_w, h, stroke=1, fill=1)
        c.setFillGray(0.55)
        c.setFont(_register_fonts()[0], 10)
        c.drawCentredString(MX + box_w / 2, top - h / 2 - 3,
                            note or "缺少渲染图，请重新分析后再导出")
        c.setFillGray(0)
        return

    ir = ImageReader(path)
    iw, ih = ir.getSize()
    s = min(box_w / float(iw), box_h / float(ih))
    w, h = iw * s, ih * s
    c.drawImage(ir, MX + (box_w - w) / 2, top - h, w, h,
                preserveAspectRatio=False, mask=None)


def _footer(c, font: str, created: str, page: int, total: int) -> None:
    c.setFont(font, 9)
    c.setFillGray(GREY)
    c.drawCentredString(PAGE_W / 2, 40, f"生成时间: {created}")
    c.drawRightString(MX + CW, 40, f"第 {page} 页，共 {total} 页")
    c.setFillGray(0)


def _cover(c, font_b: str, font: str, title: str, n: int, created: str) -> None:
    c.setFillGray(0)
    c.setFont(font, 30)
    c.drawCentredString(PAGE_W / 2, 415, title)
    c.setFont(font, 26)
    c.drawCentredString(PAGE_W / 2, 361, "图片间重叠检测结果")
    c.setFont(font, 20)
    c.drawCentredString(PAGE_W / 2, 313, f"共检测到 {n} 个重叠结果")
    w = CW * 0.62
    c.setLineWidth(1)
    c.line((PAGE_W - w) / 2, 286, (PAGE_W + w) / 2, 286)
    c.setFont(font, 12)
    c.drawCentredString(PAGE_W / 2, 246, "以下结果为待检测图片之间的重叠检测")
    _footer(c, font, created, 1, 1 + 2 * n)
    c.showPage()


def _pair_page(c, font_b: str, font: str, title: str, k: int, n: int,
               created: str, a_name: str, a_path: str,
               b_name: str, b_path: str, img: str | None,
               metrics: str = "", page: int = 0, total: int = 0) -> None:
    c.setFillGray(0)
    c.setFont(font, 22)
    c.drawCentredString(PAGE_W / 2, 537, f"{title} - 图片间比对 (结果 {k + 1}/{n})")

    c.setFont(font, 10)
    c.drawCentredString(PAGE_W / 2, 509, f"分析时间: {created}")

    c.setFont(font, 12)
    c.drawString(MX, 466, _fit(c, f"图片1: {a_name}", font, 12, CW))
    c.setFont(font, 8)
    c.drawString(MX, 453, _fit(c, f"路径: {a_path or '—'}", font, 8, CW))
    c.setFont(font, 12)
    c.drawString(MX, 433, _fit(c, f"图片2: {b_name}", font, 12, CW))
    c.setFont(font, 8)
    c.drawString(MX, 419, _fit(c, f"路径: {b_path or '—'}", font, 8, CW))

    _rule(c, 402)

    c.setFont(font, 14)
    c.drawCentredString(PAGE_W / 2, 372, "特征点匹配分析 (Feature Matching)")

    if metrics:
        c.setFont(font, 9)
        c.setFillGray(GREY)
        c.drawCentredString(PAGE_W / 2, 352, metrics)
        c.setFillGray(0)

    # 拼图按宽度铺满时高度不超过 224 就顶格放（和原报告一致）；
    # 两张图本身是竖图时拼接图更方，改用更大的高度、往上让位，别缩成一小块。
    iw_ih = _aspect(img)
    if iw_ih and CW / iw_ih > 224:
        _image(c, img, CW, 270, 330, "缺少拼接图，请重新分析后再导出")
    else:
        _image(c, img, CW, 224, 284, "缺少拼接图，请重新分析后再导出")
    _footer(c, font, created, page, total)
    c.showPage()


def _overlap_page(c, font, title_a: str, title_b: str, img_ab: str | None,
                  img_ba: str | None, created: str, page: int, total: int) -> None:
    c.setFillGray(0)
    c.setFont(font, 18)
    c.drawCentredString(PAGE_W / 2, 537, "重叠区域检测结果")
    _rule(c, 524)

    c.setFont(font, 12)
    c.drawString(MX, 497, _fit(c, f"{title_a} 在 {title_b} 上的投影", font, 12, CW))
    _image(c, img_ab, CW, 168, 484, "缺少投影图，请重新分析后再导出")

    _rule(c, 312)

    c.setFont(font, 12)
    c.drawString(MX, 296, _fit(c, f"{title_b} 在 {title_a} 上的投影", font, 12, CW))
    _image(c, img_ba, CW, 168, 279, "缺少投影图，请重新分析后再导出")

    _footer(c, font, created, page, total)
    c.showPage()


def build_pdf(ctx, out_path: str, title: str = "科研图片检测报告",
              metrics: bool = True) -> None:
    font, font_b = _register_fonts()
    pairs = ctx.pairs or []
    n = len(pairs)
    total = 1 + 2 * n
    created = ctx.created or ""

    paths = {}
    for it in (ctx.items or []):
        if isinstance(it, dict):
            paths[it.get("id")] = it.get("path") or ""

    c = pdfcanvas.Canvas(out_path, pagesize=(PAGE_W, PAGE_H))
    c.setTitle(title)
    c.setAuthor("ImgDupGuard")
    c.setSubject("图片间重叠检测")

    _cover(c, font_b, font, title, n, created)

    for k, p in enumerate(pairs):
        img = None
        try:
            img = ctx.image_getter(k, "stitch")
        except Exception:  # noqa: BLE001
            img = None
        line = ""
        if metrics:
            line = (f"相似度 {p.get('sim', 0):.1f}% · 内点 {p.get('inliers', 0)}"
                    f" · 重叠 {p.get('overlap', 0) * 100:.0f}%")
            if p.get("flip") and p["flip"] != "none":
                line += " · 含翻转"
        _pair_page(c, font_b, font, title, k, n, created,
                   p.get("a", ""), paths.get(p.get("a_id"), ""),
                   p.get("b", ""), paths.get(p.get("b_id"), ""),
                   img, line, page=2 + 2 * k, total=total)

        ab = ba = None
        try:
            ab = ctx.image_getter(k, "proj_ab")
            ba = ctx.image_getter(k, "proj_ba")
        except Exception:  # noqa: BLE001
            pass
        _overlap_page(c, font, p.get("a", ""), p.get("b", ""), ab, ba,
                      created, page=3 + 2 * k, total=total)

    c.save()
