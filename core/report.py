"""报告导出：HTML / PDF / CSV。

PDF 结构对齐 ReFig 的 `pdf_export`：封面 → 汇总表 → 每组一份详情（连线图 + 重叠区 + 差异图）
→ 无重叠附录。中文字体优先用系统雅黑，缺失时退回 ReportLab 内置的 STSong-Light。
"""
from __future__ import annotations

import base64
import csv
import os
from dataclasses import dataclass, field
from typing import Callable

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

FONT = "ImgDupCN"
FONT_BOLD = "ImgDupCN-Bold"
_INK = colors.HexColor("#1b2230")
_MUTED = colors.HexColor("#697386")
_LINE = colors.HexColor("#dfe4ee")
_ACCENT = colors.HexColor("#2563eb")
_DANGER = colors.HexColor("#c0392b")
_WARN = colors.HexColor("#b26a00")


def _register_fonts() -> tuple[str, str]:
    if FONT in pdfmetrics.getRegisteredFontNames():
        return FONT, FONT_BOLD
    candidates = [
        ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc"),
        ("C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/simhei.ttf"),
        ("C:/Windows/Fonts/simsun.ttc", "C:/Windows/Fonts/simsun.ttc"),
    ]
    for regular, bold in candidates:
        try:
            if not os.path.exists(regular):
                continue
            pdfmetrics.registerFont(TTFont(FONT, regular, subfontIndex=0))
            pdfmetrics.registerFont(TTFont(FONT_BOLD, bold if os.path.exists(bold) else regular,
                                           subfontIndex=0))
            return FONT, FONT_BOLD
        except Exception:
            continue
    # 兜底：ReportLab 自带的中日韩 CID 字体，无需字体文件
    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    return "STSong-Light", "STSong-Light"


def flip_cn(v: str) -> str:
    return {"none": "无", "h": "水平翻转", "v": "垂直翻转", "hv": "双向翻转"}.get(v, v)


@dataclass
class ReportCtx:
    created: str
    items: list                       # [{id,name,w,h}]
    pairs: list                       # 判为重复的 pair dict
    negatives: list                   # 未判为重复的 pair dict
    groups: list                      # [[item_idx,...]]
    elapsed: float
    pair_count: int
    options: dict
    image_getter: Callable[[int, str], str | None]
    mask_paths: dict = field(default_factory=dict)   # item_id -> 掩膜调试图路径
    notes: list = field(default_factory=list)
    skipped: dict = field(default_factory=dict)      # 被预筛跳过的图对统计


def _b64(path: str) -> str:
    with open(path, "rb") as f:
        return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()


# ------------------------------------------------------------------ HTML
def build_html(ctx: ReportCtx) -> str:
    rows = []
    for k, d in enumerate(ctx.pairs):
        rows.append(
            f"<tr><td>{k + 1}</td><td class='sim'>{d['sim']:.1f}</td><td>{d['inliers']}</td>"
            f"<td>{d['overlap'] * 100:.0f}%</td><td>{flip_cn(d['flip'])}</td>"
            f"<td>{d['rot']}°</td><td>{_esc(d['a'])}</td><td>{_esc(d['b'])}</td></tr>")

    cards = []
    for k, d in enumerate(ctx.pairs):
        imgs = ""
        match = ctx.image_getter(k, "match")
        if match:
            imgs += f"<img src='{_b64(match)}' alt='match'>"
        dst = ctx.image_getter(k, "dst")
        src = ctx.image_getter(k, "src")
        diff = ctx.image_getter(k, "diff")
        if dst and src:
            parts = [f"<figure><img src='{_b64(dst)}'><figcaption>图B 重叠区</figcaption></figure>",
                     f"<figure><img src='{_b64(src)}'><figcaption>图A 变换后</figcaption></figure>"]
            if diff:
                parts.append(f"<figure><img src='{_b64(diff)}'><figcaption>差异热图（亮色=改动处）</figcaption></figure>")
            imgs += "<div class='grid'>" + "".join(parts) + "</div>"
        cards.append(f"""
        <section class='card'>
          <h3>第 {k + 1} 对　相似度 {d['sim']:.1f}%　·　{flip_cn(d['flip'])}　·　旋转 {d['rot']}°　·　缩放 {d['scale']}×</h3>
          <p class='meta'>{_esc(d['a'])} ↔ {_esc(d['b'])}　|　内点 {d['inliers']}　有效内点 {d['unique']}　重叠 {d['overlap'] * 100:.0f}%</p>
          {imgs}
        </section>""")

    neg_rows = "".join(
        f"<tr><td>{n['a']}</td><td>{n['b']}</td><td>{n['sim']:.1f}</td><td>{n['inliers']}</td></tr>"
        for n in ctx.negatives)

    mask_html = ""
    if ctx.mask_paths:
        figs = "".join(
            f"<figure><img src='{_b64(p)}'><figcaption>{_esc(n)}</figcaption></figure>"
            for n, p in ctx.mask_paths.items())
        mask_html = f"<section class='card'><h3>掩膜调试图</h3><p class='meta'>红色为被排除的区域（比例尺 / 坐标轴 / 平坦区）</p><div class='grid'>{figs}</div></section>"

    neg_html = ""
    if ctx.negatives:
        neg_html = f"""
        <section class='card'>
          <h3>附录：未判为重复的图对（{len(ctx.negatives)} 对）</h3>
          <p class='meta'>列出全部比对结果，便于自查留痕；分数越高越接近阈值，建议重点复核。
             {f"另有 {ctx.skipped.get('weak_gate', 0)} 对 ORB 预筛命中很低，已用轻量模式比对。" if ctx.skipped.get('weak_gate') else ""}</p>
          <table><thead><tr><th>图 A</th><th>图 B</th><th>相似度</th><th>内点</th></tr></thead>
          <tbody>{neg_rows}</tbody></table>
        </section>"""

    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>图片查重报告 · {ctx.created}</title>
<style>
 body{{font-family:"Microsoft YaHei",system-ui,sans-serif;margin:0;background:#f5f6f8;color:#1d2330}}
 header{{background:#16233a;color:#fff;padding:28px 40px}}
 header h1{{margin:0 0 6px;font-size:22px}}
 header p{{margin:0;opacity:.75;font-size:13px}}
 main{{padding:24px 40px 60px;max-width:1180px;margin:0 auto}}
 table{{width:100%;border-collapse:collapse;background:#fff;font-size:13px;box-shadow:0 1px 3px #0001}}
 th,td{{padding:9px 10px;border-bottom:1px solid #e8eaf0;text-align:left}}
 th{{background:#eef1f6;font-weight:600}}
 .sim{{font-weight:700;color:#c0392b}}
 .card{{background:#fff;margin:22px 0;padding:18px 20px;border-radius:10px;box-shadow:0 1px 4px #0001}}
 .card h3{{margin:0 0 4px;font-size:15px}}
 .meta{{color:#5b6475;font-size:12.5px;margin:0 0 12px}}
 .card img{{max-width:100%;border-radius:6px;display:block}}
 .grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:12px}}
 figure{{margin:0}} figcaption{{font-size:12px;color:#5b6475;margin-top:4px}}
 .note{{font-size:12px;color:#7a8296}}
</style></head><body>
<header>
  <h1>科研图片查重报告</h1>
  <p>生成时间 {ctx.created}　·　图片 {len(ctx.items)} 张　·　重复 {len(ctx.pairs)} 对　·　比对 {ctx.pair_count} 对
     ·　耗时 {ctx.elapsed}s　·　本地离线分析</p>
</header>
<main>
  <table><thead><tr><th>#</th><th>相似度%</th><th>内点</th><th>重叠</th><th>变换</th><th>旋转</th><th>图 A</th><th>图 B</th></tr></thead>
  <tbody>{''.join(rows)}</tbody></table>
  {''.join(cards)}
  {mask_html}
  {neg_html}
  <p class="note">说明：阳性结果不等于学术不端，请结合实验记录人工复核（如不同通道荧光图与 merge 图、
  同一视野不同放大倍数、图例文字复用等均为正常重复）。</p>
</main></body></html>"""


def _esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ------------------------------------------------------------------ CSV
def build_csv(ctx: ReportCtx, out_path: str, include_negatives: bool = True) -> None:
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["判定", "相似度%", "内点", "有效内点", "重叠占比", "变换",
                    "旋转角", "缩放", "图A", "图B", "说明"])
        for d in ctx.pairs:
            w.writerow(["重复", d["sim"], d["inliers"], d["unique"], d["overlap"],
                        flip_cn(d["flip"]), d["rot"], d["scale"],
                        d["a"], d["b"], d["note"]])
        if include_negatives:
            for d in ctx.negatives:
                w.writerow(["未重复", d["sim"], d["inliers"], d["unique"], d["overlap"],
                            flip_cn(d["flip"]), d["rot"], d["scale"],
                            d["a"], d["b"], d["note"]])


# ------------------------------------------------------------------ PDF
class _NumberedDoc(SimpleDocTemplate):
    """带"第 X 页"页脚的单栏文档。"""

    def __init__(self, path: str, footer_left: str, **kw):
        super().__init__(path, **kw)
        self.footer_left = footer_left
        self.onFirstPage = self._decorate
        self.onLaterPages = self._decorate

    def _decorate(self, canvas, doc):
        canvas.saveState()
        w, h = A4
        canvas.setStrokeColor(_LINE)
        canvas.setLineWidth(0.5)
        canvas.line(18 * mm, 14 * mm, w - 18 * mm, 14 * mm)
        canvas.setFont(FONT, 8)
        canvas.setFillColor(_MUTED)
        canvas.drawString(18 * mm, 9.5 * mm, self.footer_left)
        canvas.drawRightString(w - 18 * mm, 9.5 * mm, f"第 {canvas.getPageNumber()} 页")
        canvas.restoreState()


def _img_flowable(path: str | None, max_w: float, max_h: float) -> Image | None:
    if not path or not os.path.exists(path):
        return None
    try:
        iw, ih = ImageReader(path).getSize()
    except Exception:
        return None
    s = min(max_w / iw, max_h / ih)
    return Image(path, width=iw * s, height=ih * s)


def build_pdf(ctx: ReportCtx, out_path: str) -> None:
    font, bold = _register_fonts()
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=styles["Title"], fontName=bold, fontSize=22,
                        leading=30, textColor=_INK, spaceAfter=6)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontName=bold, fontSize=13,
                        leading=18, textColor=_INK, spaceBefore=10, spaceAfter=6)
    body = ParagraphStyle("body", parent=styles["BodyText"], fontName=font, fontSize=9.5,
                          leading=15, textColor=colors.HexColor("#33415c"))
    small = ParagraphStyle("small", parent=body, fontSize=8, textColor=_MUTED, leading=12)
    center = ParagraphStyle("center", parent=body, alignment=TA_CENTER)

    doc = _NumberedDoc(
        out_path,
        footer_left=f"ImgDupGuard · {ctx.created} · 本地离线分析",
        pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
        topMargin=18 * mm, bottomMargin=18 * mm,
        title="科研图片查重报告",
    )
    story: list = []

    # ---------------- 封面
    story.append(Spacer(1, 42 * mm))
    story.append(Paragraph("科研图片查重报告", h1))
    story.append(Paragraph("Image Duplication Check Report", ParagraphStyle(
        "sub", parent=body, fontSize=11, textColor=_MUTED, alignment=TA_CENTER)))
    story.append(Spacer(1, 2 * mm))
    story.append(Spacer(1, 8 * mm))

    stat = [
        ["生成时间", ctx.created],
        ["图片数量", f"{len(ctx.items)} 张"],
        ["比对图对", f"{ctx.pair_count} 对"],
        ["判定重复", f"{len(ctx.pairs)} 对"],
        ["重复分组", f"{len(ctx.groups)} 组"],
        ["分析耗时", f"{ctx.elapsed} 秒"],
        ["相似度阈值", f"{ctx.options.get('threshold', 70)}%"],
        ["翻转检测", "开启" if ctx.options.get("flip") else "关闭"],
    ]
    t = Table(stat, colWidths=[36 * mm, 90 * mm])
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (0, -1), bold),
        ("FONTNAME", (1, 0), (1, -1), font),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("TEXTCOLOR", (0, 0), (0, -1), _MUTED),
        ("TEXTCOLOR", (1, 0), (1, -1), _INK),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LINEBELOW", (0, 0), (-1, -2), 0.4, _LINE),
    ]))
    story.append(t)
    story.append(Spacer(1, 12 * mm))
    story.append(Paragraph(
        "本报告由 ImgDupGuard 在本机离线生成，图片未上传任何服务器。"
        "阳性结果不等于学术不端：不同通道荧光图与其 merge 图、同一视野不同放大倍数、"
        "图例文字与比例尺复用，均可能被判为重复，请结合实验记录人工复核。", small))
    story.append(PageBreak())

    # ---------------- 汇总
    story.append(Paragraph("一、汇总", h2))
    head = ["#", "相似度%", "内点", "重叠", "变换", "旋转", "图 A", "图 B"]
    data = [head]
    for k, d in enumerate(ctx.pairs):
        data.append([str(k + 1), f"{d['sim']:.1f}", str(d["inliers"]),
                     f"{d['overlap'] * 100:.0f}%", flip_cn(d["flip"]),
                     f"{d['rot']}°", d["a"], d["b"]])
    if len(data) == 1:
        data.append(["—", "—", "—", "—", "—", "—", "未发现重复", "—"])
    tbl = Table(data, colWidths=[10 * mm, 18 * mm, 14 * mm, 14 * mm, 20 * mm, 14 * mm, 55 * mm, 55 * mm],
                repeatRows=1)
    tbl.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), bold),
        ("FONTNAME", (0, 1), (-1, -1), font),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef1f6")),
        ("TEXTCOLOR", (0, 0), (-1, 0), _INK),
        ("TEXTCOLOR", (1, 1), (1, -1), _DANGER),
        ("GRID", (0, 0), (-1, -1), 0.3, _LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(tbl)
    if ctx.groups:
        story.append(Spacer(1, 5 * mm))
        gtext = "；".join(
            "、".join(ctx.items[i]["name"] for i in g if i < len(ctx.items))
            for g in ctx.groups)
        story.append(Paragraph(f"重复分组（同组内互相关联）：{gtext}", small))

    # ---------------- 详情
    if ctx.pairs:
        story.append(PageBreak())
        story.append(Paragraph("二、逐对详情", h2))
    for k, d in enumerate(ctx.pairs):
        if k > 0:
            story.append(PageBreak())
        story.append(Paragraph(
            f"第 {k + 1} 对　相似度 {d['sim']:.1f}%", ParagraphStyle(
                "ph", parent=h2, fontSize=12, spaceBefore=0)))
        story.append(Paragraph(
            f"{_esc(d['a'])} ↔ {_esc(d['b'])}　|　{flip_cn(d['flip'])}　旋转 {d['rot']}°　"
            f"缩放 {d['scale']}×　内点 {d['inliers']}（有效 {d['unique']}）　重叠 {d['overlap'] * 100:.0f}%",
            small))
        story.append(Spacer(1, 3 * mm))

        m = _img_flowable(ctx.image_getter(k, "match"), doc.width, 80 * mm)
        if m:
            story.append(KeepTogether([Paragraph("特征点匹配连线", small), m]))

        imgs, labels = [], []
        for kind, label in (("dst", "图 B 重叠区"), ("src", "图 A 变换后"), ("diff", "差异热图")):
            im = _img_flowable(ctx.image_getter(k, kind), doc.width / 3 - 5 * mm, 62 * mm)
            if im is not None:
                imgs.append(im)
                labels.append(Paragraph(label, small))
        if imgs:
            while len(imgs) < 3:
                imgs.append(Spacer(1, 1))
                labels.append(Paragraph("", small))
            grid = Table([imgs, labels], colWidths=[doc.width / 3] * 3)
            grid.setStyle(TableStyle([
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 2),
                ("RIGHTPADDING", (0, 0), (-1, -1), 2),
            ]))
            story.append(Spacer(1, 4 * mm))
            story.append(grid)

        if d.get("note"):
            story.append(Paragraph(f"说明：{_esc(d['note'])}", small))

    # ---------------- 掩膜
    if ctx.mask_paths:
        story.append(PageBreak())
        story.append(Paragraph("三、掩膜调试图", h2))
        story.append(Paragraph("红色区域在特征提取时被排除（比例尺、坐标轴、平坦背景）。"
                               "若某张图的关键内容被误掩，可关闭「比例尺/坐标轴抑制」后复检。", small))
        cells = []
        for name, p in ctx.mask_paths.items():
            im = _img_flowable(p, doc.width / 2 - 6 * mm, 55 * mm)
            if im is not None:
                cells.append((name, im))
        for i in range(0, len(cells), 2):
            chunk = cells[i:i + 2]
            imgs = [c[1] for c in chunk]
            caps = [Paragraph(_esc(c[0]), small) for c in chunk]
            while len(imgs) < 2:
                imgs.append(Spacer(1, 1))
                caps.append(Paragraph("", small))
            row = Table([imgs, caps], colWidths=[doc.width / 2] * 2)
            row.setStyle(TableStyle([
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 2),
                ("RIGHTPADDING", (0, 0), (-1, -1), 2),
            ]))
            story.append(row)
            story.append(Spacer(1, 4 * mm))

    # ---------------- 附录
    if ctx.negatives:
        story.append(PageBreak())
        story.append(Paragraph("附录：未判为重复的图对", h2))
        gated = int(ctx.skipped.get("weak_gate", 0))
        extra = f"另有 {gated} 对 ORB 预筛命中很低，已用轻量模式比对（只试单一方向）。" if gated else ""
        story.append(Paragraph(f"共 {len(ctx.negatives)} 对，分数由高到低排列。"
                               "靠前的几对最接近阈值，建议优先人工扫一眼。" + extra, small))
        story.append(Spacer(1, 3 * mm))
        nd = [["图 A", "图 B", "相似度", "内点"]]
        for n in ctx.negatives:
            nd.append([n["a"], n["b"], f"{n['sim']:.1f}", str(n["inliers"])])
        nt = Table(nd, colWidths=[70 * mm, 70 * mm, 22 * mm, 18 * mm], repeatRows=1)
        nt.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (-1, 0), bold),
            ("FONTNAME", (0, 1), (-1, -1), font),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef1f6")),
            ("GRID", (0, 0), (-1, -1), 0.3, _LINE),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        story.append(nt)

    doc.build(story)
