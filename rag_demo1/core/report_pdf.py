"""
Markdown → PDF 导出
------------------------------------------------------------------
零基础说明：
  大模型的回答是 Markdown（带 # 标题、- 列表、**加粗**）。要把这些变成 PDF，
  需要自己做"排版"：把每种 Markdown 语法翻译成 reportlab 的"段落/表格/代码块"。
  中文最容易出问题的是字体——reportlab 默认字体不含汉字，直接输出会变成黑框。
  这里用 reportlab 内置的 CID 字体 STSong-Light（宋体），它不依赖你电脑装了
  什么字体，拷到别的 Windows 电脑上也不会乱码。

  另外中文没有空格，reportlab 默认按空格换行会导致整段文字冲出页面，
  所以所有样式都要设置 wordWrap="CJK"，让它按字换行。
"""
import re
from datetime import datetime
from io import BytesIO
from pathlib import Path

import config
from core.utils import latex_to_plain
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import (
    HRFlowable,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# ---------- 一、注册中文字体（整个程序只注册一次） ----------
_FONT = config.PDF_FONT_NAME
pdfmetrics.registerFont(UnicodeCIDFont(_FONT))
pdfmetrics.registerFontFamily(_FONT, normal=_FONT, bold=_FONT, italic=_FONT, boldItalic=_FONT)

# ---------- 二、样式表 ----------
_STYLE_TITLE = ParagraphStyle(
    "TitleCN", fontName=_FONT, fontSize=20, leading=30, alignment=TA_CENTER,
    textColor=colors.HexColor("#111111"), spaceAfter=6, wordWrap="CJK",
)
_STYLE_META = ParagraphStyle(
    "MetaCN", fontName=_FONT, fontSize=9, leading=14, alignment=TA_CENTER,
    textColor=colors.HexColor("#6B7280"), spaceAfter=18, wordWrap="CJK",
)
_STYLE_H1 = ParagraphStyle(
    "H1CN", fontName=_FONT, fontSize=15, leading=24, textColor=colors.HexColor("#111111"),
    spaceBefore=14, spaceAfter=8, wordWrap="CJK",
)
_STYLE_H2 = ParagraphStyle(
    "H2CN", fontName=_FONT, fontSize=13, leading=21, textColor=colors.HexColor("#1F2937"),
    spaceBefore=10, spaceAfter=6, wordWrap="CJK",
)
_STYLE_H3 = ParagraphStyle(
    "H3CN", fontName=_FONT, fontSize=11.5, leading=19, textColor=colors.HexColor("#374151"),
    spaceBefore=8, spaceAfter=4, wordWrap="CJK",
)
_STYLE_BODY = ParagraphStyle(
    "BodyCN", fontName=_FONT, fontSize=10.5, leading=18, textColor=colors.HexColor("#1F2937"),
    spaceAfter=6, wordWrap="CJK", firstLineIndent=0,
)
_STYLE_BULLET = ParagraphStyle(
    "BulletCN", parent=_STYLE_BODY, leftIndent=14, bulletIndent=2, spaceAfter=3,
)
_STYLE_QUOTE = ParagraphStyle(
    "QuoteCN", parent=_STYLE_BODY, leftIndent=12, textColor=colors.HexColor("#4B5563"),
    backColor=colors.HexColor("#F3F4F6"), borderPadding=6, spaceBefore=4, spaceAfter=8,
)
_STYLE_CODE = ParagraphStyle(
    "CodeCN", fontName=_FONT, fontSize=9, leading=14, textColor=colors.HexColor("#111827"),
    backColor=colors.HexColor("#F9FAFB"), borderPadding=6, leftIndent=8, spaceAfter=8,
)
_STYLE_CELL = ParagraphStyle(
    "CellCN", fontName=_FONT, fontSize=9, leading=13, textColor=colors.HexColor("#1F2937"),
    wordWrap="CJK",
)
_STYLE_CELL_HEAD = ParagraphStyle(
    "CellHeadCN", parent=_STYLE_CELL, textColor=colors.HexColor("#111111"),
)


# ---------- 三、行内语法处理 ----------
def _inline(text: str) -> str:
    r"""
    处理 **加粗**、*斜体*、`行内代码`，并转义 XML 特殊字符。
    注意顺序：先转义 & < >，否则后面的标签会被当成正文。
    举例：  "**结论**：`qwen-max` 可用"
          → "<b>结论</b>：<font color='#B45309'>qwen-max</font> 可用"

    PDF 引擎（reportlab）不认识 LaTeX，所以先"翻译"成人能读的字符，
    例如 \frac{D}{2} 变成 (D)/(2)、\delta 变成 δ，否则 PDF 里会看到一堆反斜杠。
    """
    text = latex_to_plain(text)
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<i>\1</i>", text)
    text = re.sub(r"`([^`]+?)`", r'<font color="#B45309">\1</font>', text)
    return text


def _make_table(rows: list[list[str]]) -> Table:
    """把 Markdown 表格的二维单元格变成 reportlab 表格。"""
    data = []
    for r_index, row in enumerate(rows):
        style = _STYLE_CELL_HEAD if r_index == 0 else _STYLE_CELL
        data.append([Paragraph(_inline(cell), style) for cell in row])

    col_count = max(len(r) for r in rows)
    available = A4[0] - 40 * mm
    # 按每列最长内容的字数分配宽度，避免某一列被挤成一条缝
    weights = []
    for c in range(col_count):
        longest = max((len(r[c]) for r in rows if c < len(r)), default=1)
        weights.append(max(longest, 4))
    total_weight = sum(weights)
    col_widths = [available * w / total_weight for w in weights]

    table = Table(data, colWidths=col_widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D1D5DB")),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F3F4F6")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


# ---------- 四、Markdown 解析 ----------
def _markdown_to_flowables(markdown_text: str) -> list:
    """把整篇 Markdown 逐行翻译成 PDF 元素列表。"""
    story: list = []
    lines = markdown_text.replace("\r\n", "\n").split("\n")

    i = 0
    while i < len(lines):
        raw = lines[i]
        line = raw.strip()

        # 1) 代码块：``` 开头到下一个 ``` 之间的内容原样保留
        if line.startswith("```"):
            i += 1
            code_lines: list[str] = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            if code_lines:
                story.append(Preformatted("\n".join(code_lines), _STYLE_CODE, maxLineLength=95))
            continue

        # 2) 空行 → 一点间距
        if not line:
            story.append(Spacer(1, 4))
            i += 1
            continue

        # 3) 分隔线
        if re.fullmatch(r"-{3,}|\*{3,}|_{3,}", line):
            story.append(Spacer(1, 4))
            story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#E5E7EB")))
            story.append(Spacer(1, 6))
            i += 1
            continue

        # 4) 标题
        heading = re.match(r"^(#{1,6})\s+(.*)$", line)
        if heading:
            level = len(heading.group(1))
            text = _inline(heading.group(2).strip())
            if level == 1:
                story.append(Paragraph(text, _STYLE_H1))
            elif level == 2:
                story.append(Paragraph(text, _STYLE_H2))
            else:
                story.append(Paragraph(text, _STYLE_H3))
            i += 1
            continue

        # 5) 表格：当前行以 | 开头且下一行是 |---| 分隔行
        if line.startswith("|") and i + 1 < len(lines) and re.match(
            r"^\|[\s:|-]+\|?$", lines[i + 1].strip()
        ):
            rows: list[list[str]] = []
            header_cells = [c.strip() for c in line.strip("|").split("|")]
            rows.append(header_cells)
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                # 补齐/截断，保证每行列数一致，否则 reportlab 会报错
                while len(cells) < len(header_cells):
                    cells.append("")
                rows.append(cells[: len(header_cells)])
                i += 1
            story.append(_make_table(rows))
            story.append(Spacer(1, 8))
            continue

        # 6) 引用块
        if line.startswith(">"):
            quote_lines = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                quote_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            story.append(Paragraph(_inline(" ".join(quote_lines)), _STYLE_QUOTE))
            continue

        # 7) 无序列表（支持两级缩进）
        bullet = re.match(r"^(\s*)[-*+]\s+(.*)$", raw)
        if bullet:
            indent_level = len(bullet.group(1)) // 2
            style = ParagraphStyle(
                f"BulletL{indent_level}",
                parent=_STYLE_BULLET,
                leftIndent=14 + indent_level * 12,
                bulletIndent=2 + indent_level * 12,
            )
            story.append(Paragraph(_inline(bullet.group(2)), style, bulletText="•"))
            i += 1
            continue

        # 8) 有序列表
        ordered = re.match(r"^(\d+)[.、)]\s+(.*)$", line)
        if ordered:
            story.append(
                Paragraph(_inline(ordered.group(2)), _STYLE_BULLET, bulletText=f"{ordered.group(1)}.")
            )
            i += 1
            continue

        # 9) 普通段落：把连续的几行合并成一段（Markdown 里软换行不代表分段）
        paragraph_lines = [line]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt.startswith(("#", "|", ">", "```"))
                or re.match(r"^(\s*)[-*+]\s+", lines[i])
                or re.match(r"^\d+[.、)]\s+", nxt)
                or re.fullmatch(r"-{3,}", nxt)
            ):
                break
            paragraph_lines.append(nxt)
            i += 1
        story.append(Paragraph(_inline(" ".join(paragraph_lines)), _STYLE_BODY))

    return story


# ---------- 五、对外接口 ----------
def _page_decorate(title: str):
    """页脚：左侧标题、右侧页码，中间一条细线。"""

    def draw(canvas, doc):
        canvas.saveState()
        canvas.setFont(_FONT, 8)
        canvas.setFillColor(colors.HexColor("#9CA3AF"))
        canvas.drawString(20 * mm, 11 * mm, title[:48])
        canvas.drawRightString(A4[0] - 20 * mm, 11 * mm, f"第 {doc.page} 页")
        canvas.setStrokeColor(colors.HexColor("#E5E7EB"))
        canvas.line(20 * mm, 15 * mm, A4[0] - 20 * mm, 15 * mm)
        canvas.restoreState()

    return draw


def _now_cn() -> str:
    """当前本地时间的“年月日 时分”字符串；手工拼装避免 Windows locale 编码问题。"""
    n = datetime.now()
    return f"{n.year}年{n.month:02d}月{n.day:02d}日 {n.hour:02d}:{n.minute:02d}"


def markdown_to_pdf_bytes(markdown_text: str, title: str = "") -> bytes:
    """把 Markdown 转成 PDF 的字节流，供网页直接下载，不用落到磁盘。"""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=20 * mm,
        bottomMargin=20 * mm,
        title=title or config.PDF_TITLE_FALLBACK,
        author="SG-agent",
    )

    story: list = [
        Paragraph(_inline(title or config.PDF_TITLE_FALLBACK), _STYLE_TITLE),
        Paragraph(f"生成时间：{_now_cn()}", _STYLE_META),
        HRFlowable(width="100%", thickness=1, color=colors.HexColor("#111111")),
        Spacer(1, 12),
    ]
    story.extend(_markdown_to_flowables(markdown_text))
    if not story:
        story.append(Paragraph("（空内容）", _STYLE_BODY))

    decorate = _page_decorate(title or config.PDF_TITLE_FALLBACK)
    doc.build(story, onFirstPage=decorate, onLaterPages=decorate)
    return buffer.getvalue()


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\r\n\t]', "_", name).strip() or "报告"
    return cleaned[:40]


def markdown_to_pdf(
    markdown_text: str,
    title: str = "",
    output_dir: Path | None = None,
) -> Path:
    """
    把 Markdown 存成磁盘上的 PDF，返回路径。
    文件名 = 标题 + 时间戳，落在 data/reports/ 下，方便事后翻查历史报告。
    """
    out_dir = Path(output_dir or config.REPORT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    filename = f"{_safe_filename(title or config.PDF_TITLE_FALLBACK)}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    path = out_dir / filename
    path.write_bytes(markdown_to_pdf_bytes(markdown_text, title))
    return path


if __name__ == "__main__":
    # 自测：生成一份各种语法齐全的示例 PDF
    demo = """# 测试报告标题

## 一、摘要
这是一段**加粗**的正文，包含 `code` 行内代码，用来验证中文排版是否正常换行、是否会溢出页面边界。

## 二、要点
- 第一条要点
- 第二条要点，内容故意写长一些，验证在中文没有空格的情况下能否按字换行。
  - 子要点
1. 有序第一条
2. 有序第二条

| 项目 | 说明 |
|---|---|
| 模型 | qwen-max |
| 向量库 | Chroma |

> 这是一段引用。

```python
print("hello")
```
"""
    out = markdown_to_pdf(demo, "测试报告")
    print("已生成：", out, out.stat().st_size, "字节")
