"""
扫描件 OCR（云端识别）
------------------------------------------------------------------
零基础说明：
  有些 PDF 是"扫描件"——每页其实是一张照片，里面没有文字层，
  普通解析器只能读到空白。OCR（光学字符识别）就是让模型"看图识字"，
  把图片里的文字读出来变成可检索的文本。

  这里用的是阿里云百炼的 qwen-vl-ocr 模型，和你项目里已有的 DASHSCOPE_API_KEY
  是同一个 Key，不需要再注册别家服务。流程是：
      PDF 某一页没读到文字  →  把这一页渲染成图片  →  发给 qwen-vl-ocr  →  拿回文字
  只对"没文字层"的页做 OCR，电子版 PDF 一页都不会多花钱。
"""
import base64
import io

import config


def is_available() -> bool:
    """当前配置下能不能用 OCR（需要 DashScope 的 Key）。"""
    if not config.OCR_ENABLED:
        return False
    return config.LLM_PROVIDER == "dashscope" and bool(config.DASHSCOPE_API_KEY)


def _render_pdf_page_to_png(pdf, page_index: int, dpi: int) -> bytes:
    """
    把 PDF 的第 page_index 页（从 0 开始）渲染成 PNG 图片。
    dpi 越高越清晰、但传的图更大也更慢；200 左右对中文文档够用了。
    """
    page = pdf[page_index]
    scale = dpi / 72.0                  # PDF 默认 72 dpi
    bitmap = page.render(scale=scale)
    image = bitmap.to_pil().convert("RGB")

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def ocr_image_png(png_bytes: bytes) -> str:
    """把一张 PNG 图片发给 qwen-vl-ocr，返回识别出的文字（失败返回空串）。"""
    if not is_available():
        return ""

    from dashscope import MultiModalConversation

    b64 = base64.b64encode(png_bytes).decode()
    try:
        response = MultiModalConversation.call(
            api_key=config.DASHSCOPE_API_KEY,
            model=config.OCR_MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"image": f"data:image/png;base64,{b64}"},
                        {"text": "提取图片中的全部文字，保持原有的行序和段落，不要翻译、不要解释、不要添加任何前后缀。"},
                    ],
                }
            ],
        )
    except Exception:
        return ""

    if getattr(response, "status_code", 0) != 200:
        return ""

    try:
        content = response.output.choices[0].message.content
    except Exception:
        return ""

    pieces: list[str] = []
    for item in content or []:
        if not isinstance(item, dict):
            continue
        ocr_result = item.get("ocr_result") or {}
        if ocr_result.get("processed_text"):
            pieces.append(ocr_result["processed_text"])
        elif item.get("text"):
            pieces.append(item["text"])
    return "\n".join(p for p in pieces if p).strip()


def ocr_pdf_pages(pdf_bytes: bytes, page_indexes: list[int], dpi: int | None = None) -> dict[int, str]:
    """
    批量识别 PDF 里指定的几页（page_indexes 从 0 开始）。
    返回 {页索引: 识别文字}，识别失败的页不出现在结果里。
    """
    if not is_available() or not page_indexes:
        return {}

    try:
        import pypdfium2 as pdfium
    except ImportError:
        return {}

    dpi = dpi or config.OCR_DPI
    results: dict[int, str] = {}
    pdf = pdfium.PdfDocument(pdf_bytes)
    try:
        for index in page_indexes:
            try:
                png = _render_pdf_page_to_png(pdf, index, dpi)
            except Exception:
                continue
            text = ocr_image_png(png)
            if text:
                results[index] = text
    finally:
        pdf.close()
    return results


def ocr_pdf_pages_progress(pdf_bytes: bytes, page_indexes: list[int], callback=None) -> dict[int, str]:
    """
    带进度的版本：每识别完一页调用一次 callback(已完成页数, 总页数)。
    界面想显示"OCR 第 3/12 页"时用它。
    """
    if not is_available() or not page_indexes:
        return {}

    try:
        import pypdfium2 as pdfium
    except ImportError:
        return {}

    results: dict[int, str] = {}
    pdf = pdfium.PdfDocument(pdf_bytes)
    try:
        total = len(page_indexes)
        for done, index in enumerate(page_indexes, start=1):
            try:
                png = _render_pdf_page_to_png(pdf, index, config.OCR_DPI)
                text = ocr_image_png(png)
                if text:
                    results[index] = text
            except Exception:
                pass
            if callback:
                callback(done, total)
    finally:
        pdf.close()
    return results


if __name__ == "__main__":
    # 自测：造一张"扫描件"，识别其中的文字
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (900, 260), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(r"C:\Windows\Fonts\simhei.ttf", 34)
    draw.text((40, 50), "保密项目纪要", fill="black", font=font)
    draw.text((40, 130), "项目代号：蓝鲸七号", fill="black", font=font)
    draw.text((40, 200), "预算：1200 万元", fill="black", font=font)

    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    print("OCR 可用：", is_available())
    print("识别结果：", ocr_image_png(buffer.getvalue()))
