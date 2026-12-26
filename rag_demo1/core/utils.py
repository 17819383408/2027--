"""
小工具集合
------------------------------------------------------------------
放一些多个模块都要用的小函数，避免到处复制粘贴。
"""
import re
from datetime import datetime
from typing import Any


def content_to_text(content: Any) -> str:
    """
    模型返回的 content 可能是三种形态：
      1. 纯字符串                         -> 直接用
      2. [{"type": "text", "text": "..."}] -> 新版多模态格式，把 text 段拼起来
      3. 其他（None 等）                   -> 返回空串
    统一成一个字符串，界面才好显示、存储才好落盘。
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces: list[str] = []
        for item in content:
            if isinstance(item, str):
                pieces.append(item)
            elif isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if isinstance(text, str):
                    pieces.append(text)
        return "".join(pieces)
    return str(content)


def now_str(fmt: str = "%Y-%m-%d %H:%M:%S") -> str:
    return datetime.now().strftime(fmt)


def human_size(num_bytes: float) -> str:
    """把字节数变成人看的大小：1536 -> 1.5 KB。"""
    for unit in ("B", "KB", "MB", "GB"):
        if num_bytes < 1024 or unit == "GB":
            return f"{num_bytes:.0f} {unit}" if unit == "B" else f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f} GB"


# ---------------------------------------------------------------------------
# PDF 导出意图判断
# ---------------------------------------------------------------------------
# 说明：不是每轮回答都要给"导出 PDF"按钮，那样太吵。只有用户明确提了
# "导出/输出 PDF"才显示；另一条路径是我们在回答末尾问一句"需要导出 PDF 吗"，
# 用户回"要/好/导出"时，再把上一条回答导出。
#
# 触发词举例（命中任意一个就算要 PDF）：
#   "把这部分导出成 pdf"       -> 命中"导出…pdf"
#   "给我一个 pdf 文件"         -> 命中"pdf…文件"
#   "生成报告并另存为 PDF"      -> 命中"另存…PDF"、"pdf"
_PDF_REQUEST_PATTERN = re.compile(
    r"(导出|输出|生成|保存|存成|存为|另存|下载|转成|转换成|打成|打印|给我|来个|出个).{0,10}pdf"
    r"|pdf.{0,8}(文件|格式|版本|版|报告)"
    r"|导出.{0,6}(报告|文档|结果)",
    re.IGNORECASE,
)

# 否定说法：说的是"不要导出 PDF"，那就别给他弹按钮
_PDF_NEGATION_PATTERN = re.compile(
    r"(不要|不用|无需|不需要|别|甭|取消).{0,10}pdf"
    r"|(不要|不用|无需|不需要|别|甭|取消).{0,8}(导出|输出|生成|保存|下载)",
    re.IGNORECASE,
)


def is_pdf_export_request(text: str) -> bool:
    """判断用户这句话是不是在要 PDF 文件。"""
    if not text:
        return False
    if _PDF_NEGATION_PATTERN.search(text):
        return False
    return bool(_PDF_REQUEST_PATTERN.search(text))


def is_export_confirm(text: str) -> bool:
    """
    判断用户这句是不是在"确认导出"。
    只认短回复（不超过 15 个字），避免把一段正常提问误判成确认。
    例如："要""好的""可以""导出""输出pdf""是的，导出吧" 都算。
    """
    if not text:
        return False
    cleaned = text.strip()
    if len(cleaned) > 15:
        return False
    if re.search(r"(不|别|无需|算了|不用)", cleaned):
        return False
    if "pdf" in cleaned.lower():
        return True
    return bool(
        re.match(r"^(要|好的|好|可以|行|嗯|是的|是|对|确认|需要|导出|输出|生成|保存|下载|ok|yes)", cleaned, re.IGNORECASE)
    )


def answer_offers_pdf(answer_text: str) -> bool:
    """判断这条回答里是否提到了 PDF / 导出，用来确认"用户回的'好'是在答应导出"。"""
    if not answer_text:
        return False
    lowered = answer_text.lower()
    return ("pdf" in lowered) or ("导出" in answer_text)


def _looks_like_plain_command(text: str, max_len: int = 20) -> bool:
    """短句、且不是疑问句，才当成"命令"处理，避免把正常提问误判。"""
    cleaned = text.strip()
    if not cleaned or len(cleaned) > max_len:
        return False
    if re.search(r"[？?]|怎么|如何|怎样|为什么|能不能|可不可以", cleaned):
        return False
    return True


def is_export_command(text: str) -> bool:
    """
    判断这句是不是"单纯的导出指令"，比如"导出pdf""把上面的回答导出成 pdf""PDF"。

    关键点是"单纯"：把导出动词、指代词、语气词、pdf 这些词都删掉后，
    如果几乎什么都不剩，才算指令；剩下的就是用户真正想生成的内容。
      "输出贪吃蛇的代码pdf"  -> 剩下"贪吃蛇代码"，说明用户要的是新代码，
                                  应该正常回答再给 PDF 按钮，而不是导出上一轮
      "把上面这份导出成pdf"  -> 剩下空，说明确实是在导出上一条 -> 走快捷导出
    """
    cleaned = text.strip()
    if not cleaned or len(cleaned) > 24:
        return False
    if re.search(r"[？?]|怎么|如何|怎样|为什么|能不能|可不可以", cleaned):
        return False
    if "pdf" not in cleaned.lower():
        return False
    rest = _EXPORT_FILLER.sub("", cleaned).strip(" 的,，。！!？?、")
    return len(rest) <= 2


# 导出指令里的"套话"：动词、指代词、语气词、文件名，删掉它们看还剩多少实质内容
_EXPORT_FILLER = re.compile(
    r"(请|帮我|帮忙|麻烦|给我|把|将|那个|这个|这份|这段|这篇|上面|上边|刚才|之前|前面|上一条|这条|"
    r"该回答|这版|的回答|回答|内容|结果|整理|一下|吧|谢谢|了|的|"
    r"转成|转换成|转|存成|存为|另存为|另存|导出|输出|生成|保存|下载|做成|弄成|变成|打印|"
    r"pdf|PDF|文件|文档|报告|版本|格式|版|个|份|页|"
    r"[\s,，。！!？?:：、]+)+"
)


# "澄清/反问"类回答：这类内容导出成 PDF 没有意义，导出时应当跳过
_CLARIFY_PATTERN = re.compile(
    r"(您似乎|你似乎|信息不足|信息不够|不够明确|不够具体|请提供|请补充|请具体说明|"
    r"无法确定|没有找到|未找到相关内容|不知道您)"
)


def looks_like_clarification(text: str) -> bool:
    """判断一条回答是不是"我在反问你要什么"这种没有实质内容的回答。"""
    head = (text or "").strip()[:140]
    return bool(_CLARIFY_PATTERN.search(head)) and len(text or "") < 260


def pick_export_target(messages: list[dict]) -> dict | None:
    """
    挑出"该导出的那条回答"：从最新往回找，跳过太短的和反问式的回答。
    场景：用户先要贪吃蛇代码（有内容），接着说了一句"PDF"（模型回了一句
    "您似乎想要……"），这时导出的应该是贪吃蛇代码，而不是那句反问。
    """
    assistants = [
        m for m in messages
        if m.get("role") == "assistant" and (m.get("content") or "").strip()
    ]
    if not assistants:
        return None
    for message in reversed(assistants):
        text = message["content"].strip()
        if len(text) < 40:
            continue
        if looks_like_clarification(text):
            continue
        return message
    return assistants[-1]


# 清空聊天窗的说法有很多种，统一收在这里
# 说明：中文按"包含关键词"判断；英文的 clc / cls / clear 只认整句相等，
#       免得正常提问里出现 clear 三个字母就被当成清屏。
_CLEAR_COMMAND_KEYWORDS = (
    "清除聊天框", "清空聊天框", "清除聊天窗", "清空聊天窗",
    "清空对话", "清除对话", "清空会话", "清除会话",
    "清空聊天记录", "清除聊天记录", "清空记录", "清除记录",
    "清空聊天", "清除聊天",
    "清屏", "清空屏幕", "清除屏幕", "清理屏幕", "清理一下屏幕",
    "清空页面", "清除页面", "清理聊天", "刷新屏幕", "清理界面",
)

_EN_CLEAR_WORDS = {"clc", "cls", "clear", "/clear", "clearscreen", "clear screen"}


def is_clear_command(text: str) -> bool:
    """
    判断这句是不是"清空聊天窗"的指令。
    支持：清除聊天框、清屏、清理屏幕、clc、cls、clear 等说法。
    """
    cleaned = text.strip()
    # 英文命令：clc / cls / clear，允许后面跟"一下/吧/啦"这类语气词
    if re.fullmatch(r"(clc|cls|clear|/clear)\s*[!！。.,，]?\s*(一下|吧|啦|了)?", cleaned.lower()):
        return True
    if not _looks_like_plain_command(cleaned, max_len=14):
        return False
    return any(keyword in cleaned for keyword in _CLEAR_COMMAND_KEYWORDS)


# ---------------------------------------------------------------------------
# 公式处理
# ---------------------------------------------------------------------------
# 零基础说明：
#   大模型写公式喜欢用 LaTeX，比如 \delta x \approx \frac{D}{2}。
#   Streamlit 只有在公式被 $...$（行内）或 $$...$$（独立成行）包起来时，
#   才会调用 KaTeX 把它画成漂亮的数学式；裸着写就原样显示成一串反斜杠，
#   看起来就是"乱码"。下面两个函数各管一头：
#     normalize_math_markdown —— 给网页显示用：把裸 LaTeX 自动补上 $
#     latex_to_plain          —— 给 PDF 用：PDF 引擎不认 LaTeX，翻译成 Unicode 符号
_MATH_COMMAND = re.compile(r"\\[a-zA-Z]+")

# 参与"公式范围扩张"的字符：碰到中文、中文标点、换行就停
_MATH_CHARS = set(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    "\\{}^_+-*/=<>.,;:| \t'"
)

# 行内代码/围栏代码不处理，否则会把示例代码里的反斜杠也包成公式
_CODE_SPLIT = re.compile(r"(```.*?```|`[^`\n]*`)", re.S)


def _wrap_bare_math(segment: str) -> str:
    """把一段普通文本里"裸奔"的 LaTeX 命令补上 $ 包裹。"""
    pieces: list[str] = []
    i = 0
    length = len(segment)
    while i < length:
        match = _MATH_COMMAND.match(segment, i)
        if not match:
            pieces.append(segment[i])
            i += 1
            continue

        start, end = match.start(), match.end()
        # 已经在 $...$ 里的不再重复包
        if segment.count("$", 0, start) % 2 == 1:
            pieces.append(segment[start:end])
            i = end
            continue

        # 向左、向右把公式内容一起圈进来（遇到中文/换行就停）
        while start > 0 and segment[start - 1] in _MATH_CHARS:
            start -= 1
        while end < length and segment[end] in _MATH_CHARS:
            end += 1

        math = segment[start:end].strip()
        pieces.append(f"${math}$")
        i = end
    return "".join(pieces)


def normalize_math_markdown(text: str) -> str:
    """
    让网页里的公式正常渲染。
      "（\\delta x \\approx \\frac{D}{2}）"  ->  "（$\\delta x \\approx \\frac{D}{2}$）"
      "\\(a^2+b^2\\)"                        ->  "$a^2+b^2$"
      "\\[E=mc^2\\]"                          ->  "$$E=mc^2$$"
    已经用 $ 包好的保持原样；代码块里的内容不动。
    """
    if not text or "\\" not in text:
        return text

    # 1) 先把 \( ... \) 与 \[ ... \] 统一成 $ / $$
    text = re.sub(r"\\\[(.+?)\\\]", lambda m: f"$${m.group(1).strip()}$$", text, flags=re.S)
    text = re.sub(r"\\\((.+?)\\\)", lambda m: f"${m.group(1).strip()}$", text, flags=re.S)

    # 2) 再处理裸 LaTeX，代码片段跳过
    parts = _CODE_SPLIT.split(text)
    for index, part in enumerate(parts):
        if part.startswith("`"):        # 代码块/行内代码
            continue
        parts[index] = _wrap_bare_math(part)
    return "".join(parts)


# LaTeX 命令 → 可读符号（PDF 用）。顺序很重要：长的放前面，避免 \leq 被 \le 抢先替换
_LATEX_SYMBOLS = [
    ("\\approx", "≈"), ("\\times", "×"), ("\\cdot", "·"), ("\\div", "÷"),
    ("\\leq", "≤"), ("\\geq", "≥"), ("\\neq", "≠"), ("\\le", "≤"), ("\\ge", "≥"),
    ("\\pm", "±"), ("\\infty", "∞"), ("\\partial", "∂"), ("\\nabla", "∇"),
    ("\\sum", "Σ"), ("\\prod", "Π"), ("\\int", "∫"), ("\\propto", "∝"),
    ("\\rightarrow", "→"), ("\\to", "→"), ("\\Rightarrow", "⇒"), ("\\leftarrow", "←"),
    ("\\Delta", "Δ"), ("\\delta", "δ"), ("\\alpha", "α"), ("\\beta", "β"),
    ("\\gamma", "γ"), ("\\theta", "θ"), ("\\lambda", "λ"), ("\\mu", "μ"),
    ("\\pi", "π"), ("\\rho", "ρ"), ("\\sigma", "σ"), ("\\tau", "τ"),
    ("\\phi", "φ"), ("\\omega", "ω"), ("\\Omega", "Ω"), ("\\eta", "η"),
    ("\\varepsilon", "ε"), ("\\epsilon", "ε"), ("\\zeta", "ζ"), ("\\kappa", "κ"),
    ("\\angle", "∠"), ("\\circ", "°"), ("\\degree", "°"), ("\\prime", "′"),
    ("\\cdots", "…"), ("\\ldots", "…"), ("\\quad", " "), ("\\qquad", "  "),
]


def _latex_span_to_text(span: str) -> str:
    """把一小段 LaTeX 公式翻译成纯文本，例如 \\frac{D}{2} -> D/2。"""
    span = re.sub(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"(\1)/(\2)", span)
    span = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"√(\1)", span)
    span = re.sub(r"\\(mathbf|mathrm|mathit|text|operatorname|mathcal)\s*\{([^{}]*)\}", r"\2", span)
    span = span.replace("\\left", "").replace("\\right", "")
    for command, symbol in _LATEX_SYMBOLS:
        span = span.replace(command, symbol)
    span = re.sub(r"\^\{([^{}]*)\}", r"^\1", span)      # x^{2} -> x^2
    span = re.sub(r"_\{([^{}]*)\}", r"_\1", span)       # x_{i} -> x_i
    span = span.replace("{", "").replace("}", "")
    span = span.replace("\\", "")
    span = re.sub(r"[ \t]{2,}", " ", span)
    return span.strip()


def _convert_bare_latex(text: str) -> str:
    """
    处理没有被 $ 包住的裸公式。
    注意不能用 re.sub 逐个替换命令——那会把命令前后同一段文字重复输出，
    所以这里按"扫到命令 → 向两边扩到公式边界 → 整段翻译"的方式拼接。
    """
    pieces: list[str] = []
    i = 0
    length = len(text)
    while i < length:
        match = _MATH_COMMAND.match(text, i)
        if not match:
            pieces.append(text[i])
            i += 1
            continue

        start, end = match.start(), match.end()
        while start > 0 and text[start - 1] in _MATH_CHARS:
            start -= 1
        while end < length and text[end] in _MATH_CHARS:
            end += 1
        pieces.append(_latex_span_to_text(text[start:end]))
        i = end
    return "".join(pieces)


def latex_to_plain(text: str) -> str:
    """
    PDF 里不能显示 LaTeX，转成直觉可读的字符：
      "$\\delta x \\approx \\frac{D}{2}$"  ->  "δ x ≈ (D)/(2)"
    公式外的普通文字（含中文）原样保留。
    """
    if not text or "\\" not in text:
        return text

    # 0) 先把 \( \) 与 \[ \] 统一成 $ / $$
    text = re.sub(r"\\\[(.+?)\\\]", lambda m: f"$${m.group(1).strip()}$$", text, flags=re.S)
    text = re.sub(r"\\\((.+?)\\\)", lambda m: f"${m.group(1).strip()}$", text, flags=re.S)

    # 1) $$...$$ 与 $...$ 里的内容整体翻译
    text = re.sub(r"\$\$(.+?)\$\$", lambda m: f"\n{_latex_span_to_text(m.group(1))}\n", text, flags=re.S)
    text = re.sub(r"\$(.+?)\$", lambda m: _latex_span_to_text(m.group(1)), text, flags=re.S)

    # 2) 剩下的裸命令逐个翻译
    return _convert_bare_latex(text)
