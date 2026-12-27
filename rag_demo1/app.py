"""
SG-agent · 界面入口
==================================================================
启动方式（在项目目录下执行）：
    cd D:\2027大挑\rag_demo1
streamlit run app.py

零基础说明：
  Streamlit 的运行模型很特别：页面上任何一次点击/输入，整个脚本都会从头再跑一遍
  （叫 rerun）。所以"对话历史""当前选的知识库"这类需要跨 rerun 记住的东西，
  必须放在 st.session_state 里，不能放在普通变量里——普通变量每次 rerun 都会重置。
"""
import time
import base64
import re
from pathlib import Path

import streamlit as st

import config
from core.agent import KnowledgeAgent
from core.kb_store import get_kb_manager
from core.memory import ChatMemory
from core.report_pdf import markdown_to_pdf, markdown_to_pdf_bytes
from core.utils import (
    answer_offers_pdf,
    human_size,
    is_clear_command,
    is_export_command,
    is_export_confirm,
    is_pdf_export_request,
    normalize_math_markdown,
    pick_export_target,
)

# ===================================================================
# 一、页面基础设置与样式
# ===================================================================
st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon=config.APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

# 仿 Trae CN 的浅色风格：白底、细边框、圆角输入框、深色圆形发送按钮
CSS = """
<style>
  .stApp { background: #FFFFFF; }
  [data-testid="stHeader"] { background: transparent; }
  /* 只藏右上角的菜单/状态角标，不要把整个工具栏藏掉：
     侧边栏收起后，"重新展开"的小箭头就在这块区域里，
     整个藏掉会导致侧边栏再也打不开（窗口窄的时候尤其明显）。 */
  #MainMenu, footer, [data-testid="stToolbarActions"], [data-testid="stStatusWidget"] { visibility: hidden; }
  /* 保证侧边栏的展开/收起箭头始终可见、可点 */
  [data-testid="stSidebarCollapsedControl"],
  [data-testid="stSidebarCollapseButton"] {
      visibility: visible !important; opacity: 1 !important; z-index: 1000;
  }
  .block-container { padding-top: 1.4rem; padding-bottom: 1rem; max-width: 1100px; }

  section[data-testid="stSidebar"] { background: #FAFAFB; border-right: 1px solid #EFEFEF; }
  .brand { font-size: 1.02rem; font-weight: 700; letter-spacing: .3px; margin-bottom: 14px; }

  .page-head { display: flex; align-items: center; gap: 10px; margin-bottom: 4px; }
  .page-title { font-size: 1.3rem; font-weight: 700; color: #111827; }
  .pill { display: inline-block; background: #F3F4F6; color: #111827; border-radius: 999px;
          padding: 3px 11px; font-size: .76rem; margin-right: 6px; }
  .hint { color: #8A8F98; font-size: .78rem; }

  /* 聊天输入框：圆角卡片 + 深色圆形发送按钮 */
  [data-testid="stChatInput"] {
      border: 1px solid #E5E7EB; border-radius: 22px; background: #FFFFFF;
      box-shadow: 0 2px 16px rgba(17, 24, 39, .06); padding: 6px 8px;
  }
  [data-testid="stChatInput"] textarea { background: transparent; font-size: .95rem; }
  [data-testid="stBottomBlockContainer"] { background: #FFFFFF; }
  [data-testid="stChatInputSubmitButton"] {
      background: #111111 !important; border-radius: 50% !important;
      width: 38px; height: 38px; min-height: 38px;
  }
  [data-testid="stChatInputSubmitButton"]:hover { background: #333333 !important; }
  [data-testid="stChatInputSubmitButton"] svg { fill: #FFFFFF; color: #FFFFFF; }

  /* "＋" 圆形按钮 */
  div[data-testid="stPopover"] > button {
      border: 1px solid #E5E7EB !important; background: #FFFFFF !important;
      border-radius: 999px !important; color: #111827;
  }
  div[data-testid="stPopover"] > button:hover { background: #F3F4F6 !important; }

  [data-testid="stExpander"] { border: 1px solid #EFEFEF; border-radius: 14px; }
  [data-testid="stFileUploader"] section { border-radius: 14px; }
  .stChatMessage { padding: 4px 0; }
  [data-testid="stChatMessageContent"] { font-size: .95rem; line-height: 1.78; }
  .src-item { font-size: .8rem; color: #4B5563; margin-bottom: 4px; }
  .empty { border: 1px dashed #E5E7EB; border-radius: 16px; padding: 18px 20px;
           color: #6B7280; font-size: .88rem; line-height: 2; background: #FCFCFD; }
  hr { border-color: #F1F1F1; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# 助手头像：用 assets/logo.png（用户指定的照片）。文件不存在时退回默认头像
_AVATAR_FILE = Path(config.BASE_DIR) / "assets" / "logo.png"
ASSISTANT_AVATAR = str(_AVATAR_FILE) if _AVATAR_FILE.exists() else None

# 标题前面那个小图标：把 logo 直接内联成 base64，避免额外起一个静态文件服务
LOGO_HTML = ""
if _AVATAR_FILE.exists():
    _logo_b64 = base64.b64encode(_AVATAR_FILE.read_bytes()).decode()
    LOGO_HTML = (
        f"<img src='data:image/png;base64,{_logo_b64}' "
        "style='height:24px;width:24px;border-radius:6px;vertical-align:-5px;margin-right:8px'>"
    )

S = st.session_state


# ===================================================================
# 二、状态初始化
# ===================================================================
def init_state() -> None:
    """只在第一次运行时执行，之后靠 session_state 记住。"""
    if "kbm" not in S:
        S.kbm = get_kb_manager()
        S.kb_list = S.kbm.list_knowledge_bases()
        if not S.kb_list:
            S.kb_list = [S.kbm.ensure_default_kb()]
        S.kb_id = S.kb_list[0]["id"]
    if "memory" not in S:
        S.memory = ChatMemory("local_user")
    if "agent" not in S:
        S.agent = None                 # 真正用到时再创建，避免每次 rerun 都初始化模型
    if "pdf_cache" not in S:
        S.pdf_cache = {}
    if "flash" not in S:
        S.flash = []


def refresh_kbs(select_id: str | None = None) -> None:
    S.kb_list = S.kbm.list_knowledge_bases()
    if not S.kb_list:
        # 把最后一个库也删掉时，自动补一个空库，避免页面处于"没有任何知识库"的奇怪状态
        S.kb_list = [S.kbm.ensure_default_kb()]
    ids = [kb["id"] for kb in S.kb_list]
    if select_id:
        S.kb_id = select_id
    elif S.kb_id not in ids:
        S.kb_id = ids[0]


def current_kb() -> dict:
    return S.kbm.get_kb(S.kb_id) or {"id": S.kb_id, "name": "（未选择）"}


def target_kb_ids() -> list[str]:
    """检索范围：默认只查当前库，勾选后查全部库。"""
    if S.get("cross_kb"):
        return [kb["id"] for kb in S.kb_list]
    return [S.kb_id]


def get_agent() -> KnowledgeAgent | None:
    if S.agent is None:
        try:
            S.agent = KnowledgeAgent()
        except Exception as e:
            st.error(f"模型初始化失败：{e}")
            return None
    return S.agent


# ===================================================================
# 三、新建知识库弹窗
# ===================================================================
@st.dialog("新建知识库")
def new_kb_dialog() -> None:
    name = st.text_input("知识库名称", placeholder="例如：保密资料、项目文档")
    desc = st.text_input("备注（可选）", placeholder="这个库放什么内容")
    if st.button("创建", type="primary", use_container_width=True):
        if not name.strip():
            st.warning("请先填写名称")
            return
        kb = S.kbm.create_kb(name.strip(), desc.strip())
        refresh_kbs(select_id=kb["id"])
        S.flash = [f"已创建知识库「{kb['name']}」，现在可以上传文件了"]
        st.rerun()


# ===================================================================
# 四、侧边栏
# ===================================================================
@st.dialog("查看知识库内容", width="large")
def show_file_preview(kb_id: str, file_id: str) -> None:
    """
    点文件清单里的"👁"弹出这个窗口，直接看这份文件在知识库里存了什么。
    注意：显示的是"已经被切块、可能经过 OCR 的文字"，也就是智能体检索时
    真正读到的东西，而不是原文件的排版效果。
    """
    info = next((f for f in S.kbm.list_files(kb_id) if f["file_id"] == file_id), None)
    if not info:
        st.warning("这个文件已经被删除了")
        return

    st.markdown(f"**{info['filename']}**")
    st.caption(
        f"{human_size(info.get('size', 0))} · {info.get('chunks', 0)} 个片段 · "
        f"上传于 {info.get('uploaded_at', '')}"
    )

    text = S.kbm.file_text(kb_id, file_id)
    if text:
        with st.container(height=420, border=True):
            st.markdown(text)
    else:
        st.info("没有取到正文片段，可能文件刚被删除")

    path = S.kbm.file_path(kb_id, file_id)
    if path:
        st.download_button(
            "⬇ 下载原件",
            data=path.read_bytes(),
            file_name=info["filename"],
            key=f"dl_orig_{file_id}",
        )


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown(f'<div class="brand">{LOGO_HTML}{config.APP_TITLE}</div>', unsafe_allow_html=True)

        # ---- 知识库选择 ----
        kbs = S.kb_list
        names = [kb["name"] for kb in kbs]
        index = next((i for i, kb in enumerate(kbs) if kb["id"] == S.kb_id), 0)
        chosen = st.selectbox("当前知识库", names, index=index)

        if kbs and kbs[names.index(chosen)]["id"] != S.kb_id:
            S.kb_id = kbs[names.index(chosen)]["id"]
            st.rerun()

        stats = S.kbm.stats(S.kb_id)
        st.caption(
            f"文件 {stats['file_count']} 个 · 知识片段 {stats['chunk_count']} 个 · 原件 {stats['size_mb']} MB"
        )
        if S.kbm.embedding_mismatch(S.kb_id):
            st.warning("这个库是用另一个嵌入模型建的，检索结果可能不准，建议重建知识库。")

        c1, c2 = st.columns(2)
        if c1.button("＋ 新建知识库", use_container_width=True):
            new_kb_dialog()
        if c2.button("🗑 删除本库", use_container_width=True):
            if stats["file_count"] == 0 or st.session_state.get("confirm_delete") == S.kb_id:
                S.kbm.delete_kb(S.kb_id)
                refresh_kbs()
                S.flash = ["知识库已删除"]
                st.rerun()
            else:
                S.confirm_delete = S.kb_id
                st.warning("再点一次「删除本库」确认删除（文件与向量会一起清掉）")

        st.divider()

        # ---- 上传文件 ----
        with st.expander("📎 上传文件到本库", expanded=True):
            st.caption(f"单个文件最大 {config.MAX_UPLOAD_MB} MB；扫描版 PDF 会自动云端 OCR")
            files = st.file_uploader(
                "选择 PDF / Word / TXT / Markdown",
                type=config.ALLOWED_FILE_TYPES,
                accept_multiple_files=True,
                key="side_files",
                label_visibility="collapsed",
            )
            with st.form("upload_form", clear_on_submit=False):
                c1, c2 = st.columns(2)
                chunk_size = c1.number_input("每块字数", 200, 3000, config.DEFAULT_CHUNK_SIZE, 100)
                overlap = c2.number_input("重叠字数", 0, 500, config.DEFAULT_CHUNK_OVERLAP, 20)
                submitted = st.form_submit_button("开始入库", type="primary", use_container_width=True)

            if submitted:
                if not files:
                    st.warning("请先选择文件")
                else:
                    bar = st.progress(0.0)
                    notes = []
                    for i, file in enumerate(files):
                        result = S.kbm.add_file(
                            S.kb_id, file.name, file.getvalue(), int(chunk_size), int(overlap)
                        )
                        notes.append(result["message"])
                        bar.progress((i + 1) / len(files))
                    refresh_kbs()
                    S.flash = notes
                    st.rerun()

        # ---- 文件清单 ----
        files_meta = S.kbm.list_files(S.kb_id)
        if files_meta:
            with st.expander(f"📄 文件清单（{len(files_meta)}）", expanded=False):
                for item in files_meta:
                    ocr_pages = item.get("ocr_pages", 0)
                    ocr_tag = f" · OCR {ocr_pages} 页" if ocr_pages else ""
                    col_text, col_view, col_del = st.columns([0.56, 0.22, 0.22])
                    col_text.markdown(
                        f"<div style='font-size:.82rem'>{item['filename']}<br>"
                        f"<span class='hint'>{human_size(item.get('size', 0))} · {item.get('chunks', 0)} 片段{ocr_tag}</span></div>",
                        unsafe_allow_html=True,
                    )
                    if col_view.button("查看", key=f"view_{item['file_id']}", help="查看知识库里存的内容"):
                        show_file_preview(S.kb_id, item["file_id"])
                    if col_del.button("删除", key=f"del_{item['file_id']}", help="从知识库删除该文件"):
                        result = S.kbm.remove_file(S.kb_id, item["file_id"])
                        refresh_kbs()
                        # 删除可能失败（比如向量库被占用），失败时不能再报"已删除"，否则用户以为删掉了
                        if result.get("status") == "error":
                            S.flash = [result.get("message", "删除失败，请稍后重试")]
                        else:
                            S.flash = [f"已删除《{item['filename']}》"]
                        st.rerun()

        st.divider()

        # ---- 会话与记忆 ----
        st.markdown("**会话与记忆**")
        mem_stats = S.memory.stats()
        st.caption(
            f"消息 {mem_stats['message_count']} 条 · 累计 {mem_stats['char_count']} 字 · "
            f"摘要 {mem_stats['summary_chars']} 字 · 已压缩 {mem_stats['compress_count']} 次 · "
            f"归档 {mem_stats['archive_files']} 个"
        )
        S.cross_kb = st.checkbox("检索全部知识库（跨库）", value=S.get("cross_kb", False))
        st.caption(
            f"当消息超过 {config.MEMORY_MAX_MESSAGES} 条或 {config.MEMORY_MAX_CHARS} 字时，"
            "自动把旧对话压缩成摘要，向量库不受影响。"
        )

        c1, c2 = st.columns(2)
        if c1.button("立即压缩", use_container_width=True):
            with st.spinner("正在压缩历史对话…"):
                info = S.memory.compress(force=True)
            S.flash = [
                f"已压缩 {info['compressed_messages']} 条历史消息，摘要 {info['summary_chars']} 字"
                if info
                else "对话还不够长，暂时不需要压缩"
            ]
            st.rerun()
        if c2.button("清空聊天窗", use_container_width=True, help="只清掉屏幕上的对话，内容会压缩成记忆保留"):
            info = S.memory.clear_display_keep_memory()
            S.pdf_cache = {}
            S.flash = [
                f"聊天窗已清空，之前的 {info['cleared']} 条对话已压缩记住（摘要 {info['summary_chars']} 字）"
            ]
            st.rerun()

        if st.button("导出整段对话 PDF", use_container_width=True):
            messages = S.memory.all_messages()
            if not messages:
                S.flash = ["当前没有对话内容"]
            else:
                md = "\n\n".join(
                    f"### {'用户' if m['role'] == 'user' else '助手'}（{m.get('time', '')}）\n\n{m['content']}"
                    for m in messages
                )
                path = markdown_to_pdf(md, "对话记录")
                S.flash = [f"已导出：{path.name}（在 data/reports 目录）"]
            st.rerun()

        with st.expander("❓ 使用提示", expanded=False):
            st.markdown(
                "- 先在「上传文件到本库」把资料入库，再提问；同一个文件重复上传会自动跳过。\n"
                "- 聊天框左侧的「＋」也能上传文件，附件发送后会自动入库。\n"
                "- 问具体条款、数据时，回答下方「查看出处」可以核对原文。\n"
                "- 扫描版 PDF（整页是图片）不用手动转换，系统会对没有文字层的页自动做云端 OCR。\n"
                "- 直接说「导出pdf」：把上一条回答转成 PDF 并给下载按钮，不再长篇解释。\n"
                "- 说「清除聊天框」「清屏」「clc」都可以清屏，之前的对话会压缩成记忆保留，后面提问仍能用上。\n"
                "- 文件清单里点「查看」能直接看这份文件在知识库里存了什么，也能下载原件。\n"
                "- 说「帮我写一份关于 XX 的报告」，会直接生成 PDF 并给下载按钮。\n"
                "- 换模型改 `.env` 里的 `LLM_PROVIDER` 等配置，重启后生效。"
            )


# ===================================================================
# 五、主区域
# ===================================================================
def derive_title(content: str) -> str:
    """
    从回答里挑一个标题，用作 PDF 文件名。
    优先用 Markdown 标题（# 开头），但必须跳过代码块里的 # 注释——
    否则一段 Python 代码的注释会被当成标题，文件名变成"外层循环控制…"这种怪东西。
    """
    in_code = False
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        if stripped.startswith("#"):
            title = stripped.lstrip("#").strip()
            if title:
                return title[:40]

    # 没有标题就用第一句正常文字（同样跳过代码块）
    in_code = False
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            continue
        if in_code or not stripped:
            continue
        stripped = re.sub(r"^[>*\-\d.、\s]+", "", stripped)
        if len(stripped) >= 4:
            return stripped[:28]

    return config.PDF_TITLE_FALLBACK


def render_answer_footer(index: int, message: dict, allow_export: bool) -> None:
    """
    每条助手回答下面的一行小工具：查看出处、下载 PDF。
    allow_export 为 False 时不出现任何 PDF 按钮——只有用户明确要 PDF
    （或上一轮我们问过、用户答"要/好/导出"）才置为 True。
    """
    sources = message.get("sources") or []
    reports = message.get("reports") or []
    exports = message.get("exports") or []
    content = message.get("content", "")

    # 已经有报告/导出文件时就不再额外生成一份"回答 PDF"，避免两个下载按钮打架
    show_answer_pdf = allow_export and not reports and not exports
    if not sources and not reports and not exports and not show_answer_pdf:
        return

    with st.container(horizontal=True, vertical_alignment="center"):
        if sources:
            with st.popover(f"出处 {len(sources)}"):
                for src in sources:
                    st.markdown(
                        f"<div class='src-item'><b>{src.get('index', '')}. {src.get('location', '')}</b>"
                        f" · 相关度 {src.get('score', 0):.2f}<br>{src.get('snippet', '')[:160]}…</div>",
                        unsafe_allow_html=True,
                    )

        if show_answer_pdf:
            cache_key = f"auto_pdf_{index}"
            # 用户要 PDF，就直接把这份回答生成好，按钮点下去就是下载，不用再多点一步
            if cache_key not in S.pdf_cache:
                try:
                    S.pdf_cache[cache_key] = markdown_to_pdf_bytes(content, derive_title(content))
                except Exception as e:
                    st.caption(f"PDF 生成失败：{e}")
            if cache_key in S.pdf_cache:
                st.download_button(
                    "⬇ 导出 PDF",
                    data=S.pdf_cache[cache_key],
                    file_name=f"{derive_title(content)}.pdf",
                    mime="application/pdf",
                    key=f"dl_{cache_key}",
                )

        for name in exports:
            path = Path(config.REPORT_DIR) / name
            if path.exists():
                st.download_button(
                    "⬇ 下载 PDF",
                    data=path.read_bytes(),
                    file_name=name,
                    mime="application/pdf",
                    key=f"exp_{index}_{name}",
                )

        for name in reports:
            path = Path(config.REPORT_DIR) / name
            if path.exists():
                st.download_button(
                    f"⬇ 下载报告：{name}",
                    data=path.read_bytes(),
                    file_name=name,
                    mime="application/pdf",
                    key=f"rep_{index}_{name}",
                )


def _allow_export_for(messages: list[dict], index: int) -> bool:
    """
    决定某条助手回答要不要挂"导出 PDF"按钮（大部分回答都不挂，页面才干净）。

    规则：这条回答对应的提问里明确要求 PDF，就给按钮；
    但如果那句提问只是"导出pdf"这类单纯指令（导出的是更早的回答），
    按钮就不该挂在当前这条上——界面会把 PDF 直接生成在那条确认消息下。
    """
    prev_user = next(
        (messages[j]["content"] for j in range(index - 1, -1, -1) if messages[j]["role"] == "user"),
        "",
    )
    if is_export_command(prev_user):
        return False
    return is_pdf_export_request(prev_user)


def render_history() -> None:
    """渲染对话历史，并按需给个别回答挂上"导出 PDF"按钮。"""
    messages = S.memory.all_messages()
    for index, message in enumerate(messages):
        avatar = ASSISTANT_AVATAR if message["role"] == "assistant" else None
        with st.chat_message(message["role"], avatar=avatar):
            # 公式处理：模型爱写裸 LaTeX，补上 $ 后浏览器才会用 KaTeX 正常画出公式
            st.markdown(normalize_math_markdown(message["content"]))
            if message["role"] == "assistant":
                render_answer_footer(index, message, _allow_export_for(messages, index))


def stream_answer(question: str) -> tuple[str, list[dict], list[str]]:
    """
    跑一轮 Agent，把过程显示在页面上。
    返回 (最终回答, 出处列表, 本轮生成的报告文件名列表)。
    """
    agent = get_agent()
    if agent is None:
        return "模型未就绪，请检查 .env 配置后重启。", [], []

    history = S.memory.history_for_model()     # 先取历史（此时还没写入本轮提问）

    final_text = ""
    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        status = st.status("正在思考…", expanded=False)
        placeholder = st.empty()
        buffer = ""

        try:
            for event in agent.stream_events(question, history=history, kb_ids=target_kb_ids()):
                kind = event["type"]
                if kind == "tool":
                    status.write(f"🔧 调用工具：{event['name']}")
                elif kind == "reset":
                    buffer = ""
                    placeholder.markdown("")
                elif kind == "delta":
                    buffer += event["text"]
                    placeholder.markdown(normalize_math_markdown(buffer) + "▌")
                elif kind == "done":
                    final_text = event["text"]
        except Exception as e:
            status.update(label="出错", state="error")
            st.error(f"对话失败：{e}")
            return f"对话失败：{e}", [], []

        status.update(label="完成", state="complete", expanded=False)

        # 通义模型常常一次性返回全文，这里加一个轻量的逐字显现，观感更接近真流式
        if len(buffer) > 1200:
            placeholder.markdown(normalize_math_markdown(final_text))
        else:
            step = max(1, len(final_text) // 90)
            normalized = normalize_math_markdown(final_text)
            for i in range(0, len(final_text), step):
                # 逐字显现按原文长度走，显示时用规范化后的文本
                placeholder.markdown(normalize_math_markdown(final_text[: i + step]) + "▌")
                time.sleep(0.006)
            placeholder.markdown(normalized)

    reports = [Path(p).name for p in agent.last_reports]
    return final_text, agent.last_sources, reports


def run_turn(question: str, display_text: str | None = None) -> None:
    """完整的一轮：写入记忆 → 调 Agent → 存回复 → 触发压缩 → 重绘页面。"""
    S.memory.add("user", display_text or question)
    answer, sources, reports = stream_answer(question)
    S.memory.add("assistant", answer, {"sources": sources, "reports": reports})

    # 超过阈值就压缩（只压对话文本，不动向量库）
    if S.memory.should_compress():
        with st.spinner("历史对话变长了，正在压缩成摘要…"):
            info = S.memory.compress()
        if info:
            S.flash.append(f"已自动压缩 {info['compressed_messages']} 条历史消息")

    st.rerun()


def _last_assistant_message() -> dict | None:
    """找最近一条"有实质内容"的助手回答，导出 PDF 时导的就是它。"""
    return pick_export_target(S.memory.all_messages())


def try_text_command(text: str) -> bool:
    """
    在聊天框里直接说"导出pdf""清除聊天框"时，不必再让模型答一遍，
    界面自己就能办到——这样又快，也不会冒出那一段没必要的 AI 回答。
    返回 True 表示这句话已经被当成指令处理掉了。
    """
    if is_clear_command(text):
        # 清空聊天窗：显示清掉，但先把这段对话压缩成摘要存进记忆（不清空记忆）
        info = S.memory.clear_display_keep_memory()
        S.pdf_cache = {}
        S.flash = [
            f"聊天窗已清空，之前的 {info['cleared']} 条对话已压缩记住"
            f"（摘要 {info['summary_chars']} 字），后续提问仍会参考它"
        ]
        return True

    messages = S.memory.all_messages()
    previous = pick_export_target(messages)
    wants_export = is_export_command(text) or (
        previous is not None and is_export_confirm(text) and answer_offers_pdf(previous["content"])
    )
    if not wants_export:
        return False

    S.memory.add("user", text)
    if previous is None:
        S.memory.add("assistant", "还没有可以导出的回答，先提问或上传资料吧。")
        return True

    try:
        path = markdown_to_pdf(previous["content"], derive_title(previous["content"]))
    except Exception as e:
        S.memory.add("assistant", f"导出失败：{e}")
        return True

    # 如果导出的不是紧挨着的那条（中间夹着"您似乎想要…"这类反问），说清楚导的是哪条
    last_answer = next(
        (m for m in reversed(messages) if m["role"] == "assistant" and (m.get("content") or "").strip()),
        None,
    )
    if last_answer is not None and last_answer is not previous:
        preview = previous["content"].strip().replace("\n", " ")[:24]
        reply = f"已把前面那条有内容的回答（{preview}…）转成 PDF，请点下方按钮下载。"
    else:
        reply = "已转为 PDF，请点下方按钮下载。还有什么需求，随时呼唤我。"

    S.memory.add("assistant", reply, {"exports": [path.name]})
    return True


def handle_chat_input(result) -> None:
    """处理聊天框提交：可能带文字、可能带附件、也可能两者都有。"""
    text = (getattr(result, "text", "") or "").strip()
    files = list(getattr(result, "files", []) or [])

    signature = (text, tuple((f.name, f.size) for f in files))
    if signature == S.get("last_submit"):
        return
    S.last_submit = signature

    notes: list[str] = []
    for file in files:
        res = S.kbm.add_file(S.kb_id, file.name, file.getvalue())
        notes.append(res["message"])
    if files:
        refresh_kbs()

    if not text:
        if notes:
            S.memory.add("user", "📎 已上传文件：\n" + "\n".join(f"- {n}" for n in notes))
            S.flash.extend(notes)
        st.rerun()
        return

    # 先看是不是"导出pdf""清除聊天框"这类指令，是就直接处理，不惊动模型
    if try_text_command(text):
        st.rerun()
        return

    display = text
    if notes:
        display += "\n\n" + "\n".join(f"> {n}" for n in notes)
    run_turn(text, display)


def render_empty_state() -> None:
    """还没有对话时给点示例，比空白页好用。"""
    st.markdown(
        "<div class='empty'>👋 先在左侧「上传文件到本库」把资料入库，然后就可以这样问：<br>"
        "· 这份合同里关于违约责任的条款是怎么写的？<br>"
        "· 把资料里提到的关键技术指标整理成一张对照表<br>"
        "· 帮我根据这些资料写一份分析报告（会直接导出 PDF）<br>"
        "小技巧：直接说「导出pdf」可把上一条回答转成 PDF；说「清除聊天框」会清屏，"
        "但对话内容会压缩成记忆保留，后面继续提问不会忘。</div>",
        unsafe_allow_html=True,
    )
    st.write("")


def render_composer() -> None:
    """
    聊天输入框。
    Streamlit 的 chat_input 自带一个"＋"附件按钮（点开就能选 PDF / Word 上传）和
    右侧深色圆形发送按钮，正好和参考图的交互一致：文字和文件可以一起发出去。
    """
    result = st.chat_input(
        "输入你的问题，或点左侧 ＋ 上传资料…",
        accept_file="multiple",
        file_type=config.ALLOWED_FILE_TYPES,
        max_upload_size=config.MAX_UPLOAD_MB,     # 单个附件上限（MB）
        key="main_chat_input",
    )
    if result:
        handle_chat_input(result)
    else:
        # 没提交时清掉去重标记，避免下次问同样的问题被误判为重复提交
        S.last_submit = None


def render_header() -> None:
    kb = current_kb()
    stats = S.kbm.stats(S.kb_id)
    scope = "全部知识库" if S.get("cross_kb") else "当前库"
    st.markdown(
        f"<div class='page-head'><span class='page-title'>{LOGO_HTML}{config.APP_TITLE}</span>"
        f"<span class='pill'>{kb['name']}</span>"
        f"<span class='pill'>{stats['file_count']} 文件</span>"
        f"<span class='pill'>{stats['chunk_count']} 片段</span>"
        f"<span class='pill'>检索范围：{scope}</span></div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div class='hint'>SG，你的学习搭子</div>",
        unsafe_allow_html=True,
    )
    st.divider()


# ===================================================================
# 六、主流程
# ===================================================================
def main() -> None:
    init_state()

    # 首页顶部提示（来自上传/删除等操作的反馈）
    if S.flash:
        for message in S.flash:
            st.toast(message)
        S.flash = []

    if config.LLM_PROVIDER == "dashscope" and not config.DASHSCOPE_API_KEY:
        st.error("尚未配置 DASHSCOPE_API_KEY：请打开项目根目录的 .env 文件填入阿里云百炼的 Key 后重启。")
        st.stop()

    render_sidebar()
    render_header()
    if S.memory.all_messages():
        render_history()
    else:
        render_empty_state()
    render_composer()


main()
