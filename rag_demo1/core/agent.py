"""
智能体（Agent）组装
------------------------------------------------------------------
零基础说明：
  "Agent"和"普通 RAG"的区别在于：普通 RAG 是"你问 → 一定去库里查 → 拼答案"；
  Agent 会先自己判断"这问题要不要查库？查哪个库？要不要再查一次？"，
  这个判断—行动—再判断的循环叫 ReAct。

  这里用 LangChain 1.x 的 create_agent 把模型和五个工具组装起来：
     search_knowledge_base      在选中的库里检索并总结（主力工具）
     search_all_knowledge_bases 跨全部库检索
     list_knowledge_files       列出库里有哪些文件（元数据类问题）
     generate_report_pdf        检索 + 写报告 + 导出 PDF
     get_current_datetime       当前时间（防止模型瞎猜日期）

  工具是"全局函数"，但每次对话要让它知道"当前用户选的是哪个库"，
  所以用模块级的 _CTX 字典当"临时小黑板"：每轮对话开始前写进去，工具里读出来。
  单机本地使用没有并发问题，这样做比传一堆运行时参数简单得多。
"""
from datetime import datetime

import config
from core.kb_store import get_kb_manager
from core.model_factory import get_chat_model
from core.rag_service import RagService
from core.report_pdf import markdown_to_pdf
from core.utils import content_to_text
from langchain.agents import create_agent
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

# 临时小黑板：记录本轮对话的知识库范围、检索出处、新生成的报告
_CTX: dict = {"kb_ids": [], "sources": [], "reports": [], "report_markdown": ""}


def _hits_to_text(answer: str, sources: list[dict]) -> str:
    """把"答案 + 出处"拼成一段给模型看的文本。"""
    if not sources:
        return answer
    lines = [f"{s['index']}. {s['location']}（相关度 {s['score']:.2f}）" for s in sources]
    return f"{answer}\n\n【出处】\n" + "\n".join(lines)


# 注：_CTX 是模块级可变状态，仅适合单机单用户使用；多用户部署需改为请求级上下文。


# ---------------------------------------------------------------------------
# 工具一：当前知识库检索
# ---------------------------------------------------------------------------
@tool
def search_knowledge_base(query: str) -> str:
    """
    在用户当前选中的知识库中检索资料并总结。当问题涉及文件内容、条款、数据、
    结论、某份资料写了什么时，必须先用这个工具。query 传问题的核心关键词，
    不要传整句长问句。
    """
    kb_ids = _CTX.get("kb_ids") or []
    if not kb_ids:
        return "当前没有选中任何知识库，请先在左侧选择一个知识库。"
    try:
        result = RagService().answer(query, kb_ids)
    except Exception as e:
        return f"检索失败：{e}"

    _CTX["sources"].extend(result["sources"])
    if not result["sources"]:
        return result["answer"]
    return _hits_to_text(result["answer"], result["sources"])


# ---------------------------------------------------------------------------
# 工具二：跨库检索
# ---------------------------------------------------------------------------
@tool
def search_all_knowledge_bases(query: str) -> str:
    """
    在全部知识库中检索资料并总结。用于用户不确定资料在哪个库，或当前库里
    没找到、怀疑资料在别的库的场景。query 传核心关键词。
    """
    kb_ids = [kb["id"] for kb in get_kb_manager().list_knowledge_bases()]
    if not kb_ids:
        return "本地还没有任何知识库，请先上传文件。"
    try:
        result = RagService().answer(query, kb_ids, k=config.TOP_K * 2)
    except Exception as e:
        return f"检索失败：{e}"

    _CTX["sources"].extend(result["sources"])
    if not result["sources"]:
        return result["answer"]
    return _hits_to_text(result["answer"], result["sources"])


# ---------------------------------------------------------------------------
# 工具三：资料清单
# ---------------------------------------------------------------------------
@tool
def list_knowledge_files() -> str:
    """
    列出当前知识库里的文件清单和统计信息（文件名、大小、片段数、上传时间）。
    用户问"我都有哪些资料""这个库里有什么"时使用，不需要做向量检索。
    """
    kb_ids = _CTX.get("kb_ids") or []
    manager = get_kb_manager()
    if not kb_ids:
        return "当前没有选中任何知识库。"

    lines: list[str] = []
    for kb_id in kb_ids:
        kb = manager.get_kb(kb_id)
        if not kb:
            continue
        stats = manager.stats(kb_id)
        lines.append(f"【知识库：{kb['name']}】文件 {stats['file_count']} 个，片段 {stats['chunk_count']} 个")
        files = manager.list_files(kb_id)
        if not files:
            lines.append("  （空库，还没有上传文件）")
        for f in files[:30]:
            size_kb = f.get("size", 0) / 1024
            lines.append(
                f"  - {f['filename']}（{size_kb:.0f} KB，{f.get('chunks', 0)} 个片段，上传于 {f.get('uploaded_at', '')}）"
            )
        if len(files) > 30:
            lines.append(f"  …… 还有 {len(files) - 30} 个文件未列出")
    return "\n".join(lines) if lines else "没有可用的知识库。"


# ---------------------------------------------------------------------------
# 工具四：生成报告并导出 PDF
# ---------------------------------------------------------------------------
@tool
def generate_report_pdf(topic: str) -> str:
    """
    根据知识库资料撰写一份完整的分析报告，并自动导出成 PDF 文件保存。
    当用户要求"写一份报告""总结成材料""做对比分析并成文"时使用。
    topic 传报告主题，例如"2026年设备采购情况分析"。
    """
    kb_ids = _CTX.get("kb_ids") or []
    if not kb_ids:
        return "当前没有选中任何知识库，无法生成报告。"

    try:
        rag = RagService()
        hits = rag.retrieve(kb_ids, topic, k=max(config.TOP_K, 8))
        if not hits:
            return f"知识库里没有检索到与「{topic}」相关的资料，报告未生成。请先上传相关资料。"

        markdown = rag.write_report(topic, hits)
        path = markdown_to_pdf(markdown, title=topic)
    except Exception as e:
        return f"报告生成失败：{e}"

    _CTX["reports"].append(str(path))
    _CTX["report_markdown"] = markdown
    # 只给模型一小段内容用来概括，避免它把整篇报告在聊天框里再复述一遍（省 token 也更清爽）
    return (
        f"报告已生成并导出为 PDF：{path.name}（用户可在回答下方直接下载）。\n"
        f"请在回答中用 3~5 句话概括报告的核心结论，并提示用户可以下载完整 PDF，不要整篇复述。\n"
        f"报告开头内容：{markdown[:200]}"
    )


# ---------------------------------------------------------------------------
# 工具五：当前时间
# ---------------------------------------------------------------------------
@tool
def get_current_datetime() -> str:
    """
    获取当前日期、时间与星期。涉及"今天""本月""最近"等时间表述时使用，
    不要凭模型记忆猜日期。
    """
    now = datetime.now()
    weekday = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"][now.weekday()]
    # 不用 strftime 中的非 ASCII 字面量，避免 Windows 下 locale 编码报错
    return f"{now.year}年{now.month:02d}月{now.day:02d}日 {now.hour:02d}:{now.minute:02d}（{weekday}）"


TOOLS = [
    search_knowledge_base,
    search_all_knowledge_bases,
    list_knowledge_files,
    generate_report_pdf,
    get_current_datetime,
]


class KnowledgeAgent:
    def __init__(self):
        self.agent = create_agent(
            model=get_chat_model(),
            tools=TOOLS,
            system_prompt=config.read_prompt("system_prompt.txt"),
        )
        self.last_sources: list[dict] = []
        self.last_reports: list[str] = []

    # ---------------- 每轮对话 ----------------
    def stream_events(self, question: str, history: list[dict] | None = None, kb_ids: list[str] | None = None):
        """
        生成器，吐出界面需要的事件字典：
          {"type": "delta", "text": "..."}  追加显示一段文字
          {"type": "reset"}                 清空已显示内容（模型在思考/调工具）
          {"type": "tool",  "name": "..."}  正在调用某个工具
          {"type": "done",  "text": "..."}  最终完整回答
        """
        _CTX["kb_ids"] = list(kb_ids or [])
        _CTX["sources"] = []
        _CTX["reports"] = []
        _CTX["report_markdown"] = ""
        # 每轮开始时清空实例上的累计值，避免上一轮遗留的报告/出处串进本轮
        self.last_sources = []
        self.last_reports = []

        messages = list(history or [])
        messages.append({"role": "user", "content": question})

        final_text = ""
        shown_chars = 0          # 当前这条消息已经吐出的字符数
        current_is_tool = False  # 当前这条模型消息是不是"决定调工具"的消息
        seen_tool_ids: set[str] = set()

        # 同时监听两种流：
        #   messages —— 模型逐字吐出的内容（用来做打字机效果）
        #   values   —— 每一步的完整状态（用来拿到准确无误的最终答案与工具调用）
        for mode, payload in self.agent.stream(
            {"messages": messages}, stream_mode=["messages", "values"]
        ):
            if mode == "messages":
                chunk, _meta = payload
                # 注意：不同模型实现的流式粒度不同。
                # 支持真流式的模型会吐 AIMessageChunk（逐字），
                # 通义 qwen 这里会直接吐完整的 AIMessage（一次性），两种都要接住。
                if getattr(chunk, "type", "") not in ("ai", "AIMessageChunk"):
                    continue

                # 这条消息带工具调用 → 判定为"决定调工具"的消息，不显示它的文字
                if getattr(chunk, "tool_call_chunks", None) or getattr(chunk, "tool_calls", None):
                    current_is_tool = True
                    if shown_chars:
                        yield {"type": "reset"}
                        shown_chars = 0
                    continue

                text = content_to_text(chunk.content)
                if text and not current_is_tool:
                    shown_chars += len(text)
                    yield {"type": "delta", "text": text}
                continue

            # ---- values：整步状态 ----
            state_messages = payload.get("messages", []) if isinstance(payload, dict) else []
            if not state_messages:
                continue
            latest = state_messages[-1]

            # 出现工具调用时，提示界面"正在使用某个工具"
            for call in getattr(latest, "tool_calls", None) or []:
                call_id = call.get("id") or call.get("name", "")
                if call_id not in seen_tool_ids:
                    seen_tool_ids.add(call_id)
                    yield {"type": "tool", "name": call.get("name", "工具")}

            # 工具执行完，下一条模型消息重新开始计数
            if getattr(latest, "type", "") == "tool":
                current_is_tool = False
                shown_chars = 0

            # 收集最终答案：最后一条"有正文、且不打算调工具"的 AI 消息
            if isinstance(latest, AIMessage) and not (latest.tool_calls or []):
                text = content_to_text(latest.content).strip()
                if text:
                    final_text = text
                    current_is_tool = False

        self.last_sources = self._dedupe_sources(_CTX["sources"])
        self.last_reports = list(_CTX["reports"])
        yield {"type": "done", "text": final_text or "（模型没有返回内容，请重试或换一种问法）"}

    # ---------------- 辅助 ----------------
    @staticmethod
    def _dedupe_sources(sources: list[dict]) -> list[dict]:
        """同一段资料可能被多次检索到，按文件名+片段去重，只留相关度最高的那条。"""
        best: dict[str, dict] = {}
        for s in sources:
            key = f"{s['filename']}|{s['page']}|{s['snippet'][:40]}"
            if key not in best or s["score"] > best[key]["score"]:
                best[key] = s
        merged = sorted(best.values(), key=lambda x: x["score"], reverse=True)
        for i, s in enumerate(merged, start=1):
            s["index"] = i
        return merged


if __name__ == "__main__":
    # 自测：需要先有知识库并入库过文件
    manager = get_kb_manager()
    kbs = manager.list_knowledge_bases()
    if not kbs:
        print("还没有知识库，先运行 core.kb_store 的自测建一个。")
    else:
        agent = KnowledgeAgent()
        kb_id = kbs[0]["id"]
        question = "我的资料里提到了什么内容？"
        print(f"问：{question}")
        answer = ""
        for event in agent.stream_events(question, kb_ids=[kb_id]):
            if event["type"] == "delta":
                print(event["text"], end="", flush=True)
            elif event["type"] == "tool":
                print(f"\n[调用工具] {event['name']}")
            elif event["type"] == "done":
                answer = event["text"]
        print("\n\n最终答案：", answer)
        print("出处：", agent.last_sources)
