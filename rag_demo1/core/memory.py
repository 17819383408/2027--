"""
会话记忆与"提示词压缩"
------------------------------------------------------------------
零基础说明：
  聊天记录会越攒越长。如果每次提问都把全部历史塞给模型：
    1. 花钱变多（按字数计费）；
    2. 太长的提示词会让模型"抓不住重点"，甚至报超长错误；
    3. 会话文件越写越大，磁盘越占越多。
  所以这里做三件事（合起来就是需求里说的"过一段时间压缩提示词等检索数据信息"）：

    A. 历史预算：每轮只把最近若干字的历史塞给模型，超出预算的旧内容不参与本轮。
    B. 摘要压缩：当会话超过 16 条或 4000 字时，把较旧的消息交给模型浓缩成
       一段不超过 300 字的摘要，之后用"摘要 + 最近 6 条原文"代替全部历史。
    C. 归档压缩：被摘要替代的原始消息不丢弃，写入 chat_history/archive/*.jsonl.gz，
       压缩后体积约为原文件 1/10；归档总量超限时自动删最旧的。

  再次强调：以上三步只作用于"对话文本"，绝不会去压缩 data/knowledge_bases 里的向量库。
"""
import glob
import gzip
import json
import time
from pathlib import Path

import config
from core.model_factory import get_chat_model
from core.utils import content_to_text, now_str
from langchain_core.prompts import PromptTemplate


class ChatMemory:
    def __init__(self, session_id: str = "default"):
        self.session_id = session_id
        self.path = Path(config.HISTORY_DIR) / f"{session_id}.json"
        self.data = self._load()

    # ---------------- 读写 ----------------
    def _load(self) -> dict:
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                data.setdefault("summary", "")
                data.setdefault("messages", [])
                data.setdefault("compress_count", 0)
                return data
            except Exception:
                pass
        return {
            "session_id": self.session_id,
            "summary": "",
            "messages": [],
            "compress_count": 0,
            "created_at": now_str(),
            "updated_at": now_str(),
        }

    def _save(self) -> None:
        self.data["updated_at"] = now_str()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # ---------------- 增删查 ----------------
    def add(self, role: str, content: str, extra: dict | None = None) -> None:
        """
        extra 用来附带界面需要展示的信息（例如本轮回答的出处、生成的报告文件名），
        这些内容不参与模型提示词，只在历史渲染时使用。
        """
        item = {"role": role, "content": content, "time": now_str()}
        if extra:
            item.update(extra)
        self.data["messages"].append(item)
        self._save()

    def all_messages(self) -> list[dict]:
        """界面渲染用：摘要 + 全部原文消息。"""
        return list(self.data["messages"])

    def clear(self) -> None:
        self.data["messages"] = []
        self.data["summary"] = ""
        self.data["compress_count"] = 0
        self._save()

    def clear_display_keep_memory(self) -> dict:
        """
        "清空聊天窗"用的方法：页面上不再显示旧对话，但内容不丢——
        先把整段对话压缩成摘要存进记忆，原文写进归档包，然后清空消息列表。
        之后提问时，历史摘要仍会作为背景交给模型，相当于"人忘了细节但记得梗概"。
        返回给界面用来提示用户压缩了多少条。
        """
        messages = list(self.data["messages"])
        if not messages:
            return {"cleared": 0, "summary_chars": len(self.data.get("summary", ""))}

        dialogue = "\n".join(f"{m['role']}：{m['content']}" for m in messages)
        new_summary = self._summarize(self.data.get("summary", ""), dialogue)
        # 摘要不能无限长，太长就再压一次，最终统一限制在 SUMMARY_MAX_CHARS 以内
        if len(new_summary) > config.SUMMARY_MAX_CHARS:
            new_summary = self._summarize("", new_summary)

        self._archive(messages)
        self.data["summary"] = new_summary[: config.SUMMARY_MAX_CHARS]
        self.data["messages"] = []
        self.data["compress_count"] = self.data.get("compress_count", 0) + 1
        self._save()
        self._cleanup_archives()

        return {"cleared": len(messages), "summary_chars": len(self.data["summary"])}

    def stats(self) -> dict:
        messages = self.data["messages"]
        return {
            "message_count": len(messages),
            "char_count": sum(len(m.get("content", "")) for m in messages),
            "summary_chars": len(self.data.get("summary", "")),
            "compress_count": self.data.get("compress_count", 0),
            "archive_files": len(glob.glob(str(Path(config.ARCHIVE_DIR) / "*.gz"))),
        }

    # ---------------- 给模型的历史消息 ----------------
    def history_for_model(self) -> list[dict]:
        """
        组装历史消息：[摘要背景] + [最近若干条原文（受字符预算限制）]。
        注意：这里不包含"本轮提问"，本轮提问由调用方（Agent）追加，
        避免同一句话被发两遍。
        """
        messages: list[dict] = []

        if self.data.get("summary"):
            messages.append(
                {
                    "role": "user",
                    "content": f"【背景：更早对话的压缩摘要，仅供参考】\n{self.data['summary']}",
                }
            )
            messages.append({"role": "assistant", "content": "好的，我已了解这些背景信息。"})

        picked: list[dict] = []
        used = 0
        for item in reversed(self.data["messages"]):
            length = len(item.get("content", ""))
            if used + length > config.MEMORY_PROMPT_CHAR_BUDGET:
                break
            picked.append({"role": item["role"], "content": item["content"]})
            used += length

        messages.extend(reversed(picked))
        return messages

    # ---------------- 压缩 ----------------
    def should_compress(self) -> bool:
        stats = self.stats()
        return (
            stats["message_count"] > config.MEMORY_MAX_MESSAGES
            or stats["char_count"] > config.MEMORY_MAX_CHARS
        )

    def compress(self, force: bool = False) -> dict | None:
        """
        执行一次摘要压缩。返回压缩结果摘要（给界面显示），没压缩则返回 None。
        """
        stats = self.stats()
        # 消息不够多时压缩没有意义：至少要有"要压缩的旧消息"+"要保留的新消息"
        if not force and not self.should_compress():
            return None
        if stats["message_count"] <= config.MEMORY_KEEP_RECENT:
            return None

        older = self.data["messages"][: -config.MEMORY_KEEP_RECENT]
        recent = self.data["messages"][-config.MEMORY_KEEP_RECENT :]
        if not older:
            return None

        dialogue = "\n".join(f"{m['role']}：{m['content']}" for m in older)
        new_summary = self._summarize(self.data.get("summary", ""), dialogue)

        # 摘要本身也不能无限膨胀：超过上限就再压一次，最终统一限制在 SUMMARY_MAX_CHARS 以内
        if len(new_summary) > config.SUMMARY_MAX_CHARS:
            new_summary = self._summarize("", new_summary)

        self._archive(older)

        self.data["summary"] = new_summary[: config.SUMMARY_MAX_CHARS]
        self.data["messages"] = recent
        self.data["compress_count"] = self.data.get("compress_count", 0) + 1
        self._save()
        self._cleanup_archives()

        return {
            "compressed_messages": len(older),
            "summary_chars": len(self.data["summary"]),
            "compress_count": self.data["compress_count"],
        }

    def _summarize(self, previous_summary: str, dialogue: str) -> str:
        prompt = PromptTemplate.from_template(
            config.read_prompt("memory_compress_prompt.txt")
        ).format(
            previous_summary=previous_summary or "（无）",
            dialogue=dialogue,
            max_chars=config.SUMMARY_MAX_CHARS,
        )
        try:
            response = get_chat_model(temperature=0.1).invoke(prompt)
            text = content_to_text(response.content).strip()
            return text or dialogue[: config.SUMMARY_MAX_CHARS]
        except Exception:
            # 模型调用失败时退化成"截断"，保留旧摘要不被挤掉，并给新对话留出空间
            old_summary = previous_summary.strip()
            budget = config.SUMMARY_MAX_CHARS * 2
            if not old_summary:
                return dialogue.strip()[-budget:]
            room = max(0, budget - len(old_summary) - 1)
            fallback_dialogue = dialogue.strip()
            if room > 0 and fallback_dialogue:
                return (old_summary + "\n" + fallback_dialogue[-room:]).strip()
            return old_summary[:budget]

    # ---------------- 归档 ----------------
    def _archive(self, messages: list[dict]) -> Path:
        """把被压缩掉的原文写成 gzip 文件，需要时还能解开查历史。"""
        archive_dir = Path(config.ARCHIVE_DIR)
        archive_dir.mkdir(parents=True, exist_ok=True)
        base = f"{self.session_id}_{now_str('%Y%m%d_%H%M%S')}"
        path = archive_dir / f"{base}.jsonl.gz"
        # 同一秒内多次压缩时不覆盖旧归档
        seq = 1
        while path.exists():
            path = archive_dir / f"{base}_{seq}.jsonl.gz"
            seq += 1
        with gzip.open(path, "wt", encoding="utf-8") as f:
            for message in messages:
                f.write(json.dumps(message, ensure_ascii=False) + "\n")
        return path

    def _cleanup_archives(self) -> None:
        """归档目录"体检"：超过保留天数或总量超限的旧压缩包直接删除。"""
        archive_dir = Path(config.ARCHIVE_DIR)
        files = sorted(archive_dir.glob("*.gz"), key=lambda p: p.stat().st_mtime)

        # 1) 按天数清理
        deadline = time.time() - config.ARCHIVE_RETENTION_DAYS * 86400
        for p in list(files):
            try:
                if p.stat().st_mtime < deadline:
                    p.unlink()
                    files.remove(p)
            except OSError:
                pass

        # 2) 按总大小清理（从最旧的开始删）
        total = sum(p.stat().st_size for p in files if p.exists())
        limit = config.ARCHIVE_MAX_MB * 1024 * 1024
        for p in files:
            if total <= limit:
                break
            try:
                total -= p.stat().st_size
                p.unlink()
            except OSError:
                pass

    def restore_archive(self, archive_path: str | Path) -> list[dict]:
        """（备用）解开某个归档包，返回当时被压缩掉的消息列表。"""
        path = Path(archive_path)
        if not path.exists():
            return []
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]


if __name__ == "__main__":
    # 自测：塞 20 条消息触发压缩，观察摘要与归档文件
    memory = ChatMemory("selftest")
    memory.clear()
    for i in range(20):
        memory.add("user", f"第{i}个问题：关于项目进度和预算的细节，请说明清楚，越详细越好。")
        memory.add("assistant", f"第{i}个回答：目前进度正常，预算按计划执行，具体数字见附表{i}。")
    print("压缩前：", memory.stats())
    print("压缩结果：", memory.compress(force=True))
    print("压缩后：", memory.stats())
    print("摘要：", memory.data["summary"][:120])
