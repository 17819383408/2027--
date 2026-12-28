"""真实本地 Ollama 端到端测试（默认跳过；仅当 OLLAMA_E2E=1 时运行）。

要求：
- 本地 Ollama 在 http://127.0.0.1:11434 运行（GPU：Vulkan 后端），已拉取
  qwen2.5:7b-instruct（对话）与 bge-m3（嵌入）；
- 所有知识库/报告/会话数据写入 pytest 临时目录，不污染仓库 data/。
"""
from __future__ import annotations

import os

import pytest

# 必须在导入 config 前写入，避免 dotenv 覆盖；config 首次导入时会读取 .env
E2E = os.environ.get("OLLAMA_E2E", "") == "1"
if E2E:
    os.environ["LLM_PROVIDER"] = "ollama"
    os.environ["CHAT_MODEL_NAME"] = os.environ.get("OLLAMA_CHAT_MODEL", "qwen2.5:7b-instruct")
    os.environ["EMBEDDING_MODEL_NAME"] = os.environ.get("OLLAMA_EMBED_MODEL", "bge-m3")
    os.environ["OLLAMA_BASE_URL"] = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    os.environ["OCR_ENABLED"] = "0"

pytestmark = pytest.mark.skipif(not E2E, reason="set OLLAMA_E2E=1 to run real local Ollama tests")


def _api_alive() -> bool:
    import urllib.request

    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


@pytest.fixture(scope="module")
def ollama_env(tmp_path_factory):
    if not E2E:
        pytest.skip("OLLAMA_E2E not enabled")
    if not _api_alive():
        pytest.skip("local Ollama server is not reachable on 127.0.0.1:11434")
    # 重新加载 config 使其读取 OLLAMA_E2E 设置的模型配置
    import importlib

    import config

    importlib.reload(config)
    root = tmp_path_factory.mktemp("local_ollama_e2e")
    return config, root


class TestModelFactoryReal:
    def test_chat_model_and_embedding(self, ollama_env):
        _, _ = ollama_env
        from core.model_factory import get_chat_model, get_embedding_model

        chat = get_chat_model(temperature=0.1)
        msg = chat.invoke("只回复两个字：可用")
        text = msg.content if hasattr(msg, "content") else str(msg)
        assert isinstance(text, str) and text.strip()
        emb = get_embedding_model().embed_query("测试中文向量一句话")
        assert isinstance(emb, list) and len(emb) == 1024


class TestKnowledgeBaseReal:
    def test_add_answer_and_refuse(self, ollama_env, tmp_path, monkeypatch):
        config, _ = ollama_env
        from core.kb_store import KnowledgeBaseManager
        from core.rag_service import RagService

        # 把知识库根指向测试临时目录，绝不写正式 data/
        root = tmp_path / "kb_root"
        root.mkdir()
        monkeypatch.setattr(config, "KB_ROOT", root)

        kbm = KnowledgeBaseManager(root)
        monkeypatch.setattr(RagService, "__init__", _rag_init_with_kb(kbm))
        kb = kbm.create_kb("本地E2E库")

        fact_text = (
            "蓝鲸项目的总预算为1200万元，项目负责人是李明，交付日期是2027年3月31日。"
            "项目代号为蓝鲸七号。"
        )
        r1 = kbm.add_file(kb["id"], "项目纪要.txt", fact_text.encode("utf-8"), 200, 20)
        assert r1["status"] == "ok", r1
        assert r1["chunks"] >= 1
        # 幂等去重
        r2 = kbm.add_file(kb["id"], "副本.txt", fact_text.encode("utf-8"), 200, 20)
        assert r2["status"] == "duplicate"
        stats = kbm.stats(kb["id"])
        assert stats["file_count"] == 1

        from langchain_core.prompts import PromptTemplate

        svc = RagService.__new__(RagService)
        svc.kb = kbm
        svc.summarize_prompt = PromptTemplate.from_template(config.read_prompt("rag_summarize_prompt.txt"))
        svc.report_prompt = PromptTemplate.from_template(config.read_prompt("report_prompt.txt"))
        res = svc.answer("蓝鲸项目的总预算和负责人是谁？", [kb["id"]], k=4)
        assert res["hit_count"] > 0 and res["sources"], res
        joined = res["answer"]
        assert ("1200" in joined) or ("预算" in joined)
        assert ("李明" in joined) or ("负责人" in joined)

        # 无命中问题：真实 bge-m3 下不相关查询余弦相似度约 0.3-0.4（高于默认阈值 0.15），
        # 因此默认阈值下不会走拒答分支；这里把阈值临时调高来验证拒答路径（不调用模型）。
        old_threshold = config.SCORE_THRESHOLD
        try:
            config.SCORE_THRESHOLD = 0.99
            res2 = svc.answer("火星殖民地的土壤酸碱度是多少？", [kb["id"]], k=4)
            assert res2["hit_count"] == 0
            assert "未检索到" in res2["answer"]
        finally:
            config.SCORE_THRESHOLD = old_threshold
        # 记录默认阈值下真实相似度的观察值，便于后续评估阈值是否应调高
        default_hits = svc.answer("火星殖民地的土壤酸碱度是多少？", [kb["id"]], k=4)
        print(f"[observe] default threshold=0.15 unrelated query hit_count={default_hits['hit_count']} "
              f"scores={[round(s['score'],3) for s in default_hits['sources']]}")


def _rag_init_with_kb(kbm):
    def init(self):
        self.kb = kbm
        import config as cfg
        from langchain_core.prompts import PromptTemplate

        self.summarize_prompt = PromptTemplate.from_template(cfg.read_prompt("rag_summarize_prompt.txt"))
        self.report_prompt = PromptTemplate.from_template(cfg.read_prompt("report_prompt.txt"))

    return init


class TestMemoryAndReportReal:
    def test_memory_compress_real(self, ollama_env, tmp_path, monkeypatch):
        config, _ = ollama_env
        from core.memory import ChatMemory

        monkeypatch.setattr(config, "HISTORY_DIR", tmp_path / "hist")
        monkeypatch.setattr(config, "ARCHIVE_DIR", tmp_path / "hist_archive")
        (tmp_path / "hist").mkdir()
        (tmp_path / "hist_archive").mkdir()
        m = ChatMemory("e2e_user")
        for i in range(10):
            m.add("user", f"第{i}轮：我在整理蓝鲸七号项目的资料，预算1200万元。")
            m.add("assistant", f"第{i}轮回复：记录项目预算为1200万元，负责人李明。")
        info = m.compress(force=True)
        assert info and info["compressed_messages"] > 0
        assert len(m.data["summary"]) <= config.SUMMARY_MAX_CHARS
        assert len(m.data["messages"]) == config.MEMORY_KEEP_RECENT
        assert list((tmp_path / "hist_archive").glob("*.gz"))

    def test_report_pdf_real(self, ollama_env, tmp_path, monkeypatch):
        config, _ = ollama_env
        from core.report_pdf import markdown_to_pdf

        md = "# 本地模型验证报告\n\n## 一、摘要\n本报告由本地 qwen2.5:7b-instruct 生成。\n\n| 项 | 值 |\n|---|---|\n| 模型 | qwen2.5 |"
        out = markdown_to_pdf(md, "本地模型验证", tmp_path / "reports")
        assert out.exists() and out.read_bytes()[:5] == b"%PDF-"
