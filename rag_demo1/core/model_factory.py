"""
模型工厂
------------------------------------------------------------------
零基础说明：
  "工厂"就是一个统一发模型的地方。项目里很多地方都要用大模型（聊天、总结、
  压缩记忆、写报告）和嵌入模型（把文字变成向量）。如果每处都自己 new 一个，
  以后换模型就要改十几处。所以统一在这里造，其他地方只说"给我一个聊天模型"。

  本项目支持三种模型来源，由 .env 里的 LLM_PROVIDER 决定：
    dashscope —— 阿里云通义千问（默认，和 rag_2 一样）
    openai    —— 任何 OpenAI 兼容接口
    ollama    —— 本地 Ollama 模型
"""
import time
from functools import lru_cache
from typing import List

import config
from langchain_core.embeddings import Embeddings


# ---------------------------------------------------------------------------
# 嵌入模型包装：解决"一次最多送 10 段文本"的限制
# ---------------------------------------------------------------------------
class BatchedEmbeddings(Embeddings):
    """
    为什么需要这层包装？
      DashScope 的嵌入接口一次只允许 10 条文本，而一个 PDF 切块后可能有几十上百条。
      直接把一大串丢过去会报错。所以这里拆成小批，一批批送，失败自动重试。
    举例：48 段文本 → 拆成 10 + 10 + 10 + 10 + 8，共 5 次请求。
    """

    def __init__(self, inner: Embeddings, batch_size: int = 10, max_retry: int = 3):
        self._inner = inner
        self._batch_size = max(1, batch_size)
        self._max_retry = max_retry

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        vectors: List[List[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start:start + self._batch_size]
            vectors.extend(self._embed_with_retry(batch))
        return vectors

    def embed_query(self, text: str) -> List[float]:
        return self._inner.embed_query(text)

    def _embed_with_retry(self, batch: List[str]) -> List[List[float]]:
        last_error = None
        for attempt in range(self._max_retry + 1):
            try:
                return self._inner.embed_documents(batch)
            except Exception as e:          # 网络抖动、限流都可能失败，重试即可
                last_error = e
                if attempt < self._max_retry:
                    time.sleep(min(2 ** attempt, 8))   # 指数退避，避免瞬间打满限流
        raise RuntimeError(f"文本向量化失败：{last_error}")


# ---------------------------------------------------------------------------
# 聊天模型
# ---------------------------------------------------------------------------
@lru_cache(maxsize=4)
def get_chat_model(temperature: float | None = None):
    """返回聊天模型对象。temperature 不传时用配置里的默认值。"""
    temp = config.TEMPERATURE if temperature is None else temperature
    provider = config.LLM_PROVIDER

    if provider == "dashscope":
        if not config.DASHSCOPE_API_KEY:
            raise RuntimeError(
                "未配置 DASHSCOPE_API_KEY。请打开项目根目录的 .env 文件，"
                "把阿里云百炼的 Key 填到 DASHSCOPE_API_KEY= 后面。"
            )
        from langchain_community.chat_models.tongyi import ChatTongyi
        return ChatTongyi(
            model=config.CHAT_MODEL_NAME,
            dashscope_api_key=config.DASHSCOPE_API_KEY,
            temperature=temp,
        )

    if provider == "openai":
        if not config.OPENAI_API_KEY:
            raise RuntimeError("LLM_PROVIDER=openai，但 .env 里没有配置 OPENAI_API_KEY。")
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=config.CHAT_MODEL_NAME,
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL,
            temperature=temp,
        )

    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=config.CHAT_MODEL_NAME,
            base_url=config.OLLAMA_BASE_URL,
            temperature=temp,
        )

    raise RuntimeError(f"不支持的 LLM_PROVIDER：{provider}")


# ---------------------------------------------------------------------------
# 嵌入模型
# ---------------------------------------------------------------------------
@lru_cache(maxsize=2)
def get_embedding_model() -> Embeddings:
    provider = config.LLM_PROVIDER

    if provider == "dashscope":
        from langchain_community.embeddings import DashScopeEmbeddings
        inner = DashScopeEmbeddings(
            model=config.EMBEDDING_MODEL_NAME,
            dashscope_api_key=config.DASHSCOPE_API_KEY,
        )
        return BatchedEmbeddings(inner, batch_size=config.EMBEDDING_BATCH_SIZE)

    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings
        inner = OpenAIEmbeddings(
            model=config.EMBEDDING_MODEL_NAME,
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL,
        )
        return BatchedEmbeddings(inner, batch_size=config.EMBEDDING_BATCH_SIZE)

    if provider == "ollama":
        from langchain_ollama import OllamaEmbeddings
        return OllamaEmbeddings(
            model=config.EMBEDDING_MODEL_NAME,
            base_url=config.OLLAMA_BASE_URL,
        )

    raise RuntimeError(f"不支持的 LLM_PROVIDER：{provider}")


def embedding_signature() -> str:
    """
    嵌入模型指纹，例如 "dashscope:text-embedding-v4"。
    用途：向量库是按某个嵌入模型建的，换了嵌入模型两套向量就"语言不通"了，
    所以入库时把指纹记进清单，检索时比对，不一致就提醒用户重建知识库。
    """
    return f"{config.LLM_PROVIDER}:{config.EMBEDDING_MODEL_NAME}"


if __name__ == "__main__":
    # 自测：能打印出模型名和一句话回答，说明 Key 和网络都正常
    print("当前模型：", config.describe_model())
    print("回答：", get_chat_model().invoke("只回复：模型可用").content)
    print("向量维度：", len(get_embedding_model().embed_query("测试")))
