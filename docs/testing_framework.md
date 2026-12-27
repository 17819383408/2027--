# 测试框架说明

> 状态：已落地离线测试框架（pytest + Hypothesis + pytest-cov + CI 工作流）。当前 106+ 项离线测试通过；Rattle 等价测试为可选。

## 1. 设计目标

- **离线可重复**：不联网、不需要 `DASHSCOPE_API_KEY`；第三方依赖缺失时由 `tests/conftest.py` 提供最小桩（真实包存在时优先用真实包）。
- **隔离**：所有路径经 `tmp_config` 夹具重定向到 pytest 临时目录，不写工作区 `data/`、`chat_history/`。
- **分层**：
  - `tests/test_utils.py`：`core/utils.py` 纯函数（PDF 导出意图、清屏指令、导出目标选择、公式归一化/LaTeX→纯文本，含 Hypothesis 属性测试）。
  - `tests/test_memory.py`：会话持久化、压缩阈值、归档（gzip 读取/按天清理）、摘要失败回退、历史预算。
  - `tests/test_model_factory.py`：`BatchedEmbeddings` 分批与重试、配置签名、provider 错误分支。
  - `tests/test_kb_store.py`：`KnowledgeBaseManager` 建库/入库/MD5 去重/删除（FakeStore）/预览/搜索阈值/`_safe_name`/`_md5_hex`。
  - `tests/test_loaders.py`：TXT/MD 编码探测、PDF 页号与空页跳过（FakeReader）。
  - `tests/test_rag_service.py`：`build_context` 预算/截断/来源定位；无命中不调用模型；有命中组装 answer+sources。
  - `tests/test_rattle_kernel.py`：可选 Rattle 内核等价测试（见 `docs/rattle_adoption.md`）。
- **CI**：`.github/workflows/ci.yml`——Ubuntu + Windows × Python 3.10/3.12 跑 `pytest -m "not e2e"` 与覆盖率；ruff 告警不阻塞；Rattle 步骤占位。
- **标记**：`unit`（现有测试均为离线单元测试）；`e2e` 留给需真实密钥的网络测试（未实现，默认不跑）。

## 2. 运行方式

```bash
pip install -r requirements-dev.txt
python -m pytest -q                   # 全部离线测试（默认）
python -m pytest -q --cov=core --cov-report=term-missing
RATTLE_BIN=<kernel.exe> python -m pytest -q tests/test_rattle_kernel.py   # 可选
```

本机（无系统 Python/真实依赖）使用临时便携 Python 3.12.7 运行：`106 passed`；设置 `RATTLE_BIN` 后 Rattle 等价测试 `1 passed`。

## 3. 现状边界（如实记录）

- 本机未安装真实 LangChain/Chroma/Streamlit 等依赖，测试在 `tests/conftest.py` 的极简桩上运行（`PromptTemplate/班模型/Chroma/TextSplitter/PdfReader` 等）；已在 CI 配置真实依赖安装，但真实环境下测试的通过情况尚未在本地验证。
- 工作区 `core/` 是**未合入 PR #1 的基线版本**；测试按基线行为断言（如摘要上限 `*2`、归档同秒覆盖、删除异常被吞、重试无显式 sleep 等），因此与 PR #1 的修复并不对应。合并 PR #1 后应同步更新相应断言。
- 未覆盖：真实 LLM/Embedding/OCR 调用、`app.py` UI（Streamlit AppTest/Playwright）、`report_pdf.py` 的 PDF 渲染字节校验、`core/agent.py` 流式事件（需更完整的 langchain 桩）、`core/ocr.py`。
- 覆盖率数字未在本地生成（缺 `pytest-cov` 运行时完整依赖）；CI 会输出。

## 4. 参考实践

- pytest 官方文档：https://docs.pytest.org/en/stable/
- Hypothesis：https://hypothesis.readthedocs.io/
- LangChain 测试指南：https://python.langchain.com/docs/contributing/testing/
- GitHub Actions Python CI：https://github.com/actions/setup-python
- Rattle 官方发布与风险声明：https://github.com/rattle-foundation/rattle/releases/tag/v0.1.0-preview.3

## 5. 执行结果与后续补充（2026-12-27 更新）

- **真实依赖环境（临时 venv，Python 3.12.7，requirements-dev.txt 全量安装）**：`python -m pytest -q tests` => **153 passed, 1 skipped**（skip 是可选 Rattle 等价测试，未设置 RATTLE_BIN）。
- **覆盖率**：`--cov=rag_demo1/core` 总覆盖率 **87%**（agent 81%，kb_store 80%，loaders 87%，memory 94%，model_factory 87%，rag_service 85%，report_pdf 97%，utils 88%；ocr 通过既有离线测试覆盖，其余未覆盖为自测入口/网络分支）。
- **本轮新增/加强的测试模块**：`test_agent_core.py`（mock create_agent 流式事件、_CTX 每轮清空、工具函数）、`test_report_pdf.py`（真实 reportlab 输出 PDF 字节/中文/表格）、`test_ocr.py`（开关与失败路径，不触网）、`test_loaders.py`（真实 docx 生成与解析）、`test_model_factory.py`（provider 分支假模块）、`test_memory.py`（归档读取/同秒去重/clear）、`test_kb_store.py`（跨库切片身份去重、add_file 失败回滚）、`test_rag_service.py`（预算截断/跳过）。
- **已修复并对齐测试的基线缺口**：`build_context` 预算不足时由 `break` 改为截断/跳过（新增 `MIN_SNIPPET_KEEP`）；跨库去重由 `content[:80]` 改为 `file_id+chunk_index`/内容哈希；`utf-8-sig` 解码优先消除 BOM；`add_file` 原件/清单落盘失败回滚向量。
- **未完成（如实）**：Rattle `prove` 仅在 Linux CI 可跑（本地 Windows 无法证明）；`.github/workflows/ci.yml` 的推送等待 gh token 获得 `workflow` scope；E2E 真实 DashScope 测试因无 Key 未执行。
## 6. 最终验证（2026-12-27 更新）

- **本地真实依赖 venv（Python 3.12.7，requirements-dev.txt 全量安装）**：`python -m pytest -q tests` => **153 passed, 1 skipped**（skip 为未设置 RATTLE_BIN 的可选 Rattle 等价测试）。
- **GitHub Actions（fork `wgm66/2027--`，run `52063527594`，commit `c9da399`）**：**success**。矩阵 `test`：ubuntu-latest 3.10/3.12、windows-latest 3.10/3.12 全部通过；`rattle` job 通过：`cargo-rattle check`、`cargo-rattle prove`（日志：`Proved reliability_kernel, reliability_kernel_main (11 steps, 8.6s)`）、`cargo-rattle build`，并在安装 pytest 后通过 `tests/test_rattle_kernel.py` 等价测试。
- **覆盖率（本地真实 venv）**：`--cov=rag_demo1/core` 总覆盖率约 87%（修复后最终值以 `pytest --cov` 输出为准）。
- **注意事项**：Rattle 证明依赖 Linux CI（Windows 包 `cargo-rattle prove` 被官方禁用）；`rattle/reliability_kernel/src/main.rt` 已改为无循环、无 `Command` 的闭式 kernel 以便证明闭合。
- **仍未做**：真实 DashScope 端到端测试（无 API Key）；未合并 PR #2（等待上游维护者审阅）。