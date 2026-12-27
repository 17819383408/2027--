# 本地开源 RAG（Ollama）部署与真实模型验证记录

> 日期：2026-12-27 · 环境：Windows x64 · AMD Ryzen 7 5800H · NVIDIA GeForce RTX 3060 Laptop GPU（6144 MiB，驱动 546.30）· 32 GB RAM
> 结论：**本地 Ollama 在 GPU 上跑通（Vulkan 后端），qwen2.5:7b-instruct + bge-m3 真实端到端验证通过。**

## 1. 安装与模型

| 项 | 值 |
|---|---|
| Ollama | **0.40.26**，官方 `OllamaSetup.exe`（来自 `https://ollama.com/download/OllamaSetup.exe`，重定向至 GitHub releases），2,109,369,192 字节，SHA-256 `C9863BD8ABEBEE1EDC956B10513EE80E553E8A9E23C23B3B2BA342E9D4FFCD66`，Authenticode 有效签名 `CN=Ollama Inc.` |
| 安装方式 | 静默安装 `/VERYSILENT /SUPPRESSMSGBOXES /NORESTART` 到 `%LOCALAPPDATA%\Programs\Ollama` |
| 对话模型 | `qwen2.5:7b-instruct`（7.6B，Q4_K_M，4.68 GB），Ollama 库 |
| 嵌入模型 | `bge-m3:latest`（566.70M，F16，1.16 GB，embedding_length=1024），Ollama 库 |
| 配置 | `rag_demo1/.env`：`LLM_PROVIDER=ollama`、`CHAT_MODEL_NAME=qwen2.5:7b-instruct`、`EMBEDDING_MODEL_NAME=bge-m3`、`OLLAMA_BASE_URL=http://127.0.0.1:11434`、`OCR_ENABLED=0`、`TEMPERATURE=0.2`（已被 `rag_demo1/.gitignore` 忽略，不提交） |

## 2. GPU 兼容性问题与解决（未动驱动、未用 CPU 推理）

**现象**：Ollama 0.40.26 默认选择 CUDA 后端（日志 `library=CUDA compute=8.6 ... cuda_v12`），首次请求即失败：

```
llama-server process has terminated: exit status 0xc0000409: ...
CUDA error: device kernel image is invalid
current device: 0, in function ggml_cuda_kernel_can_use_pdl
cudaFuncGetAttributes(&attr, kernel)
```

`OLLAMA_DEBUG=1` 日志显示 CUDA 后端加载/分配模型正常，但预热执行阶段 `cudaFuncGetAttributes` 报 `device kernel image is invalid`（Ollama 内嵌 CUDA 内核与驱动 546.30 的组合问题）；qwen 与 bge-m3 均复现。

**解决**：改用 Ollama 自带的 **Vulkan GPU 后端**，显式禁用 CUDA 设备但保留 GPU：

```
CUDA_VISIBLE_DEVICES=-1 OLLAMA_LLM_LIBRARY=vulkan OLLAMA_VULKAN=1 ollama serve
```

- 日志显示 `inference compute ... library=Vulkan ... NVIDIA GeForce RTX 3060 Laptop GPU`，`offloaded 25/25 layers to GPU`（bge-m3）/ 全量 GPU 运行（qwen）；
- `/api/ps` 显示 `size_vram` ≈ 模型大小（qwen 约 4.34 GB VRAM / 5.16 GB 总占用；bge-m3 664 MB），`nvidia-smi` 显存占用由 ~1.9 GB 升至 ~5.5 GB，证实推理在 RTX 3060 上执行（非 CPU 回退）；
- **驱动 546.30 未改动、未重装**；Ollama 版本保持 0.40.26。

## 3. 真实模型验证结果

测试文件：`tests/test_e2e_local_ollama.py`（默认跳过；`OLLAMA_E2E=1` 启用），在临时 venv（Python 3.12.7，`requirements-dev.txt`）中针对本机 Ollama 运行；知识库/报告/会话均指向 pytest 临时目录，不写正式 `data/`。

| 用例 | 结果 |
|---|---|
| `get_chat_model()`（`ChatOllama`，`qwen2.5:7b-instruct`）真实调用并返回非空 | ✅（单次短生成约 18.9 s 含模型加载） |
| `get_embedding_model()`（`OllamaEmbeddings`，`bge-m3`）返回 1024 维向量 | ✅ |
| 知识库入库（`bge-m3` 真实嵌入）+ MD5 去重 + `stats` | ✅ |
| `RagService.answer` 真实检索+总结：命中事实（预算 1200 万、负责人 李明）并带出处 | ✅ |
| 拒答路径（将阈值临时调至 0.99 时无命中，不调用模型，返回未检索到） | ✅ |
| 记忆压缩（`ChatMemory.compress(force=True)` 真实摘要 ≤300 字 + gzip 归档） | ✅ |
| 报告：`markdown_to_pdf` 生成合法 PDF 字节头 | ✅ |
| 额外：`RagService.write_report` 真实生成 629 字 Markdown 报告并转 PDF（5174 字节） | ✅（36.3 s） |
| Streamlit UI headless 启动（`rag_demo1/app.py` 在 Ollama 配置下，端口 8591） | ✅ HTTP 200 |

**真实 E2E 结果**：`4 passed in 150.78s`。

**观察**：默认 `SCORE_THRESHOLD=0.15` 下，与知识库无关的问题（火星殖民地土壤酸碱度）经 bge-m3 仍得到 1 条片段（相关度 0.273），说明默认阈值对 bge-m3 偏低、拒答分支通常不会触发；未擅自修改阈值，建议后续按真实数据调参（如 0.4~0.6）并补充测试。

## 4. 限制与说明

- OCR 仅支持 DashScope 云端；本地模式 `OCR_ENABLED=0`，扫描版 PDF 无文字层时不会被识别。
- 切换嵌入模型需重建知识库（`embedding_mismatch` 告警）。
- GPU 模式使用 Vulkan 后端（因 CUDA 0.40.26 与驱动 546.30 不兼容）；每次启动 Ollama 服务需设置 `CUDA_VISIBLE_DEVICES=-1 OLLAMA_LLM_LIBRARY=vulkan OLLAMA_VULKAN=1`。
- 按用户要求验证结束后不保留模型：清理阶段执行 `ollama rm` 并停止服务；`rag_demo1/.env` 保留。
