# xhs-rag · 小红书收藏夹 RAG

把本人小红书账号里收藏 / 点赞过的**图文与视频笔记**采集到本机，经 OCR 与语音转写转成可检索文本，
再通过「向量 + 关键词」混合检索和带引用的 LLM 问答，把只进不出的收藏夹变成一个**能问、能查、能回溯原帖**的本地个人知识库。

当前样本：**91 篇笔记 · 574 张图片 · 21 个视频 · 约 300 个文本块**；50 条人工标注评测集上混合检索 **Recall@5 0.968 / MRR@10 0.946 / nDCG@5 0.942**；负例拒绝率 **7/8**。

> 合规边界：仅采集本人账号的收藏内容，低频访问、不外传、不商用。
> 隐私边界：检索链路全部本地模型（bge-m3 + bge-reranker）；`.env`、登录态、原始媒体、数据库、Markdown vault 全部 gitignore，不入库。

---

## 目录

- [1. 背景：收藏夹为什么需要一个 RAG](#1-背景收藏夹为什么需要一个-rag)
- [2. 需求](#2-需求)
- [3. 系统设计](#3-系统设计)
- [4. 技术栈](#4-技术栈)
- [5. 关键设计决策](#5-关键设计决策)
- [6. 工程难题与解决](#6-工程难题与解决)
- [7. 评测与实测数据](#7-评测与实测数据)
- [8. 快速开始](#8-快速开始)
- [9. 命令与接口](#9-命令与接口)
- [10. 目录结构](#10-目录结构)
- [11. 已知限制](#11-已知限制)

---

## 1. 背景：收藏夹为什么需要一个 RAG

小红书收藏夹是典型的「只收不看」：

| 问题 | 具体表现 |
|---|---|
| **没有检索** | 只有按时间排列的卡片流，不能全文搜索，更不能问「收藏里有没有关于 X 的」 |
| **信息锁在非文本形态** | 菜谱类笔记的正文往往只有标题和几句感慨，真正的用量、步骤、火候**都在图片里**；视频笔记的口播/字幕不是可直接检索的文本 |
| **找不到出处** | 即使记得「收藏过一篇讲某道菜的」，也翻不回去，或者翻回去了找不到具体是哪一步 |

所以需求不是「把收藏夹抓下来」，而是**把图片和视频里的信息变成可检索文本，并且回答可以点回原帖**。

**为什么是 RAG 而不是直接问大模型**：收藏内容属于个人私有语料，通用模型不知道；且菜谱 / 育儿 / 生活技巧类回答一旦编造用量或步骤，代价比「不知道」更高。因此答案必须**只依据检索到的收藏片段**，并带可点击的 `[n]` 引用。

---

## 2. 需求

### 功能需求

| 需求 | 实现 |
|---|---|
| 用本人账号登录并保持登录态 | Playwright 扫码登录，`storage_state` + 持久化浏览器目录 |
| 收藏列表同步与笔记详情采集 | 增量同步、断点续传、限速与验证码冷却 |
| 图片文字提取 | RapidOCR 本地引擎；复杂图片可降级云端 OCR（可配置） |
| 视频内容提取 | ffmpeg 抽帧 + OCR；ASR 转写（本地 SenseVoiceSmall / 云端 Qwen3-ASR） |
| 原始内容落盘 | Markdown（Obsidian 可直接打开），图片 / 视频本地归档 |
| 语义检索 | bge-m3 向量 + jieba BM25 稀疏检索，RRF 融合；LanceDB 存储 |
| 带引用的 LLM 问答 | SSE 流式输出，事实陈述带 `[n]` 角标，点击跳转对应笔记卡片 |
| 多入口 | Web UI（移动端优先，局域网手机可访问）/ CLI / MCP server / 多步 Agent |
| 长期记忆 | 对话记录 → 摘要轨（`memory_digests`）+ 用户画像轨（`profile_entries`） |
| 运维能力 | 定时增量同步、同步健康面板、失败告警、调试模式错误落盘 |

### 非功能需求

| 维度 | 要求 | 做法 |
|---|---|---|
| **隐私** | 收藏内容与检索不出本机 | 检索模型（bge-m3）与重排模型本地推理；只有显式启用云端 OCR/ASR 或 LLM 问答时才出网 |
| **成本** | 个人项目，尽量零成本 | 主链路本地模型；云端链路只用于 LLM 生成，且带月度预算上限（`budget.monthly_limit`） |
| **稳定** | 失败可重试、可观测 | 采集幂等（按 note_id 去重）、同步记录 `sync_runs`、失败写告警、LLM / OCR 失败均优雅降级 |
| **可恢复** | 中途中断不丢进度 | 采集与转写逐条落库；检索结果带 LRU 缓存 |
| **风控与合规** | 不触发平台风控 | 只采本人账号；列表滚动 / 详情间隔随机抖动；验证码冷却 |
| **可评估** | 结论有数据支撑 | 固定评测集 + 四个评测脚本（检索 / 回答 / RAGAS / Agent 行为），脚本复用生产组件 |

---

## 3. 系统设计

### 3.1 总体架构

```
                     ┌────────────────────┐
                     │ 小红书收藏夹（本人） │
                     └─────────┬──────────┘
                               │ Playwright 扫码登录（持久化登录态 + Cookie 恢复）
                               ▼
  采集层   ┌──────────────────────────────────────────┐
           │ collect 列表（增量/断点）→ detail → 媒体下载 │  限速 / 冷却 / 去重
           └────────────────────┬─────────────────────┘
                                ▼
  处理层   ┌───────────────┬──────────────────────────┐
           │ 图片 → OCR    │ 视频 → 抽帧 OCR + ASR     │
           │（本地优先+降级）│（本地优先 + 云端降级）      │
           └───────┬───────┴───────────┬──────────────┘
                   ▼                   ▼
              Markdown Vault（Obsidian 可直接打开）
                   │
                   ▼
  索引层   chunk 切分（清洗 OCR 噪声）→ bge-m3 向量 → LanceDB
                   │                       └→ jieba BM25（内存稀疏索引）
                   ▼
  检索层   query → 向量召回 + BM25 → RRF 融合 → 同笔记补全 → 低置信判定
                   │
                   ▼
  生成层   LLM 回答（带 [n] 引用，SSE 流式）
                   │
                   ▼
  ┌────────────┬───────────┬────────────┬──────────────┐
  │ Web UI     │ CLI       │ MCP server │ Agent（多步） │
  └────────────┴───────────┴────────────┴──────────────┘
```

### 3.2 模块划分

| 层 | 位置 | 职责 |
|---|---|---|
| 认证 | `src/xhs_rag/auth/` | 扫码登录、登录态检查、`storage_state` 持久化 |
| 采集 | `src/xhs_rag/crawler/` | 列表滚动翻页、详情页解析、图片/视频下载、stealth 脚本 |
| 处理 | `src/xhs_rag/process/` | `ocr.py`（RapidOCR 本地 + 云端混合、共享引擎）、`video.py`（抽帧 + ASR） |
| 索引 | `src/xhs_rag/index/` | `chunk.py` 切分与噪声清洗、`embedding.py` 本地/远程 embedding、`bm25.py`、`indexer.py` 建表、`retriever.py` 混合检索与重排 |
| 生成 | `src/xhs_rag/qa/` | `answer.py`：系统提示、`[n]` 引用注入、低置信提示、LLM 调用与降级 |
| Agent | `src/xhs_rag/agent.py` | LangGraph 状态机（`llm → tools → 条件路由`），只读工具：search / ask / read_note / stats |
| 记忆 | `src/xhs_rag/memory.py` | 对话采集、离线 digest（摘要 + 画像）、`recent_context` 注入 |
| 存储 | `src/xhs_rag/store/` | SQLite schema 与访问层、同步记录、评测结果表 |
| 服务 | `src/xhs_rag/serve/server.py` | 标准库 `http.server` 实现的 Web UI 与 API（零额外依赖） |
| 对外协议 | `src/xhs_rag/mcp_server.py` | MCP stdio server：search / ask / agent / stats |
| 运维 | `src/xhs_rag/schedule.py`、`notify.py` | Windows 计划任务注册、失败告警（日志 + 落盘 + 桌面通知） |

### 3.3 数据模型

| 存储 | 内容 |
|---|---|
| SQLite（`data/xhs.db`，WAL） | `notes` / `images` / `videos`（采集与处理状态）、`sync_runs`（同步记录）、`dialog_log`、`memory_digests`、`profile_entries`、`eval_cases` / `eval_results` |
| LanceDB（`data/lancedb`） | `xhs_notes` 向量表：chunk 文本、1024 维 bge-m3 向量、`note_id` 等元数据 |
| 文件系统 | `vault/` 每篇笔记一个 Markdown；`data/images`、`data/videos` 原始媒体；`data/models` 本地模型 |
| 评测集（`data/eval`） | 50 条标注问题（含多跳与负例），不入公开仓库 |

### 3.4 一次问答的完整链路

1. 用户提问 → 向量化（bge-m3，查询侧 CPU）→ LanceDB cosine 召回头部候选
2. jieba 分词 → BM25 打分 → 与向量结果做 **RRF 融合**（`concat` 口径，k=60）
3. **同笔记补全**：命中某笔记的任一块后，把该笔记其余块（配置上限 3 条）一起带入候选
4. **低置信判定**：dense top-1 距离 > 阈值（默认 0.95）时给结果打 `low_confidence` 标记
5. 拼装系统提示与片段 → LLM 流式生成 → 正则校验引用编号 → 返回 `[n]` 可点击引用的回答
6. 对话追加到 `dialog_log`（不阻塞回答）；离线 digest 将其压缩为摘要 / 画像，供后续轮次作为「背景注记」注入

---

## 4. 技术栈

| 层 | 选型 | 选择理由 |
|---|---|---|
| 采集 | **Playwright** + 自写 `stealth.min.js` | 需要真实浏览器执行 JS、处理扫码登录；相比纯 HTTP 抓取更接近真人行为，降低风控 |
| 图片 OCR | **RapidOCR（ONNX Runtime）** 本地 + 云端 API 可选降级 | 本地零成本、离线可用；复杂图片走云端更高的识别质量 |
| 视频 | **ffmpeg** 抽帧 + ASR（SenseVoiceSmall / Qwen3-ASR） | 收藏视频多为口播菜谱，语音转写 + 关键帧 OCR 双通道覆盖 |
| 文本切分 | 自写 chunker | 小红书正文短（整篇入库优于硬切）；对 OCR 噪声（定位标记、乱码行）在切分时清洗 |
| Embedding | **bge-m3**（本地，1024 维） | 中文语义检索强、长文本友好；查询与文档同空间，支持本地部署 |
| 稀疏检索 | **jieba** 分词 + BM25 | 关键词型查询（菜名、食材名）向量召回不稳，需要词面匹配兜底 |
| 融合 | **RRF**（Reciprocal Rank Fusion） | 不依赖两路分数量纲，参数少、鲁棒；`concat` 口径经对照实验选出 |
| 向量库 | **LanceDB** | 嵌入式列式存储，无需独立服务；支持 cosine 距离与元数据过滤 |
| 重排 | bge-reranker（base / v2-m3） | 已实现且可配置；经 50 条对照实验后生产默认关闭（见 §5） |
| 回答 LLM | OpenAI 兼容接口（DeepSeek / 本地 Ollama） | 统一走 `requests`，无额外 SDK 依赖；温度 0.2，关闭思考链以降延迟与成本 |
| Agent 编排 | **LangGraph** `StateGraph` | 显式状态机比 `while` 循环可审计；节点级重试与检查点扩展位 |
| MCP | `mcp`（v1 `FastMCP`）+ stdio | 把检索 / 问答暴露给任意支持 MCP 的 AI 客户端 |
| Web 服务 | Python 标准库 `http.server`（ThreadingHTTPServer） | 零额外运行时依赖，单机部署简单；SSE 流式输出手写实现 |
| 配置 | YAML + `.env` | `config.example.yaml` 带默认值与注释，`config.yaml` 本地覆盖且不入库 |
| 测试与评测 | 独立脚本 + 固定评测集 | 检索（Recall/MRR/nDCG）、回答、RAGAS 四指标、Agent 行为断言 |

---

## 5. 关键设计决策

| # | 决策 | 备选 | 结论与依据 |
|---|---|---|---|
| 1 | **混合检索而非纯向量** | dense only | 50 条评测集：dense R@5 0.929 / MRR 0.921 / nDCG 0.896 → hybrid **0.968 / 0.946 / 0.942**，三项均提升 |
| 2 | **生产关闭 rerank** | 常开 / 换 v2-m3 | v2-m3@400 是唯一在 MRR 上胜出的配置（+1.2pp），但 Recall −0.6pp、nDCG −1.0pp，且单查询 22s（CPU）；对「top-5 全部喂 LLM、宁滥勿缺」的目标不划算。数据见 §7 |
| 3 | **查询侧用 CPU，索引侧可用 GPU** | 全 GPU | `serve` 常驻进程省显存；embedding 设备分离：`device: auto`（索引）/ `query_device: cpu`（查询） |
| 4 | **整篇入库 + 长文才切** | 固定滑窗 | 小红书正文通常 < 800 字，硬切会打断语义；`chunk.strategy: auto`，超过 800 字才按 800/100 重叠切分 |
| 5 | **同笔记补全** | 只返回单个 chunk | 配方类笔记的用量常落在图片 OCR 块里，单块召回会丢上下文；命中一块则带出该笔记其余块（上限 3） |
| 6 | **引用可验证** | 让 LLM 自由总结 | 回答中的 `[n]` 由代码按检索片段编号注入，前端可点击跳转到对应笔记卡片；系统提示明确禁止编造引用 |
| 7 | **双轨长期记忆** | 只存全文历史 | `dialog_log` 保留原文，`memory_digests` 存摘要，`profile_entries` 存画像；采集在线零成本，加工离线批量做，失败可重试 |
| 8 | **Agent 只读最小权限** | 给 Agent 全部能力 | 工具集仅有 search / ask / read_note / stats；同步、删索引等写操作不暴露，决策循环不可控但副作用可控 |
| 9 | **配置默认值即最佳实践** | 让用户自己调 | `config.example.yaml` 的候选池、RRF、低置信阈值等默认值均来自实测标定，并写明标定数据与反例 |

---

## 6. 工程难题与解决

### 6.1 登录态被服务端"登出"

- **现象**：扫码登录成功，过一段时间同步时报未登录；持久化浏览器目录里的 `Cookies` 库为空。
- **定位**：抓包与检查 SQLite cookie 库发现，小红书会下发删除指令清掉 `web_session`——只靠 persistent profile 等于把登录态交给服务端控制。
- **解决**：登录成功后把 `storage_state.json` 另存一份；每次启动浏览器（`crawler/browser.py`）先注入这份 cookie 副本，再走持久化 profile。同时固定浏览器 profile 目录（设备指纹稳定）。
- **结果**：多次同步不再无故掉登录；掉线时也有冷却与提示。

### 6.2 非文本内容变成可检索文本

- **问题**：收藏里最值钱的是图片里的步骤 / 用量和视频里的口播，文本-only 的 RAG 等于没做。
- **做法**：
  - 图片走 RapidOCR（ONNX，本地）；识别置信度低或版面复杂的图片可配置走云端 OCR 降级；
  - 视频用 ffmpeg 抽帧后的关键帧 OCR + ASR 转写，两路文本合并写入该笔记的 Markdown；
  - OCR 结果清洗：剔除视频帧里的 `<|LOC_n|>` 定位标记、纯 emoji 行与纯字母乱码行，保留数字与中英混排内容。
- **结果**：91 篇笔记 / 574 图 / 21 视频 → 约 300 个可检索 chunk；`vault/` 中的 Markdown 在 Obsidian 里可直接阅读。

### 6.3 检索质量：先用数据证伪，再决定要不要 rerank

- **问题**：单靠 bge-m3 向量对菜名、食材名这类关键词查询召回不稳。
- **解决**：加 jieba BM25 + RRF 融合；用 50 条评测集（语义 19 / 关键词 14 / 多跳 5 / 负例 8 / 歧义 4）对照三种模式。
- **结果**：hybrid 比 dense 三项全胜（0.968 / 0.946 / 0.942 vs 0.929 / 0.921 / 0.896）。
- **反向结论（同样有数据）**：重排模型确实能提升 MRR——bge-reranker-v2-m3 在窗口 400 时 MRR 0.958（+1.2pp），但 Recall@5 掉 0.6pp、nDCG 掉 1.0pp，且 CPU 单查询 22s（GPU 0.98s）。对一个「9 篇候选全部喂 LLM」的个人库，**召回比头部排序更重要**，因此生产保持 `rerank.enabled: false`，把选择权留给配置项。

### 6.4 负例硬答：整条链路的"相不相关"判断失效

这是本项目最隐蔽的一个问题，值得单独写：

- **现象**：关掉 rerank 之后，对「宝宝发烧怎么物理降温」这类**库里根本不相关**的问题，模型会一本正经地编出答案，还带上 13 个伪造引用。
- **定位**：
  1. 原 CRAG-lite 自评依赖 `top_score`（重排分数）；rerank 关闭后 `_search_once` 的 `top_score` 恒为 `None`，低置信判断永远不触发；
  2. 此时下游的 `score` 是 RRF 分数按 top-1 归一化的结果——**top-1 恒为 1.0，没有绝对量纲**，无法判断「这条结果到底像不像」；
  3. 评测脚本只统计正例的 Recall/MRR/nDCG，8 条负例从未进入验收口径，问题因此长期未被发现。
- **解决**（两条互补，而不是一个硬阈值）：
  1. **提示层**：系统提示加入「作答前自检」——同领域 ≠ 能回答；禁止先写自己的知识再贴片段编号；拒答时不得推荐外部搜索词；
  2. **信号层**：新增配置 `retrieval.crag.dense_low_conf_dist`（默认 0.95），用 LanceDB 的 dense top-1 距离（越小越相似）作为低置信判据，命中则给结果打 `low_confidence`，在消息中追加低置信系统提示。
- **结果**：负例拒答从 0/8 提升到 **7/8**，同时正例作答 8/9（唯一误拒是一个措辞边界 case，为避免过拟合评测集而停止微调）。
- **阈值为什么是 0.95 而不是 0.85**：50 条实测 dense top-1 距离：正例 0.390–0.890，负例 0.592–1.087——**单阈值本就不可分**。试过 0.85，反而把 0.890 / 0.882 这类"比部分负例还像负例"的正例一并标记，正例通过率从 5/5 掉到 3/5 而对负例毫无改善。0.95 只兜底极端情况，对正例零误伤。
- **结论**：单阈值无法胜任语义边界判定，必须是「提示自检为主 + 距离标记为辅」的组合。

### 6.5 长期记忆：LLM 不可用时不能消费对话轮次

- **现象**：验收「LLM 不可用时 digest 不影响主流程且不丢数据」时发现：把 LLM 指向不可用地址，`run_digest` 返回 `errors: 0`，但 `pending_rounds` 从 4 变成 0——**数据被永久消费**。
- **定位**：摘要与画像两趟 LLM 调用各自 `try/except` 后只打 warning，异常不会冒到 `run_digest` 的外层 `except`；于是「没有产出」被当成了「处理成功」，照常 `mark_digested`。这与此处注释「失败不 mark，下次重试」的意图直接矛盾。
- **解决**：改用产出信号判定——一个块既没生成摘要也没生成画像，即视为失败：`errors += 1` 且**不 mark**。
- **验证**：坏 LLM（不可达地址）下 `errors=2` 且 `pending` 6 → 6 不变；换回真 LLM 后同一批数据 `errors=0` 且 `pending` 6 → 0。
- **附带**：幂等验证——同一批数据二次 digest 不产生新摘要/画像。

### 6.6 OCR 引擎重复加载与 Windows 线程陷阱

- **现象**：同一进程内连续 OCR，第二张图还要 10 秒左右。
- **定位**：`ocr_image_to_query` 每次调用都新建 `OcrEngine`，而 RapidOCR 引擎加载要 3–15 秒；同时 Web 服务启动时的预热函数把实例创建在局部变量里，**预热完全无效**。
- **解决**：新增进程级共享引擎 `shared_ocr_engine()`（双检查锁），Web / MCP / CLI 三处统一走它；`_load_rapid` 加锁防止并发重复初始化。
- **结果**：同进程第二次 OCR **10.6s → 2.1s**。
- **同一类坑（Windows 专属）**：
  - worker 线程首次 `import torch` / 加载模型会死等不返回 → 模型预热必须放在主线程、服务启动阶段完成；
  - MCP 走 stdio，stdout 只能承载 JSON-RPC → 把日志输出全部改道 stderr，否则客户端解析失败。

### 6.7 GPU 加速与批大小标定

- **做法**：把 torch 从 CPU 版换到 CUDA 版（版本号对齐 `2.14.0+cu130`，只换 build 后缀，避免连带降级）；embedding 索引侧使用 CUDA + fp16，查询侧保持 CPU（常驻进程省显存）。
- **标定**：512 条 × 多个批大小实测吞吐：**GPU 532 chunk/s vs CPU 146 chunk/s**（约 3.6×）；`batch_size=64` 对 GPU 与 CPU 都是最优，更大（128/256）反而因长文本 padding 掉速 → 配置从 32 调整为 64。
- **端到端**：303 chunks 索引 GPU 2.9s vs CPU 4.6s。
- **限制如实记录**：同进程首次走 CUDA 要付约 9 秒上下文初始化，小规模重建未必净赚；且 3.6× 只是编码环节，全量构建的瓶颈在 OCR/ASR/网络，整链收益远小于该数字。

### 6.8 「间歇性段错误」定位：先验证问题是否真的存在

- **背景**：早期一次用 bge-reranker-v2-m3 对 50 条问题做全量重排时，跑到一半进程 `exit 139`；第二次同样配置却完整跑完。现象间歇、无法直接复现。
- **做法**（写成了可复用的压力台 `scripts/t7_rerank_*.py`）：
  - 忠实复刻当时的配置（CPU 路径、窗口 400、候选池 20、50 条查询）；
  - `faulthandler` 在 `import torch` 之前开启，抓 native 异常栈；
  - 在 `prepare_for_model` / 批次 padding / `model.forward` 三处打阶段标记；
  - 每完成一次调用记录 RSS、句柄数、耗时、分数校验和，判断是泄漏型还是瞬时竞态型。
- **结果**：**133 次批量重排 / 45 分钟 / 3 轮循环，零 native 异常**；RSS 净下降，句柄数下降，阶段标记两端配平（266/266）——排除内存、句柄与泄漏。
- **旁证**：该机 Windows 错误报告被禁用，但本地 `LocalDumps` 配置有效（另一进程崩溃留下过 6GB dump 可证）；如果 09-16 真发生过未处理的访问冲突，本应留下 dump 而实际没有。结合两次运行一崩一不崩，判断更可能是进程被外部终止（超时 / 会话回收）而非代码级 native 崩溃。
- **顺带挖出的真 bug**：`FlagReranker(..., device="cpu")` 的 `device` 参数名是错的——正确名是 `devices`（复数），`device` 被 `**kwargs` 吞掉后变成无害属性，实际设备由 `torch.cuda.is_available()` 决定。在 CPU 版 torch 时代恰好退化成 CPU 而被掩盖，换 CUDA 版后 reranker **静默跑到了 GPU**。同时把此前记录的「单查询 27 秒」纠正为实测的 GPU 0.98s / CPU 22.3s，并验证 rerank 分数与设备无关（50 条中 49 条逐位一致，1 条差 1e-4）。

### 6.9 其它已修复的问题（摘要）

| 问题 | 修复 |
|---|---|
| `/api/sync` 因缺少 `import sqlite3` 抛 `NameError` 被吞，永远返回空列表 | 补齐 import，并让接口断言返回的数据量 |
| 同步记录遗留 `running` 僵尸行（最长 392 小时） | `DB.reap_stale_runs` 回收过期 running 记录 |
| 评测跑 Agent 会把测试问答写进真实记忆库 | 增加 `record` 开关；`session` 为空不落盘 |
| OCR 噪声拉低检索质量（62 个定位标记混入分块） | 切分阶段清洗噪声，重建索引后标记归零 |
| 检索早期在双核笔记本上要 35–75 秒 | 噪声清洗 + 候选池控制 + query 缓存/结果 LRU（`rerank.cache_ttl`），降至 9–14 秒；换本地 GPU 后当前约 1 秒量级 |

---

## 7. 评测与实测数据

### 检索（50 条评测集，42 正例 / 8 负例，候选池 20，k=5）

| 模式 | Recall@5 | MRR@10 | nDCG@5 | 查询时延 |
|---|---|---|---|---|
| dense（仅向量） | 0.929 | 0.921 | 0.896 | 0.62s |
| **hybrid（向量 + BM25 + RRF，生产配置）** | **0.968** | **0.946** | **0.942** | 1.06s |
| hybrid + bge-reranker-v2-m3@400 | 0.962 | 0.958 | 0.932 | 0.98s（GPU）/ 22.3s（CPU） |

> 说明：评测集为人工标注，ground truth 来自笔记原文；50 条规模适合做方案对比，不代表十万级语料的绝对表现。评测脚本直接复用生产检索组件。

### 负例与拒答（8 条库内无相关内容的提问）

| 阶段 | 负例正确拒答 | 正例正常作答 |
|---|---|---|
| 修复前（rerank 关闭 + CRAG 失效） | 0/8 | — |
| 修复后（提示自检 + dense 低置信标记） | **7/8** | 8/9 |

### 其他

| 项目 | 结果 |
|---|---|
| Agent 行为测试（单跳 / 多跳 / 无结果 / 步数上限 / stats） | 5/5 通过 |
| 长期记忆验收（摘要 + 画像产出 / 幂等 / 注入但不作事实 / LLM 不可用不丢数据） | 4/4 通过 |
| GPU 索引吞吐（bge-m3，batch=64） | 532 chunk/s（GPU）vs 146 chunk/s（CPU） |
| 303 chunks 端到端索引 | 2.9s（GPU）vs 4.6s（CPU） |
| OCR 引擎复用（同进程第二次 OCR） | 10.6s → 2.1s |
| v2-m3 重排稳定性复测 | 133 次调用 / 45 分钟 / 0 异常 |

---

## 8. 快速开始

环境要求：Python ≥ 3.11（3.13 实测），ffmpeg；Node 仅在 Playwright 首次安装时使用。

```bash
# 0. 安装（按需选 extras；serve 为纯标准库无额外依赖）
pip install -e ".[ocr,index,serve,agent]"
pip install "mcp<2"            # 仅使用 MCP server 时需要
playwright install chromium

# 0b. 本地检索模型（二选一）
#   A. 本地模型（推荐）：首次建索引自动下载到 data/models/
pip install torch --index-url https://download.pytorch.org/whl/cpu
#      有 NVIDIA GPU 可装 CUDA 版（注意版本号与项目一致，只换 build 后缀）：
#      pip install torch==2.14.0+cu130 --index-url https://download.pytorch.org/whl/cu130
pip install flagembedding modelscope
#   B. 或用云端 embedding API（.env 配 key；本地缺省时自动降级）

# 1. 配置（可选：只有走云端 OCR/ASR 或 LLM 问答才需要 key）
cp .env.example .env            # 填入 DEEPSEEK_API_KEY / SILICONFLOW_API_KEY 等
python scripts/verify_keys.py
#   需要改参数时：cp config/config.example.yaml config/config.yaml

# 2. 一键建库：登录检查（失效自动弹出扫码）→ 全流水线 → 完成
python -m xhs_rag.cli setup

# 3. 日常使用
python -m xhs_rag.cli serve              # Web UI: http://0.0.0.0:8765
python -m xhs_rag.cli ask "月子里怎么吃"   # 命令行问答，带 [n] 引用
python -m xhs_rag.cli sync               # 增量同步（采集 → OCR/ASR → 索引）
```

Windows 用户也可双击 `scripts/run.bat`（自动查找虚拟环境 Python）。

### Docker 部署（仅查询与问答）

镜像只运行查询与问答服务，采集 / 同步留在宿主机（依赖登录态与真实浏览器环境，容器 IP 易触发风控）。`./data` 整目录挂载（模型、索引、数据库），升级镜像不丢数据。

```bash
docker compose up -d --build     # 访问 http://<host>:8765
```

公网部署前请将 `serve.debug` 设为 `false`（不返回堆栈），并自行在反向代理上加访问鉴权。服务器内存建议 ≥ 4GB。

---

## 9. 命令与接口

### CLI

| 命令 | 说明 |
|---|---|
| `doctor` | 环境自检：Python / Chromium / ffmpeg / API key |
| `login` / `check` | 扫码登录；检查登录态（`--offline` 只看本地） |
| `collect` / `detail` | 同步收藏列表；抓详情并下载媒体 |
| `ocr` / `video` | 图片 OCR + 生成 Markdown；视频抽帧 OCR + ASR |
| `index` | 向量化 Markdown 建索引（`--force` 重建） |
| `search` / `ask` | 语义检索 / 带引用问答（均支持 `--image` 传截图） |
| `sync` / `setup` | 全流水线；一键建库 |
| `serve` | Web UI 与 API |
| `agent "问题"` | 多步 Agent（`--max-steps` 控制上限） |
| `mcp` | MCP stdio server |
| `memory digest\|show\|clear` | 长期记忆加工 / 查看 / 清空 |
| `schedule install\|uninstall\|status\|run` | Windows 计划任务 |
| `alerts list\|ack` | 失败告警查看 / 确认 |

### Web API

`/api/search`、`/api/answer`（SSE 流式）、`/api/agent`、`/api/ocr`、`/api/stats`、`/api/memory`、`/api/sync`、`/api/alerts`、`/api/health`。

### MCP（stdio）

`mcp_server.py` 暴露 4 个工具：`search(query, k, image)`、`ask(query, history)`、`agent(query, image)`、`stats()`。
客户端配置示例（`command` 指向装好依赖的 Python，`cwd` 指向本仓库）：

```json
{
  "mcpServers": {
    "xhs-rag": {
      "command": "<python path>",
      "args": ["-m", "xhs_rag.cli", "mcp"],
      "cwd": "<repo path>"
    }
  }
}
```

### 评测脚本

| 脚本 | 测什么 |
|---|---|
| `scripts/eval_retrieval.py` | 检索三模式对比（Recall@5 / MRR@10 / nDCG@5） |
| `scripts/eval_answers.py` | 回答质量（faithfulness / relevance / citation） |
| `scripts/eval_ragas.py` | 自实现 RAGAS 四指标（零重依赖） |
| `scripts/test_agent_cases.py` | Agent 行为断言 |
| `scripts/eval_rerank_variants.py` | 重排模型 × 窗口大小对照实验 |
| `scripts/eval_rrf_variants.py` | RRF 口径与权重对照实验 |
| `scripts/t7_rerank_stress.py` | 重排压力台（阶段埋点 + faulthandler + 资源曲线） |

---

## 10. 目录结构

```
config/               配置模板（config.yaml 不入库）
src/xhs_rag/
  auth/               扫码登录、登录态管理
  crawler/            列表 / 详情 / 媒体下载 / 浏览器
  process/            OCR、视频抽帧与 ASR
  index/              chunk / embedding / BM25 / LanceDB / retriever
  qa/                 提示词、引用注入、LLM 调用与降级
  serve/              Web UI 与 API（标准库 http.server）
  store/              SQLite schema 与数据访问
  agent.py            LangGraph 多步 Agent
  memory.py           长期记忆（摘要 + 画像）
  mcp_server.py       MCP server
  schedule.py / notify.py  定时任务与告警
  cli.py              统一命令行入口
scripts/              评测、基准、压测、验证脚本
assets/               stealth.min.js 等静态资源
docs/                 本地设计文档（不入库）
data/                 运行时数据：db / lancedb / images / videos / models（不入库）
vault/                生成的 Markdown（不入库）
```

---

## 11. 已知限制

- **语料规模小**：评测基于 91 篇笔记、约 300 chunk 的 50 条标注集，结论不直接外推到万级语料；候选池、RRF 等参数届时需要重新标定。
- **单阈值不可分**：dense 距离只能兜底极端低置信，语义边界用例（措辞差异大、部分相关）仍有误拒或漏拒，当前依赖提示层自检兜底。
- **rerank 默认关闭**：精度收益（MRR +1.2pp）与召回损失、延迟代价权衡后的选择，并非 rerank 本身无效；开启前需要重新标定低置信阈值。
- **云端链路依赖**：OCR/ASR 的云端降级与 LLM 问答需要外部 API key；未配置时问答仅展示检索结果。
- **平台适配**：采集与风控绕过针对小红书桌面网页版实现，平台改版可能导致选择器失效；调度部分依赖 Windows 计划任务。
- **仅本人账号**：采集器不做多账号或他人内容抓取。

---

## License

[MIT](LICENSE)
