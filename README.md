<div align="center">

![MediLearn — Evidence before answers](docs/images/banner.svg)

# MediLearn · 医知

**把医学资料、知识图谱与可追溯问答放进一个本地学习空间。**

[简体中文](README.md) · [English](README.en.md) · [快速开始](#快速开始) · [用户模式对比](#三种用户模式) · [界面预览](#界面预览) · [进阶部署](docs/SETUP.md) · [致谢](NOTICE.md)

[![Source checks](https://github.com/zimingwu18/medilearn-rag/actions/workflows/checks.yml/badge.svg)](https://github.com/zimingwu18/medilearn-rag/actions/workflows/checks.yml)
![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![UI Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Inference Ollama optional](https://img.shields.io/badge/Inference-Ollama_optional-222222)
![Engineering edition](https://img.shields.io/badge/Status-Engineering_edition-2467AD)

</div>

## 这是什么

MediLearn 面向科普读者、医学生和研究阅读，提供按用户需求组织回答的医学知识学习工作空间。你可以导入自己的学习资料，选择检索范围，查看回答引用的实际片段，并保存对话、反馈和学习笔记。需要更完整的链路时，可接入本地 Ollama、Neo4j 和可选的 BERT NER。

**从轻量演示开始：不用 GPU、不下载模型、不启动 Neo4j。** 默认以规则匹配和原文证据展示验证流程。安装依赖需要网络，依赖安装完成后，默认演示无需外部模型服务。

| 能力 | 可以做什么 |
| --- | --- |
| 问答工作台 | 通俗科普、医学生学习、研究阅读三种模式；支持图谱、文档和混合检索 |
| 资料中心 | 导入可提取文字的 PDF / TXT / MD，查看片段并管理个人资料 |
| 图谱探索 | 从本地 JSON 投影交互关系，明确当前使用的数据来源 |
| 医学证据中心 | 补充来源版本、适用范围、审核状态，保留处理记录 |
| 医学评测台 | 运行软件策略样例与问答对比，人工核对回答和来源 |
| 学习看板 | 汇总对话、资料、来源覆盖和反馈，帮助回顾学习过程 |
| 系统配置 | 管理模型与数据库连接、检索阈值、回答方式和运行方案 |

## 三种用户模式

同一个问题，可以按科普读者、医学生和研究阅读的需求组织回答。在 **问答工作台 → 回答设置 → 辅助学习方式** 中切换。

| 模式 | 回答重点 |
| --- | --- |
| **通俗科普** | 简短结论、日常语言解释、继续学习的问题 |
| **医学生学习** | 核心知识、术语与机制、复习要点 |
| **研究阅读** | 证据结论、来源与适用性、待研究问题 |

![三种用户模式的回答结构](docs/images/user-modes-overview.png)

### 同题实测对比

**问题：高血压是什么？** · **模型：Qwen2.5:3b** · **共同证据：[S1] 高血压 · 疾病简介**

| 模式 | 实际回答节选 |
| --- | --- |
| 通俗科普 | 高血压就是血压一直偏高的情况，它可能会影响心脏、大脑和肾脏。 |
| 医学生学习 | 高血压是以体循环动脉压增高为主要表现的临床综合征，是最常见的心血管疾病。 |
| 研究阅读 | 本轮证据来源于“高血压 · 疾病简介”这一段落，提供了关于高血压的基本定义、分类、诊断标准以及分级的信息。 |

<table>
<tr><th>通俗科普</th><th>医学生学习</th><th>研究阅读</th></tr>
<tr>
<td width="33%" valign="top"><a href="docs/images/user-mode-public.png"><img src="docs/images/user-mode-public.png" alt="同题实测：通俗科普回答" width="320"/></a></td>
<td width="33%" valign="top"><a href="docs/images/user-mode-student.png"><img src="docs/images/user-mode-student.png" alt="同题实测：医学生学习回答" width="320"/></a></td>
<td width="33%" valign="top"><a href="docs/images/user-mode-research.png"><img src="docs/images/user-mode-research.png" alt="同题实测：研究阅读回答" width="320"/></a></td>
</tr>
</table>

[查看完整对比与截图复现步骤](docs/USER_MODES.md) · [实测回答记录](docs/examples/user-mode-comparison.json)

## 本版工程重点

本版在上游图谱问答链路上补充可复现的学习工作空间，重点是检索、证据和工程验证：

- **回答随用户切换**：三种模式分别组织通俗解释、术语机制和证据分析。
- **来源可核对**：个人文档词法融合检索、引用片段与回答来源快照，支持人工检查。
- **运行可拆分**：规则匹配与原文证据组成轻量入口，Ollama、Neo4j、神经 NER 按需接入。
- **状态可管理**：SQLite 保存个人资料、对话、反馈与评测；全局配置有校验、持久化和脱敏导出。
- **结果可复现**：独立环境验证 105 项软件测试通过、9 项可选测试跳过；附真实截图及中英文操作指南。

## 界面预览

从登录进入工作台，导入学习资料，查看回答来源，再探索知识关联与学习记录。

### 从登录到工作台

![本地登录界面](docs/images/login.png)

首次启动时设置管理员账号，登录后进入个人学习空间。

![问答工作台与实际引用](docs/images/workspace.png)

回答下方可展开检索原文和处理详情，核对“回答说了什么”与“资料实际写了什么”。

<table>
<tr><td width="50%"><img src="docs/images/graph.png" alt="交互式知识图谱"/><br/><b>图谱探索</b> · 交互查看疾病与相关节点。</td><td width="50%"><img src="docs/images/documents.png" alt="个人资料管理"/><br/><b>资料中心</b> · 导入、检索和删除个人学习资料。</td></tr>
<tr><td width="50%"><img src="docs/images/evidence.png" alt="来源审核与证据管理"/><br/><b>证据中心</b> · 整理来源、版本与审核状态。</td><td width="50%"><img src="docs/images/settings.png" alt="系统配置页面"/><br/><b>系统配置</b> · 从原文演示切换到模型链路。</td></tr>
</table>

<details>
<summary>更多界面：学习看板与窄屏布局</summary>

学习看板统计来自实际会话；窄屏布局截图用于展示阅读效果。

![Dashboard](docs/images/dashboard.png)

<img src="docs/images/mobile.png" width="300" alt="MediLearn narrow-screen layout"/>

</details>

## 选择你的运行方式

| | 轻量演示：建议先跑通 | 模型辅助 | 完整图谱与 NER |
| --- | --- | --- | --- |
| 回答方式 | 直接展示检索原文与引用 | Ollama 生成，引用校验失败可回退原文 | 模型生成 + Neo4j 检索 + 可选神经 NER |
| GPU | 不需要 | 依模型与设备决定 | 依模型与设备决定 |
| 额外服务 | 无 | Ollama | Ollama、Neo4j |
| 额外文件 | 无 | Ollama 模型 | 图谱数据及匹配的 NER 资源 |
| 启动 | `python run.py` | `python run.py --model` | 配置环境变量后 `python run.py --model` |

仓库提供 **3 个演示条目** 和可导入的学习资料，开箱即可体验检索、图谱和引用流程。扩展自己的知识库时，可按 [数据格式说明](data/README.md) 准备 JSONL 数据。

## 快速开始

### 1. 准备 Python 3.11

当前复现基线为 **Python 3.11**。先获取源码：

```bash
git clone https://github.com/zimingwu18/medilearn-rag.git
cd medilearn-rag
```

也可使用 GitHub 的 **Code → Download ZIP**，解压后在项目根目录打开终端。后续命令均从项目根目录执行。

### 2. 建立隔离环境并安装依赖

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/preflight.py
.\.venv\Scripts\python.exe scripts/setup_admin.py
.\.venv\Scripts\python.exe run.py
```

**macOS / Linux**

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/preflight.py
.venv/bin/python scripts/setup_admin.py
.venv/bin/python run.py
```

`setup_admin.py` 会交互询问用户名和密码，密码至少 12 位，输入时不回显。它不会覆盖现有账号。请在通过界面注册普通用户之前初始化管理员。

**打开 [http://127.0.0.1:8501](http://127.0.0.1:8501)**，使用刚设置的账号登录。按 `Ctrl+C` 停止服务。以上命令直接调用虚拟环境解释器，无需修改 PowerShell 执行策略。

### 3. 完成第一次可核对的问答

1. 在侧边栏进入 **资料中心**，点击 **导入课程演示资料**。
2. 进入 **问答工作台**，把 **回答依据** 切换为 **指定文档**。
3. 在 **选择用于回答的文档** 中勾选演示资料。
4. 输入 **“高血压学习可以围绕哪些方面展开？”**。
5. 展开 **查看回答依据与原文**，核对文档名、片段和 `[S1]` 等引用编号。

**预期结果：** 回答显示检索片段与 `[S1]` 引用，展开后可查看文档名、页码和原文。接着切换到图谱依据，提问“高血压是什么？”，体验本地 JSON 检索。

## 它如何工作

```mermaid
flowchart LR
    Q[问题与对话] --> P[问题分流与有限隐私格式遮盖]
    P --> R{检索依据}
    R --> D[个人文档的词法融合检索]
    R --> K[规则实体与意图]
    K --> G[Neo4j 可选]
    K --> J[本地 JSON 回退]
    D --> E[来源合并与阈值判断]
    G --> E
    J --> E
    E --> X[默认：原文证据]
    E --> L[可选：Ollama 生成]
    L --> C[引用与数值等有限检查]
    C --> S[回答与来源快照]
    X --> S
    S --> H[SQLite：对话、反馈、评测]
```

个人文档检索使用词法与字符匹配的融合评分。实体识别支持词典规则与 BERT NER，处理详情展示本轮的识别方式、检索来源和回答引擎。

下文为简洁使用 `python`，均指刚建立的虚拟环境解释器：Windows 是 `.\.venv\Scripts\python.exe`，macOS / Linux 是 `.venv/bin/python`。

## 接入 Ollama 与 Neo4j

建议先完成上面的原文演示，再逐项增加服务。模型标记仅作为示例，需按内存和设备自行选择。

```bash
ollama pull qwen2.5:3b
```

以 Windows PowerShell 为例，确保 Ollama 服务已运行，然后设置模型并启动：

```powershell
$env:OLLAMA_HOST = 'http://127.0.0.1:11434'
$env:OLLAMA_QWEN_MODEL = 'qwen2.5:3b'
.\.venv\Scripts\python.exe run.py --model
```

首次使用可在 **系统配置 → 模型辅助学习 → 应用此方案** 中确认回答方式。若已保存过原文模式，保存的设置会优先于启动参数。

Neo4j、图谱导入、可信 NER 资源、SSH 转发与参数说明见 **[进阶复现指南](docs/SETUP.md)**。本次验证范围见 **[验证记录](docs/VALIDATION.md)**。

## 配置与数据存放

**优先级：系统配置中保存的设置 > 启动环境变量 > 代码默认值。** `.env.example` 是字段示例，应用不会自动加载 `.env`。

| 变量 | 用途 | 默认 / 说明 |
| --- | --- | --- |
| `TMP_DIR` | 账号与私人工作空间 | `tmp_data/`；改位置后需自行补充忽略规则 |
| `DATA_DIR` | 本地图谱与实体词典 | `data/` |
| `OLLAMA_HOST` | 模型服务地址 | `http://127.0.0.1:11434` |
| `OLLAMA_QWEN_MODEL` | 使用的模型标记 | 进阶模式建议显式设置 |
| `NEO4J_URL` | 图数据库地址 | `http://localhost:7474` |
| `NEO4J_PASSWORD` | 数据库密码 | 空；默认演示不连接数据库 |
| `NER_MODE` | 神经模型或规则识别 | 启动器默认 `rules` |
| `DOC_MIN_SCORE` / `DOC_ANSWER_SCORE` | 召回 / 回答门槛 | `0.18` / `0.18` |

`tmp_data/` 中的账号哈希、聊天、文档和配置均为私人数据，已加入忽略规则。发送到远程 Ollama 的问题和检索片段会离开本机。更多说明见 [SECURITY.md](SECURITY.md)。

## 项目结构

```text
medilearn-rag/
├── README.md / README.en.md  # 中英文入口
├── run.py                   # 仅监听本机的演示 / 模型启动器
├── login.py / webui.py      # 登录与问答工作台
├── learning_rag.py          # 文档检索、引用和 SQLite 持久化
├── local_kg.py / kg_client.py
├── medical_policy.py        # 有限医学规则与隐私格式遮盖
├── workspace_pages.py       # 资料、图谱、看板与配置
├── ner/                     # 可选 BERT + BiRNN 路径
├── data/                    # 三个人工流程测试条目
├── examples/                # 可导入的人工学习资料
├── scripts/                 # 管理员初始化、检查与图像复现
├── tests/                   # 软件行为测试
└── docs/                    # 进阶指南、截图与验证说明
```

## 检查与复现

在已安装依赖的虚拟环境中运行：

```bash
python scripts/preflight.py
python -m pip install pytest
python -m pytest -q
python scripts/check_release.py
```

测试覆盖检索、账号隔离、引用处理、界面与规则。轻量环境下结果为 **105 项通过、9 项可选运行时测试跳过**。环境与截图复现步骤见 [验证记录](docs/VALIDATION.md)。

## 常见问题

| 现象 | 处理方式 |
| --- | --- |
| 没有 `py` / `python3.11` | 安装 Python 3.11，并确认终端调用的是正确版本 |
| 提示账号不存在 | 先运行 `scripts/setup_admin.py` 设置管理员账号 |
| 模型设置后仍显示原文模式 | 检查系统配置，应用模型辅助方案；已保存值优先 |
| 无法连接 Ollama / Neo4j | 默认演示不需要这些服务；进阶模式检查服务、地址及模型是否安装 |
| 本地 JSON 只有三个条目 | 默认演示数据包含三个条目；按 `data/README.md` 扩展自己的知识库 |
| PDF 没有可提取文字 | 扫描件需先 OCR；加密 PDF 需要先合法解密 |
| 引用完整但答案有误 | 展开引用原文，核对片段内容，并在回答下方记录反馈 |
| 8501 端口被占用 | 运行 `python run.py --port 8502` |

## 致谢

MediLearn 基于 [honeyandme/RAGQnASystem](https://github.com/honeyandme/RAGQnASystem) 扩展，感谢原作者与相关知识图谱项目。

主要来源和组件见 [致谢说明](NOTICE.md)。

