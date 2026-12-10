<div align="center">

![MediLearn — Evidence before answers](docs/images/banner.svg)

# MediLearn

**A local workspace for medical documents, knowledge graphs, and traceable answers.**

[简体中文](README.md) · [English](README.en.md) · [Quick start](#quick-start) · [User modes](#three-user-modes) · [Screenshots](#screenshots) · [Advanced setup](docs/SETUP.en.md) · [Acknowledgments](NOTICE.md)

[![Source checks](https://github.com/zimingwu18/medilearn-rag/actions/workflows/checks.yml/badge.svg)](https://github.com/zimingwu18/medilearn-rag/actions/workflows/checks.yml)
![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![UI Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Inference Ollama optional](https://img.shields.io/badge/Inference-Ollama_optional-222222)
![Engineering edition](https://img.shields.io/badge/Status-Engineering_edition-2467AD)

</div>

## What is MediLearn?

MediLearn adapts medical knowledge Q&A to general readers, medical students, and research reading, combining documents, graphs, and source inspection in one workspace. Import your own materials, choose the retrieval scope, inspect the passages actually used in an answer, and save conversations, feedback, and study notes. Optional integrations add Ollama generation, Neo4j queries, and BERT NER.

**Start with the lightweight demo: no GPU, model downloads, or Neo4j server required.** It uses dictionary matching and retrieved excerpts to demonstrate the workflow. Dependency installation requires internet access; after installation, the default demo needs no external model service.

| Workspace | What it does |
| --- | --- |
| Q&A | Three user modes with graph, document, and hybrid retrieval, plus follow-up questions |
| Documents | Import text-based PDF / TXT / MD files; inspect chunks and manage personal materials |
| Graph explorer | Interactive, read-only projections of the local JSON dataset |
| Medical evidence | Source versions, intended scope, review status, and processing records |
| Evaluation | Software policy examples, answer comparisons, and manual source review |
| Learning dashboard | Conversations, documents, source coverage, and feedback in one learning dashboard |
| Settings | Model and database connections, retrieval thresholds, answer modes, and presets |

## Three user modes

Adapt the same question to general readers, medical students, or research reading. Switch modes under **回答设置 → 辅助学习方式** in the Q&A sidebar.

| Mode | Answer focus |
| --- | --- |
| **General audience** | A concise conclusion, everyday explanations, and follow-up questions |
| **Medical student** | Core concepts, terminology and mechanisms, and revision prompts |
| **Research reading** | Evidence, source applicability, and open research questions |

![Answer structure for the three user modes](docs/images/user-modes-overview.png)

### Same question, three recorded answers

**Question: 高血压是什么？ (What is hypertension?)** · **Model: Qwen2.5:3b** · **Shared evidence: [S1] 高血压 · 疾病简介**

| Mode | Original answer excerpt |
| --- | --- |
| General audience | 高血压就是血压一直偏高的情况，它可能会影响心脏、大脑和肾脏。 |
| Medical student | 高血压是以体循环动脉压增高为主要表现的临床综合征，是最常见的心血管疾病。 |
| Research reading | 本轮证据来源于“高血压 · 疾病简介”这一段落，提供了关于高血压的基本定义、分类、诊断标准以及分级的信息。 |

<table>
<tr><th>General audience</th><th>Medical student</th><th>Research reading</th></tr>
<tr>
<td width="33%" valign="top"><a href="docs/images/user-mode-public.png"><img src="docs/images/user-mode-public.png" alt="Recorded answer in general-audience mode" width="320"/></a></td>
<td width="33%" valign="top"><a href="docs/images/user-mode-student.png"><img src="docs/images/user-mode-student.png" alt="Recorded answer in medical-student mode" width="320"/></a></td>
<td width="33%" valign="top"><a href="docs/images/user-mode-research.png"><img src="docs/images/user-mode-research.png" alt="Recorded answer in research-reading mode" width="320"/></a></td>
</tr>
</table>

[Full comparison and screenshot reproduction](docs/USER_MODES.md) · [Recorded answers](docs/examples/user-mode-comparison.json)

## Engineering highlights

This edition extends the upstream graph Q&A foundation with a reproducible learning workspace focused on retrieval, evidence, and software validation:

- **Answers for each audience:** distinct explanations, terminology and mechanisms, or evidence analysis across three modes.
- **Inspectable evidence:** lexical document retrieval, cited passages, and answer-source snapshots for manual review.
- **Separate runtime paths:** a lightweight dictionary/excerpt entry point, with optional Ollama, Neo4j, and neural NER integrations.
- **Managed state:** SQLite-backed documents, conversations, feedback, and evaluations, plus validated settings and redacted configuration export.
- **Reproducible checks:** 105 passing software tests and 9 optional skips in an isolated environment, accompanied by real screenshots and bilingual instructions.

## Screenshots

Explore the workflow from login and document import to cited answers, knowledge graphs, and learning records.

### From login to cited evidence

![Local login screen](docs/images/login.png)

Create an administrator account on first launch, then sign in to your learning workspace.

![Q&A workspace with actual source citations](docs/images/workspace.png)

Expand the evidence and processing details to compare the answer with the passages actually retrieved.

<table>
<tr><td width="50%"><img src="docs/images/graph.png" alt="Interactive knowledge graph"/><br/><b>Graph explorer</b> · Explore diseases and connected nodes.</td><td width="50%"><img src="docs/images/documents.png" alt="Personal document management"/><br/><b>Documents</b> · Import, retrieve, and delete personal learning materials.</td></tr>
<tr><td width="50%"><img src="docs/images/evidence.png" alt="Evidence provenance and review"/><br/><b>Evidence center</b> · Organize sources, versions, and review status.</td><td width="50%"><img src="docs/images/settings.png" alt="Runtime settings"/><br/><b>Settings</b> · Progress from excerpts to model-assisted answers.</td></tr>
</table>

<details>
<summary>More views: dashboard and narrow screens</summary>

Dashboard counts reflect actual sessions. The narrow-screen image demonstrates the reading layout.

![Dashboard](docs/images/dashboard.png)

<img src="docs/images/mobile.png" width="300" alt="MediLearn narrow-screen layout"/>

</details>

## Choose a runtime

| | Lightweight demo: start here | Model-assisted | Graph + optional NER |
| --- | --- | --- | --- |
| Answers | Retrieved passages with source citations | Ollama generation with checks and excerpt fallback | Generation + Neo4j + optional neural NER |
| GPU | Not required | Depends on model and hardware | Depends on model and hardware |
| Services | None | Ollama | Ollama and Neo4j |
| Extra assets | None | Ollama model | Graph data and matching NER resources |
| Launch | `python run.py` | `python run.py --model` | Configure environment, then `python run.py --model` |

The repository includes **3 demo entries** and importable study notes for trying retrieval, graphs, and citations. Prepare your own JSONL knowledge base using the [data format guide](data/README.md).

## Quick start

### 1. Use Python 3.11

The reproduction baseline is **Python 3.11**. Get the source:

```bash
git clone https://github.com/zimingwu18/medilearn-rag.git
cd medilearn-rag
```

Alternatively use GitHub's **Code → Download ZIP**, extract it, and open a terminal in the project root. All subsequent commands run from that directory.

### 2. Create an environment and install dependencies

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

The setup command prompts for a username and a password of at least 12 characters, without echoing the password. It refuses to overwrite existing accounts. Initialize the administrator before registering regular users through the UI.

Open **[http://127.0.0.1:8501](http://127.0.0.1:8501)** and sign in with the account you created. Press `Ctrl+C` to stop. These commands use the environment's interpreter directly, so no PowerShell execution-policy change is necessary.

### 3. Reproduce your first traceable answer

1. Open **资料中心** (Documents) in the sidebar and click **导入课程演示资料** (Import demo notes).
2. Return to **问答工作台** (Q&A) and set **回答依据** (Evidence scope) to **指定文档** (Selected documents).
3. Select the imported notes under **选择用于回答的文档**.
4. Ask **“高血压学习可以围绕哪些方面展开？”** (What topics can a hypertension study cover?).
5. Expand **查看回答依据与原文** (Inspect evidence and original text) and check filenames, passages, and markers such as `[S1]`.

**Expected:** the answer displays retrieved passages and `[S1]` citations. Expand the evidence to inspect the filename, page, and source text. Then switch to graph evidence and ask “高血压是什么？” to try local JSON retrieval.

## How it works

```mermaid
flowchart LR
    Q[Question and history] --> P[Question routing and limited privacy masking]
    P --> R{Evidence scope}
    R --> D[Lexical document retrieval]
    R --> K[Dictionary entities and intent rules]
    K --> G[Optional Neo4j]
    K --> J[Local JSON fallback]
    D --> E[Evidence merge and thresholds]
    G --> E
    J --> E
    E --> X[Default: retrieved excerpts]
    E --> L[Optional: Ollama generation]
    L --> C[Limited citation and numeric checks]
    C --> S[Answer and source snapshot]
    X --> S
    S --> H[SQLite: chats, feedback, evaluations]
```

Document retrieval combines lexical and character-level matching. Entity extraction supports dictionaries and BERT NER; processing details show the extraction method, retrieved sources, and answer engine used for each question.

For brevity, later `python` commands mean your virtual environment interpreter: `.\.venv\Scripts\python.exe` on Windows or `.venv/bin/python` on macOS / Linux. 

## Add Ollama and Neo4j

Complete the excerpt demo first, then add services individually. The model tag below is an example; choose one that fits your hardware.

```bash
ollama pull qwen2.5:3b
```

Ensure the Ollama service is running. In Windows PowerShell:

```powershell
$env:OLLAMA_HOST = 'http://127.0.0.1:11434'
$env:OLLAMA_QWEN_MODEL = 'qwen2.5:3b'
.\.venv\Scripts\python.exe run.py --model
```

In **系统配置** (Settings), select the **模型辅助学习** preset and click **应用此方案**. A previously saved excerpt setting overrides launcher defaults.

See **[Advanced setup](docs/SETUP.en.md)** for Neo4j import, trusted NER assets, SSH forwarding, and configuration. See **[Validation](docs/VALIDATION.md)** for the actual verification scope of this release.

## Configuration and private data

**Precedence: saved Settings > launch environment > code defaults.** `.env.example` documents fields; the application does not automatically load `.env` files.

| Variable | Purpose | Default / notes |
| --- | --- | --- |
| `TMP_DIR` | Accounts and private workspace | `tmp_data/`; ignore any custom location too |
| `DATA_DIR` | Local graph and dictionaries | `data/` |
| `OLLAMA_HOST` | Model endpoint | `http://127.0.0.1:11434` |
| `OLLAMA_QWEN_MODEL` | Model tag | Set explicitly for model-assisted use |
| `NEO4J_URL` | Graph endpoint | `http://localhost:7474` |
| `NEO4J_PASSWORD` | Database password | Empty; demo does not connect |
| `NER_MODE` | Neural or dictionary matching | Launcher defaults to `rules` |
| `DOC_MIN_SCORE` / `DOC_ANSWER_SCORE` | Retrieval / answer thresholds | `0.18` / `0.18` |

Account hashes, conversations, uploaded text, and saved settings under `tmp_data/` are private and ignored by Git. A remote Ollama endpoint receives questions and retrieved passages. See [SECURITY.md](SECURITY.md).

## Repository layout

```text
medilearn-rag/
├── README.md / README.en.md  # Chinese and English entry points
├── run.py                   # Loopback-only demo / model launcher
├── login.py / webui.py      # Authentication and Q&A workspace
├── learning_rag.py          # Retrieval, citations, SQLite persistence
├── local_kg.py / kg_client.py
├── medical_policy.py        # Limited medical rules and privacy masking
├── workspace_pages.py       # Documents, graph, dashboard, settings
├── ner/                     # Optional BERT + BiRNN pipeline
├── data/                    # Three authored workflow fixtures
├── examples/                # Importable authored study notes
├── scripts/                 # Setup, checks, and screenshot reproduction
├── tests/                   # Software behavior checks
└── docs/                    # Advanced guides, screenshots, validation
```

## Checks and reproduction

From the configured virtual environment:

```bash
python scripts/preflight.py
python -m pip install pytest
python -m pytest -q
python scripts/check_release.py
```

The suite covers retrieval, account isolation, citations, UI, and rules. The lightweight environment reports **105 passing tests and 9 optional runtime skips**. See [Validation](docs/VALIDATION.md) for environments and screenshot reproduction.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| `py` / `python3.11` not found | Install Python 3.11 and check which interpreter your terminal uses |
| No account found | Run `scripts/setup_admin.py` to create your administrator account |
| Excerpts still appear after enabling a model | Apply the model-assisted preset in Settings; saved values take precedence |
| Ollama / Neo4j unavailable | The demo needs neither service; for advanced use, check endpoint, service, and model availability |
| Only three graph entries | The demo starts with three entries; follow `data/README.md` to add your own knowledge base |
| PDF text cannot be extracted | OCR scanned pages first; decrypt protected files lawfully before importing |
| An answer is wrong despite valid citations | Expand the original passage, compare its content, and record feedback below the answer |
| Port 8501 is busy | Run `python run.py --port 8502` |

## Acknowledgments

MediLearn builds on [honeyandme/RAGQnASystem](https://github.com/honeyandme/RAGQnASystem). Thanks to its author and the related knowledge graph projects.

See [Acknowledgments](NOTICE.md) for sources and components.

