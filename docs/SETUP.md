# 进阶复现指南

[返回首页](../README.md) · [English](SETUP.en.md)

先完成首页的轻量演示。以下步骤逐项引入可选服务，不会自动下载原始医学数据或训练模型。

## 1. 运行环境

基线为 Python 3.11，直接依赖固定在 `requirements.txt`。默认路径不依赖 PyTorch、Transformers 或 GPU。后续 `python` 命令请使用虚拟环境解释器：Windows 为 `.venv\Scripts\python.exe`，macOS / Linux 为 `.venv/bin/python`。

## 2. 模型生成：Ollama

安装并运行 [Ollama](https://ollama.com/)，下载适合设备的模型。示例：

```bash
ollama pull qwen2.5:3b
ollama list
```

Windows PowerShell：

```powershell
$env:OLLAMA_HOST = 'http://127.0.0.1:11434'
$env:OLLAMA_QWEN_MODEL = 'qwen2.5:3b'
$env:NER_MODE = 'rules'
.\.venv\Scripts\python.exe run.py --model
```

macOS / Linux：

```bash
export OLLAMA_HOST=http://127.0.0.1:11434
export OLLAMA_QWEN_MODEL=qwen2.5:3b
export NER_MODE=rules
.venv/bin/python run.py --model
```

登录管理员，在 **系统配置** 应用 **模型辅助学习** 方案并保存模型名称。回答详情显示实际引擎、来源及回退原因。

若模型运行在自己的远程主机，可通过 SSH 转发端口：

```bash
ssh -N -L 11434:127.0.0.1:11434 your-user@your-host
```

此时仍把 `OLLAMA_HOST` 设为本机回环地址。问题和检索片段实际会发到该远程主机。

## 3. 图数据库：Neo4j

请在独立数据库中操作。可安装 [Neo4j Community 或 Desktop](https://neo4j.com/deployment-center/)。本版本保留 py2neo 连接方式；具体服务端兼容性需在你的环境验证。

Windows：

```powershell
. .\scripts\env-local.example.ps1
.\.venv\Scripts\python.exe build_up_graph.py --keep-existing
.\.venv\Scripts\python.exe run.py --model
```

示例脚本会安全提示输入密码。不要把密码写进命令行参数、源码或截图。默认用户和数据库名都是 `neo4j`，请按实际实例调整。

macOS / Linux：

```bash
export NEO4J_URL=http://127.0.0.1:7474
export NEO4J_USER=neo4j
export NEO4J_DBNAME=neo4j
read -r -s -p 'Neo4j password: ' NEO4J_PASSWORD
export NEO4J_PASSWORD
.venv/bin/python build_up_graph.py --keep-existing
.venv/bin/python run.py --model
```

`--keep-existing` 使用 MERGE，不清空数据库，但仍创建或更新节点和关系。默认只导入三个软件演示条目。完整医学图谱需要另行获取可使用的数据，核对格式和来源后再导入。

在 **系统配置** 保存连接参数并点击 **检测表单中的连接**。提问后展开处理详情，确认来源是否为在线 Neo4j；本地 JSON 回退会单独标注。

## 4. 数据格式与授权

`data/medical_new_2.json` 为 JSONL，一行一个对象。字段与 `local_kg.py` 的映射一致，例如：

```json
{"name":"示例疾病","desc":"明确说明来源的学习文字","symptom":["演示关联"],"check":[],"cure_department":[],"cure_way":[],"acompany":[],"drug_detail":[]}
```

使用自己的数据后，可仅生成词典与关系文件，不写数据库：

```bash
python build_up_graph.py --prepare-only
```

这会更新 `data/ent_aug/` 并生成 `data/rel_aug.txt`。准备自己的知识库后，可用相同流程生成配套词典。

## 5. 可选神经 NER

默认规则模式足以验证界面和检索链路。需要神经 NER 时：

1. 按设备安装可信且兼容的 PyTorch。
2. 执行 `python -m pip install -r requirements-ner.txt`。
3. 获取授权明确、互相匹配的 tokenizer、编码器、checkpoint、标签映射与词典，按 [模型目录说明](../model/README.md) 放置。
4. 设置 `NER_MODE=auto` 并启动模型模式，在回答详情中核对实际识别路径。

NER 路径使用 PyTorch 与 Transformers 4.39 系列。历史标签映射采用 pickle 格式，请使用可信资源。

## 6. 配置、隐私与恢复

**已保存设置 > 环境变量 > 代码默认值。** `run.py` 不会覆盖已保存的 `tmp_data/app_settings.json`。

- 回到原文模式：在系统配置应用 **本地离线演示**。
- 恢复环境变量：停止应用，备份并移走本机配置 JSON，再启动。
- `.env.example` 不会自动读取，需在终端显式设置变量。
- 不公开账号、SQLite、上传资料、密码、导出配置或日志。
- 若改 `TMP_DIR`，新路径也必须排除在 Git 之外。

## 7. 开发检查与截图

```bash
python -m pip install -r requirements-dev.txt
python -m playwright install chromium
python -m pytest -q
python scripts/capture_docs.py
python scripts/check_release.py
```

截图脚本仅创建独立随机账号，导入人工资料，使用本机临时端口并在完成后停止自己创建的服务。不会读取原项目账号或数据库。结果见 [验证记录](VALIDATION.md)。
