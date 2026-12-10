# Advanced reproduction guide

[Home](../README.en.md) · [简体中文](SETUP.md)

Complete the lightweight demo first. These steps add optional services individually. Original medical datasets and trained models are not downloaded automatically.

## 1. Runtime baseline

Use Python 3.11 and the pinned direct dependencies in `requirements.txt`. Default mode needs neither PyTorch nor Transformers nor a GPU. Use your environment's interpreter for subsequent `python` commands: `.venv\Scripts\python.exe` on Windows or `.venv/bin/python` on macOS / Linux.

## 2. Ollama generation

Install and start [Ollama](https://ollama.com/). Choose a model appropriate for your hardware, for example:

```bash
ollama pull qwen2.5:3b
ollama list
```

Windows PowerShell:

```powershell
$env:OLLAMA_HOST = 'http://127.0.0.1:11434'
$env:OLLAMA_QWEN_MODEL = 'qwen2.5:3b'
$env:NER_MODE = 'rules'
.\.venv\Scripts\python.exe run.py --model
```

macOS / Linux:

```bash
export OLLAMA_HOST=http://127.0.0.1:11434
export OLLAMA_QWEN_MODEL=qwen2.5:3b
export NER_MODE=rules
.venv/bin/python run.py --model
```

Sign in as administrator. Apply **模型辅助学习** (Model-assisted learning) in **系统配置** (Settings) and save the model tag. Processing details show the engine, sources, and any fallback reason.

For your own remote model host, forward its port:

```bash
ssh -N -L 11434:127.0.0.1:11434 your-user@your-host
```

Keep OLLAMA_HOST on loopback. Questions and retrieved text still travel to the remote host through this tunnel.

## 3. Neo4j

Use a separate database. Install [Neo4j Community or Desktop](https://neo4j.com/deployment-center/). This version retains py2neo; verify server compatibility in your environment.

Windows:

```powershell
. .\scripts\env-local.example.ps1
.\.venv\Scripts\python.exe build_up_graph.py --keep-existing
.\.venv\Scripts\python.exe run.py --model
```

The example script prompts securely for a password. Never place passwords in command-line arguments, source, or screenshots. The example username and database name are both `neo4j`; adjust for your instance.

macOS / Linux:

```bash
export NEO4J_URL=http://127.0.0.1:7474
export NEO4J_USER=neo4j
export NEO4J_DBNAME=neo4j
read -r -s -p 'Neo4j password: ' NEO4J_PASSWORD
export NEO4J_PASSWORD
.venv/bin/python build_up_graph.py --keep-existing
.venv/bin/python run.py --model
```

`--keep-existing` uses MERGE without clearing the database, but still creates or updates nodes and relationships. Only three software fixtures are included. Obtain authorized medical data and check its source and schema before importing a full graph.

Save connections in Settings and click **检测表单中的连接** (Check connections). Ask a question and inspect the actual backend. Local JSON fallback is labeled separately.

## 4. Data format and authorization

`data/medical_new_2.json` is JSONL, one object per line. Fields follow `local_kg.py`, for example:

```json
{"name":"Example disease","desc":"Attributed study text","symptom":["demo relation"],"check":[],"cure_department":[],"cure_way":[],"acompany":[],"drug_detail":[]}
```

After supplying your own data, generate dictionaries and relationships without writing to Neo4j:

```bash
python build_up_graph.py --prepare-only
```

This updates `data/ent_aug/` and writes `data/rel_aug.txt`. Use the same workflow to generate matching dictionaries for your own knowledge base.

## 5. Optional neural NER

Dictionary mode is sufficient for interface and retrieval demonstrations. To use neural NER:

1. Install a trusted, device-compatible PyTorch build.
2. Run `python -m pip install -r requirements-ner.txt`.
3. Obtain authorized, mutually compatible tokenizer, encoder, checkpoint, label mapping, and dictionaries. Follow [model notes](../model/README.md).
4. Set `NER_MODE=auto`, launch model mode, and inspect the actual extraction backend.

The NER path uses PyTorch and the Transformers 4.39 series. The legacy label mapping uses pickle; use trusted resources.

## 6. Settings, privacy, and reset

**Saved Settings > environment > code defaults.** `run.py` does not override saved `tmp_data/app_settings.json` values.

- Apply **本地离线演示** (Local offline demo) to return to excerpts.
- To restore environment settings, stop the app, back up and move its local settings JSON, then restart.
- `.env.example` is not automatically loaded; set variables in the terminal.
- Keep accounts, SQLite, uploads, passwords, exported settings, and logs private.
- Ignore any custom TMP_DIR location too.

## 7. Developer checks and screenshots

```bash
python -m pip install -r requirements-dev.txt
python -m playwright install chromium
python -m pytest -q
python scripts/capture_docs.py
python scripts/check_release.py
```

The screenshot script uses an isolated random account and authored notes, listens on a temporary loopback port, and stops the server it created. It never reads the original project's accounts or database. See [Validation](VALIDATION.md).
