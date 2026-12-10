# Security and privacy / 安全与隐私

The launcher binds to `127.0.0.1`. User accounts separate personal documents and conversations; runtime files stay in the configured local storage directory.

首次使用先运行 `python scripts/setup_admin.py`，自行设置至少12位管理员密码。不存在通用默认管理员密码。不要复用其他网站密码。账号 JSON 保存 PBKDF2 密码哈希，仍属于敏感数据。

Private runtime files live under `TMP_DIR` (default `tmp_data/`):

| File | Contents / 内容 |
| --- | --- |
| `user_credentials.json` | Usernames and password hashes / 用户名及密码哈希 |
| `learning.sqlite3` | Uploaded text, chats, source snapshots, feedback, evaluations / 文档、对话、来源快照、反馈、评测 |
| `app_settings.json` | Shared settings, potentially including a Neo4j password / 全局配置，可能包含数据库密码 |

All are ignored by Git. If you change TMP_DIR, exclude the new path too. `.gitignore` does not protect manually uploaded archives or files already tracked in Git.

Ollama receives prompts and retrieved snippets at the configured OLLAMA_HOST. A remote endpoint moves those contents off this computer. Neo4j connections use the configured database endpoint. Do not use real patient records in public demos, screenshots, issue reports or CI.

向远程 Ollama 地址发送问题时，问题与检索片段会发送到该服务。分享运行日志、导出笔记和配置前，请检查其中的账号、连接信息和文档内容。

If a secret was exposed, revoke/rotate it first, then remove it from files and Git history. Do not post secrets or private records in public issues. Report reproducible security problems with synthetic examples only.
