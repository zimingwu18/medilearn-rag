# 演示数据 / Demo data

`medical_new_2.json` 包含三个手工编写的演示条目：高血压、糖尿病、偏头痛。每个条目通过名称、介绍与示例关联展示本地 JSON 检索和图谱投影。

`medical_new_2.json` contains three authored demo entries: hypertension, diabetes, and migraine. Each entry provides a name, description, and example relations for local retrieval and graph projection.

`ent_aug/` 是配套实体词典，每行一个实体。 / `ent_aug/` holds the matching entity dictionaries, with one entity per line.

## 扩展知识库 / Extend the knowledge base

1. 按 JSONL 格式准备自己的数据，一行一个对象。 / Prepare JSONL data with one object per line.
2. 使用 `name`、`desc`、`symptom`、`check` 等字段，具体映射见 `local_kg.py`。 / Follow field mappings in `local_kg.py`.
3. 设置 `DATA_DIR`，重启应用。 / Set `DATA_DIR` and restart the app.
4. 可执行 `python build_up_graph.py --prepare-only` 生成词典与关系文件。 / Generate dictionaries and relationship files with the prepare command.

完整连接与导入步骤见 [进阶指南](../docs/SETUP.md)。 / See the [advanced guide](../docs/SETUP.en.md) for connection and import steps.
