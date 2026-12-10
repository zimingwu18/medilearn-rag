# 来源与致谢 / Sources and acknowledgments

MediLearn 基于 [honeyandme/RAGQnASystem](https://github.com/honeyandme/RAGQnASystem) 扩展，将图谱问答与资料检索、来源管理和辅助学习工作空间结合。

MediLearn builds on [honeyandme/RAGQnASystem](https://github.com/honeyandme/RAGQnASystem), bringing graph Q&A, document retrieval, evidence management, and a learning workspace together.

## 参考项目 / Related projects

| 项目 / Project | 用途 / Role |
| --- | --- |
| [RAGQnASystem](https://github.com/honeyandme/RAGQnASystem) | 问答系统基础 / Q&A foundation |
| [QASystemOnMedicalKG](https://github.com/liuhuanyong/QASystemOnMedicalKG) | 医学知识图谱参考 / Medical knowledge graph reference |
| [RAGOnMedicalKG](https://github.com/liuhuanyong/RAGOnMedicalKG) | 图谱检索与问答参考 / Graph retrieval and Q&A reference |
| [OpenKG 疾病信息](http://data.openkg.cn/dataset/disease-information) | 扩展医学图谱时的数据来源参考 / Dataset reference for extending the graph |

## 主要组件 / Main components

| 组件 / Component | 用途 / Role |
| --- | --- |
| Streamlit | 页面、表单、上传与会话 / UI, forms, uploads, sessions |
| Plotly | 交互图谱与统计图 / Interactive graphs and charts |
| Ollama | 本地模型推理 / Local model inference |
| Neo4j / py2neo | 图数据库与查询 / Graph storage and queries |
| SQLite | 文档、对话、反馈与评测记录 / Documents, chats, feedback, evaluations |
| Transformers / PyTorch | 可选 BERT NER / Optional BERT NER |
| Playwright / pytest | 浏览器验收与自动化测试 / Browser checks and automated tests |

各组件的许可证见对应项目仓库。 / Refer to the respective repositories for component licenses.
