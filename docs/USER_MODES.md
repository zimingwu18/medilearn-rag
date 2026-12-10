# 三种用户模式实测 / Three user modes

[中文首页](../README.md#三种用户模式) · [English README](../README.en.md#three-user-modes)

**问题 / Question:** 高血压是什么？ / What is hypertension?

**模型 / Model:** `qwen2.5:3b`  
**共同证据 / Shared evidence:** `[S1] 高血压 · 疾病简介`  
**检索来源 / Retrieval:** Neo4j

以下对比使用项目保存的同题实测记录，截图在当前工作台中回放这些原始回答生成。

This comparison uses the project's saved model run. Screenshots replay the recorded answers in the current workspace.

## 通俗科普 / General audience

以简短结论和日常语言解释概念，结尾给出继续学习的问题。

A concise conclusion and everyday explanation, followed by questions for further learning.

> 高血压就是血压一直偏高的情况，它可能会影响心脏、大脑和肾脏。

![通俗科普实测回答 / General-audience answer](images/user-mode-public.png)

## 医学生学习 / Medical student

围绕核心知识、术语与机制展开，并给出复习要点。

Core knowledge, terminology and mechanisms, followed by revision prompts.

> 高血压是以体循环动脉压增高为主要表现的临床综合征，是最常见的心血管疾病。

![医学生学习实测回答 / Medical-student answer](images/user-mode-student.png)

## 研究阅读 / Research reading

整理证据结论、来源与适用性，并提出待研究问题。

Evidence conclusions, source applicability, and questions for further research.

> 本轮证据来源于“高血压 · 疾病简介”这一段落，提供了关于高血压的基本定义、分类、诊断标准以及分级的信息。

![研究阅读实测回答 / Research-reading answer](images/user-mode-research.png)

## 自己切换模式 / Try the modes

在 **问答工作台 → 回答设置 → 辅助学习方式** 选择模式，再对同一问题提问。可配合 **平衡回答** 或 **严格依据** 策略。

Choose a mode under **回答设置 → 辅助学习方式** in the Q&A sidebar, then ask the same question with the same materials. Combine it with the balanced or strict evidence policy.

## 复现截图 / Reproduce the screenshots

```bash
python -m pip install -r requirements-dev.txt
python -m playwright install chromium
python scripts/capture_profiles.py
```

脚本使用独立临时账号，将 [实测记录](examples/user-mode-comparison.json) 中的三组回答回放到工作台，生成 `docs/images/user-mode-*.png`。

The script creates isolated temporary accounts, loads the [recorded answers](examples/user-mode-comparison.json), and captures them as `docs/images/user-mode-*.png`.

回答原文及 SHA256 校验值保存在记录文件中。三种模式结构图复用了项目演示文稿的现有图。

The record includes the original answers and their SHA256 checksums. The mode overview reuses the existing project presentation graphic.
