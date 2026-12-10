"""项目集中配置。

所有外部依赖参数（Neo4j 连接、ollama 模型名、本地模型/数据路径）都通过环境变量
覆盖。普通参数保留兼容默认值；Neo4j 密码不在源码中提供默认值。

使用方式::

    from config import settings
    print(settings.NEO4J_URL)

环境变量列表见下方常量定义；亦可参考 README 的「环境变量」章节。
"""

from __future__ import annotations

import os
from dataclasses import dataclass


def _env(name: str, default: str) -> str:
    """读取环境变量，未设置时返回 default。"""
    value = os.getenv(name)
    return value if value is not None and value != "" else default


@dataclass(frozen=True)
class Settings:
    """运行时配置容器（不可变）。"""

    # --- Neo4j ---
    NEO4J_URL: str
    NEO4J_USER: str
    NEO4J_PASSWORD: str
    NEO4J_DBNAME: str

    # --- Ollama LLM ---
    OLLAMA_QWEN_MODEL: str
    OLLAMA_LLAMA_MODEL: str
    OLLAMA_HOST: str
    OLLAMA_NUM_CTX: int
    NER_DEVICE: str
    DOC_MIN_SCORE: float
    DOC_ANSWER_SCORE: float
    DOC_TOP_K: int
    DOC_MAX_PER_SOURCE: int

    # --- 本地模型与数据路径 ---
    NER_MODEL_NAME: str         # HuggingFace BERT 路径（chinese-roberta-wwm-ext）
    NER_CHECKPOINT: str         # 训练好的 NER 权重文件名（不含 .pt 后缀）
    DATA_DIR: str
    TMP_DIR: str
    MODEL_DIR: str

    # --- 日志 ---
    LOG_LEVEL: str
    OLLAMA_TEMPERATURE: float = 0.1
    ANSWER_ENGINE: str = 'auto'
    NER_MODE: str = 'auto'
    DEFAULT_MODE: str = '知识图谱（原功能）'


def _build_settings() -> Settings:
    return Settings(
        NEO4J_URL=_env("NEO4J_URL", "http://localhost:7474"),
        NEO4J_USER=_env("NEO4J_USER", "neo4j"),
        # 不在源码内保存可用密码；启动脚本会安全地提示输入。
        NEO4J_PASSWORD=_env("NEO4J_PASSWORD", ""),
        NEO4J_DBNAME=_env("NEO4J_DBNAME", "neo4j"),
        OLLAMA_QWEN_MODEL=_env("OLLAMA_QWEN_MODEL", "qwen:32b"),
        OLLAMA_LLAMA_MODEL=_env("OLLAMA_LLAMA_MODEL", "llama2-chinese:13b-chat-q8_0"),
        OLLAMA_HOST=_env("OLLAMA_HOST", "http://127.0.0.1:11434"),
        OLLAMA_NUM_CTX=int(_env("OLLAMA_NUM_CTX", "4096")),
        NER_DEVICE=_env("NER_DEVICE", "auto"),
        DOC_MIN_SCORE=float(_env("DOC_MIN_SCORE", "0.18")),
        # 默认与召回阈值相同，保持旧行为；提高该值可让弱证据直接拒答。
        DOC_ANSWER_SCORE=float(_env("DOC_ANSWER_SCORE", _env("DOC_MIN_SCORE", "0.18"))),
        DOC_TOP_K=int(_env("DOC_TOP_K", "5")),
        DOC_MAX_PER_SOURCE=int(_env("DOC_MAX_PER_SOURCE", "2")),
        NER_MODEL_NAME=_env("NER_MODEL_NAME", "model/chinese-roberta-wwm-ext"),
        NER_CHECKPOINT=_env("NER_CHECKPOINT", "best_roberta_rnn_model_ent_aug"),
        DATA_DIR=_env("DATA_DIR", "data"),
        TMP_DIR=_env("TMP_DIR", "tmp_data"),
        MODEL_DIR=_env("MODEL_DIR", "model"),
        LOG_LEVEL=_env("LOG_LEVEL", "INFO"),
        OLLAMA_TEMPERATURE=float(_env('OLLAMA_TEMPERATURE', '0.1')),
        ANSWER_ENGINE=_env('ANSWER_ENGINE', 'auto'),
        NER_MODE=_env('NER_MODE', 'auto'),
        DEFAULT_MODE=_env('DEFAULT_MODE', '知识图谱（原功能）'),
    )


# 全局单例：模块导入时即冻结一份当前环境变量快照
settings: Settings = _build_settings()
