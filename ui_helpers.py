"""Streamlit 界面的纯逻辑与样式常量。

这里不导入 Streamlit，便于在没有完整运行依赖时测试对话标题、统计和就绪提示。
"""
from __future__ import annotations

from typing import Iterable, Mapping, Sequence
from datetime import datetime, timezone, timedelta


def local_timestamp(value: str) -> str:
    """SQLite timestamps are UTC; display the course workstation's UTC+8 time."""
    try:
        stamp = datetime.fromisoformat(value)
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return stamp.astimezone(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S')
    except (ValueError, TypeError):
        return str(value)


from pathlib import Path

APP_CSS = '<style>' + (Path(__file__).parent / 'assets' / 'medilearn.css').read_text(encoding='utf-8') + '</style>'


MODE_DESCRIPTIONS = {
    '知识图谱（原功能）': '疾病知识优先查询 Neo4j，未命中时回退本地 JSON；基础术语使用有来源的内置释义。',
    '指定文档': '只依据所选 PDF、TXT 或 Markdown 回答，适合本地先体验界面。',
    '图谱 + 文档': '合并图谱/本地 JSON 与所选资料，任一侧失败时保留另一侧证据。',
}


QUICK_PROMPTS = (
    '高血压是什么？',
    '高血压常见症状有哪些？',
    '根据我上传的资料总结核心知识点。',
)


def chat_window_label(messages: Sequence[Mapping], index: int, max_length: int = 18) -> str:
    """用首条用户问题生成稳定、简短的对话窗口标题。"""
    title = ''
    for message in messages:
        if message.get('role') == 'user' and message.get('content'):
            title = ' '.join(str(message['content']).split())
            break
    if not title:
        return f'对话 {index + 1} · 新对话'
    if len(title) > max_length:
        title = title[:max_length - 1] + '…'
    return f'对话 {index + 1} · {title}'


def conversation_metrics(messages: Iterable[Mapping]) -> dict:
    """统计当前对话轮次、回答数和实际引用来源数。"""
    rows = list(messages)
    return {
        'questions': sum(1 for row in rows if row.get('role') == 'user'),
        'answers': sum(1 for row in rows if row.get('role') == 'assistant'),
        'sources': sum(len(row.get('sources', [])) for row in rows
                       if row.get('role') == 'assistant'),
    }


def document_metrics(documents: Iterable[Mapping]) -> dict:
    """汇总当前用户的文档数和可检索片段数。"""
    rows = list(documents)
    return {
        'documents': len(rows),
        'chunks': sum(len(row.get('chunks', [])) for row in rows),
    }


def readiness_notice(mode: str, document_count: int, model_ready: bool) -> tuple[str, str]:
    """返回 ``(级别, 文案)``，供侧边栏显示当前回答链路是否就绪。"""
    issues = []
    if not model_ready:
        issues.append('未检测到当前 Ollama 模型')
    if mode != '知识图谱（原功能）' and document_count == 0:
        issues.append('尚未保存可检索文档')
    if issues:
        return 'warning', '；'.join(issues) + '。'
    if mode == '知识图谱（原功能）':
        return 'info', '模型已检测到；Neo4j 不可用时会自动查询本地医学 JSON。'
    if mode == '图谱 + 文档':
        return 'success', '模型和文档已就绪；提问时会同时尝试图谱检索。'
    return 'success', '模型和文档已就绪，可以开始指定资料问答。'

