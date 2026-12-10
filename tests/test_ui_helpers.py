from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ui_helpers import (chat_window_label, conversation_metrics, document_metrics,
                        readiness_notice, MODE_DESCRIPTIONS, QUICK_PROMPTS)


class UIHelperTests(unittest.TestCase):
    def test_chat_label_uses_first_user_question_and_truncates(self):
        messages = [
            {'role': 'assistant', 'content': '欢迎'},
            {'role': 'user', 'content': '  高血压   长期管理需要注意哪些方面？  '},
            {'role': 'user', 'content': '后续问题'},
        ]
        label = chat_window_label(messages, 1, max_length=10)
        self.assertTrue(label.startswith('对话 2 · 高血压'))
        self.assertTrue(label.endswith('…'))
        self.assertEqual(chat_window_label([], 0), '对话 1 · 新对话')

    def test_conversation_and_document_metrics_ignore_unrelated_fields(self):
        messages = [
            {'role': 'user', 'content': '问题'},
            {'role': 'assistant', 'content': '回答', 'sources': [{'id': 'S1'}, {'id': 'S2'}]},
            {'role': 'system', 'content': '内部信息'},
        ]
        self.assertEqual(conversation_metrics(messages),
                         {'questions': 1, 'answers': 1, 'sources': 2})
        documents = [{'chunks': [{}, {}]}, {'chunks': [{}]}]
        self.assertEqual(document_metrics(documents), {'documents': 2, 'chunks': 3})

    def test_readiness_notice_covers_document_and_graph_modes(self):
        level, text = readiness_notice('指定文档', 0, False)
        self.assertEqual(level, 'warning')
        self.assertIn('Ollama', text)
        self.assertIn('文档', text)
        self.assertEqual(readiness_notice('指定文档', 1, True)[0], 'success')
        graph_level, graph_text = readiness_notice('知识图谱（原功能）', 0, True)
        self.assertEqual(graph_level, 'info')
        self.assertIn('Neo4j', graph_text)

    def test_ui_copy_tables_cover_all_modes_and_quick_prompts(self):
        self.assertEqual(set(MODE_DESCRIPTIONS),
                         {'知识图谱（原功能）', '指定文档', '图谱 + 文档'})
        self.assertGreaterEqual(len(QUICK_PROMPTS), 3)


if __name__ == '__main__':
    unittest.main()

