"""实际依赖的集成回归：需先安装requirements-runtime和torch。"""
from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

# 避免 Windows 受限环境在 Streamlit 退出时无法清理系统沙箱临时目录。
tempfile.tempdir = str(Path(__file__).resolve().parent)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import torch
    import webui
    from streamlit.testing.v1 import AppTest
    from ner.inference import rule_find, merge
    from ner.dataset import find_entities, get_data
    from learning_rag import LearningStore, validate_citations
    from pypdf import PdfWriter
    from pypdf.generic import (NameObject, DictionaryObject, DecodedStreamObject)
    from io import BytesIO
    from local_kg import LocalMedicalKGClient
    RUNTIME_AVAILABLE = True
except (ImportError, OSError):
    RUNTIME_AVAILABLE = False


@unittest.skipUnless(RUNTIME_AVAILABLE, '未安装实际运行依赖；在配置好的环境运行本组测试')
class RuntimeTests(unittest.TestCase):
    def test_generate_prompt_uses_real_local_json_fallback_for_hypertension(self):
        data_path = Path(webui.__file__).with_name('data') / 'medical_new_2.json'
        client = LocalMedicalKGClient(data_path)
        _, intents, entities = webui.generate_prompt(
            '["查询疾病简介"]', '高血压是什么？', client,
            None, None, None, None, None, None,
            entities_override={'疾病': ['高血压']},
        )
        self.assertEqual(entities, {'疾病': ['高血压']})
        self.assertIn('查询疾病简介', intents)
        self.assertTrue(client.evidence)
        self.assertEqual(client.evidence[0]['backend'], 'local_json')
        self.assertGreater(len(client.evidence[0]['text']), 100)

    def test_pdf_pages_are_preserved_and_scan_or_encryption_rejected(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
            writer = PdfWriter()
            for text in ['Medical study of hypertension and blood pressure.',
                         'Diabetes study concerns glucose regulation.']:
                page = writer.add_blank_page(width=595, height=842)
                font = DictionaryObject({NameObject('/Type'): NameObject('/Font'),
                                         NameObject('/Subtype'): NameObject('/Type1'),
                                         NameObject('/BaseFont'): NameObject('/Helvetica')})
                page[NameObject('/Resources')] = DictionaryObject({
                    NameObject('/Font'): DictionaryObject({NameObject('/F1'): font})})
                stream = DecodedStreamObject()
                stream.set_data(f'BT /F1 12 Tf 50 750 Td ({text}) Tj ET'.encode())
                page[NameObject('/Contents')] = stream
            output = BytesIO()
            writer.write(output)
            store = LearningStore(Path(folder) / 'test.sqlite3')
            store.add_document('qa', 'study.pdf', output.getvalue())
            chunks = store.documents('qa')[0]['chunks']
            self.assertEqual([c['page'] for c in chunks], [1, 2])
            self.assertIn('Diabetes', chunks[1]['text'])
            writer.encrypt('password')
            encrypted = BytesIO()
            writer.write(encrypted)
            with self.assertRaises(ValueError):
                store.add_document('qa', 'locked.pdf', encrypted.getvalue())
            blank = PdfWriter()
            blank.add_blank_page(width=100, height=100)
            output = BytesIO()
            blank.write(output)
            with self.assertRaises(ValueError):
                store.add_document('qa', 'scan.pdf', output.getvalue())

    def test_final_bio_sample_without_newline_is_kept(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
            path = Path(folder) / 'bio.txt'
            path.write_text('高 B-疾病\n血 I-疾病\n压 I-疾病', encoding='utf-8')
            texts, labels = get_data(str(path))
            self.assertEqual(texts, [['高', '血', '压']])

    def test_rule_entity_types_survive_length_sorting(self):
        matches = rule_find().find('高血压和糖尿病，检查血常规')
        self.assertIn(('疾病', '高血压'), [(m[2], m[3]) for m in matches])
        self.assertIn(('疾病', '糖尿病'), [(m[2], m[3]) for m in matches])

    def test_bio_entity_types_cannot_run_together(self):
        self.assertEqual(find_entities(['B-疾病', 'I-疾病', 'I-药品', 'O']), [(0, 1, '疾病')])

    def test_containing_overlap_is_removed(self):
        self.assertEqual(merge([(0, 8, '疾病', '完整实体内容')], [(2, 3, '疾病', '实体')]),
                         [(0, 8, '疾病', '完整实体内容')])

    def test_streamlit_missing_citations_fall_back_to_visible_evidence(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
            configured = replace(webui.settings, TMP_DIR=folder)
            store = LearningStore(Path(folder) / 'learning.sqlite3')
            store.add_document('qa_student', '高血压简介.md',
                               '高血压学习资料介绍血压升高、危险因素与长期管理。'.encode())
            first_draft = iter([{'message': {'content': '高血压需要长期管理。'}}])
            failed_repair = iter([{'message': {'content': '这是重写后但仍无引用的回答。'}}])
            with patch.object(webui, 'settings', configured), \
                 patch.object(webui, 'available_models', return_value=[]), \
                 patch.object(webui.llm, 'chat', side_effect=[first_draft, failed_repair]) as chat_mock:
                app = AppTest.from_file(str(Path(webui.__file__).with_name('login.py')), default_timeout=30)
                app.session_state['logged_in'] = True
                app.session_state['admin'] = False
                app.session_state['usname'] = 'qa_student'
                app.run()
                next(s for s in app.selectbox if s.label == '回答依据').select('指定文档').run()
                app.chat_input[0].set_value('高血压学习资料介绍什么？').run()
                self.assertEqual(len(app.exception), 0)
                answer = store.chats('qa_student')[0]['messages'][-1]
                self.assertEqual(chat_mock.call_count, 2)
                self.assertIn('直接展示本轮检索到的依据', answer['content'])
                self.assertIn('[S1]', answer['content'])
                self.assertTrue(validate_citations(answer['content'], answer['sources'])[1])
                self.assertIn('切换为可核对的检索原文', answer['evidence_status'])

    def test_streamlit_model_failure_still_shows_visible_evidence(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
            configured = replace(webui.settings, TMP_DIR=folder)
            store = LearningStore(Path(folder) / 'learning.sqlite3')
            store.add_document('qa_student', '高血压简介.md',
                               '高血压学习资料介绍血压升高、危险因素与长期管理。'.encode())
            with patch.object(webui, 'settings', configured), \
                 patch.object(webui, 'available_models', return_value=[]), \
                 patch.object(webui.llm, 'chat', side_effect=RuntimeError('Ollama offline')):
                app = AppTest.from_file(str(Path(webui.__file__).with_name('login.py')), default_timeout=30)
                app.session_state['logged_in'] = True
                app.session_state['admin'] = False
                app.session_state['usname'] = 'qa_student'
                app.run()
                next(s for s in app.selectbox if s.label == '回答依据').select('指定文档').run()
                app.chat_input[0].set_value('高血压学习资料介绍什么？').run()
                self.assertEqual(len(app.exception), 0)
                answer = store.chats('qa_student')[0]['messages'][-1]
                self.assertIn('[S1]', answer['content'])
                self.assertTrue(validate_citations(answer['content'], answer['sources'])[1])
                self.assertIn('回答模型暂不可用', answer['evidence_status'])

    def test_streamlit_document_flow_history_and_feedback(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
            configured = replace(webui.settings, TMP_DIR=folder)
            store = LearningStore(Path(folder) / 'learning.sqlite3')
            store.add_document('qa_student', '医学学习.md',
                               '高血压学习关注血压测量、危险因素与长期管理。本文不提供诊疗决策。'.encode())
            with patch.object(webui, 'settings', configured), \
                 patch.object(webui, 'available_models', return_value=[]), \
                 patch.object(webui.llm, 'chat', return_value=iter([
                     {'message': {'content': '资料提到血压测量与长期管理[S1]。'}}])) as chat_mock:
                app = AppTest.from_file(str(Path(webui.__file__).with_name('login.py')), default_timeout=30)
                app.session_state['logged_in'] = True
                app.session_state['admin'] = False
                app.session_state['usname'] = 'qa_student'
                app.run()
                self.assertEqual(len(app.exception), 0)
                next(s for s in app.selectbox if s.label == '回答依据').select('指定文档').run()
                app.chat_input[0].set_value('高血压学习关注什么？').run()
                self.assertEqual(len(app.exception), 0)
                self.assertEqual(len(store.chats('qa_student')[0]['messages']), 2)
                self.assertTrue(store.chats('qa_student')[0]['messages'][1]['sources'])
                next(b for b in app.button if b.label == '保存反馈').click().run()
                self.assertEqual(len(app.exception), 0)
                with store.connect() as db:
                    self.assertEqual(db.execute('SELECT count(*) FROM feedback').fetchone()[0], 1)
                app.chat_input[0].set_value('银河系恒星爆炸').run()
                self.assertEqual(len(app.exception), 0)
                self.assertEqual(chat_mock.call_count, 1)
                self.assertIn('无法回答', store.chats('qa_student')[0]['messages'][-1]['content'])
                next(b for b in app.button if b.label == '新建对话窗口').click().run()
                self.assertEqual(len(app.exception), 0)
                self.assertEqual(len(store.chats('qa_student')), 2)


if __name__ == '__main__':
    unittest.main()
