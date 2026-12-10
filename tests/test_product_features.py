"""Product acceptance: persistence, permissions, offline flow, data isolation."""
from dataclasses import replace
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

tempfile.tempdir = str(Path(__file__).resolve().parent)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import settings
from runtime_config import load_config, save_config, validate_config, public_config
from learning_rag import LearningStore
from graph_explorer import rule_entities, rule_intents, project_disease, graph_figure
from local_kg import load_medical_json
from user_data_storage import Credentials, read_credentials
import webui
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


class ProductTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / 'tests')
        self.addCleanup(self.temp.cleanup)
        self.config = replace(settings, TMP_DIR=self.temp.name, NER_MODE='rules',
                              ANSWER_ENGINE='extractive', NEO4J_PASSWORD='')

    def app(self, admin=True):
        app = AppTest.from_file(str(ROOT / 'login.py'), default_timeout=30)
        app.session_state['logged_in'] = True
        app.session_state['admin'] = admin
        app.session_state['usname'] = 'product_student'
        return app

    def test_configuration_survives_restart_and_export_has_no_password(self):
        save_config(self.config, {'NEO4J_PASSWORD': 'private-test-value', 'DOC_TOP_K': 2})
        loaded, warning = load_config(self.config)
        self.assertFalse(warning)
        self.assertEqual(loaded.DOC_TOP_K, 2)
        self.assertEqual(loaded.NEO4J_PASSWORD, 'private-test-value')
        self.assertNotIn('private-test-value', json.dumps(public_config(loaded)))
        self.assertNotIn('NEO4J_PASSWORD', public_config(loaded))

    def test_invalid_configuration_never_replaces_last_valid_save(self):
        save_config(self.config, {'DOC_TOP_K': 3})
        for invalid in [{'DOC_TOP_K': 0}, {'DOC_TOP_K': 2.5}, {'DOC_TOP_K': True},
                        {'DOC_MIN_SCORE': .8, 'DOC_ANSWER_SCORE': .2},
                        {'OLLAMA_HOST': 'http://user:secret@localhost:11434'},
                        {'OLLAMA_HOST': 'http://localhost:99999'}, {'UNKNOWN': 1},
                        {'NER_MODE': 'fake'}, {'OLLAMA_TEMPERATURE': float('nan')}]:
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    save_config(self.config, invalid)
                self.assertEqual(load_config(self.config)[0].DOC_TOP_K, 3)

    def test_corrupted_config_falls_back_without_crashing(self):
        (Path(self.temp.name) / 'app_settings.json').write_text('not-json', encoding='utf-8')
        loaded, warning = load_config(self.config)
        self.assertEqual(loaded, self.config)
        self.assertTrue(warning)

    def test_legacy_password_migrates_and_still_logs_in(self):
        path = Path(self.temp.name) / 'users.json'
        path.write_text(json.dumps({'alice': {'username': 'alice', 'password': 'old-password', 'is_admin': False}}))
        users = read_credentials(str(path))
        self.assertTrue(users['alice'].verify_password('old-password'))
        self.assertFalse(users['alice'].verify_password('wrong-password'))
        self.assertNotIn('old-password', path.read_text())
        self.assertTrue(read_credentials(str(path))['alice'].verify_password('old-password'))
        self.assertNotEqual(Credentials('a', 'same').password, Credentials('b', 'same').password)

    def test_delete_operations_respect_owner_and_keep_evidence_snapshots(self):
        store = LearningStore(Path(self.temp.name) / 'learning.sqlite3')
        doc, _ = store.add_document('alice', 'notes.md', '医学学习资料用于检索，来源信息需要保留。'.encode())
        store.save_chat('alice', 'chat', [{'id': 'a1', 'role': 'assistant', 'content': '原文',
                                         'sources': [{'title': 'notes.md', 'text': '保留原文快照'}]}])
        store.feedback('alice', 'chat', 'a1', '有帮助', 'ok')
        store.delete_document('bob', doc)
        store.delete_chat('bob', 'chat')
        self.assertEqual(len(store.documents('alice')), 1)
        store.delete_document('alice', doc)
        self.assertEqual(store.documents('alice'), [])
        self.assertTrue(store.chats('alice')[0]['messages'][0]['sources'])
        store.delete_chat('alice', 'chat')
        self.assertEqual(store.chats('alice'), [])
        self.assertEqual(store.feedback_history('alice'), [])

    def test_offline_graph_flow_uses_real_sources_without_model_calls(self):
        with patch.object(webui, 'settings', self.config), \
             patch.object(webui, 'available_models', return_value=[]), \
             patch.object(webui, 'load_model') as ner_mock, \
             patch.object(webui.llm, 'chat') as llm_mock:
            app = self.app().run()
            app.chat_input[0].set_value('高血压常见症状有哪些？').run()
            self.assertEqual(len(app.exception), 0)
            store = LearningStore(Path(self.temp.name) / 'learning.sqlite3')
            answer = store.chats('product_student')[0]['messages'][-1]
            self.assertTrue(answer['sources'])
            self.assertIn('[S1]', answer['content'])
            self.assertIn('原文证据模式', answer['evidence_status'])
            self.assertNotIn('模型未能', answer['content'])
            self.assertEqual(answer['sources'][0]['backend'], 'local_json')
            self.assertGreaterEqual(answer['elapsed_seconds'], 0)
            ner_mock.assert_not_called()
            llm_mock.assert_not_called()
            app.chat_input[0].set_value('它需要做哪些检查？').run()
            answer = store.chats('product_student')[0]['messages'][-1]
            self.assertIn('高血压', answer['resolved_query'])
            self.assertTrue(any('检查' in s['title'] for s in answer['sources']))

    def test_pages_and_settings_permissions(self):
        with patch.object(webui, 'settings', self.config), patch.object(webui, 'available_models', return_value=[]):
            app = self.app().run()
            for page in ['资料中心', '图谱探索', '学习看板', '系统配置', '问答工作台']:
                next(r for r in app.radio if r.label == '工作空间').set_value(page).run()
                self.assertEqual(len(app.exception), 0, page)
            student = self.app(admin=False).run()
            navigation = next(r for r in student.radio if r.label == '工作空间')
            self.assertNotIn('系统配置', navigation.options)

    def test_settings_form_saves_values_and_applies_to_retrieval(self):
        with patch.object(webui, 'settings', self.config), patch.object(webui, 'available_models', return_value=[]):
            app = self.app().run()
            next(r for r in app.radio if r.label == '工作空间').set_value('系统配置').run()
            next(n for n in app.number_input if n.label == '最多召回片段数').set_value(1)
            next(b for b in app.button if b.label == '保存并应用配置').click().run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(load_config(self.config)[0].DOC_TOP_K, 1)
            next(r for r in app.radio if r.label == '工作空间').set_value('资料中心').run()
            next(b for b in app.button if b.label == '导入课程演示资料').click().run()
            next(r for r in app.radio if r.label == '工作空间').set_value('问答工作台').run()
            next(s for s in app.selectbox if s.label == '回答依据').select('指定文档').run()
            app.chat_input[0].set_value('高血压学习关注什么？').run()
            self.assertEqual(len(app.exception), 0)
            store = LearningStore(Path(self.temp.name) / 'learning.sqlite3')
            answer = store.chats('product_student')[0]['messages'][-1]
            self.assertEqual(len(answer['sources']), 1)
            self.assertEqual(answer['config_snapshot']['top_k'], 1)

    def test_graph_projection_only_contains_selected_real_relations(self):
        data = load_medical_json(str((ROOT / 'data' / 'medical_new_2.json').resolve()))
        entities = rule_entities('高血压和糖尿病常见症状', data)
        self.assertEqual(set(entities['疾病']), {'高血压', '糖尿病'})
        names = rule_intents('高血压的治疗周期是多久', entities)
        self.assertEqual(names, ['查询疾病治疗周期'])
        edges = project_disease('高血压', data['diseases']['高血压'], ['症状'], limit=2)
        self.assertTrue(edges)
        self.assertLessEqual(len(edges), 2)
        self.assertTrue(all(e['relation'] == '症状' for e in edges))
        self.assertTrue(graph_figure('高血压', edges).data)


if __name__ == '__main__':
    unittest.main()
