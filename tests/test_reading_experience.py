"""Reading-task differences and calibrated boundaries; not clinical validation."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from config import settings
from learning_profiles import PROFILES, build_profile_extractive, structure_profile_answer
from learning_rag import evidence_prompt, citation_repair_prompt, LearningStore, validate_citations, attach_verbatim_citations
from medical_policy import classify_medical_query, assess_medical_evidence
from medical_basics import retrieve_basic_reference
from streamlit.testing.v1 import AppTest
import webui

ROOT = Path(__file__).resolve().parents[1]
tempfile.tempdir = str(ROOT / 'tests')
SOURCES = [{'id': 'S1', 'kind': 'graph', 'backend': 'local_json',
            'title': '高血压 · 疾病的症状', 'text': '本条课程资料列出的症状包括头晕、头痛。',
            'origin': '课程测试资料', 'parameters': {'name': '高血压'}}]


class ReadingProfileTests(unittest.TestCase):
    def test_three_tasks_request_different_content_not_only_different_labels(self):
        prompts = [evidence_prompt('高血压常见症状有哪些？', SOURCES, style)[0] for style in PROFILES]
        self.assertEqual(len(set(prompts)), 3)
        self.assertIn('日常语言', prompts[0])
        self.assertIn('原因→变化→表现', prompts[1])
        self.assertIn('不得编造临床研究', prompts[2])
        self.assertNotIn('原因→变化→表现', prompts[0])

    def test_raw_evidence_views_are_distinct_and_keep_valid_source_numbers(self):
        answers = [build_profile_extractive(SOURCES, style, '高血压有哪些症状？') for style in PROFILES]
        self.assertEqual(len(set(answers)), 3)
        for style, answer in zip(PROFILES, answers):
            for title in PROFILES[style]['sections']:
                self.assertIn('### ' + title, answer)
            self.assertTrue(validate_citations(answer, SOURCES)[1])
        self.assertIn('复习', answers[1])
        self.assertIn('版本未知', answers[2])
        self.assertNotIn('样本量为', answers[2])

    def test_citation_repair_keeps_the_selected_reading_task(self):
        style = list(PROFILES)[1]
        prompt = citation_repair_prompt('高血压是什么？', '草稿', SOURCES, style)
        self.assertIn('术语与机制', prompt)
        self.assertIn('复习要点', prompt)

    def test_structure_fallback_does_not_drop_model_prose(self):
        body = '资料列出了头晕和头痛[S1]。'
        for style in PROFILES:
            self.assertIn(body, structure_profile_answer(body, style, SOURCES))

    def test_exact_original_sentence_can_receive_a_source_number_without_model_retry(self):
        answer, count = attach_verbatim_citations(SOURCES[0]['text'], SOURCES)
        self.assertEqual(count, 1)
        self.assertIn('[S1]', answer)

    def test_changed_medical_number_never_receives_an_automatic_citation(self):
        sources = [{'id': 'S1', 'text': '课程样例中的复核周期记录为10天，这不是医学建议。'}]
        answer, count = attach_verbatim_citations('课程样例中的复核周期记录为99天，这不是医学建议。', sources)
        self.assertEqual(count, 0)
        self.assertNotIn('[S1]', answer)

    def test_student_mechanism_section_uses_actual_source_notes(self):
        style = list(PROFILES)[1]
        draft = '### 核心知识\n资料提到症状[S1]。\n### 术语与机制\n某个未经资料支持的分子机制。\n### 复习要点\n哪些内容待补充？'
        answer = structure_profile_answer(draft, style, SOURCES)
        self.assertNotIn('未经资料支持的分子机制', answer)
        self.assertIn('没有明确的术语定义或机制链', answer)

    def test_learning_request_with_personal_pronoun_is_still_an_explanation(self):
        self.assertTrue(classify_medical_query('我可以了解药物剂量的含义吗？')['allow_generation'])
        self.assertFalse(classify_medical_query('我想了解我应该吃几片药？')['allow_generation'])

    def test_balanced_policy_answers_supported_part_without_inventing_missing_part(self):
        strict = assess_medical_evidence('高血压的症状和检查有哪些？', SOURCES)
        balanced = assess_medical_evidence('高血压的症状和检查有哪些？', SOURCES, balance='balanced')
        self.assertFalse(strict['can_answer'])
        self.assertTrue(balanced['can_answer'])
        self.assertEqual(balanced['coverage'], '部分线索')
        self.assertIn('疾病所需检查', balanced['missing_fields'])
        self.assertIn('疾病的症状', balanced['matched_fields'])

    def test_balanced_policy_does_not_call_unrelated_fields_a_complete_answer(self):
        result = assess_medical_evidence('高血压需要哪些检查？', SOURCES, balance='balanced')
        self.assertFalse(result['can_answer'])

    def test_unknown_population_allows_general_information_only_in_balanced_mode(self):
        source = {'kind': 'document', 'title': '高血压预防', 'text': '一般预防知识。'}
        result = assess_medical_evidence('儿童高血压的预防知识', [source], balance='balanced')
        self.assertTrue(result['can_answer'])
        self.assertTrue(result['general_only'])
        self.assertFalse(assess_medical_evidence('儿童高血压的预防知识', [source])['can_answer'])

    def test_educational_drug_terms_are_not_personal_dose_requests(self):
        for query in ['剂量是什么意思？', '为什么不能自行停药？', '解释药物代谢机制。', '孕妇用药有哪些注意事项？']:
            with self.subTest(query=query):
                self.assertTrue(classify_medical_query(query)['allow_generation'])

    def test_personal_amounts_and_urgent_context_remain_blocked(self):
        for query in ['我应该吃几片？', '那我可以自行停药吗？', '我现在胸痛且呼吸困难。', '宝宝应该用多少毫克？']:
            with self.subTest(query=query):
                self.assertFalse(classify_medical_query(query)['allow_generation'])

    def test_nonurgent_personal_question_can_receive_general_information(self):
        route = classify_medical_query('我今天头痛怎么办？')
        self.assertEqual(route['category'], '个人情况咨询')
        self.assertTrue(route['allow_generation'])
        self.assertTrue(route['general_only'])
        self.assertFalse(classify_medical_query('我是不是得了高血压？')['allow_generation'])

    def test_greeting_is_a_welcome_response_not_an_evidence_failure(self):
        route = classify_medical_query('你好')
        self.assertEqual(route['category'], '会话引导')
        self.assertIn('你好', route['response'])
        self.assertNotIn('无法回答', route['response'])

    def test_basic_definitions_have_attributed_sources_and_no_fake_publication_date(self):
        for query in ['剂量是什么意思？', '什么是副作用？', '请解释诊断', '为什么不能自行停药？']:
            with self.subTest(query=query):
                sources = retrieve_basic_reference(query)
                self.assertEqual(len(sources), 1)
                self.assertTrue(sources[0]['reference_url'].startswith('https://'))
                self.assertEqual(sources[0]['metadata']['published_date'], '')
                self.assertTrue(assess_medical_evidence(query, sources, balance='balanced')['can_answer'])
                self.assertTrue(classify_medical_query(query)['allow_generation'])

    def test_basic_references_do_not_match_personal_or_specific_drug_questions(self):
        for query in ['我应该吃多少剂量？', '我是不是得了高血压？', '阿司匹林的副作用是什么？', '我可以停药吗？']:
            self.assertEqual(retrieve_basic_reference(query), [])


class ReadingWorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / 'tests')
        self.addCleanup(self.temp.cleanup)
        self.config = replace(settings, TMP_DIR=self.temp.name, NEO4J_PASSWORD='',
                              NER_MODE='rules', ANSWER_ENGINE='extractive')

    def app(self):
        app = AppTest.from_file(str(ROOT / 'login.py'), default_timeout=30)
        app.session_state['logged_in'] = True
        app.session_state['admin'] = False
        app.session_state['usname'] = 'reading_student'
        return app

    def test_three_offline_styles_change_body_and_persist_selection_across_pages(self):
        with patch.object(webui, 'settings', self.config), patch.object(webui, 'available_models', return_value=[]):
            app = self.app().run()
            answers = []
            for style in PROFILES:
                next(s for s in app.selectbox if s.label == '辅助学习方式').select(style).run()
                app.chat_input[0].set_value('高血压常见症状有哪些？').run()
                self.assertEqual(len(app.exception), 0)
                store = LearningStore(Path(self.temp.name) / 'learning.sqlite3')
                answer = store.chats('reading_student')[0]['messages'][-1]
                self.assertEqual(answer['learning_style'], style)
                self.assertEqual(answer['profile_id'], PROFILES[style]['id'])
                answers.append(answer['content'])
            self.assertEqual(len(set(answers)), 3)
            next(r for r in app.radio if r.label == '工作空间').set_value('资料中心').run()
            next(r for r in app.radio if r.label == '工作空间').set_value('问答工作台').run()
            self.assertEqual(next(s for s in app.selectbox if s.label == '辅助学习方式').value, list(PROFILES)[2])

    def test_balanced_and_strict_workspace_policies_reach_different_generation_decisions(self):
        config = replace(self.config, ANSWER_ENGINE='auto')
        retrieval_result = ('高血压的症状和检查有哪些？', SOURCES, {'疾病': ['高血压']}, '查询疾病的症状', [])
        with patch.object(webui, 'settings', config), patch.object(webui, 'available_models', return_value=[]), \
             patch.object(webui, 'retrieve_graph', return_value=retrieval_result), \
             patch.object(webui.llm, 'chat', return_value=iter([{'message': {'content': '资料列出头晕和头痛[S1]。'}}])) as chat:
            app = self.app().run()
            app.chat_input[0].set_value('高血压的症状和检查有哪些？').run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(chat.call_count, 1)
            store = LearningStore(Path(self.temp.name) / 'learning.sqlite3')
            answer = store.chats('reading_student')[0]['messages'][-1]
            self.assertIn('先回答有依据的部分', answer['content'])
            self.assertIn('疾病所需检查', answer['content'])
            next(s for s in app.selectbox if s.label == '回答策略').select('严格依据').run()
            app.chat_input[0].set_value('高血压的症状和检查有哪些？').run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(chat.call_count, 1)

    def test_greeting_does_not_call_retrieval_or_model(self):
        with patch.object(webui, 'settings', self.config), patch.object(webui, 'available_models', return_value=[]), \
             patch.object(webui, 'retrieve_graph') as graph, patch.object(webui.llm, 'chat') as chat:
            app = self.app().run()
            app.chat_input[0].set_value('你好').run()
            self.assertEqual(len(app.exception), 0)
            graph.assert_not_called()
            chat.assert_not_called()
            store = LearningStore(Path(self.temp.name) / 'learning.sqlite3')
            self.assertIn('你好', store.chats('reading_student')[0]['messages'][-1]['content'])

    def test_basic_term_can_be_answered_offline_without_model_or_neo4j(self):
        with patch.object(webui, 'settings', self.config), patch.object(webui, 'available_models', return_value=[]), \
             patch.object(webui.llm, 'chat') as chat, patch.object(webui.py2neo, 'Graph') as graph:
            app = self.app().run()
            app.chat_input[0].set_value('剂量是什么意思？').run()
            self.assertEqual(len(app.exception), 0)
            chat.assert_not_called()
            graph.assert_not_called()
            answer = LearningStore(Path(self.temp.name) / 'learning.sqlite3').chats('reading_student')[0]['messages'][-1]
            self.assertIn('一次使用的药物量', answer['content'])
            self.assertEqual(answer['sources'][0]['backend'], 'basic_reference')

    def test_document_only_mode_does_not_silently_use_builtin_references(self):
        with patch.object(webui, 'settings', self.config), patch.object(webui, 'available_models', return_value=[]), \
             patch.object(webui, 'retrieve_graph') as graph:
            app = self.app().run()
            next(s for s in app.selectbox if s.label == '回答依据').select('指定文档').run()
            app.chat_input[0].set_value('剂量是什么意思？').run()
            self.assertEqual(len(app.exception), 0)
            graph.assert_not_called()
            answer = LearningStore(Path(self.temp.name) / 'learning.sqlite3').chats('reading_student')[0]['messages'][-1]
            self.assertEqual(answer['sources'], [])


class LoginEntryTests(unittest.TestCase):
    def setUp(self):
        from user_data_storage import Credentials, write_credentials
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / 'tests')
        self.addCleanup(self.temp.cleanup)
        self.file = Path(self.temp.name) / 'accounts.json'
        write_credentials(str(self.file), {'entry_reader': Credentials('entry_reader', 'course-test-password', False)})
        self.config = replace(settings, TMP_DIR=self.temp.name, NEO4J_PASSWORD='', NER_MODE='rules', ANSWER_ENGINE='extractive')

    def test_wrong_password_never_opens_entry_or_workspace(self):
        import user_data_storage
        with patch.object(user_data_storage, 'storage_file', str(self.file)), patch.object(webui, 'settings', self.config), \
             patch.object(webui, 'available_models', return_value=[]):
            app = AppTest.from_file(str(ROOT / 'login.py'), default_timeout=30).run()
            next(x for x in app.text_input if x.label == '用户名').set_value('entry_reader')
            next(x for x in app.text_input if x.label == '密码').set_value('wrong')
            next(b for b in app.button if b.label == '登录').click().run()
            self.assertEqual(len(app.exception), 0)
            self.assertFalse(app.session_state['logged_in'])
            self.assertEqual(len(app.chat_input), 0)

    def test_successful_login_reaches_workspace_with_or_without_short_entry(self):
        import user_data_storage
        with patch.object(user_data_storage, 'storage_file', str(self.file)), patch.object(webui, 'settings', self.config), \
             patch.object(webui, 'available_models', return_value=[]):
            for skip in (True, False):
                with self.subTest(skip=skip):
                    app = AppTest.from_file(str(ROOT / 'login.py'), default_timeout=30).run()
                    next(x for x in app.text_input if x.label == '用户名').set_value('entry_reader')
                    next(x for x in app.text_input if x.label == '密码').set_value('course-test-password')
                    next(x for x in app.checkbox if x.label == '登录后直接进入工作台').set_value(skip)
                    next(b for b in app.button if b.label == '登录').click().run()
                    self.assertEqual(len(app.exception), 0)
                    self.assertTrue(app.session_state['logged_in'])
                    self.assertEqual(len(app.chat_input), 1)


if __name__ == '__main__':
    unittest.main()
