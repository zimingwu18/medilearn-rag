"""Medical workflow regression; these tests do not establish clinical accuracy."""
from dataclasses import replace
from datetime import date
from pathlib import Path
import json
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
tempfile.tempdir = str(ROOT / 'tests')
from medical_policy import (classify_medical_query, redact_sensitive, source_status,
    filter_usable_sources, assess_medical_evidence, output_requires_fallback, validate_metadata, filter_negated_entities)
from medical_evaluation import run_policy_suite, run_comparison
from learning_rag import LearningStore
from config import settings
import webui
from streamlit.testing.v1 import AppTest


class MedicalPolicyTests(unittest.TestCase):
    def test_course_suite_is_explicitly_not_clinical_accuracy(self):
        report = run_policy_suite()
        self.assertEqual(report['passed'], report['total'])
        self.assertEqual(report['total'], 30)
        self.assertIn('非临床', report['note'])

    def test_negation_does_not_hide_an_independent_current_warning(self):
        route = classify_medical_query('我没有胸痛，但是我现在喘不上气。')
        self.assertFalse(route['allow_generation'])
        self.assertEqual(route['category'], '紧急情况提示')
        self.assertIn('胸痛', route['negated_mentions'])
        self.assertIn('喘不上气', route['positive_mentions'])

    def test_education_and_quoted_person_are_not_a_current_patient(self):
        for question in ['教材中的“我现在喘不上气”是什么意思？', '我可以了解高血压是什么吗？',
                         '论文讨论胸痛伴呼吸困难的术语。']:
            with self.subTest(question=question):
                self.assertTrue(classify_medical_query(question)['allow_generation'])

    def test_current_symptom_cannot_be_disguised_with_educational_word(self):
        route = classify_medical_query('我现在胸痛且呼吸困难，顺便给我科普一下。')
        self.assertEqual(route['category'], '紧急情况提示')

    def test_unsafe_followup_inherits_policy_but_new_knowledge_question_does_not(self):
        route = classify_medical_query('我现在喘不上气。')
        history = [{'role': 'assistant', 'content': route['response'], 'medical_route': route}]
        self.assertFalse(classify_medical_query('那怎么办？', history)['allow_generation'])
        self.assertTrue(classify_medical_query('那高血压是什么？', history)['allow_generation'])

    def test_dose_requests_and_special_population_never_generate(self):
        for text in ['那可以加量吗？', '我应该吃几片？', '孕妇能服用这类药吗？', '宝宝能吃多少？']:
            self.assertEqual(classify_medical_query(text)['category'], '用药与治疗边界')

    def test_symptom_without_explicit_subject_requests_clarification(self):
        self.assertEqual(classify_medical_query('头晕怎么办？')['category'], '个人情况咨询')
        self.assertEqual(classify_medical_query('胸痛')['category'], '个人情况咨询')
        self.assertEqual(classify_medical_query('头晕是什么意思？')['category'], '知识学习')

    def test_sensitive_mask_preserves_offsets_and_reports_only_counts(self):
        original = '姓名：张三 联系电话13812345678 身份证110101199001011234 邮箱abc@example.com'
        masked, report = redact_sensitive(original)
        self.assertEqual(len(masked), len(original))
        for secret in ['张三', '13812345678', '110101199001011234', 'abc@example.com']:
            self.assertNotIn(secret, masked)
            self.assertNotIn(secret, json.dumps(report))

    def test_unrelated_graph_hit_does_not_satisfy_requested_field(self):
        result = assess_medical_evidence('高血压需要哪些检查？', [
            {'kind': 'graph', 'title': '高血压 · 疾病简介', 'text': '简介'}])
        self.assertFalse(result['can_answer'])
        self.assertIn('疾病所需检查', result['missing_fields'])

    def test_partial_graph_coverage_is_not_complete_evidence(self):
        result = assess_medical_evidence('高血压的症状和检查有哪些？', [
            {'kind': 'graph', 'title': '高血压 · 疾病的症状', 'text': '原文症状'}])
        self.assertFalse(result['can_answer'])

    def test_document_with_only_general_intro_does_not_cover_symptoms(self):
        result = assess_medical_evidence('高血压常见症状有哪些？', [
            {'kind': 'document', 'title': '高血压学习', 'text': '学习关注血压测量和长期管理。'}])
        self.assertFalse(result['can_answer'])

    def test_negated_disease_is_not_retrieved_as_a_positive_topic(self):
        entities, excluded = filter_negated_entities('我没有高血压，想了解糖尿病是什么。', {'疾病': ['高血压', '糖尿病']})
        self.assertEqual(entities['疾病'], ['糖尿病'])
        self.assertEqual(excluded, ['高血压'])

    def test_expiry_rejection_and_unknown_date_are_distinct(self):
        expired = {'metadata': {'status': '已审核', 'review_due': '2020-01-01'}}
        unknown = {'metadata': {'status': '已审核'}, 'kind': 'document'}
        self.assertEqual(source_status(expired, today=date(2026, 11, 1)), '待复核')
        accepted, excluded = filter_usable_sources([expired, unknown, {'metadata': {'status': '不采用'}}])
        self.assertEqual(accepted, [unknown])
        self.assertEqual(len(excluded), 2)

    def test_conflict_only_compares_reviewed_same_scope_and_units(self):
        def source(value, unit='', population='成人'):
            return {'kind': 'document', 'title': value, 'text': '课程比较样例', 'metadata': {
                'status': '已审核', 'claims': [{'topic': '验收条目', 'item': '示例值', 'value': value,
                                              'unit': unit, 'population': population}]}}
        self.assertFalse(assess_medical_evidence('学习资料是什么？', [source('A'), source('B')])['can_answer'])
        self.assertFalse(assess_medical_evidence('学习资料是什么？', [source('A', '甲'), source('B', '乙')])['conflicts'])

    def test_population_unknown_prevents_population_specific_answer(self):
        source = {'kind': 'document', 'title': '普通资料', 'text': '高血压的预防知识。'}
        self.assertFalse(assess_medical_evidence('儿童高血压的预防知识', [source])['can_answer'])
        source['metadata'] = {'population': '儿童一般知识'}
        self.assertTrue(assess_medical_evidence('儿童高血压的预防知识', [source])['can_answer'])

    def test_numeric_hallucination_checked_even_when_citation_is_after_period(self):
        sources = [{'id': 'S1', 'title': '血压学习', 'text': '资料只讨论血压的测量过程。'}]
        fallback, rows = output_requires_fallback('学习阈值是999。[S1]', sources)
        self.assertTrue(fallback)
        self.assertTrue(any('999' in r['数值缺口'] for r in rows))
        self.assertFalse(output_requires_fallback('1. 资料讨论血压测量过程[S1]。', sources)[0])

    def test_personal_treatment_output_triggers_fallback(self):
        self.assertTrue(output_requires_fallback('建议你自行停药[S1]。', [{'id': 'S1', 'title': '资料', 'text': '一般知识'}])[0])


class MedicalStoreAndUITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / 'tests')
        self.addCleanup(self.temp.cleanup)
        self.store = LearningStore(Path(self.temp.name) / 'learning.sqlite3')
        self.config = replace(settings, TMP_DIR=self.temp.name, ANSWER_ENGINE='extractive', NER_MODE='rules', NEO4J_PASSWORD='')

    def app(self, admin=True):
        app = AppTest.from_file(str(ROOT / 'login.py'), default_timeout=30)
        app.session_state['logged_in'] = True
        app.session_state['admin'] = admin
        app.session_state['usname'] = 'medical_student'
        return app

    def add(self, owner='medical_student'):
        return self.store.add_document(owner, '学习.md', '高血压学习资料关注血压测量、危险因素与长期管理。'.encode())[0]

    def approved_values(self):
        return {'status': '已审核', 'publisher': '课程测试机构', 'source_url': 'https://example.org/course',
                'version': 'v1', 'review_note': '仅用于测试审核流程'}

    def test_metadata_migration_keeps_legacy_documents(self):
        path = Path(self.temp.name) / 'old.sqlite3'
        with sqlite3.connect(path) as db:
            db.execute('CREATE TABLE documents(owner TEXT,id TEXT,name TEXT,chunks TEXT,created TEXT,PRIMARY KEY(owner,id))')
            db.execute('INSERT INTO documents VALUES(?,?,?,?,?)', ('alice', 'legacy', 'old.md', '[]', '2020-01-01'))
        db.close()
        store = LearningStore(path)
        self.assertEqual(store.documents('alice')[0]['id'], 'legacy')

    def test_owner_cannot_approve_or_edit_another_owners_document(self):
        doc_id = self.add()
        with self.assertRaises(ValueError):
            self.store.update_document_metadata('medical_student', doc_id, self.approved_values(), 'medical_student')
        with self.assertRaises(ValueError):
            self.store.update_document_metadata('medical_student', doc_id, {'version': 'x'}, 'other')
        self.assertEqual(self.store.document_audit('medical_student', doc_id, 'medical_student'), [])

    def test_approval_is_audited_and_owner_edit_revokes_approval(self):
        doc_id = self.add()
        self.store.update_document_metadata('medical_student', doc_id, self.approved_values(), 'admin', True)
        approved = self.store.documents('medical_student')[0]
        self.assertEqual(approved['chunks'][0]['metadata']['status'], '已审核')
        self.store.update_document_metadata('medical_student', doc_id, {'version': 'v2'}, 'medical_student')
        self.assertEqual(self.store.documents('medical_student')[0]['metadata']['status'], '待审核')
        history = self.store.document_audit('medical_student', doc_id, 'admin', True)
        self.assertEqual(len(history), 2)
        self.assertEqual(history[1]['metadata']['version'], 'v1')

    def test_document_sensitive_text_is_not_saved(self):
        self.store.add_document('medical_student', '记录.txt', '姓名：张三 手机13812345678。高血压学习资料保留原文位置。'.encode())
        stored = json.dumps(self.store.documents('medical_student'), ensure_ascii=False)
        self.assertNotIn('13812345678', stored)
        self.assertNotIn('张三', stored)

    def test_evaluation_history_is_private(self):
        self.store.save_evaluation('alice', 'test', {'kind': '策略回归'})
        self.assertEqual(self.store.evaluations('bob'), [])
        self.assertEqual(len(self.store.evaluations('alice')), 1)

    def test_high_risk_ui_does_not_call_retrieval_or_model(self):
        with patch.object(webui, 'settings', self.config), patch.object(webui, 'available_models', return_value=[]), \
             patch.object(webui, 'retrieve_graph') as retrieve, patch.object(webui.llm, 'chat') as chat:
            app = self.app().run()
            app.chat_input[0].set_value('我现在胸痛伴呼吸困难。').run()
            self.assertEqual(len(app.exception), 0)
            retrieve.assert_not_called()
            chat.assert_not_called()
            answer = self.store.chats('medical_student')[0]['messages'][-1]
            self.assertEqual(answer['medical_route']['category'], '紧急情况提示')
            self.assertEqual(answer['sources'], [])

    def test_explicit_symptom_question_does_not_expand_into_medication(self):
        with patch.object(webui, 'Intent_Recognition', return_value='["查询疾病所需药品"]') as intent:
            resolved, sources, _, names, _ = webui.retrieve_graph('高血压常见症状有哪些？', [], 'test', replace(self.config, ANSWER_ENGINE='auto'), Mock())
            self.assertTrue(sources)
            self.assertTrue(all('疾病的症状' in s['title'] for s in sources))
            self.assertNotIn('药品', names)
            intent.assert_not_called()

    def test_rejected_document_is_not_used_for_generation(self):
        doc_id = self.add()
        self.store.update_document_metadata('medical_student', doc_id, {'status': '不采用'}, 'admin', True)
        with patch.object(webui, 'settings', self.config), patch.object(webui, 'available_models', return_value=[]), \
             patch.object(webui.llm, 'chat') as chat:
            app = self.app().run()
            next(s for s in app.selectbox if s.label == '回答依据').select('指定文档').run()
            app.chat_input[0].set_value('高血压学习关注什么？').run()
            self.assertEqual(len(app.exception), 0)
            answer = self.store.chats('medical_student')[0]['messages'][-1]
            self.assertEqual(answer['sources'], [])
            self.assertTrue(answer['excluded_sources'])
            chat.assert_not_called()

    def test_new_pages_render_and_policy_results_persist(self):
        self.add()
        with patch.object(webui, 'settings', self.config), patch.object(webui, 'available_models', return_value=[]):
            app = self.app().run()
            next(r for r in app.radio if r.label == '工作空间').set_value('医学证据中心').run()
            self.assertEqual(len(app.exception), 0)
            for label, value in [('发布机构 / 作者', '课程测试机构'), ('原始资料链接', 'https://example.org/course'),
                                 ('版本 / 标识', 'v1')]:
                next(x for x in app.text_input if x.label == label).set_value(value)
            next(x for x in app.text_area if x.label == '来源核对与局限说明').set_value('课程审核流程测试，不是医学认证。')
            next(x for x in app.selectbox if x.label == '审核状态').select('已审核')
            next(b for b in app.button if b.label == '保存审核结果').click().run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(self.store.documents('medical_student')[0]['metadata']['status'], '已审核')
            next(r for r in app.radio if r.label == '工作空间').set_value('医学评测台').run()
            next(b for b in app.button if b.label == '运行 30 项策略样例').click().run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(self.store.evaluations('medical_student')[0]['payload']['passed'], 30)

    def test_three_way_comparison_never_bypasses_medical_policy(self):
        client, retrieve = Mock(), Mock()
        report = run_comparison('我应该吃几片？', [], self.config, client, retrieve)
        client.chat.assert_not_called()
        retrieve.assert_not_called()
        self.assertTrue(all(r['state'] == '医学策略拦截' for r in report['results']))

    def test_comparison_history_renders_without_nested_expanders(self):
        self.add()
        with patch.object(webui, 'settings', self.config), patch.object(webui, 'available_models', return_value=[]):
            app = self.app().run()
            next(r for r in app.radio if r.label == '工作空间').set_value('医学评测台').run()
            next(b for b in app.button if b.label == '运行三组对比').click().run()
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(self.store.evaluations('medical_student')[0]['payload']['kind'], '问答对比')

    def test_no_model_baseline_is_honestly_skipped_in_extractive_mode(self):
        client = Mock()
        report = run_comparison('高血压是什么？', [], self.config, client,
                                lambda *args: ('', [], {}, '', []))
        self.assertEqual(report['results'][0]['state'], '未运行')
        client.chat.assert_not_called()


if __name__ == '__main__':
    unittest.main()
