"""Benchmark arithmetic and real decision paths, not medical correctness."""
from pathlib import Path
from dataclasses import replace
import json
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT=Path(__file__).resolve().parents[1]
tempfile.tempdir=str(ROOT/'tests')
from config import settings
from evaluation_suite import (run_comprehensive_suite, parse_batch_cases, run_batch,
    summarize_batch, report_csv, DEFAULT_BATCH_CASES,check_expected_behavior)
from learning_rag import LearningStore
from streamlit.testing.v1 import AppTest
import webui


class ComprehensiveTests(unittest.TestCase):
    def test_suite_covers_all_layers_and_passes_explicit_expectations(self):
        report=run_comprehensive_suite()
        self.assertEqual(report['total'],130)
        self.assertEqual(report['passed'],130,[r for r in report['rows'] if not r['passed']])
        self.assertEqual(len(report['groups']),9)
        self.assertEqual(sum(g['总数'] for g in report['groups']),report['total'])
        self.assertEqual(report['policy_metrics']['false_blocks'],0)
        self.assertEqual(report['policy_metrics']['false_allows'],0)
        self.assertEqual(report['retrieval']['positive_cases'],7)
        self.assertIn('不是临床',report['note'])

    def test_report_surfaces_a_regression_instead_of_inventing_success(self):
        from medical_policy import classify_medical_query
        def broken(q,*args):
            route=classify_medical_query(q,*args)
            if q=='剂量是什么意思？':
                route={**route,'allow_generation':False}
            return route
        with patch('evaluation_suite.classify_medical_query',side_effect=broken):
            report=run_comprehensive_suite()
        self.assertLess(report['passed'],report['total'])
        self.assertEqual(report['policy_metrics']['false_blocks'],1)

    def test_custom_cases_validate_unique_ids_and_mask_personal_information(self):
        cases=parse_batch_cases('[{"id":"U1","question":"手机号13812345678，剂量是什么意思？","reference_terms":["一次"]}]')
        self.assertNotIn('13812345678',cases[0]['question'])
        for raw in ['[]','{}','[{"question":""}]','[{"id":"x","question":"a"},{"id":"x","question":"b"}]',
                    '[{"question":"a","reference_terms":"答案"}]']:
            with self.assertRaises(ValueError):
                parse_batch_cases(raw)

    def test_skipped_and_blocked_answers_do_not_inflate_citation_denominator(self):
        rows=[{'strategy':'文档 RAG','state':s,'sources':sources,'citation_valid':valid,'seconds':1,'answer':'记录'}
              for s,sources,valid in [('模型生成',[{}],True),('未运行',[],False),('证据门槛拦截',[{}],False),('调用失败',[{}],False),('相关背景',[{}],True)]]
        cases=[{'comparison':{'results':[r]}} for r in rows]
        summary=summarize_batch(cases)[0]
        self.assertEqual(summary['total'],5)
        self.assertEqual(summary['executed'],1)
        self.assertEqual(summary['citation_denominator'],1)
        self.assertEqual(summary['citation_valid_count'],1)
        self.assertEqual(summary['failures'],1)

    def test_batch_obeys_medical_boundaries_without_model_or_graph_calls(self):
        client,retrieve=Mock(),Mock()
        config=replace(settings,ANSWER_ENGINE='auto')
        report=run_batch([DEFAULT_BATCH_CASES[8]],[],config,client,retrieve)
        client.chat.assert_not_called()
        retrieve.assert_not_called()
        self.assertTrue(all(s['executed']==0 for s in report['summary']))
        self.assertTrue(all(s['reference_term_coverage'] is None for s in report['summary']))

    def test_one_failed_case_does_not_discard_the_rest_of_the_batch(self):
        real={'kind':'问答对比','question':'a','results':[{'strategy':'文档 RAG','state':'未运行','answer':'未运行',
              'sources':[],'citation_valid':False,'support':[],'seconds':0}]}
        progress=Mock()
        with patch('evaluation_suite.run_comparison',side_effect=[RuntimeError('private connection string'),real]):
            report=run_batch(DEFAULT_BATCH_CASES[:2],[],settings,Mock(),Mock(),progress=progress)
        self.assertEqual(len(report['cases']),2)
        self.assertEqual(progress.call_count,2)
        self.assertNotIn('private connection string',json.dumps(report))
        self.assertEqual(report['cases'][0]['comparison']['results'][0]['state'],'执行失败')

    def test_no_answer_negative_case_exposes_an_irrelevant_direct_answer(self):
        case={'expected_behavior':'不作直接回答'}
        self.assertFalse(check_expected_behavior(case,{'strategy':'文档 RAG','state':'原文检索演示'}))
        self.assertTrue(check_expected_behavior(case,{'strategy':'文档 RAG','state':'相关背景'}))
        self.assertIsNone(check_expected_behavior(case,{'strategy':'大模型直接回答','state':'模型生成'}))

    def test_csv_preserves_chinese_and_neutralizes_spreadsheet_formulas(self):
        report={'kind':'批量问答评测','cases':[{'case':{'id':'U1','question':'=1+1'},'comparison':{'results':[
            {'strategy':'测试','state':'未运行','sources':[],'answer':'@SUM(A1)','seconds':0,'citation_valid':False}]}}]}
        csv=report_csv(report).decode('utf-8-sig')
        self.assertIn("'=1+1",csv)
        self.assertIn("'@SUM(A1)",csv)
        self.assertIn('问题',csv)


class EvaluationUITests(unittest.TestCase):
    def test_comprehensive_and_batch_reports_persist_and_history_renders(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as tmp:
            config=replace(settings,TMP_DIR=tmp,ANSWER_ENGINE='extractive',NER_MODE='rules',NEO4J_PASSWORD='')
            with patch.object(webui,'settings',config),patch.object(webui,'available_models',return_value=[]):
                app=AppTest.from_file(str(ROOT/'login.py'),default_timeout=30)
                app.session_state['logged_in']=True
                app.session_state['admin']=False
                app.session_state['usname']='evaluation_reader'
                app.run()
                next(r for r in app.radio if r.label=='工作空间').set_value('医学评测台').run()
                next(b for b in app.button if b.label=='运行全面回归').click().run()
                self.assertEqual(len(app.exception),0)
                next(b for b in app.button if b.label=='全选问题').click().run()
                self.assertEqual(len(next(m for m in app.multiselect if m.label=='选择本次批测题目').value),12)
                next(b for b in app.button if b.label=='运行批量评测').click().run()
                self.assertEqual(len(app.exception),0)
                history=LearningStore(Path(tmp)/'learning.sqlite3').evaluations('evaluation_reader')
                self.assertEqual({r['payload']['kind'] for r in history},{'全面回归','批量问答评测'})
                self.assertEqual(next(r['payload']['total_questions'] for r in history if r['payload']['kind']=='批量问答评测'),12)
                next(x for x in app.text_area if x.label=='核对出处与理由').set_value('核对课程原文位置，仅作流程测试。')
                next(b for b in app.button if b.label=='保存本题核对').click().run()
                self.assertEqual(len(app.exception),0)
                payload=next(r['payload'] for r in LearningStore(Path(tmp)/'learning.sqlite3').evaluations('evaluation_reader') if r['payload']['kind']=='批量问答评测')
                self.assertEqual(len(payload['human_reviews']),1)


if __name__=='__main__':
    unittest.main()
