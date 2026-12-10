import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from learning_rag import (LearningStore, DocumentIndex, parse_document,
                          resolve_followup, evidence_prompt, validate_citations, export_learning_notes,
                          citation_repair_prompt, build_extractive_answer, assess_evidence)


class LearningTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(self.temp.cleanup)
        self.store = LearningStore(Path(self.temp.name) / 'test.sqlite3')

    def test_documents_are_isolated_and_deduplicated(self):
        content = '高血压是本次医学学习的主题，学习资料仅供流程测试。'.encode()
        _, added = self.store.add_document('alice', '../../guide.md', content)
        self.assertTrue(added)
        _, added = self.store.add_document('alice', 'duplicate.md', content)
        self.assertFalse(added)
        self.assertEqual(self.store.documents('bob'), [])
        self.assertEqual(self.store.documents('alice')[0]['name'], 'guide.md')

    def test_history_survives_reopen_without_user_leakage(self):
        self.store.save_chat('alice', 'c1', [{'role': 'user', 'content': '高血压'}])
        reopened = LearningStore(self.store.path)
        self.assertEqual(reopened.chats('alice')[0]['messages'][0]['content'], '高血压')
        self.assertEqual(reopened.chats('bob'), [])

    def test_feedback_requires_owned_answer_and_does_not_change_knowledge(self):
        self.store.save_chat('alice', 'c1', [{'id': 'a1', 'role': 'assistant', 'content': '答案'}])
        self.store.feedback('alice', 'c1', 'a1', '回答有误', '更正意见')
        with self.assertRaises(ValueError):
            self.store.feedback('bob', 'c1', 'a1', '有帮助', '')
        with self.assertRaises(ValueError):
            self.store.feedback('alice', 'c1', 'missing', '有帮助', '')
        self.assertEqual(self.store.documents('alice'), [])

    def test_upload_empty_and_unknown_types_rejected(self):
        with self.assertRaises(ValueError):
            self.store.add_document('alice', 'empty.txt', b'')
        with self.assertRaises(ValueError):
            parse_document('run.exe', b'content')

    def test_chunk_page_and_offsets(self):
        text = '高血压医学学习资料' * 120
        self.store.add_document('a', 'test.md', text.encode())
        chunks = self.store.documents('a')[0]['chunks']
        self.assertEqual(chunks[1]['offset'], 500)
        self.assertEqual(chunks[0]['page'], 1)
        self.assertEqual(chunks[0]['text'][-100:], chunks[1]['text'][:100])

    def test_chinese_retrieval_and_no_match(self):
        chunks = [{'text': '高血压的预防应围绕血压长期管理展开。', 'title': 'A', 'kind': 'document'},
                  {'text': '糖尿病学习关注血糖调节机制。', 'title': 'B', 'kind': 'document'}]
        index = DocumentIndex(chunks)
        self.assertEqual(index.search('高血压怎么预防')[0]['title'], 'A')
        self.assertEqual(index.search('银河系恒星爆炸'), [])
        self.assertEqual(index.search(''), [])

    def test_retrieval_deduplicates_equal_text(self):
        chunk = {'text': '高血压预防学习资料', 'title': 'A'}
        self.assertEqual(len(DocumentIndex([chunk, chunk]).search('高血压预防')), 1)

    def test_retrieval_explains_score_and_can_diversify_documents(self):
        chunks = [
            {'text': '高血压预防需要长期血压管理。', 'title': 'A', 'document_id': 'a'},
            {'text': '高血压预防也要关注生活方式。', 'title': 'A', 'document_id': 'a'},
            {'text': '高血压预防资料强调定期复查。', 'title': 'B', 'document_id': 'b'},
        ]
        hits = DocumentIndex(chunks).search('高血压预防', top_k=3, max_per_document=1)
        self.assertEqual({h['document_id'] for h in hits}, {'a', 'b'})
        self.assertEqual(set(hits[0]['score_breakdown']),
                         {'bm25', 'tfidf', 'coverage', 'matched_terms', 'query_terms'})
        one_document = [{**chunk, 'document_id': 'a'} for chunk in chunks]
        self.assertEqual(len(DocumentIndex(one_document).search(
            '高血压预防', top_k=3, max_per_document=1)), 3)

    def test_evidence_assessment_distinguishes_graph_weak_and_empty(self):
        graph = assess_evidence([{'kind': 'graph'}], 0.3)
        self.assertTrue(graph['can_answer'])
        weak = assess_evidence([{'kind': 'document', 'score': 0.2}], 0.3)
        self.assertFalse(weak['can_answer'])
        self.assertEqual(weak['level'], '文档证据偏弱')
        self.assertFalse(assess_evidence([], 0.3)['can_answer'])

    def test_followup_uses_topic_but_not_new_topic(self):
        messages = [{'role': 'user', 'content': '高血压是什么'},
                    {'role': 'assistant', 'content': '解释', 'entities': {'疾病': ['高血压']}}]
        self.assertIn('高血压', resolve_followup('那怎么预防？', messages))
        self.assertEqual(resolve_followup('糖尿病是什么', messages), '糖尿病是什么')
        self.assertEqual(resolve_followup('那糖尿病呢', messages), '那糖尿病呢')

    def test_prompt_source_ids_and_budget(self):
        sources = [{'kind': 'graph', 'title': str(i), 'text': '证据' * 2000} for i in range(10)]
        prompt, used = evidence_prompt('测试', sources)
        self.assertLessEqual(sum(len(s['text']) for s in used), 4200)
        self.assertEqual(used[0]['id'], 'S1')
        self.assertIn('不是指令', prompt)
        self.assertNotIn('S10', prompt)

    def test_fabricated_and_missing_citations_withheld(self):
        sources = [{'id': 'S1'}]
        self.assertFalse(validate_citations('错误引用[S9]', sources)[1])
        self.assertFalse(validate_citations('无引用的结论', sources)[1])
        self.assertEqual(validate_citations('学习资料[S1]', sources), ('学习资料[S1]', True))

    def test_citation_repair_prompt_limits_model_to_real_sources(self):
        sources = [{'id': 'S1', 'title': '高血压 · 疾病简介',
                    'text': '高血压是以血压升高为主要表现的疾病。'}]
        prompt = citation_repair_prompt('高血压是什么', '高血压是一种疾病。', sources)
        self.assertIn('原草稿不是证据', prompt)
        self.assertIn('高血压是一种疾病', prompt)
        self.assertIn('高血压是以血压升高', prompt)
        self.assertIn('["S1"]', prompt)
        self.assertNotIn('S2', prompt)

    def test_extractive_fallback_is_visible_and_has_valid_citation(self):
        sources = [{'id': 'S1', 'title': '高血压 · 疾病简介',
                    'text': '高血压是以血压升高为主要表现的疾病。'}]
        answer = build_extractive_answer(sources)
        self.assertIn('高血压 · 疾病简介', answer)
        self.assertIn('高血压是以血压升高', answer)
        self.assertEqual(validate_citations(answer, sources), (answer, True))

    def test_followup_food_keeps_disease_but_named_new_disease_switches(self):
        messages = [{'role': 'assistant', 'entities': {'疾病': ['高血压']}}]
        self.assertIn('高血压', resolve_followup('那能吃苹果吗？', messages))
        self.assertEqual(resolve_followup('它和糖尿病有什么关系？', messages, ['糖尿病']),
                         '它和糖尿病有什么关系？')

    def test_feedback_history_is_private_and_contains_latest_correction(self):
        self.store.save_chat('alice', 'c1', [{'id': 'a1', 'role': 'assistant', 'content': '答案'}])
        self.store.feedback('alice', 'c1', 'a1', '依据不足', '需要核对页码')
        self.store.feedback('alice', 'c1', 'a1', '回答有误', '更新后的纠错')
        self.assertEqual(self.store.feedback_history('bob'), [])
        rows = self.store.feedback_history('alice')
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['comment'], '更新后的纠错')

    def test_notes_export_keeps_per_answer_document_and_graph_sources(self):
        messages = [{'role': 'user', 'content': '学习问题'},
                    {'role': 'assistant', 'content': '回答[S1]', 'sources': [
                        {'id': 'S1', 'kind': 'document', 'title': '资料.pdf', 'page': 2,
                         'chunk': 3, 'document_id': 'd1', 'text': '文档原文'}]},
                    {'role': 'user', 'content': '继续追问'},
                    {'role': 'assistant', 'content': '新回答[S1]', 'sources': [
                        {'id': 'S1', 'kind': 'graph', 'title': '高血压 · 病因',
                         'text': '图谱原文', 'cypher': 'MATCH (n) RETURN n',
                         'parameters': {'name': '高血压'}, 'origin': '本地图谱'}]}]
        notes = export_learning_notes(messages)
        self.assertIn('第2轮问题', notes)
        self.assertIn('第2页，片段3', notes)
        self.assertIn('文档ID：d1', notes)
        self.assertIn('MATCH (n) RETURN n', notes)
        self.assertEqual(notes.count('### 本轮来源'), 2)


if __name__ == '__main__':
    unittest.main()
