from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kg_client import KGClient
from intent_router import route_intents, execute_intents


class Cursor:
    def __init__(self, rows):
        self.rows = rows
    def data(self):
        return self.rows


class Graph:
    def __init__(self, rows=None, error=False):
        self.rows = rows or []
        self.error = error
        self.calls = []
    def run(self, cypher, **params):
        self.calls.append((cypher, params))
        if self.error:
            raise RuntimeError('offline')
        return Cursor(self.rows)


class GraphTests(unittest.TestCase):
    def test_intent_comment_cannot_trigger_unselected_intent(self):
        specs = route_intents('["查询疾病治疗周期"] # 此处不查询治疗方法和药品')
        self.assertEqual([s.intent_name for s in specs], ['查询疾病治疗周期'])

    def test_symptom_lookup_is_the_sixteenth_explicit_intent(self):
        specs = route_intents('["查询症状可能关联的疾病"]')
        self.assertEqual([s.intent_name for s in specs], ['查询症状可能关联的疾病'])
        graph = Graph([{'name': '偏头痛'}])
        kg = KGClient(graph)
        prompt, intents = execute_intents('["查询症状可能关联的疾病"]',
                                          {'疾病症状': ['头痛']}, kg)
        self.assertEqual(intents, ['查询症状可能关联的疾病'])
        self.assertIn('偏头痛', prompt)
        self.assertEqual(graph.calls[0][1]['name'], '头痛')

    def test_multi_disease_queries_keep_both_sources(self):
        graph = Graph([{'value': '来自图谱的学习信息'}])
        kg = KGClient(graph)
        execute_intents('["查询疾病简介"]', {'疾病': ['高血压', '糖尿病']}, kg)
        self.assertEqual([p['name'] for _, p in graph.calls], ['高血压', '糖尿病'])
        self.assertEqual(len(kg.evidence), 2)

    def test_name_is_parameterized(self):
        graph = Graph([{'value': '简介'}])
        name = "x' MATCH (n) DETACH DELETE n //"
        KGClient(graph).get_disease_attribute(name, '疾病简介')
        self.assertNotIn(name, graph.calls[0][0])
        self.assertEqual(graph.calls[0][1]['name'], name)

    def test_unknown_identifier_rejected(self):
        kg = KGClient(Graph())
        with self.assertRaises(ValueError):
            kg.get_disease_attribute('高血压', '非法字段')
        with self.assertRaises(ValueError):
            kg.get_related_entities('高血压', '未知关系', '药品')

    def test_missing_data_is_not_evidence(self):
        kg = KGClient(Graph())
        self.assertIsNone(kg.get_disease_attribute('不存在', '疾病简介'))
        self.assertEqual(kg.evidence, [])

    def test_service_failure_is_different_from_missing_data(self):
        kg = KGClient(Graph(error=True))
        with self.assertLogs('kg_client', level='ERROR'):
            self.assertEqual(kg.get_diseases_by_symptom('头痛'), [])
        self.assertTrue(kg.errors)
        self.assertFalse(kg.evidence)


if __name__ == '__main__':
    unittest.main()
