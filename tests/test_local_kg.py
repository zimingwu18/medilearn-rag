"""本地医学 JSON 图谱回退测试。"""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from local_kg import LocalMedicalKGClient, load_medical_json
from learning_rag import assess_evidence


class LocalKGTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'medical.json'
        rows = [
            {
                'name': '高血压', 'desc': '高血压学习简介', 'cause': '测试病因',
                'symptom': ['头痛', '眼花...'], 'common_drug': ['测试药'],
                'recommand_drug': ['备选药'], 'do_eat': ['芹菜'], 'recommand_eat': [],
                'not_eat': ['高盐食物'], 'check': ['血压'],
                'cure_department': ['内科', '心内科'], 'cure_way': ['健康管理'],
                'acompany': ['中风'], 'drug_detail': ['测试药,测试药厂'],
            },
            {'name': '偏头痛', 'desc': '偏头痛简介', 'symptom': ['头痛']},
        ]
        self.path.write_text('\n'.join(json.dumps(row, ensure_ascii=False) for row in rows),
                             encoding='utf-8')
        load_medical_json.cache_clear()

    def test_attribute_relation_and_origin_are_available(self):
        client = LocalMedicalKGClient(self.path)
        self.assertEqual(client.get_disease_attribute('高血压', '疾病简介'),
                         '高血压学习简介')
        self.assertEqual(client.get_related_entities(
            '高血压', '疾病的症状', '疾病症状'), ['头痛', '眼花'])
        self.assertEqual(client.evidence[0]['backend'], 'local_json')
        self.assertIn('本地只读回退', client.evidence[0]['origin'])
        self.assertFalse(client.evidence[0]['cypher'])
        assessment = assess_evidence(client.evidence)
        self.assertEqual(assessment['level'], '本地医学数据命中')
        self.assertEqual(assessment['local_json_hits'], 2)

    def test_reverse_symptom_and_drug_producer_indexes(self):
        client = LocalMedicalKGClient(self.path)
        self.assertEqual(client.get_diseases_by_symptom('头痛'), ['偏头痛', '高血压'])
        self.assertEqual(client.get_drug_producers('测试药'), ['测试药厂'])

    def test_unknown_disease_does_not_create_false_evidence(self):
        client = LocalMedicalKGClient(self.path)
        self.assertIsNone(client.get_disease_attribute('不存在疾病', '疾病简介'))
        self.assertEqual(client.evidence, [])


if __name__ == '__main__':
    unittest.main()
