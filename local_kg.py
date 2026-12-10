"""Neo4j 不可用或未建图时的本地医学 JSON 只读回退。

数据源与 ``build_up_graph.py`` 相同，都是 ``data/medical_new_2.json``。
该客户端保持与 :class:`kg_client.KGClient` 相同的查询接口，
但不修改原数据，也不伪装成已执行 Cypher。
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
from typing import Iterable, List, Optional


ATTRIBUTE_FIELDS = {
    "疾病简介": "desc",
    "疾病病因": "cause",
    "预防措施": "prevent",
    "治疗周期": "cure_lasttime",
    "治愈概率": "cured_prob",
    "疾病易感人群": "easy_get",
}

RELATION_FIELDS = {
    "疾病使用药品": ("common_drug", "recommand_drug"),
    "疾病宜吃食物": ("do_eat", "recommand_eat"),
    "疾病忌吃食物": ("not_eat",),
    "疾病所需检查": ("check",),
    "疾病所属科目": ("cure_department",),
    "疾病的症状": ("symptom",),
    "治疗的方法": ("cure_way",),
    "疾病并发疾病": ("acompany",),
}


def _unique_strings(values: Iterable) -> List[str]:
    """将字符串/列表展平为保持原顺序的去重文本列表。"""
    result: List[str] = []
    for value in values:
        candidates = value if isinstance(value, list) else [value]
        for item in candidates:
            if isinstance(item, list):
                item = item[0] if item else ""
            text = str(item).strip() if item is not None else ""
            if text and text not in result:
                result.append(text)
    return result


@lru_cache(maxsize=4)
def load_medical_json(path_text: str) -> dict:
    """加载并缓存医学 JSONL，构建疾病、症状和药品商索引。"""
    path = Path(path_text).resolve()
    diseases = {}
    symptoms = defaultdict(set)
    producers = defaultdict(set)
    with path.open("r", encoding="utf-8") as source:
        for raw_line in source:
            line = raw_line.strip().rstrip(",")
            if not line:
                continue
            row = json.loads(line)
            name = str(row.get("name", "")).strip()
            if not name:
                continue
            diseases[name] = row
            for symptom in _unique_strings(row.get("symptom", [])):
                cleaned = symptom[:-3] if symptom.endswith("...") else symptom
                if cleaned:
                    symptoms[cleaned].add(name)
            for detail in row.get("drug_detail", []) or []:
                if not isinstance(detail, str):
                    continue
                parts = [part.strip() for part in detail.split(",")]
                if len(parts) == 2 and all(parts):
                    # 与 build_up_graph.py 现有导入规则保持一致。
                    drug, producer = parts
                    producers[drug].add(producer)
    return {
        "diseases": diseases,
        "symptoms": {key: tuple(sorted(values)) for key, values in symptoms.items()},
        "producers": {key: tuple(sorted(values)) for key, values in producers.items()},
    }


class LocalMedicalKGClient:
    """从本地 JSON 提供与 ``KGClient`` 同形的只读查询。"""

    def __init__(self, data_path) -> None:
        self.data_path = Path(data_path).resolve()
        self.data = load_medical_json(str(self.data_path))
        self.evidence: List[dict] = []
        self.errors: List[str] = []

    def reset_evidence(self) -> None:
        self.evidence.clear()
        self.errors.clear()

    def _record(self, entity: str, field: str, body: str) -> None:
        if not body:
            return
        item = {
            "kind": "graph",
            "backend": "local_json",
            "title": f"{entity} · {field}",
            "text": body,
            "cypher": "",
            "parameters": {"name": entity},
            "origin": "data/medical_new_2.json（本地只读回退；Neo4j 未命中或不可用）",
        }
        if item not in self.evidence:
            self.evidence.append(item)

    def get_disease_attribute(self, disease: str, attribute: str) -> Optional[str]:
        if attribute not in ATTRIBUTE_FIELDS:
            raise ValueError("不支持的疾病属性")
        row = self.data["diseases"].get(disease)
        if not row:
            return None
        value = row.get(ATTRIBUTE_FIELDS[attribute])
        value = str(value).strip() if value is not None else ""
        if not value:
            return None
        self._record(disease, attribute, value)
        return value

    def get_related_entities(self, disease: str, relation: str, target_label: str) -> List[str]:
        allowed = {
            ("疾病使用药品", "药品"), ("疾病宜吃食物", "食物"),
            ("疾病忌吃食物", "食物"), ("疾病所需检查", "检查项目"),
            ("疾病所属科目", "科目"), ("疾病的症状", "疾病症状"),
            ("治疗的方法", "治疗方法"), ("疾病并发疾病", "疾病"),
        }
        if (relation, target_label) not in allowed:
            raise ValueError("不支持的图谱关系")
        row = self.data["diseases"].get(disease)
        if not row:
            return []
        fields = RELATION_FIELDS[relation]
        items = _unique_strings(row.get(field, []) for field in fields)
        if relation == "疾病所属科目" and items:
            # 建图脚本只保留 cure_department 的最后一级科室。
            items = items[-1:]
        if relation == "疾病的症状":
            items = [item[:-3] if item.endswith("...") else item for item in items]
        self._record(disease, relation, "、".join(items))
        return items

    def get_diseases_by_symptom(self, symptom: str) -> List[str]:
        items = list(self.data["symptoms"].get(symptom, ()))[:20]
        self._record(symptom, "症状关联疾病（非诊断，最多展示20项）", "、".join(items))
        return items

    def get_drug_producers(self, drug: str) -> List[str]:
        items = list(self.data["producers"].get(drug, ()))
        self._record(drug, "药品生产商", "、".join(items))
        return items

