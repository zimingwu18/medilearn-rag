"""Neo4j 知识图谱查询封装。

把原 ``webui.py`` 中散落的 Cypher 查询集中到 :class:`KGClient`，统一处理：

* 空结果：返回空列表而非抛 ``IndexError``
* 异常：通过 logger 记录但不中断 UI 流
* 提示拼接：把 ``<提示>...</提示>`` 模板放在一处，便于后续维护

设计原则：**查询方法只返回数据**，提示文本拼接由调用方（例如 ``intent_router``）完成，
保持职责单一，便于单元测试。
"""

from __future__ import annotations

import logging
from typing import List, Optional, Sequence

logger = logging.getLogger(__name__)


class KGClient:
    """对 :class:`py2neo.Graph` 的薄封装。

    :param graph: 已建立连接的 py2neo Graph 实例；接受任意支持 ``run(cypher).data()`` 接口的对象，
                  方便测试时用 mock 替换。
    """

    def __init__(self, graph) -> None:
        self.graph = graph
        self.evidence: List[dict] = []
        self.errors: List[str] = []

    def reset_evidence(self) -> None:
        self.evidence.clear()
        self.errors.clear()

    def _record(self, entity, field, body, cypher, params) -> None:
        if body:
            item = {"kind": "graph", "backend": "neo4j", "title": f"{entity} · {field}",
                    "text": str(body), "cypher": cypher, "parameters": params,
                    "origin": "data/medical_new_2.json → Neo4j；原数据未提供逐条文献出处"}
            if item not in self.evidence:
                self.evidence.append(item)

    # ------------------------------------------------------------------ helpers

    def _run_first(self, cypher: str, **params) -> Optional[dict]:
        """运行 cypher，返回首行 dict；无结果或异常时返回 None。"""
        try:
            rows = self.graph.run(cypher, **params).data()
        except Exception:
            logger.exception("Cypher 查询失败: %s", cypher)
            self.errors.append("知识图谱查询失败，请检查服务和连接配置。")
            return None
        return rows[0] if rows else None

    def _run_all(self, cypher: str, **params) -> List[dict]:
        """运行 cypher，返回所有行；异常时返回空 list。"""
        try:
            return self.graph.run(cypher, **params).data() or []
        except Exception:
            logger.exception("Cypher 查询失败: %s", cypher)
            self.errors.append("知识图谱查询失败，请检查服务和连接配置。")
            return []

    # ------------------------------------------------------------------ queries

    def get_disease_attribute(self, disease: str, attribute: str) -> Optional[str]:
        """查询疾病的某个属性值（如疾病简介、疾病病因），无结果返回 None。"""
        if attribute not in {"疾病简介", "疾病病因", "预防措施", "治疗周期", "治愈概率", "疾病易感人群"}:
            raise ValueError("不支持的疾病属性")
        cypher = f"MATCH (a:疾病 {{名称: $name}}) RETURN a.`{attribute}` AS value"
        row = self._run_first(cypher, name=disease)
        if not row:
            return None
        # row 形如 {"a.疾病简介": "..."}，只取值
        values = [v for v in row.values() if v]
        if not values:
            return None
        value = "".join(str(v) for v in values)
        self._record(disease, attribute, value, cypher, {"name": disease})
        return value

    def get_related_entities(
        self, disease: str, relation: str, target_label: str
    ) -> List[str]:
        """查询疾病通过某关系连接的目标节点名称列表。"""
        allowed = {("疾病使用药品", "药品"), ("疾病宜吃食物", "食物"),
                   ("疾病忌吃食物", "食物"), ("疾病所需检查", "检查项目"),
                   ("疾病所属科目", "科目"), ("疾病的症状", "疾病症状"),
                   ("治疗的方法", "治疗方法"), ("疾病并发疾病", "疾病")}
        if (relation, target_label) not in allowed:
            raise ValueError("不支持的图谱关系")
        cypher = (f"MATCH (a:疾病 {{名称: $name}})-[:`{relation}`]->(b:`{target_label}`) "
                  "RETURN DISTINCT b.名称 AS name ORDER BY name")
        rows = self._run_all(cypher, name=disease)
        items = [list(row.values())[0] for row in rows if row and list(row.values())[0]]
        self._record(disease, relation, "、".join(items), cypher, {"name": disease})
        return items

    def get_diseases_by_symptom(self, symptom: str) -> List[str]:
        """通过症状反查可能的疾病名称列表。"""
        cypher = (
            "MATCH (a:疾病)-[:疾病的症状]->(b:疾病症状 {名称: $name}) "
            "RETURN DISTINCT a.名称 AS name ORDER BY name LIMIT 20"
        )
        rows = self._run_all(cypher, name=symptom)
        items = [list(row.values())[0] for row in rows if row and list(row.values())[0]]
        self._record(symptom, "症状关联疾病（非诊断，最多展示20项）", "、".join(items), cypher, {"name": symptom})
        return items

    def get_drug_producers(self, drug: str) -> List[str]:
        """查询某药品对应的药品商列表。"""
        cypher = (
            "MATCH (a:药品商)-[:生产]->(b:药品 {名称: $name}) "
            "RETURN DISTINCT a.名称 AS name ORDER BY name"
        )
        rows = self._run_all(cypher, name=drug)
        items = [list(row.values())[0] for row in rows if row and list(row.values())[0]]
        self._record(drug, "药品生产商", "、".join(items), cypher, {"name": drug})
        return items


# ---------------------------------------------------------------------- prompts

_PROMPT_TEMPLATE = "<提示>用户对{entity}可能有查询{action}需求，知识库内容如下：{body}</提示>"
_NO_INFO_TEXT = "图谱中无信息，查找失败。"


def build_attribute_prompt(entity: str, attribute: str, value: Optional[str]) -> str:
    """根据属性查询结果生成 ``<提示>...</提示>`` 文本。

    :param entity: 实体名（疾病名）
    :param attribute: 属性名（如 ``疾病简介``）
    :param value: 查询结果，None 或空字符串表示无信息
    """
    body = value if value else _NO_INFO_TEXT
    return _PROMPT_TEMPLATE.format(entity=entity, action=attribute, body=body)


def build_relation_prompt(entity: str, relation: str, items: Sequence[str]) -> str:
    """根据关系查询结果生成 ``<提示>...</提示>`` 文本。"""
    body = "、".join(items) if items else _NO_INFO_TEXT
    return _PROMPT_TEMPLATE.format(entity=entity, action=relation, body=body)
