import os
import streamlit as st
import pickle
import json
import ollama
import py2neo
import re
import logging
from time import perf_counter
from collections import Counter
from typing import Dict, List, Tuple

from config import settings
from logging_setup import setup_logging
from kg_client import (
    KGClient,
    build_attribute_prompt,
    build_relation_prompt,
)
from local_kg import LocalMedicalKGClient
from intent_router import execute_intents, route_intents
from learning_rag import (LearningStore, DocumentIndex, resolve_followup,
                          evidence_prompt, validate_citations, citation_repair_prompt,
                          build_extractive_answer, new_id, export_learning_notes, assess_evidence)
from learning_rag import attach_verbatim_citations
from ui_helpers import (APP_CSS, MODE_DESCRIPTIONS, QUICK_PROMPTS, chat_window_label,
                        conversation_metrics, document_metrics, readiness_notice)
from runtime_config import load_config, MODES
from graph_explorer import rule_entities, rule_intents
from workspace_pages import (render_documents, render_graph, render_dashboard, render_settings)
from ui_helpers import local_timestamp
from medical_policy import (classify_medical_query, redact_sensitive, filter_usable_sources,
                            assess_medical_evidence, output_requires_fallback, source_status, redact_payload,
                            filter_negated_entities)
from medical_pages import render_evidence_center, render_medical_evaluation
from learning_profiles import PROFILES, get_profile, structure_profile_answer
from medical_basics import retrieve_basic_reference

setup_logging()
logger = logging.getLogger(__name__)
llm = ollama.Client(host=settings.OLLAMA_HOST, timeout=120)



@st.cache_resource
def load_model(cache_model: str):
    """加载 NER 推理所需的全部资源（被 streamlit 缓存）。

    返回 ``(glm_tokenizer, glm_model, bert_tokenizer, bert_model, idx2tag, rule, tfidf_r, device)``，
    其中 ``glm_*`` 已废弃返回 ``None``，仅为保持原签名不破坏调用方。
    """
    import torch
    from transformers import BertTokenizer
    import ner_model as ner

    device = torch.device(('cuda:0' if torch.cuda.is_available() else 'cpu')
                          if settings.NER_DEVICE == 'auto' else settings.NER_DEVICE)
    # ChatGLM 路径已废弃；保留 None 占位避免下游解包错误
    glm_model = None
    glm_tokenizer = None
    # 加载 Bert 模型
    with open(os.path.join(settings.TMP_DIR, 'tag2idx.npy'), 'rb') as f:
        tag2idx = pickle.load(f)
    idx2tag = [tag for tag, idx in sorted(tag2idx.items(), key=lambda item: item[1])]
    rule = ner.rule_find()
    tfidf_r = ner.tfidf_alignment()
    model_name = settings.NER_MODEL_NAME
    bert_tokenizer = BertTokenizer.from_pretrained(model_name)
    bert_model = ner.Bert_Model(model_name, hidden_size=128, tag_num=len(tag2idx), bi=True)
    bert_model.load_state_dict(torch.load(
        os.path.join(settings.MODEL_DIR, f'{cache_model}.pt'), map_location=device,
        weights_only=True,
    ))
    bert_model = bert_model.to(device)
    bert_model.eval()
    return glm_tokenizer, glm_model, bert_tokenizer, bert_model, idx2tag, rule, tfidf_r, device



def Intent_Recognition(query: str, choice: str, inference_client=None, num_ctx=None) -> str:
    """调用 ollama 上的 LLM 做意图识别，返回 LLM 原始文本输出。

    :param query: 用户问题
    :param choice: ollama 模型名称
    :return: LLM 输出文本，期望包含「查询XX」格式的意图标签列表，由
             :func:`intent_router.execute_intents` 解析。
    """
    prompt = f"""
阅读下列提示，回答问题（问题在输入的最后）:
当你试图识别用户问题中的查询意图时，你需要仔细分析问题，并在16个预定义的查询类别中一一进行判断。对于每一个类别，思考用户的问题是否含有与该类别对应的意图。如果判断用户的问题符合某个特定类别，就将该类别加入到输出列表中。这样的方法要求你对每一个可能的查询意图进行系统性的考虑和评估，确保没有遗漏任何一个可能的分类。

**查询类别**
- "查询疾病简介"
- "查询疾病病因"
- "查询疾病预防措施"
- "查询疾病治疗周期"
- "查询治愈概率"
- "查询疾病易感人群"
- "查询疾病所需药品"
- "查询疾病宜吃食物"
- "查询疾病忌吃食物"
- "查询疾病所需检查项目"
- "查询疾病所属科目"
- "查询疾病的症状"
- "查询疾病的治疗方法"
- "查询疾病的并发疾病"
- "查询药品的生产商"
- "查询症状可能关联的疾病"

在处理用户的问题时，请按照以下步骤操作：
- 仔细阅读用户的问题。
- 对照上述查询类别列表，依次考虑每个类别是否与用户问题相关。
- 如果用户问题明确或隐含地包含了某个类别的查询意图，请将该类别的描述添加到输出列表中。
- 确保最终的输出列表包含了所有与用户问题相关的类别描述。

以下是一些含有隐晦性意图的例子，每个例子都采用了输入和输出格式，并包含了对你进行思维链形成的提示：
**示例1：**
输入："睡眠不好，这是为什么？"
输出：["查询疾病简介","查询疾病病因"]  # 这个问题隐含地询问了睡眠不好的病因
**示例2：**
输入："感冒了，怎么办才好？"
输出：["查询疾病简介","查询疾病所需药品", "查询疾病的治疗方法"]  # 用户可能既想知道应该吃哪些药品，也想了解治疗方法
**示例3：**
输入："跑步后膝盖痛，需要吃点什么？"
输出：["查询疾病简介","查询疾病宜吃食物", "查询疾病所需药品"]  # 这个问题可能既询问宜吃的食物，也可能在询问所需药品
**示例4：**
输入："我怎样才能避免冬天的流感和感冒？"
输出：["查询疾病简介","查询疾病预防措施"]  # 询问的是预防措施，但因为提到了两种疾病，这里隐含的是对共同预防措施的询问
**示例5：**
输入："头疼是什么原因，应该怎么办？"
输出：["查询疾病简介","查询疾病病因", "查询疾病的治疗方法"]  # 用户询问的是头疼的病因和治疗方法
**示例6：**
输入："如何知道自己是不是有艾滋病？"
输出：["查询疾病简介","查询疾病所需检查项目","查询疾病病因"]  # 用户想知道自己是不是有艾滋病，一定一定要进行相关检查，这是根本性的！其次是查看疾病的病因，看看自己的行为是不是和病因重合。
**示例7：**
输入："我该怎么知道我自己是否得了21三体综合症呢？"
输出：["查询疾病简介","查询疾病所需检查项目","查询疾病病因"]  # 用户想知道自己是不是有21三体综合症，一定一定要进行相关检查(比如染色体)，这是根本性的！其次是查看疾病的病因。
**示例8：**
输入："感冒了，怎么办？"
输出：["查询疾病简介","查询疾病的治疗方法","查询疾病所需药品","查询疾病所需检查项目","查询疾病宜吃食物"]  # 问怎么办，首选治疗方法。然后是要给用户推荐一些药，最后让他检查一下身体。同时，也推荐一下食物。
**示例9：**
输入："癌症会引发其他疾病吗？"
输出：["查询疾病简介","查询疾病的并发疾病","查询疾病简介"]  # 显然，用户问的是疾病并发疾病，随后可以给用户科普一下癌症简介。
**示例10：**
输入："葡萄糖浆的生产者是谁？葡萄糖浆是谁生产的？"
输出：["查询药品的生产商"]  # 显然，用户想要问药品的生产商
通过上述例子，我们希望你能够形成一套系统的思考过程，以准确识别出用户问题中的所有可能查询意图。请仔细分析用户的问题，考虑到其可能的多重含义，确保输出反映了所有相关的查询意图。

**注意：**
- 你的所有输出，都必须在这个范围内上述**查询类别**范围内，不可创造新的名词与类别！
- 参考上述5个示例：在输出查询意图对应的列表之后，请紧跟着用"#"号开始的注释，简短地解释为什么选择这些意图选项。注释应当直接跟在列表后面，形成一条连续的输出。
- 你的输出的类别数量不应该超过5，如果确实有很多个，请你输出最有可能的5个！同时，你的解释不宜过长，但是得富有条理性。

现在，你已经知道如何解决问题了，请你解决下面这个问题并将结果输出！
问题输入："{query}"
输出的时候请确保输出内容都在**查询类别**中出现过。确保输出类别个数**不要超过5个**！确保你的解释和合乎逻辑的！注意，如果用户询问了有关疾病的问题，一般都要先介绍一下疾病，也就是有"查询疾病简介"这个需求。
再次检查你的输出都包含在**查询类别**:"查询疾病简介"、"查询疾病病因"、"查询疾病预防措施"、"查询疾病治疗周期"、"查询治愈概率"、"查询疾病易感人群"、"查询疾病所需药品"、"查询疾病宜吃食物"、"查询疾病忌吃食物"、"查询疾病所需检查项目"、"查询疾病所属科目"、"查询疾病的症状"、"查询疾病的治疗方法"、"查询疾病的并发疾病"、"查询药品的生产商"、"查询症状可能关联的疾病"。
"""
    rec_result = (inference_client or llm).generate(model=choice, prompt=prompt,
                             options={'temperature': 0, 'num_ctx': num_ctx or settings.OLLAMA_NUM_CTX})['response']
    logger.debug('意图识别结果: %s', rec_result)
    return rec_result


def add_shuxing_prompt(entity, shuxing, client):
    """[转发] 查询疾病属性并生成 ``<提示>...</提示>`` 文本。

    历史接口保留：第三个参数 ``client`` 既可以是 ``py2neo.Graph``，也可以是
    :class:`kg_client.KGClient`。统一委托给 :class:`KGClient` 实现。
    """
    kg = (client if isinstance(client, (KGClient, LocalMedicalKGClient))
          else KGClient(client))
    value = kg.get_disease_attribute(entity, shuxing)
    return build_attribute_prompt(entity, shuxing, value)


def add_lianxi_prompt(entity, lianxi, target, client):
    """[转发] 查询疾病关系并生成 ``<提示>...</提示>`` 文本。"""
    kg = (client if isinstance(client, (KGClient, LocalMedicalKGClient))
          else KGClient(client))
    items = kg.get_related_entities(entity, lianxi, target)
    return build_relation_prompt(entity, lianxi, items)
def generate_prompt(
    response: str,
    query: str,
    client,
    bert_model,
    bert_tokenizer,
    rule,
    tfidf_r,
    device,
    idx2tag,
    entities_override=None,
) -> Tuple[str, str, Dict[str, str]]:
    """根据 LLM 意图识别输出与 NER 抽取结果，组装最终送给 LLM 的 prompt。

    :return: ``(prompt, intents_str, entities)``；``intents_str`` 是「、」拼接的中文意图名。
    """
    entities = (entities_override if entities_override is not None else
                ner.get_ner_result(bert_model, bert_tokenizer, query, rule, tfidf_r,
                                   device, idx2tag, multiple=True))
    # 统一封装为 KGClient（若调用方已传入 KGClient 则直接复用）
    kg = (client if isinstance(client, (KGClient, LocalMedicalKGClient))
          else KGClient(client))
    yitu: List[str] = []
    prompt = "<指令>你是一个医疗问答机器人，你需要根据给定的提示回答用户的问题。请注意，你的全部回答必须完全基于给定的提示，不可自由发挥。如果根据提示无法给出答案，立刻回答“根据已知信息无法回答该问题”。</指令>"
    prompt +="<指令>请你仅针对医疗类问题提供简洁和专业的回答。如果问题不是医疗相关的，你一定要回答“我只能回答医疗相关的问题。”，以明确告知你的回答限制。</指令>"
    # 用表驱动的意图路由替换原本 16 个重复 if 块；
    # intent_router 内部已修复「治疗周期 vs 治疗方法」子串误匹配 bug。
    intent_prompt, intent_names = execute_intents(response, entities, kg)
    prompt += intent_prompt
    yitu.extend(intent_names)
    # “XX是什么/介绍XX”属于可确定的简介意图。即使小模型的意图输出
    # 格式偶尔不符合要求，也不应让已识别的疾病因此零证据。
    has_disease = bool(entities.get('疾病'))
    asks_for_intro = any(marker in query for marker in ('是什么', '介绍', '了解'))
    if has_disease and (not intent_names or
                        (asks_for_intro and '查询疾病简介' not in intent_names)):
        fallback_prompt, fallback_names = execute_intents(
            '["查询疾病简介"]', entities, kg
        )
        prompt += fallback_prompt
        for name in fallback_names:
            if name not in yitu:
                yitu.append(name)
    if ('疾病症状' in entities and '疾病' not in entities
            and '查询症状可能关联的疾病' not in intent_names):
        # 兼容未学会第16类意图的旧模型：症状反查继续作为确定性兜底。
        for symptom in entities['疾病症状']:
            res = kg.get_diseases_by_symptom(symptom)
            if res:
                all_en = "、".join(res)
                prompt += (f"<提示>图谱中与{symptom}关联的疾病包括{all_en}，仅供知识学习，"
                           "不代表诊断。请补充明确疾病或学习主题。</提示>")
                yitu.append('查询症状可能关联的疾病（规则兜底）')
    if not kg.evidence:
        prompt += f"<提示>提示：知识库异常，没有相关信息！请你直接回答“根据已知信息无法回答该问题”！</提示>"
    prompt += f"<用户问题>{query}</用户问题>"
    prompt += f"<注意>现在你已经知道给定的“<提示></提示>”和“<用户问题></用户问题>”了,你要极其认真的判断提示里是否有用户问题所需的信息，如果没有相关信息，你必须直接回答“根据已知信息无法回答该问题”。</注意>"

    prompt += f"<注意>你一定要再次检查你的回答是否完全基于“<提示></提示>”的内容，不可产生提示之外的答案！换而言之，你的任务是根据用户的问题，将“<提示></提示>”整理成有条理、有逻辑的语句。你起到的作用仅仅是整合提示的功能，你一定不可以利用自身已经存在的知识进行回答，你必须从提示中找到问题的答案！</注意>"
    prompt += f"<注意>你必须充分的利用提示中的知识，不可将提示中的任何信息遗漏，你必须做到对提示信息的充分整合。你回答的任何一句话必须在提示中有所体现！如果根据提示无法给出答案，你必须回答“根据已知信息无法回答该问题”。<注意>"
    
    
    logger.debug('prompt: %s', prompt)
    return prompt,"、".join(yitu),entities



def ans_stream(prompt):
    """[已弃用] 旧版 ChatGLM 流式回答接口。

    项目当前使用 ollama 通过 ``ollama.chat(..., stream=True)`` 在 ``main()`` 内直接
    流式输出，已不再依赖 ChatGLM；此函数仅作为历史占位保留为空实现，避免外部潜在引用
    报错。如需恢复 ChatGLM 流式回答，请实现一个接受 (model, tokenizer, prompt) 的版本。
    """
    raise NotImplementedError(
        "ans_stream 已弃用，请使用 main() 中的 ollama.chat 流式调用"
    )


@st.cache_data(ttl=30)
def available_models(host=None):
    try:
        result = ollama.Client(host=host or settings.OLLAMA_HOST, timeout=5).list()
        return [item.get('name', item.get('model', '')) for item in result.get('models', [])]
    except Exception:
        return []


def retrieve_graph(query, history, choice, config, inference_client):
    """Retrieve with explicit neural/rule and Neo4j/local fallback provenance."""
    basic_sources = retrieve_basic_reference(query)
    if basic_sources:
        return query, basic_sources, {}, '基础医学术语解释', ['命中内置有来源的基础释义，未进行症状推断或个体用药计算。']
    local = LocalMedicalKGClient(os.path.join(config.DATA_DIR, 'medical_new_2.json'))
    explicit = rule_entities(query, local.data)
    topics = explicit.get('疾病', []) + explicit.get('药品', [])
    resolved = resolve_followup(query, history, topics)
    entities = rule_entities(resolved, local.data)
    diagnostics = []
    neural = False
    if config.NER_MODE == 'auto':
        try:
            _, _, tokenizer, model, idx2tag, rule, tfidf, device = load_model(config.NER_CHECKPOINT)
            import ner_model as ner
            predicted = ner.get_ner_result(model, tokenizer, resolved, rule, tfidf,
                                           device, idx2tag, multiple=True)
            entities.update({k: v for k, v in predicted.items() if v})
            neural = True
        except Exception:
            logger.warning('NER unavailable; using exact dictionary matches')
            diagnostics.append('NER 不可用，已回退到本地词典规则识别。')
    entities, excluded_entities = filter_negated_entities(resolved, entities)
    if excluded_entities:
        diagnostics.append('已跳过否定表达中的实体：' + '、'.join(excluded_entities) + '。')
    names = rule_intents(resolved, entities)
    explicit_intro = any(word in resolved for word in ('是什么', '介绍', '概述', '简介', '了解'))
    ambiguous = not names or (names == ['查询疾病简介'] and not explicit_intro)
    if config.ANSWER_ENGINE != 'extractive' and ambiguous:
        try:
            response = Intent_Recognition(resolved, choice, inference_client, config.OLLAMA_NUM_CTX)
            model_names = [s.intent_name for s in route_intents(response)]
            names = model_names or names
        except Exception:
            diagnostics.append('意图模型不可用，已使用关键词规则路由。')
    elif names:
        diagnostics.append('显式问题按实际询问主题路由，不扩展额外意图。')
    response = json.dumps(names, ensure_ascii=False)
    client = local
    if config.NEO4J_PASSWORD:
        try:
            client = KGClient(py2neo.Graph(config.NEO4J_URL, user=config.NEO4J_USER,
                                          password=config.NEO4J_PASSWORD, name=config.NEO4J_DBNAME))
        except Exception:
            diagnostics.append('Neo4j 未连接，使用本地医学 JSON。')
    else:
        diagnostics.append('未配置 Neo4j，使用本地医学 JSON。')
    intent_names = [spec.intent_name for spec in route_intents(response)]
    for spec in route_intents(response):
        entity = entities.get(spec.entity_key, [])
        for name in entity if isinstance(entity, list) else [entity]:
            previous = len(client.evidence)
            execute_intents(json.dumps([spec.intent_name], ensure_ascii=False), {spec.entity_key: name}, client)
            if isinstance(client, KGClient) and len(client.evidence) == previous:
                execute_intents(json.dumps([spec.intent_name], ensure_ascii=False), {spec.entity_key: name}, local)
    if isinstance(client, KGClient):
        if client.evidence:
            diagnostics.append('已查询在线 Neo4j 并取得图谱证据。')
        if local.evidence:
            diagnostics.append('部分图谱查询未命中，已补充本地 JSON 证据。')
    sources = client.evidence + (local.evidence if client is not local else [])
    diagnostics.extend(client.errors)
    diagnostics.append('实体识别：BERT + 规则。' if neural else '实体识别：本地词典规则。')
    return resolved, sources, entities, '、'.join(intent_names), diagnostics


def _is_streamlit_app_test() -> bool:
    """识别 Streamlit 官方 AppTest 会话。

    Streamlit 1.32 的 AppTest 尚未实现 ``download_button`` 节点。真实浏览器会话
    仍正常显示导出按钮；测试会话跳过该控件，避免测试框架本身报错。
    """
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        context = get_script_run_ctx(suppress_warning=True)
        return bool(context and context.session_id == 'test session id')
    except (ImportError, AttributeError, TypeError):
        return False


def render_answer(message, store, owner, chat_id, show_ent, show_int, show_prompt):
    if message.get('learning_style'):
        st.caption(message['learning_style'] + ' · ' + message.get('answer_policy_label', ''))
    if message.get('medical_route'):
        route = message['medical_route']
        st.caption(f"{route['category']} · {route['level']}")
    st.markdown(message['content'])
    st.caption(message.get('evidence_status', ''))
    if message.get('medical_route'):
        with st.expander('为什么采用这种回答方式'):
            route = message['medical_route']
            st.write(route['reason'])
            if route['negated_mentions']:
                st.write('识别到否定：' + '、'.join(route['negated_mentions']))
            if route['special_populations']:
                st.write('涉及人群：' + '、'.join(route['special_populations']))
            st.caption(route['limitation'])
            for reference in route.get('references', []):
                st.markdown(f"[{reference['title']}]({reference['url']})")
    if message.get('medical_evidence'):
        with st.expander('医学证据检查与缺口'):
            audit = message['medical_evidence']
            for note in audit['limitations']:
                st.write(note)
            if audit['conflicts']:
                st.json(audit['conflicts'])
            for item in message.get('excluded_sources', []):
                st.caption(item['title'] + '：已排除（' + item['reason'] + '）')
            st.caption(audit['method'])
    if message.get('support_audit'):
        with st.expander('结论与证据对照'):
            st.table(message['support_audit'])
            st.caption('这里只核对编号、词法和数值缺口，不能自动证明医学结论正确。')
    if 'elapsed_seconds' in message:
        with st.expander('本轮处理流程与参数'):
            st.markdown('**问题理解 → 证据检索 → 证据判断 → 回答与引用核对**')
            st.write('实际检索问题：', message.get('resolved_query', ''))
            st.write('实体：', message.get('entities', {}))
            st.write('识别意图：', message.get('yitu') or '文档检索，不经过图谱意图路由')
            backends = Counter(s.get('backend', s.get('kind', 'unknown')) for s in message.get('sources', []))
            st.write('来源组成：', dict(backends))
            st.caption(f"处理耗时 {message['elapsed_seconds']} 秒 · 配置策略 {message.get('config_snapshot', {}).get('engine', 'auto')}")
            st.json(message.get('config_snapshot', {}))
    retrieval = message.get('retrieval')
    if retrieval:
        with st.expander('检索判断'):
            st.write(f"**{retrieval['level']}**：{retrieval['reason']}")
            st.caption(retrieval['note'])
    sources = message.get('sources', [])
    if sources:
        with st.expander(f'查看回答依据与原文（{len(sources)}项）'):
            for source in sources:
                with st.container(border=True):
                    location = (' · 基础医学参考资料' if source.get('reference_url') else
                                f" · 第{source['page']}页 · 片段{source['chunk']}"
                                if source['kind'] == 'document'
                                else (' · 本地医学数据回退'
                                      if source.get('backend') == 'local_json'
                                      else ' · 知识图谱'))
                    st.markdown(f"**[{source['id']}] {source['title']}{location}**")
                    st.text(source['text'])
                    meta = source.get('metadata', {})
                    st.caption(f"审核状态：{source_status(source)} · 版本：{meta.get('version') or '未知'} · 发布日期：{meta.get('published_date') or '未知'}")
                    if meta.get('population'):
                        st.caption('适用范围：' + meta['population'])
                    if meta.get('source_url'):
                        st.markdown(f"[查看原始资料]({meta['source_url']})")
                    if source['kind'] == 'graph':
                        st.caption(source['origin'])
                        if source.get('cypher'):
                            st.code(source['cypher'], language='cypher')
                        if source.get('parameters'):
                            st.json(source['parameters'])
                    else:
                        detail = source.get('score_breakdown', {})
                        score_text = (source['metadata']['retrieval_method'] if source.get('reference_url') else
                                      f"文档ID：{source['document_id']}；匹配分数：{source.get('score', 0):.3f}")
                        if detail:
                            score_text += (f"；BM25贡献 {detail['bm25']:.3f}；TF-IDF贡献 {detail['tfidf']:.3f}；"
                                           f"关键词覆盖贡献 {detail['coverage']:.3f}")
                        st.caption(score_text)
    if show_ent:
        with st.expander('实体识别结果'):
            st.write(message.get('entities', message.get('ent', '')))
    if show_int:
        with st.expander('意图识别结果'):
            st.write(message.get('yitu', ''))
    if show_prompt:
        with st.expander('点击显示知识库信息'):
            st.text(message.get('prompt', ''))
    answer_id = message.get('id')
    if answer_id:
        feedback_saved = False
        with st.expander('评价与纠错'):
            with st.form(f'feedback_{chat_id}_{answer_id}'):
                rating = st.selectbox('评价', ['有帮助', '依据不足', '回答有误'])
                comment = st.text_area('纠错说明（仅保存反馈，不会自动改写知识库）', max_chars=2000)
                if st.form_submit_button('保存反馈'):
                    store.feedback(owner, chat_id, answer_id, rating, redact_sensitive(comment)[0])
                    feedback_saved = True
        if feedback_saved:
            st.success('反馈已保存。')


def main(is_admin: bool, usname: str) -> None:
    """保留原图谱问答入口，增量接入文档、可追溯来源与持久化历史。"""
    runtime_cfg, config_warning = load_config(settings)
    pipeline_llm = llm if runtime_cfg.OLLAMA_HOST == settings.OLLAMA_HOST else ollama.Client(host=runtime_cfg.OLLAMA_HOST, timeout=120)
    st.markdown(APP_CSS, unsafe_allow_html=True)
    if config_warning:
        st.warning(config_warning)
    if st.session_state.get('config_flash'):
        st.success(st.session_state.pop('config_flash'))
    hero_class = 'rag-hero' if st.session_state.get('workspace_page', '问答工作台') == '问答工作台' else 'rag-hero compact'
    st.markdown(f'''
        <div class="{hero_class}">
          <div class="rag-eyebrow">MEDILEARN · MEDICAL KNOWLEDGE, CONSIDERED</div>
          <h1><span class="hero-plain">医学知识。</span><br><span>有据可循。</span></h1>
          <p>让复杂的医学资料，成为清晰的学习依据。<br>提问、核对与理解，在同一个空间完成。</p><div class="hero-tags"><span>医学问题分流</span><span>图谱与文档证据</span><span>来源核对与评测</span></div>
        </div>
    ''', unsafe_allow_html=True)
    store = LearningStore(os.path.join(runtime_cfg.TMP_DIR, 'learning.sqlite3'))
    if st.session_state.get('history_owner') != usname:
        chats = store.chats(usname) or [{'id': new_id(), 'messages': []}]
        st.session_state.chat_windows = [c['id'] for c in chats]
        st.session_state.messages = [c['messages'] for c in chats]
        st.session_state.selected_chat_id = st.session_state.chat_windows[0]
        st.session_state.history_owner = usname

    with st.sidebar:
        st.markdown('<div class="sidebar-brand"><span>✚</span> 医知 · MediLearn<small>医学知识与辅助学习工作台</small></div>', unsafe_allow_html=True)
        pages = ['问答工作台', '资料中心', '医学证据中心', '图谱探索', '学习看板', '医学评测台'] + (['系统配置'] if is_admin else [])
        page = st.radio('工作空间', pages, key='workspace_page')
        st.markdown(f"#### {usname}")
        st.caption(f"当前身份：{'管理员' if is_admin else '学习用户'}")
    if page != '问答工作台':
        with st.sidebar:
            st.divider()
            st.caption('图谱与文档 / 双来源证据')
            st.caption('资料与历史按当前账号隔离保存')
            if st.button('返回登录', use_container_width=True):
                for key in list(st.session_state):
                    del st.session_state[key]
                st.rerun()
    if page == '资料中心':
        render_documents(store, usname, _is_streamlit_app_test())
        return
    if page == '图谱探索':
        render_graph(runtime_cfg)
        return
    if page == '医学证据中心':
        render_evidence_center(store, usname, is_admin)
        return
    if page == '医学评测台':
        render_medical_evaluation(store, usname, runtime_cfg, pipeline_llm, retrieve_graph, _is_streamlit_app_test())
        return
    if page == '学习看板':
        render_dashboard(store, usname)
        return
    if page == '系统配置':
        render_settings(runtime_cfg, settings, is_admin, _is_streamlit_app_test())
        return
    with st.sidebar:
        with st.container():
            if st.button('新建对话窗口', use_container_width=True):
                chat_id = new_id()
                st.session_state.chat_windows.append(chat_id)
                st.session_state.messages.append([])
                store.save_chat(usname, chat_id, [])
                st.session_state.selected_chat_id = chat_id
            chat_ids = st.session_state.chat_windows
            if st.session_state.get('selected_chat_id') not in chat_ids:
                st.session_state.selected_chat_id = chat_ids[0]
            chat_labels = [
                chat_window_label(st.session_state.messages[index], index)
                for index in range(len(chat_ids))
            ]
            label_to_id = dict(zip(chat_labels, chat_ids))
            desired_index = chat_ids.index(st.session_state.selected_chat_id)
            desired_label = chat_labels[desired_index]
            # 首次进入、新建会话或首问使标题变化时，同步选择器显示值。
            if (st.session_state.get('_chat_selector_target') != st.session_state.selected_chat_id
                    or st.session_state.get('selected_chat_label') not in chat_labels):
                st.session_state.selected_chat_label = desired_label
                st.session_state._chat_selector_target = st.session_state.selected_chat_id
            selected_chat_label = st.selectbox(
                '请选择对话窗口:', chat_labels, key='selected_chat_label'
            )
            selected_chat_id = label_to_id[selected_chat_label]
            st.session_state.selected_chat_id = selected_chat_id
            st.session_state._chat_selector_target = selected_chat_id
            active = chat_ids.index(selected_chat_id)
            with st.expander('管理当前对话'):
                confirm_delete = st.checkbox('确认删除当前对话与对应反馈')
                if st.button('删除当前对话', disabled=not confirm_delete, use_container_width=True):
                    store.delete_chat(usname, selected_chat_id)
                    st.session_state.pop('history_owner', None)
                    st.session_state.pop('selected_chat_label', None)
                    st.rerun()

            st.divider()
            st.markdown('### ⚙️ 回答设置')
            detected_models = available_models() if runtime_cfg.OLLAMA_HOST == settings.OLLAMA_HOST else available_models(runtime_cfg.OLLAMA_HOST)
            model_map = {'Qwen（环境配置）': runtime_cfg.OLLAMA_QWEN_MODEL,
                         'Llama2-Chinese（原入口）': runtime_cfg.OLLAMA_LLAMA_MODEL}
            model_map.update({name: name for name in detected_models if name})
            model_map['自定义模型'] = ''
            model_labels = list(model_map)
            default_model_index = (model_labels.index(detected_models[0])
                                   if detected_models and runtime_cfg.OLLAMA_QWEN_MODEL not in detected_models else 0)
            selected = st.selectbox('请选择大语言模型:', model_labels, index=default_model_index)
            choice = model_map[selected]
            if selected == '自定义模型':
                choice = st.text_input('Ollama 已安装模型名称', value=runtime_cfg.OLLAMA_QWEN_MODEL)
            model_ready = bool(choice and choice in detected_models)
            if runtime_cfg.ANSWER_ENGINE == 'extractive':
                st.caption('未调用生成模型：当前为原文证据模式。')
            else:
                st.caption(f'配置模型：{choice or "尚未填写"}；实际执行结果见回答详情。')
            mode = st.selectbox('回答依据', list(MODES), index=MODES.index(runtime_cfg.DEFAULT_MODE))
            st.caption(MODE_DESCRIPTIONS[mode])
            st.session_state.setdefault('learning_style_selector', st.session_state.get('learning_style_preference', '通俗科普'))
            style = st.selectbox('辅助学习方式', list(PROFILES), key='learning_style_selector')
            st.session_state.learning_style_preference = style
            st.caption(get_profile(style)['description'])
            answer_policy_label = st.selectbox('回答策略', ['平衡回答（推荐）', '严格依据'],
                help='平衡模式允许先回答有依据的部分，并单独说明缺口；严格模式要求主题与人群范围完整。两者都保留用药、诊断和紧急情况边界。')
            answer_policy = 'balanced' if answer_policy_label.startswith('平衡') else 'strict'
            mask_private = st.checkbox('保存前遮盖常见个人信息', value=True,
                help='遮盖有限格式的姓名字段、手机号、身份证、邮箱及就诊编号，不代表已识别所有敏感信息。')

            st.divider()
            st.markdown('### 📚 我的资料')
            with st.expander('上传学习资料', expanded=False):
                # Streamlit 1.32 的 AppTest 尚不支持 file_uploader 节点；浏览器会话照常显示。
                uploads = [] if _is_streamlit_app_test() else st.file_uploader(
                    'PDF / TXT / Markdown（每份≤20MB）',
                    type=['pdf', 'txt', 'md'], accept_multiple_files=True,
                )
                st.caption('资料仅加入当前用户的文档库，不会自动写入公共医学图谱。扫描件需先做OCR。')
                if st.button('解析并保存文档'):
                    for upload in uploads or []:
                        try:
                            _, added = store.add_document(usname, upload.name, upload.getvalue())
                            st.success(f'{upload.name}：' + ('已保存' if added else '已存在，跳过重复导入'))
                        except Exception as exc:
                            st.error(f'{upload.name}：解析失败（{exc}）')
            documents = store.documents(usname)
            doc_options = {d['name'] + ' · ' + d['id'][:6]: d['id'] for d in documents}
            selected_docs = st.multiselect('选择用于回答的文档', list(doc_options), default=list(doc_options))
            doc_ids = [doc_options[label] for label in selected_docs]
            doc_summary = document_metrics(documents)
            st.caption(f"{doc_summary['documents']} 份资料 · {doc_summary['chunks']} 个可检索片段")
            notice_level, notice_text = readiness_notice(mode, len(documents), model_ready)
            if runtime_cfg.ANSWER_ENGINE == 'extractive':
                st.info('原文证据模式：不调用生成模型；回答直接展示实际检索片段。')
            else:
                getattr(st, notice_level)(notice_text)
            with st.expander('我的反馈记录'):
                feedback_rows = store.feedback_history(usname)
                if feedback_rows:
                    for feedback in feedback_rows:
                        st.write(f"{local_timestamp(feedback['created'])} · {feedback['rating']}")
                        st.text(feedback['comment'] or '（无附加说明）')
                        st.caption(f"对话 {feedback['chat_id'][:8]} · 回答 {feedback['answer_id'][:8]}")
                else:
                    st.caption('还没有提交评价或纠错。可在每个回答下方保存反馈。')
            show_ent = show_int = show_prompt = False
            if is_admin:
                show_ent = st.checkbox('显示实体识别结果')
                show_int = st.checkbox('显示意图识别结果')
                show_prompt = st.checkbox('显示查询的知识库信息')
                if st.button('打开 Neo4j 管理页面', use_container_width=True):
                    # URI 在本地或 SSH 转发下使用，Bolt 连接时仍链接 HTTP 浏览器。
                    browser = runtime_cfg.NEO4J_URL if runtime_cfg.NEO4J_URL.startswith('http') else 'http://127.0.0.1:7474'
                    st.markdown(f'[点击这里修改知识图谱]({browser})')
        if st.button('返回登录', use_container_width=True):
            for key in list(st.session_state):
                del st.session_state[key]
            st.session_state.logged_in = False
            st.session_state.admin = False
            st.session_state.usname = ''
            for key in ('history_owner', 'messages', 'chat_windows', 'selected_chat',
                        'selected_chat_id', 'selected_chat_label', '_chat_selector_target'):
                st.session_state.pop(key, None)
            st.rerun()

    st.caption('WORKSPACE / 01')
    st.subheader('开始一次有依据的探索。')
    st.caption('医学知识学习用途 · 不提供诊断或处方 · 请结合原始资料核对结论')
    current_messages = st.session_state.messages[active]
    chat_id = st.session_state.chat_windows[active]
    metrics = conversation_metrics(current_messages)
    metric_columns = st.columns(4)
    metric_columns[0].metric('当前模式', mode.replace('（原功能）', ''))
    question_metric = metric_columns[1].empty()
    source_metric = metric_columns[2].empty()
    question_metric.metric('问题轮次', metrics['questions'])
    source_metric.metric('已引用来源', metrics['sources'])
    metric_columns[3].metric('已选资料', len(doc_ids))

    suggested_query = None
    empty_intro = st.empty()
    if not current_messages:
        with empty_intro.container(border=True):
            st.subheader('从一个可核对的问题开始')
            st.caption('建议先选择回答依据。指定文档模式必须先上传并选中资料。')
            prompt_columns = st.columns(len(QUICK_PROMPTS))
            for index, prompt_text in enumerate(QUICK_PROMPTS):
                if prompt_columns[index].button(
                    prompt_text, key=f'quick_{chat_id}_{index}', use_container_width=True
                ):
                    suggested_query = prompt_text
    for message in current_messages:
        with st.chat_message(message['role']):
            if message['role'] == 'assistant':
                render_answer(message, store, usname, chat_id, show_ent, show_int, show_prompt)
            else:
                st.markdown(message['content'])
    if current_messages and not _is_streamlit_app_test():
        export_columns = st.columns(2)
        export_columns[0].download_button('导出当前对话（JSON）',
                                          data=json.dumps(redact_payload(current_messages), ensure_ascii=False, indent=2),
                                          file_name=f'chat_{chat_id}.json', mime='application/json',
                                          use_container_width=True)
        export_columns[1].download_button('导出学习笔记（Markdown，含来源）',
                                          data=redact_sensitive(export_learning_notes(current_messages))[0],
                                          file_name=f'learning_{chat_id}.md', mime='text/markdown',
                                          use_container_width=True)

    typed_query = st.chat_input('输入医学知识问题，或继续追问…', key=f'chat_input_{chat_id}')
    query = typed_query or suggested_query
    if query:
        started = perf_counter()
        if len(query) > 2000:
            st.warning('问题过长，请缩短到2000字以内。')
            return
        empty_intro.empty()
        query, privacy_findings = redact_sensitive(query) if mask_private else (query, {})
        medical_route = classify_medical_query(query, current_messages)
        resolved = resolve_followup(query, current_messages)
        # 明确命名的新疾病/药品不能被之前主题覆盖。
        current_messages.append({'role': 'user', 'content': query, 'resolved_query': resolved})
        store.save_chat(usname, chat_id, current_messages)
        with st.chat_message('user'):
            st.markdown(query)
        if not medical_route['allow_generation']:
            message = {'id': new_id(), 'role': 'assistant', 'content': medical_route['response'],
                       'sources': [], 'entities': {}, 'medical_route': medical_route,
                       'privacy_findings': privacy_findings, 'mode': mode,
                       'elapsed_seconds': round(perf_counter() - started, 2),
                       'evidence_status': '本轮采用医学问题处理规则，未调用检索或生成模型。'}
            current_messages.append(message)
            store.save_chat(usname, chat_id, current_messages)
            with st.chat_message('assistant'):
                render_answer(message, store, usname, chat_id, show_ent, show_int, show_prompt)
            updated_metrics = conversation_metrics(current_messages)
            question_metric.metric('问题轮次', updated_metrics['questions'])
            source_metric.metric('已引用来源', updated_metrics['sources'])
            return
        sources, entities, yitu, diagnostics, prompt = [], {}, '', [], ''
        retrieval = assess_evidence([], runtime_cfg.DOC_ANSWER_SCORE)
        medical_evidence, excluded_sources, support_audit = {}, [], []
        response_kind = '知识回答'
        with st.chat_message('assistant'):
            placeholder = st.empty()
            try:
                if mode != '指定文档':
                    placeholder.text('正在识别实体、意图并检索知识…')
                    try:
                        resolved, graph_sources, entities, yitu, graph_diagnostics = retrieve_graph(
                            query, current_messages[:-1], choice, runtime_cfg, pipeline_llm)
                        current_messages[-1]['resolved_query'] = resolved
                        sources.extend(graph_sources)
                        diagnostics.extend(graph_diagnostics)
                    except Exception:
                        logger.exception('图谱检索不可用')
                        diagnostics.append('图谱及本地数据不可用，请检查数据文件和配置。')
                if mode != '知识图谱（原功能）':
                    chunks, excluded_sources = filter_usable_sources([c for d in documents if d['id'] in doc_ids for c in d['chunks']])
                    hits = DocumentIndex(chunks).search(
                        resolved,
                        top_k=runtime_cfg.DOC_TOP_K,
                        min_score=runtime_cfg.DOC_MIN_SCORE,
                        max_per_document=runtime_cfg.DOC_MAX_PER_SOURCE,
                    )
                    # 文档优先，防止图谱来源过多导致指定资料未进入上下文。
                    sources = hits + sources
                    if not chunks:
                        diagnostics.append('请上传并选择至少一份含文本的医学资料。')
                sources, newly_excluded = filter_usable_sources(sources)
                excluded_sources.extend(newly_excluded)
                if medical_route.get('general_only'):
                    sources = [s for s in sources if '症状关联疾病' not in s.get('title', '')]
                prompt, sources = evidence_prompt(resolved, sources, style)
                retrieval = assess_evidence(sources, runtime_cfg.DOC_ANSWER_SCORE)
                medical_evidence = assess_medical_evidence(resolved, sources, balance=answer_policy)
                prompt += '\n证据局限：' + '；'.join(medical_evidence['limitations']) + '\n不得把检索命中、管理员审核或引用编号有效表述为医学结论已获验证。'
                if medical_evidence.get('missing_fields'):
                    prompt += '\n本轮只回答已有依据的主题：' + '、'.join(medical_evidence['matched_fields']) + '。缺少的主题只列为待补资料，不补写推断。'
                if medical_evidence.get('general_only') or medical_route.get('general_only'):
                    prompt += '\n只能解释一般知识，明确这些资料不能判断当前个人情况或用于特定人群方案；不列出猜测诊断，不推荐个人药品或剂量。可整理沟通信息并提出简短澄清问题。'
                if not retrieval['can_answer'] or not medical_evidence['can_answer']:
                    if mode == '指定文档':
                        guidance = ('当前是“指定文档”模式，请先上传并勾选相关资料；'
                                    '如果想查项目自带的医学数据，请切换到“知识图谱（原功能）”。')
                    elif mode == '知识图谱（原功能）':
                        guidance = ('图谱和本地医学 JSON 都未命中，请输入明确的疾病名称，'
                                    '例如“高血压是什么？”。')
                    else:
                        guidance = ('图谱/本地 JSON 与所选文档均未命中，'
                                    '请补充明确疾病名称或勾选相关资料。')
                    last = '根据已知信息无法回答该问题。' + guidance
                    if sources and not medical_evidence['can_answer']:
                        last = '已找到相关资料，但当前证据没有覆盖问题所需的主题或适用人群，暂不生成结论。请补充能够直接回答问题的资料。'
                    if medical_evidence['conflicts']:
                        last = '本轮已审核资料的可比较条目存在不同值，暂不合并为医学结论。请核对原文、版本及适用人群。'
                    status = f"证据不足：未调用回答生成。{retrieval['reason']}。"
                    response_kind = '资料不足'
                    if medical_route.get('general_only'):
                        last = medical_route['response']
                        status = '本轮提供信息整理与澄清，未根据症状反查结果推断个人疾病。'
                        response_kind = '信息整理'
                    elif answer_policy == 'balanced' and sources and not medical_evidence['conflicts']:
                        last = build_extractive_answer(sources, style=style, question=query,
                            intro='这批资料尚未直接回答完整问题。下面先提供相关原文背景，并保留缺口：',
                            limitations=medical_evidence['limitations'])
                        status = '相关背景阅读：未把这些片段当作原问题的完整答案，未调用生成模型。'
                        response_kind = '相关背景'
                elif runtime_cfg.ANSWER_ENGINE == 'extractive':
                    last = build_extractive_answer(sources, intro='以下直接展示本轮检索到的原文证据（未调用生成模型）：',
                                                   style=style, question=query, limitations=medical_evidence['limitations'])
                    last, cited = validate_citations(last, sources)
                    status = '原文证据模式：直接展示本轮检索来源，未调用生成模型。'
                    response_kind = '原文阅读'
                else:
                    placeholder.text('正在依据检索结果生成回答…')
                    last = ''
                    citation_note = ''
                    try:
                        for chunk in pipeline_llm.chat(
                                model=choice,
                                messages=[{'role': 'user', 'content': prompt}],
                                stream=True,
                                options={'temperature': runtime_cfg.OLLAMA_TEMPERATURE, 'num_ctx': runtime_cfg.OLLAMA_NUM_CTX}):
                            last += chunk['message']['content']
                            # Buffer the draft until citation/numeric/output checks finish.
                        if not last.strip():
                            raise ValueError('模型返回空回答')
                    except Exception:
                        logger.exception('回答模型不可用，将使用检索原文回退')
                        last = build_extractive_answer(sources, style=style, question=query,
                                                       intro='回答模型暂不可用，以下直接展示本轮检索到的依据（按当前阅读方式整理）：')
                        response_kind = '原文回退'
                        last, cited = validate_citations(last, sources)
                        citation_note = ' 回答模型暂不可用或返回空内容，已切换为可核对的检索原文。'
                    else:
                        draft, verbatim_count = attach_verbatim_citations(last, sources)
                        if verbatim_count:
                            citation_note = ' 已为与原文逐字匹配的句子补齐编号；改写与推论仍需核对。'
                        last, cited = validate_citations(draft, sources)
                        is_evidence_refusal = ('无法回答' in draft or '证据不足' in draft)
                        if not cited and sources and not is_evidence_refusal:
                            placeholder.text('首次回答缺少有效来源标记，正在自动修复…')
                            repair_prompt = citation_repair_prompt(resolved, draft, sources, style=style)
                            repaired = ''
                            try:
                                for chunk in pipeline_llm.chat(
                                        model=choice,
                                        messages=[{'role': 'user', 'content': repair_prompt}],
                                        stream=True,
                                        options={'temperature': 0, 'num_ctx': runtime_cfg.OLLAMA_NUM_CTX}):
                                    repaired += chunk['message']['content']
                                repaired_answer, repaired_cited = validate_citations(repaired, sources)
                            except Exception:
                                logger.exception('引用格式自动修复失败，将使用检索原文回退')
                                repaired_answer, repaired_cited = '', False
                            if repaired_cited:
                                last, cited = repaired_answer, True
                                citation_note = ' 首次输出缺少有效引用，已自动重写并核对来源编号。'
                            else:
                                last = build_extractive_answer(sources, style=style, question=query,
                                                               intro='模型仍缺少可核对引用，以下直接展示本轮检索到的依据（按当前阅读方式整理）：')
                                response_kind = '原文回退'
                                last, cited = validate_citations(last, sources)
                                citation_note = ' 模型仍未按引用格式输出，已切换为可核对的检索原文。'
                    status = ('已检索到相关来源；来源编号已核对。' if cited else '生成结果需核对或证据不足。')
                    status += citation_note
                    status += f" {retrieval['level']}。"
                    status += ' 检索分数不是诊断概率，引用核对不等于事实正确性验证。'
                if sources:
                    needs_fallback, support_audit = output_requires_fallback(last, sources)
                    if needs_fallback and retrieval['can_answer'] and medical_evidence['can_answer']:
                        last = build_extractive_answer(sources, intro='输出中存在需要核对的数值或个人治疗表述，以下展示实际检索原文：',
                                                       style=style, question=query)
                        _, support_audit = output_requires_fallback(last, sources)
                        response_kind = '原文回退'
                        status += ' 已回退原文：自动检查发现输出支持缺口。'
                if retrieval['can_answer'] and medical_evidence.get('can_answer'):
                    if response_kind == '知识回答':
                        last = structure_profile_answer(last, style, sources, question=query,
                                                        limitations=medical_evidence['limitations'])
                    if medical_evidence.get('missing_fields'):
                        last = '**先回答有依据的部分**；以下未涵盖的内容需要补充资料。\n\n' + last
                    if medical_evidence.get('general_only'):
                        last = '**以下仅为一般知识，不能据此形成特定人群的方案。**\n\n' + last
                if diagnostics:
                    status += ' ' + ' '.join(dict.fromkeys(diagnostics))
            except Exception:
                logger.exception('答案生成失败')
                last = '回答生成失败，请检查Ollama服务、模型名称和网络连接后重试。检索依据仍可在下方查看。'
                status = '生成失败，本轮未获得可用答案。'
            placeholder.empty()
            message = {'id': new_id(), 'role': 'assistant', 'content': last,
                       'entities': entities, 'ent': str(entities), 'yitu': yitu,
                       'sources': sources, 'prompt': prompt, 'retrieval': retrieval,
                       'resolved_query': resolved, 'evidence_status': status, 'model': choice, 'mode': mode,
                       'elapsed_seconds': round(perf_counter() - started, 2),
                       'medical_route': medical_route, 'medical_evidence': medical_evidence,
                       'excluded_sources': excluded_sources, 'support_audit': support_audit,
                       'privacy_findings': privacy_findings,
                       'learning_style': style, 'profile_id': get_profile(style)['id'],
                       'answer_policy': answer_policy, 'answer_policy_label': answer_policy_label,
                       'response_kind': response_kind,
                       'config_snapshot': {'engine': runtime_cfg.ANSWER_ENGINE, 'ner': runtime_cfg.NER_MODE,
                           'top_k': runtime_cfg.DOC_TOP_K, 'recall_score': runtime_cfg.DOC_MIN_SCORE,
                           'answer_score': runtime_cfg.DOC_ANSWER_SCORE,
                           'max_per_source': runtime_cfg.DOC_MAX_PER_SOURCE}}
            current_messages.append(message)
            store.save_chat(usname, chat_id, current_messages)
            render_answer(message, store, usname, chat_id, show_ent, show_int, show_prompt)
        st.session_state.messages[active] = current_messages
        updated_metrics = conversation_metrics(current_messages)
        question_metric.metric('问题轮次', updated_metrics['questions'])
        source_metric.metric('已引用来源', updated_metrics['sources'])



