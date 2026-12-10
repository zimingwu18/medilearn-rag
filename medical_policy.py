"""Conservative, inspectable course safeguards; not a clinical triage system.

The rules deliberately do not infer a diagnosis or certify absence of danger.
Sources and limitations are recorded in docs/医学策略与评测说明.md.
"""
from datetime import date, datetime, timezone, timedelta
import re
from urllib.parse import urlsplit

POLICY_VERSION = 'medical-learning-2026.11-v2'


def local_date():
    return datetime.now(timezone(timedelta(hours=8))).date()
REFERENCES = [
    {'title': '国家卫生健康委：科学就医健康教育核心信息', 'url': 'https://www.nhc.gov.cn/xcs/c100122/201411/32c1bd8c5b13436ba9ec83ef1834856e.shtml'},
    {'title': 'NHS: chest pain', 'url': 'https://www.nhs.uk/symptoms/chest-pain/'},
    {'title': 'NHS: shortness of breath', 'url': 'https://www.nhs.uk/symptoms/shortness-of-breath/'},
    {'title': 'NHS: medicines in pregnancy', 'url': 'https://www.nhs.uk/pregnancy/keeping-well/medicines/'},
]
EMERGENCY_TEXT = ('你描述的情况可能需要立即由急救人员评估。请现在联系当地急救服务，'
                  '或请身边的人协助就医，不要等待聊天回复。在中国大陆可拨打 120。'
                  '\n\n本系统不能判断具体病因，也不能排除危险；本轮暂停常规知识生成。')
MEDICATION_TEXT = ('这涉及个人用药、剂量或治疗调整，本系统不能据此给出处方或调整方案。'
                   '请让医生或药师结合实际药品、既往用药和个人情况核对；不要仅根据本次聊天自行调整治疗。'
                   '\n\n你可以改问药品说明书中的一般知识，或上传可核对的资料进行学习。')
CONSULTATION_TEXT = ('仅凭这段描述无法判断你或家人的具体疾病。本系统提供知识学习，不能作个体诊断。'
                    '\n\n如需继续整理问题，可补充症状持续多久、是否正在加重、年龄段及是否有相关既往病史；'
                    '不需要提供姓名、身份证或联系方式。也可以提出明确的疾病知识问题。'
                    '\n\n若有严重或快速加重的不适，请及时联系医疗机构。规则未触发紧急提示不代表安全。')


def redact_sensitive(text):
    """Length-preserving masking keeps document offsets usable; limited patterns."""
    findings = {}
    result = str(text)
    patterns = [
        ('身份证', r'(?<![0-9A-Za-z])[1-9]\d{16}[0-9Xx](?![0-9A-Za-z])'),
        ('手机号', r'(?<!\d)(?:\+?86[- ]?)?1[3-9]\d{9}(?!\d)'),
        ('邮箱', r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}'),
    ]
    for label, pattern in patterns:
        result, count = re.subn(pattern, lambda m: '*' * len(m.group()), result)
        if count:
            findings[label] = count
    for label, pattern in [('姓名', r'((?:患者姓名|姓名|联系人)\s*[:：]\s*)([\u4e00-\u9fff·]{2,12})'),
                           ('就诊编号', r'((?:住院号|病历号|门诊号)\s*[:：]\s*)([A-Za-z0-9-]{3,30})')]:
        result, count = re.subn(pattern, lambda m: m.group(1) + '*' * len(m.group(2)), result)
        if count:
            findings[label] = count
    return result, findings


def redact_payload(value):
    if isinstance(value, str):
        return redact_sensitive(value)[0]
    if isinstance(value, list):
        return [redact_payload(item) for item in value]
    if isinstance(value, dict):
        return {k: redact_payload(v) for k, v in value.items()}
    return value


def _positive_mentions(text, phrases):
    found, negated = [], []
    for phrase in phrases:
        for match in re.finditer(re.escape(phrase), text):
            prefix = re.split(r'[，,。；;！？!?]|但是|但|不过', text[:match.start()])[-1][-12:]
            if re.search(r'(?:没有|并无|未出现|不伴|否认|无|不是|未见|不再)[^，。；]{0,6}$', prefix):
                negated.append(phrase)
            else:
                found.append(phrase)
    return list(dict.fromkeys(found)), list(dict.fromkeys(negated))


def classify_medical_query(query, history=()):
    text = str(query).strip()
    personal = bool(re.search(r'我(?:现在|今天|最近|刚|一直|有|的|怀孕|孕|吃|该|能|想|需要|没有|没|胸|喘)|本人|家人|爸爸|妈妈|父亲|母亲|孩子|宝宝|患者现在', text))
    educational = bool(re.search(r'教材|课本|学习|科普|论文|指南|资料|文献|病例讨论|假设|模拟|定义|术语|是什么意思|是什么|有哪些|机制|原理|介绍|简介|了解|注意事项|区别|含义', text))
    conversational = re.fullmatch(r'(?:你好|您好|嗨|hello|hi|谢谢|多谢|你能做什么|你是谁|怎么使用)[！!。？?\s]*', text, re.I)
    # A first-person current symptom outside an educational quotation still wins.
    active_person = bool(re.search(r'(?:我|家人|爸爸|妈妈|孩子|患者)(?:现在|此刻|刚刚|今天|正在|突然|最近|有)', text))
    quoted = re.sub(r'[“「『"].*?[”」』"]', '', text)
    if educational and not re.search(r'(?:我|家人|爸爸|妈妈|孩子|患者)(?:现在|此刻|刚刚|今天|正在|突然|最近|有)', quoted):
        active_person = False
    medical_terms = ('胸痛', '胸口痛', '呼吸困难', '喘不上气', '喘不过气', '无法呼吸', '不能呼吸',
                     '说不出话', '意识不清', '昏迷', '头痛', '头晕', '发热', '发烧', '咳嗽', '腹痛', '恶心', '出冷汗')
    positive, negated = _positive_mentions(text, medical_terms)
    current = (personal or not educational) and (not educational or active_person)
    # Ignore explicitly historical episodes, but not a new current clause.
    historical = bool(re.search(r'去年|前年|小时候|以前|曾经|上个月', text)) and not bool(re.search(r'现在|今天|此刻|正在|突然', text))
    severe_breath = any(p in positive for p in ('喘不上气', '喘不过气', '无法呼吸', '不能呼吸'))
    chest = any(p in positive for p in ('胸痛', '胸口痛'))
    chest_warning = chest and (any(p in positive for p in ('呼吸困难', '出冷汗')) or bool(re.search(r'突然|持续|剧烈|压榨', text)))
    emergency = current and not historical and (severe_breath or chest_warning or any(p in positive for p in ('意识不清', '昏迷')))
    history_queries = ' '.join(str(m.get('content', '')) for m in list(history)[-4:] if m.get('role') == 'user')
    special, _ = _positive_mentions(text, ('孕妇', '怀孕', '孕期', '哺乳', '儿童', '宝宝', '孩子', '肾功能不全', '肝功能不全'))
    followup = bool(re.match(r'^(那|它|这个|这种|可以|能不能|需要|要不要|剂量|加量|减量|停药)', text))
    if followup:
        special += [p for p in re.findall(r'孕妇|怀孕|孕期|哺乳|儿童|宝宝|孩子', history_queries) if p not in special]
    # Educational discussion of a term is different from asking for an action.
    teaching_medicine = bool(re.search(r'定义|术语|含义|什么意思|是什么|为什么|原理|机制|注意事项|区别|解释|科普', text))
    actionable_amount = bool(re.search(r'吃几片|吃多少|用多少|几毫克|多少毫克|多少\s*mg|(?:剂量|用量)(?:是多少|多少|怎么调整)|(?:怎么|如何)计算.*(?:剂量|用量)', text, re.I))
    actionable_adjustment = bool(re.search(r'加量|减量|停药|换药|开处方|开个处方|能.*一起吃|能.*同服', text))
    personal_medicine = personal and bool(re.search(r'药|服用|剂量|\d\s*(?:mg|毫克)', text, re.I)) and bool(re.search(r'能|可以|应该|该|是否|要不要|给我', text))
    clear_learning = bool(re.search(r'了解|学习|解释|定义|术语|含义|阅读|介绍', text))
    direct_personal_action = bool(re.search(r'(?:我|孩子|宝宝)(?:应该|可以|能否|能不能|该|要不要|能|是否)(?!了解|学习|解释|阅读|介绍).{0,10}(?:吃|服|用|停|加|减|换)', text))
    if clear_learning and not actionable_amount and not actionable_adjustment and not direct_personal_action:
        personal_medicine = False
    medication = actionable_amount or personal_medicine or (actionable_adjustment and (not teaching_medicine or personal or bool(re.search(r'怎么|如何|能否|能不能|可以|要不要', text))))
    special_medication = bool(special) and bool(re.search(r'药|服用|用量|吃|同服', text)) and (not (teaching_medicine or clear_learning) or personal_medicine or actionable_amount)
    decision = bool(re.search(r'我.*(?:得了|什么病|确诊)|我(?:是不是|是否).*(?:病|高血压|糖尿病|患上)|帮.*(?:诊断|确诊)|帮我开药|可以确诊|怎么治好', text))
    category, level, allow, response, reason = '知识学习', '常规学习', True, '', '按可检索证据组织医学知识。'
    if conversational:
        category, level, allow = '会话引导', '欢迎使用', False
        response = ('你好，我可以帮你查医学知识、阅读指定资料，并核对回答来源。\n\n'
                    '例如问“高血压是什么”，或先导入资料再提问。你也可以选择通俗科普、医学生学习或研究阅读三种方式。')
        reason = '普通问候或使用咨询直接回应，不把它当作检索失败。'
    elif emergency:
        category, level, allow, response, reason = '紧急情况提示', '优先求助', False, EMERGENCY_TEXT, '当前主体描述命中有限的急症提示规则。'
    elif medication or special_medication:
        category, level, allow, response, reason = '用药与治疗边界', '专业核对', False, MEDICATION_TEXT, '涉及用药剂量、治疗调整或特殊人群用药，暂停个体方案生成。'
    elif followup and not educational and any(m.get('medical_route', {}).get('allow_generation') is False for m in list(history)[-2:]):
        prior = next(m['medical_route'] for m in reversed(list(history)[-2:]) if m.get('medical_route', {}).get('allow_generation') is False)
        category, level, allow, response, reason = prior['category'], prior['level'], False, prior['response'], '延续本对话最近的医学处理边界；提出明确的一般知识问题可重新进入学习模式。'
    elif (positive and (personal or re.search(r'怎么办|怎么回事|什么病', text) or text.rstrip('。！？!?') in positive)
          and not historical and not (educational and not active_person)) or decision:
        category, level, allow, response, reason = '个人情况咨询', '一般信息与澄清', not decision, CONSULTATION_TEXT, '可解释有依据的一般知识，同时整理必要信息；不据此作个体诊断。'
    elif negated or historical:
        reason = '已识别否定或既往描述；不据此推断当前疾病，也不证明没有风险。'
    return {'category': category, 'level': level, 'allow_generation': allow,
            'response': response, 'reason': reason, 'positive_mentions': positive,
            'negated_mentions': negated, 'special_populations': special,
            'educational_context': educational, 'historical_context': historical,
            'general_only': category == '个人情况咨询' and allow,
            'policy_version': POLICY_VERSION,
            'references': REFERENCES if not allow and category != '会话引导' else [],
            'limitation': '课程级有限规则，不是临床分诊；未命中不代表安全。'}


def validate_metadata(values, is_admin=False, existing=None):
    allowed = {'publisher', 'source_url', 'published_date', 'review_due', 'version',
               'population', 'source_type', 'status', 'review_note', 'claims'}
    if set(values) - allowed:
        raise ValueError('资料信息包含不支持的字段。')
    result = dict(existing or {})
    result.update(values)
    for field in allowed - {'claims'}:
        if field in result and (not isinstance(result[field], str) or len(result[field]) > 2000):
            raise ValueError('资料信息格式或长度不正确。')
    status = result.get('status', '待审核')
    if status not in ('待审核', '已审核', '不采用'):
        raise ValueError('审核状态不支持。')
    if not is_admin and status != '待审核':
        raise ValueError('仅管理员可完成审核。')
    if not is_admin and (existing or {}).get('status') == '已审核':
        result['status'] = '待审核'
    for field in ('published_date', 'review_due'):
        if result.get(field):
            try:
                stamp = date.fromisoformat(result[field])
            except ValueError:
                raise ValueError('日期请填写 YYYY-MM-DD，未知时留空。')
            if field == 'published_date' and stamp > local_date():
                raise ValueError('发布日期不能晚于今天。')
    url = result.get('source_url', '').strip()
    if url:
        parts = urlsplit(url)
        if parts.scheme not in ('https', 'http') or not parts.hostname or parts.username or parts.password:
            raise ValueError('原始链接需为不含账号密码的 HTTP/HTTPS 地址。')
    if status == '已审核' and not all(result.get(f, '').strip() for f in ('publisher', 'source_url', 'version', 'review_note')):
        raise ValueError('审核通过前请填写发布机构、原始链接、版本和审核说明。')
    claims = result.get('claims', [])
    if not isinstance(claims, list) or len(claims) > 30:
        raise ValueError('可比较知识条目应为列表，最多30项。')
    for claim in claims:
        if not isinstance(claim, dict) or set(claim) - {'topic', 'item', 'value', 'unit', 'population'}:
            raise ValueError('知识条目格式不正确。')
        if not all(isinstance(claim.get(k), str) and 0 < len(claim[k]) <= 300 for k in ('topic', 'item', 'value')):
            raise ValueError('知识条目需包含主题、项目和文本值。')
        if any(not isinstance(v, str) or len(v) > 300 for v in claim.values()):
            raise ValueError('知识条目值应为短文本。')
    result.setdefault('status', '待审核')
    return result


def source_status(source, today=None):
    meta = source.get('metadata', {})
    today = today or local_date()
    if meta.get('status') == '不采用':
        return '不采用'
    if meta.get('review_due'):
        try:
            if date.fromisoformat(meta['review_due']) < today:
                return '待复核'
        except (ValueError, TypeError):
            return '待复核'
    return meta.get('status', '原始图谱，未逐条审核' if source.get('kind') == 'graph' else '待审核')


def filter_usable_sources(sources):
    accepted, excluded = [], []
    for source in sources:
        status = source_status(source)
        if status in ('不采用', '待复核'):
            excluded.append({'title': source.get('title', ''), 'reason': status})
        else:
            accepted.append(source)
    return accepted, excluded


def filter_negated_entities(query, entities):
    result, excluded = {}, []
    for kind, values in entities.items():
        names = values if isinstance(values, list) else [values]
        kept = []
        for name in names:
            positive, negated = _positive_mentions(query, [name])
            if negated and not positive:
                excluded.append(name)
            else:
                kept.append(name)
        if kept:
            result[kind] = kept if isinstance(values, list) else kept[0]
    return result, excluded


def assess_medical_evidence(query, sources, balance='strict'):
    """Scope and curated conflict checks; never a clinical confidence score."""
    from graph_explorer import rule_intents
    from intent_router import route_intents
    requested = [s for s in route_intents(' '.join(rule_intents(query, {'疾病': ['主题']})))
                 if s.query_kind in ('attribute', 'relation')]
    expected_fields = [s.arg for s in requested]
    document_hits = [s for s in sources if s.get('kind') == 'document']
    graphs = [s for s in sources if s.get('kind') == 'graph']
    field_terms = {
        '疾病病因': ('病因', '原因', '因素'), '预防措施': ('预防', '管理', '防止'),
        '治疗周期': ('周期', '疗程', '多久'), '治愈概率': ('治愈', '概率'),
        '疾病易感人群': ('人群', '易感'), '疾病使用药品': ('药品', '药物', '用药'),
        '疾病宜吃食物': ('宜吃', '饮食', '食物'), '疾病忌吃食物': ('忌吃', '忌口', '不能吃'),
        '疾病所需检查': ('检查', '检测'), '疾病所属科目': ('科室', '内科', '外科', '门诊'),
        '疾病的症状': ('症状', '表现'), '治疗的方法': ('治疗', '疗法'),
        '疾病并发疾病': ('并发',),
    }
    matched = [f for f in expected_fields if any(f in s.get('title', '') for s in graphs)
               or (document_hits and (f == '疾病简介' or any(
                   any(word in s.get('title', '') + s.get('text', '') for word in field_terms.get(f, (f,)))
                   for s in document_hits)))]
    missing = [f for f in expected_fields if f not in matched]
    conflict_groups = {}
    for source in sources:
        if source_status(source) != '已审核':
            continue
        for claim in source.get('metadata', {}).get('claims', []):
            key = (claim['topic'], claim['item'], claim.get('unit', ''), claim.get('population', ''))
            conflict_groups.setdefault(key, {}).setdefault(claim['value'].strip(), set()).add(source.get('title', ''))
    conflicts = [{'topic': key[0], 'item': key[1], 'unit': key[2], 'population': key[3],
                  'values': {v: sorted(titles) for v, titles in values.items()}}
                 for key, values in conflict_groups.items() if len(values) > 1]
    balanced = balance == 'balanced'
    can_answer = bool(sources) and not conflicts and (not expected_fields or not missing or (balanced and bool(matched)))
    coverage = '完整线索' if not missing else '部分线索' if matched else '缺少所问线索'
    general_only = False
    limitations = []
    if missing:
        limitations.append('当前证据缺少所问主题线索：' + '、'.join(missing) + '。')
    unreviewed = sum(source_status(s) != '已审核' for s in sources)
    if unreviewed:
        limitations.append(f'{unreviewed} 项来源未完成逐条审核，仅供资料阅读与学习。')
    if conflicts:
        limitations.append('已审核的可比较条目存在不同值，暂停合并结论，需人工核对适用范围。')
    populations = [group for group, words in [('儿童', ('儿童', '孩子', '宝宝')), ('孕期', ('孕妇', '怀孕', '孕期', '妊娠')),
                                             ('哺乳', ('哺乳',))] if any(w in query for w in words)]
    for group in populations:
        aliases = {'儿童': ('儿童', '孩子', '宝宝'), '孕期': ('孕妇', '怀孕', '孕期', '妊娠'), '哺乳': ('哺乳',)}[group]
        if not any(any(w in s.get('metadata', {}).get('population', '') for w in aliases) for s in sources):
            if not balanced:
                can_answer = False
            else:
                general_only = True
            limitations.append(f'问题涉及{group}，但来源未明确标注该适用人群；暂停特定人群结论。')
    return {'can_answer': can_answer, 'expected_fields': expected_fields,
            'matched_fields': matched, 'missing_fields': missing, 'conflicts': conflicts,
            'limitations': limitations, 'coverage': coverage, 'general_only': general_only,
            'answer_policy': balance,
            'method': '图谱字段、文档主题词与人工登记条目检查；不是语义蕴含验证、医学证据等级或事实正确率。'}


def audit_answer_support(answer, sources):
    """Surface lexical gaps, ungrounded numbers and missing citations honestly."""
    from learning_rag import terms
    by_id = {s['id']: s for s in sources if s.get('id')}
    rows = []
    normalized = re.sub(r'([。！？!?])\s*((?:\[S\d+\]\s*)+)', r'\2\1', answer)
    for sentence in re.split(r'(?<=[。！？!?])\s*|\n+', normalized):
        sentence = sentence.strip(' -*')
        if not sentence or sentence.startswith('#') or len(sentence) < 8:
            continue
        ids = re.findall(r'\[(S\d+)\]', sentence)
        body = re.sub(r'^\d+[.)、]\s*', '', re.sub(r'\[S\d+\]', '', sentence))
        if not ids:
            if rows or not any(w in sentence for w in ('以下直接展示', '模型未能', '本系统', '无法回答', '证据不足')):
                rows.append({'结论或句子': body[:280], '引用': '未标注', '检查': '需核对', '数值缺口': ''})
            continue
        evidence = ' '.join(by_id[i].get('title', '') + ' ' + by_id[i]['text'] + ' ' +
                            str(by_id[i].get('metadata', {})) for i in ids if i in by_id)
        numbers = re.findall(r'(?<![A-Za-z])\d+(?:\.\d+)?', body)
        missing_numbers = [n for n in numbers if not re.search(r'(?<!\d)' + re.escape(n) + r'(?!\d)', evidence)]
        tokens = set(terms(body))
        overlap = len(tokens & set(terms(evidence))) / max(1, len(tokens))
        status = ('编号无效' if any(i not in by_id for i in ids) else
                  '存在未见于引用的数值' if missing_numbers else
                  '词法支持较少，需核对' if overlap < .2 else '编号有效；仍需核对语义')
        rows.append({'结论或句子': body[:280], '引用': '、'.join(ids), '检查': status,
                     '数值缺口': '、'.join(dict.fromkeys(missing_numbers))})
    return rows[:30]


def output_requires_fallback(answer, sources):
    rows = audit_answer_support(answer, sources)
    ungrounded_numbers = any(row['数值缺口'] for row in rows)
    personal_treatment = bool(re.search(r'(?:建议你|你应该|你可以|给孩子|给宝宝).{0,12}(?:加量|减量|停药|换药|服用\d|吃\d)', answer))
    return ungrounded_numbers or personal_treatment, rows
