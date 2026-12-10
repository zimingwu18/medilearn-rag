"""Distinct reading tasks, preserved across generation, repair and raw evidence."""
import re

PROFILES = {
    '通俗科普': {
        'id': 'public', 'sections': ('先说结论', '换个方式理解', '你可以继续了解'),
        'description': '先给简短结论，再用日常语言解释；少用术语，重点讲清楚。',
        'instruction': '面向没有医学背景的读者，正文约150至250字。先用1至2句直答；再把证据中的术语改写成日常语言。'
                       '最多解释2个必要术语，不堆砌病因或研究方法。可用生活类比帮助表达，但不得让类比引入证据没有的机制。'
                       '末节给出1至2个可继续学习的问题，不给个人用药或诊断建议。',
        'source_chars': 280,
    },
    '医学生学习：解释术语与机制': {
        'id': 'student', 'sections': ('核心知识', '术语与机制', '复习要点'),
        'description': '按知识框架、术语与因果线索展开，最后给出复习问题。',
        'instruction': '面向医学生，正文约350至600字。用条理清晰的知识框架回答，保留必要医学术语。'
                       '从原文提取术语定义与“原因→变化→表现”的链条；只有证据明确支持时才解释机制。'
                       '原文缺少机制时直接说明缺口，不根据模型记忆补写。末节给出3个复习或辨析问题，可注明哪些资料尚不足以解答。'
                       '不能仅把通俗回答换成专业词汇。',
        'source_chars': 650,
    },
    '研究阅读：强调证据和局限': {
        'id': 'research', 'sections': ('证据结论', '来源与适用性', '局限与待证问题'),
        'description': '区分结论、来源与适用范围；明确研究信息和证据缺口。',
        'instruction': '面向研究阅读，正文约300至550字。先按证据强弱可描述的信息给出结论，但不虚构证据等级。'
                       '区分原始图谱、个人资料、指南摘录与研究文献；根据实际元数据说明发布机构、版本、人群和未知项。'
                       '如果只有图谱条目，不得编造临床研究、样本量、研究设计、效应量、P值或参考文献。'
                       '末节说明本轮资料不能支持哪些推论，并提出2个可检验或需补证的问题。',
        'source_chars': 500,
    },
}


def get_profile(style):
    return PROFILES.get(style, PROFILES['通俗科普'])


def profile_instruction(style):
    profile = get_profile(style)
    headings = '\n'.join('### ' + title for title in profile['sections'])
    return ('本轮阅读任务：' + style + '。' + profile['instruction'] +
            '\n严格使用下面的三个小标题，内容必须随阅读任务改变；不要只改变标题：\n' + headings +
            '\n保留每个事实性结论的本轮来源编号。复习问题和证据缺口不应写成新的医学事实。')


def _clean_title(value):
    return str(value).replace('|', '／').replace('\n', ' ').replace('[', '［').replace(']', '］')


def source_ledger(sources):
    lines = ['| 来源 | 类型与出处 | 版本 / 日期 | 适用范围 |', '| --- | --- | --- | --- |']
    for source in sources:
        meta = source.get('metadata', {})
        origin = ('基础医学参考资料' if source.get('reference_url') else
                  'Neo4j 图谱' if source.get('backend') == 'neo4j' else
                  '本地原始图谱' if source.get('kind') == 'graph' else '指定文档')
        lines.append('| ' + ' | '.join([
            f"[{source.get('id', '?')}] {_clean_title(source.get('title', '来源'))}",
            _clean_title(origin + '；' + (meta.get('publisher') or '发布机构未标注')),
            _clean_title((meta.get('version') or '版本未知') + ' / ' + (meta.get('published_date') or '日期未知')),
            _clean_title(meta.get('population') or '适用人群未标注'),
        ]) + ' |')
    return '\n'.join(lines)


def _quotes(sources, max_chars, limit):
    lines = []
    for source in sources[:limit]:
        text = re.sub(r'\s+', ' ', source.get('text', '')).strip()
        text = re.sub(r'\[(S\d+)\]', r'［\1］', text)
        if not text or not re.fullmatch(r'S\d+', source.get('id', '')):
            continue
        if len(text) > max_chars:
            text = text[:max_chars].rstrip() + '…'
        lines.append(f"- **{_clean_title(source.get('title', '原文'))}**：{text} [{source['id']}]")
    return '\n'.join(lines)


def reading_questions(question):
    return ['这段资料直接回答了问题的哪一部分？', '关键术语或因果关系在原文中如何表述？',
            '如果要进一步回答“' + str(question or '这个主题')[:65] + '”，还缺少什么资料？']


def student_source_notes(sources):
    notes = []
    for source in sources:
        for sentence in re.split(r'(?<=[。；])', source.get('text', '')):
            if re.search(r'是指|是以|定义|机制|导致|引起|由于', sentence) and len(sentence.strip()) > 12:
                text = re.sub(r'\[(S\d+)\]', r'［\1］', sentence.strip()[:400])
                notes.append(f"- 原文定义或机制线索：{text} [{source['id']}]")
                break
    if not notes:
        return '本轮资料没有明确的术语定义或机制链，暂不补写。可补充对应教材章节或机制研究资料。'
    return '\n'.join(notes[:3]) + '\n\n只保留原文给出的线索；未记载的病因、药物和分子机制仍需要补充资料。'


def _replace_section(answer, title, content, next_title):
    start = re.search(r'^#{1,6}\s*' + re.escape(title) + r'\s*$', answer, re.M)
    end = re.search(r'^#{1,6}\s*' + re.escape(next_title) + r'\s*$', answer, re.M)
    if start and end and end.start() > start.start():
        return answer[:start.start()] + f'### {title}\n{content}\n\n' + answer[end.start():]
    return answer


def build_profile_extractive(sources, style, question='', intro=None, limitations=()):
    profile = get_profile(style)
    first, second, third = profile['sections']
    lead = intro or '以下按当前阅读方式展示实际检索原文；未调用模型改写。'
    if not sources:
        return '本轮尚未取得可引用的原文，可先指定疾病名称或导入相关资料。'
    if profile['id'] == 'public':
        sections = [f'### {first}\n' + _quotes(sources, 220, 1),
                    f'### {second}\n' + (_quotes(sources[1:], 260, 2) if len(sources) > 1 else
                    '当前是原文阅读模式，保留原文中的术语，不把未经解释的词语冒充通俗结论。切换模型生成可获得基于相同资料的日常语言解释。'),
                    f'### {third}\n- 这段资料中的关键词是什么意思？\n- 哪些内容需要对照更多原文？']
    elif profile['id'] == 'student':
        sections = [f'### {first}\n' + _quotes(sources, profile['source_chars'], 4),
                    f'### {second}\n' + student_source_notes(sources),
                    f'### {third}\n' + '\n'.join('- ' + q for q in reading_questions(question))]
    else:
        gaps = list(limitations) + ['当前来源是否具备研究设计、样本和方法信息，需要原文逐项核对。',
                                    '图谱条目和阅读摘记不能直接当作临床试验结果，也不能据此推断因果或个体疗效。']
        sections = [f'### {first}\n' + _quotes(sources, profile['source_chars'], 4),
                    f'### {second}\n' + source_ledger(sources),
                    f'### {third}\n' + '\n'.join('- ' + gap for gap in dict.fromkeys(gaps))]
    return lead + '\n\n' + '\n\n'.join(sections)


def structure_profile_answer(answer, style, sources, question='', limitations=()):
    """Keep model prose intact; supply missing task structure without new facts."""
    profile = get_profile(style)
    first, second, third = profile['sections']
    has_all = all(re.search(r'^#{1,6}\s*' + re.escape(title) + r'\s*$', answer, re.M) for title in profile['sections'])
    if has_all:
        result = answer
        if profile['id'] == 'student':
            result = _replace_section(result, second, student_source_notes(sources), third)
    elif profile['id'] == 'public':
        result = (f'### {first}\n{answer}\n\n### {second}\n'
                  '可先围绕原文中的关键词理解，再区分已知内容与尚缺资料；本轮不额外补充未经证据支持的解释。\n\n'
                  f'### {third}\n- 哪个关键词还需要通俗解释？\n- 你想继续了解哪一个方面？')
    elif profile['id'] == 'student':
        result = (f'### {first}\n{answer}\n\n### {second}\n'
                  + student_source_notes(sources) + '\n\n'
                  f'### {third}\n' + '\n'.join('- ' + q for q in reading_questions(question)))
    else:
        result = (f'### {first}\n{answer}\n\n### {second}\n{source_ledger(sources)}\n\n'
                  f'### {third}\n- 这些资料能够支持哪些直接结论？\n- 是否具有研究方法、适用人群与可追溯来源？未提供的部分仍待核对。')
    # Research view always exposes actual metadata, rather than an invented bibliography.
    if profile['id'] == 'research' and has_all:
        result += '\n\n**本轮来源登记**\n\n' + source_ledger(sources)
    if limitations:
        result += '\n\n**本轮边界**\n' + '\n'.join('- ' + str(x) for x in dict.fromkeys(limitations))
    return result
