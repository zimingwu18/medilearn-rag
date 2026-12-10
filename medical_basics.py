"""Small attributed reference library for general terminology, not personal care.

Chinese paraphrases checked against the linked public sources on 2026-11-01.
Retrieval uses whole-question patterns; merely mentioning a term is not a hit.
"""
import re


_TERMS = {
    '剂量': ('dose', '剂量是一次使用的药物量，或一次给予的辐射量。这个词解释的是“量”的概念，并没有给出任何人的具体用量。'),
    '副作用': ('side-effect', '副作用指药物或其他治疗在预期作用之外产生的作用。它可能有害，也可能有益；有些会消退，有些可能持续或在治疗结束后出现。'),
    '诊断': ('diagnosis', '诊断是根据症状和体征识别疾病、健康状况或损伤的过程。病史、体格检查及相关检测可以帮助作出诊断。'),
}


def retrieve_basic_reference(query):
    text = re.sub(r'[\s，。！？?!：:、“”".]', '', query)
    term_match = re.fullmatch(
        r'(?:请|请问|帮我|我想|我可以|能否|可以|请帮我)*(?:解释一下|解释|了解一下|了解|介绍一下|介绍|什么是)?'
        r'(?:医学术语|药物)?(剂量|副作用|诊断)(?:的含义是什么|的定义是什么|是什么意思|是什么|的含义|的定义|是啥|什么意思|含义|定义)?(?:吗|呢)?', text)
    if term_match:
        term = term_match.group(1)
        slug, body = _TERMS[term]
        title = f'基础医学词条 · {term}'
        url = f'https://www.cancer.gov/publications/dictionaries/cancer-terms/def/{slug}'
        publisher = '美国国家癌症研究所（NCI）医学术语词典'
        reviewed = ''
    elif re.fullmatch(r'(?:请解释|解释|科普一下|科普)?(?:为什么|为何)(?:不能|不应|不宜)(?:自己|自行|随便)?停药', text):
        title = '基础用药知识 · 为什么不应自行停药'
        body = ('自行改变或停止用药可能使原有病情恶化。感觉好转不一定表示药物已发挥完整效果；'
                '觉得无效或出现不适时，也需要向医生或药师说明情况，共同核对用药。'
                '这条资料解释一般原因，不决定任何具体药物应继续、调整还是停止。')
        url = 'https://medlineplus.gov/ency/patientinstructions/000616.htm'
        publisher = 'MedlinePlus / A.D.A.M. 医学百科'
        reviewed = '2024-09-04'
    else:
        return []
    return [{'kind': 'document', 'backend': 'basic_reference', 'reference_url': url,
             'document_id': 'basic:' + url.rsplit('/', 1)[-1], 'page': None, 'chunk': 1,
             'title': title, 'text': body, 'score': 1.0,
             'metadata': {'publisher': publisher, 'source_url': url,
                          'version': '中文释义摘编；来源访问于2026-11-01',
                          'published_date': '', 'source_reviewed_date': reviewed,
                          'population': '一般医学知识学习，不是个人治疗方案',
                          'status': '待审核', 'retrieval_method': '完整问题规则匹配'}}]
