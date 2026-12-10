"""Read-only graph projections from the project's original medical dataset."""
import math
from html import escape
from local_kg import RELATION_FIELDS, _unique_strings

RELATIONS = {
    '症状': ('疾病的症状', '#007aff'), '检查': ('疾病所需检查', '#5856d6'),
    '科室': ('疾病所属科目', '#ff9f0a'), '治疗方法': ('治疗的方法', '#af52de'),
    '药品': ('疾病使用药品', '#e17e9c'), '并发疾病': ('疾病并发疾病', '#60a8c6'),
    '宜吃食物': ('疾病宜吃食物', '#75ab68'), '忌吃食物': ('疾病忌吃食物', '#ba8c6b'),
}


def project_disease(name, row, selected, limit=8):
    edges = []
    for label in selected:
        relation, color = RELATIONS[label]
        values = _unique_strings(row.get(field, []) for field in RELATION_FIELDS[relation])
        if label == '科室':
            values = values[-1:]
        for target in values[:limit]:
            edges.append({'source': name, 'target': target.removesuffix('...'),
                          'relation': label, 'color': color})
    return edges


def graph_figure(name, edges):
    import plotly.graph_objects as go
    figure = go.Figure()
    size = len(edges)
    coordinates = [(math.cos(2 * math.pi * i / max(size, 1)),
                    math.sin(2 * math.pi * i / max(size, 1))) for i in range(size)]
    xs, ys = [], []
    for x, y in coordinates:
        xs.extend([0, x, None]); ys.extend([0, y, None])
    figure.add_trace(go.Scatter(x=xs, y=ys, mode='lines',
                               line=dict(color='#d5e2ed', width=1.5), hoverinfo='skip'))
    figure.add_trace(go.Scatter(
        x=[p[0] for p in coordinates], y=[p[1] for p in coordinates], mode='markers+text',
        text=[escape(e['target'][:14]) for e in edges], textposition='top center',
        textfont=dict(size=12, color='#334a65'),
        marker=dict(size=17, color=[e['color'] for e in edges], line=dict(width=3, color='white')),
        customdata=[[escape(e['target']), e['relation']] for e in edges],
        hovertemplate='%{customdata[0]}<br>关系：%{customdata[1]}<extra></extra>'))
    figure.add_trace(go.Scatter(x=[0], y=[0], mode='markers+text', text=[escape(name)],
                               textposition='bottom center', textfont=dict(size=18, color='#142d4e'),
                               marker=dict(size=44, color='#1d1d1f', line=dict(color='#e8e8ed', width=8)),
                               hoverinfo='text'))
    figure.update_layout(height=510, showlegend=False, paper_bgcolor='rgba(0,0,0,0)',
                         plot_bgcolor='rgba(0,0,0,0)', margin=dict(l=35, r=35, t=35, b=35),
                         font=dict(family='Microsoft YaHei, sans-serif'),
                         xaxis=dict(visible=False, range=[-1.45, 1.45]),
                         yaxis=dict(visible=False, range=[-1.35, 1.35], scaleanchor='x'))
    return figure


def rule_entities(query, data):
    """Longest non-overlapping exact matches; no neural-model claim."""
    matches = []
    for kind, keys in [('疾病', data['diseases']), ('疾病症状', data['symptoms']),
                       ('药品', data['producers'])]:
        for name in keys:
            if len(name) >= 2 and name in query:
                matches.append((query.index(name), kind, name))
    occupied, result = set(), {}
    for start, kind, name in sorted(matches, key=lambda m: -len(m[2])):
        positions = set(range(start, start + len(name)))
        if positions & occupied:
            continue
        occupied.update(positions)
        result.setdefault(kind, []).append(name)
    return result


def rule_intents(query, entities):
    mapping = [
        (('为什么', '病因', '原因'), '查询疾病病因'),
        (('预防', '防止'), '查询疾病预防措施'),
        (('多久', '周期'), '查询疾病治疗周期'),
        (('概率', '治愈率'), '查询治愈概率'),
        (('易感', '哪些人'), '查询疾病易感人群'),
        (('吃什么药', '药品', '用药', '药物'), '查询疾病所需药品'),
        (('宜吃', '吃什么', '饮食'), '查询疾病宜吃食物'),
        (('忌吃', '不能吃', '忌口'), '查询疾病忌吃食物'),
        (('检查',), '查询疾病所需检查项目'),
        (('科室', '什么科', '挂号'), '查询疾病所属科目'),
        (('症状', '表现'), '查询疾病的症状'),
        (('治疗方法', '怎么治疗', '如何治疗'), '查询疾病的治疗方法'),
        (('并发',), '查询疾病的并发疾病'),
        (('生产商', '厂家'), '查询药品的生产商'),
        (('是什么', '介绍', '概述', '简介'), '查询疾病简介'),
    ]
    names = [name for keywords, name in mapping if any(k in query for k in keywords)]
    if not entities.get('疾病') and entities.get('疾病症状'):
        names.append('查询症状可能关联的疾病')
    if entities.get('疾病') and not names:
        names.append('查询疾病简介')
    return names
