"""Workspace views kept separate from the answer pipeline."""
from collections import Counter
from pathlib import Path
from time import perf_counter
import json
import streamlit as st
from local_kg import load_medical_json
from graph_explorer import RELATIONS, project_disease, graph_figure
from runtime_config import MODES, public_config, save_config, validate_config
from ui_helpers import local_timestamp


def page_title(kicker, title, description):
    st.caption(kicker)
    st.subheader(title)
    st.write(description)


def dataset(config):
    return load_medical_json(str((Path(config.DATA_DIR) / 'medical_new_2.json').resolve()))


def render_documents(store, owner, is_test=False):
    page_title('LIBRARY / 02', '把学习资料变成可追溯的知识',
               '导入、预览和管理个人资料。问答时可指定范围，每个片段保留原文位置。')
    left, right = st.columns([1.2, 1])
    with left:
        with st.container(border=True):
            st.markdown('#### 导入资料')
            uploads = [] if is_test else st.file_uploader('选择 PDF、TXT 或 Markdown',
                type=['pdf', 'txt', 'md'], accept_multiple_files=True, key='library_uploads')
            if st.button('加入我的资料库', type='primary', use_container_width=True):
                if not uploads:
                    st.info('请先选择文件。')
                for upload in uploads:
                    try:
                        _, added = store.add_document(owner, upload.name, upload.getvalue())
                        st.success(f'{upload.name}：' + ('已完成解析' if added else '已存在，跳过重复文件'))
                    except Exception:
                        st.error(f'{upload.name} 无法解析。请检查编码、PDF 是否加密或仅含扫描图片。')
            st.caption('每份不超过 20 MB；按 600 字分片，重叠 100 字。扫描 PDF 需先进行 OCR。')
    with right:
        with st.container(border=True):
            st.markdown('#### 无需准备文件，先体验完整流程')
            st.write('内置资料是人工编写的流程验收样例，用于展示检索与引用。')
            if st.button('导入课程演示资料', use_container_width=True):
                sample = Path(__file__).parent / 'examples' / '医学学习资料示例.md'
                _, added = store.add_document(owner, sample.name, sample.read_bytes())
                st.success('已导入，可前往问答工作台选择“指定文档”。' if added else '已导入过该资料。')
            st.caption('个人资料按账号隔离；不会自动写入公共图谱。')
    documents = store.documents(owner)
    st.divider()
    st.markdown(f'#### 我的资料 · {len(documents)} 份')
    if not documents:
        st.info('资料库还是空的。上传文件或导入演示资料即可开始。')
        return
    search = st.text_input('查找资料', placeholder='按文件名称筛选')
    for doc in documents:
        if search.casefold() not in doc['name'].casefold():
            continue
        with st.expander(f"{doc['name']}  ·  {len(doc['chunks'])} 个片段"):
            index = st.number_input('预览片段编号', min_value=1, max_value=len(doc['chunks']),
                                    value=1, step=1, key=f"chunk_{doc['id']}") - 1
            chunk = doc['chunks'][index]
            st.caption(f"第 {chunk['page']} 页 · 字符位置 {chunk['offset']} · ID {doc['id']}")
            st.text(chunk['text'])
            consent = st.checkbox('确认从我的资料库移除（已保存回答仍保留来源快照）', key=f"remove_{doc['id']}")
            if st.button('移除这份资料', key=f"delete_{doc['id']}", disabled=not consent):
                store.delete_document(owner, doc['id'])
                st.rerun()


def render_graph(config):
    page_title('KNOWLEDGE / 03', '探索疾病背后的知识关联',
               '以疾病为中心查看症状、检查、科室等关系，悬停查看名称，拖动或缩放画布。')
    try:
        data = dataset(config)
    except (OSError, ValueError):
        st.error('未找到可读取的医学数据，请检查 DATA_DIR。')
        return
    names = sorted(data['diseases'])
    cols = st.columns([1, 2, 1])
    name = cols[0].selectbox('疾病', names, index=names.index('高血压') if '高血压' in names else 0)
    selected = cols[1].multiselect('显示关系', list(RELATIONS), default=['症状', '检查', '科室', '治疗方法'])
    limit = cols[2].slider('每类最多显示', 2, 15, 5)
    row = data['diseases'][name]
    edges = project_disease(name, row, selected, limit)
    canvas, details = st.columns([2.1, 1])
    with canvas:
        with st.container(border=True):
            if edges:
                st.plotly_chart(graph_figure(name, edges), use_container_width=True,
                                config={'displaylogo': False, 'scrollZoom': False})
            else:
                st.info('所选关系没有可展示的数据。请切换关系类型。')
    with details:
        st.markdown(f'### {name}')
        st.caption(f"{len(edges)} 条展示关系 · {len(data['diseases']):,} 个可查询疾病")
        st.write(str(row.get('desc', '暂无简介'))[:320] + ('…' if len(str(row.get('desc', ''))) > 320 else ''))
        st.caption('数据来源：本地 medical_new_2.json（只读）。')
    with st.expander('查看关系明细与数据说明'):
        st.write(str(row.get('desc', '暂无简介')))
        st.dataframe([{'起点': e['source'], '关系': e['relation'], '终点': e['target']} for e in edges],
                     use_container_width=True, hide_index=True)
        st.caption('此数据集未提供逐条文献出处；关系用于知识学习。图谱不构成诊断或用药建议。')


def render_dashboard(store, owner):
    page_title('INSIGHTS / 04', '让学习过程留下可回看的记录',
               '统计来自当前账号保存的真实会话与反馈，用于检查使用情况和定位需要改进的回答。')
    chats, docs = store.chats(owner), store.documents(owner)
    answers = [m for c in chats for m in c['messages'] if m.get('role') == 'assistant']
    with store.connect() as db:
        feedback = [dict(r) for r in db.execute('SELECT rating,comment,created FROM feedback WHERE owner=? ORDER BY created DESC', (owner,))]
    cols = st.columns(4)
    for col, label, value in zip(cols, ['学习对话', '已保存回答', '个人资料', '评价记录'],
                                  [len(chats), len(answers), len(docs), len(feedback)]):
        col.metric(label, value)
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown('#### 回答依据分布')
            counts = Counter(a.get('mode', '历史记录') for a in answers)
            if counts:
                import plotly.graph_objects as go
                chart = go.Figure(go.Bar(x=list(counts.values()),
                    y=[k.replace('（原功能）', '') for k in counts], orientation='h',
                    marker_color='#0071e3', text=list(counts.values()), textposition='auto'))
                chart.update_layout(height=270, margin=dict(l=15, r=15, t=15, b=30),
                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(family='Microsoft YaHei, sans-serif', color='#334a65'),
                    xaxis=dict(dtick=1, title='回答数', gridcolor='#e4ebf3'), yaxis=dict(title=''))
                st.plotly_chart(chart, use_container_width=True, config={'displayModeBar': False})
            else:
                st.info('完成一次问答后，此处会显示实际使用的证据模式。')
    with right:
        with st.container(border=True):
            st.markdown('#### 回答可追溯性')
            sourced = sum(bool(a.get('sources')) for a in answers)
            st.metric('包含检索来源的回答', f'{sourced} / {len(answers)}')
            st.caption('按回答中的检索来源统计覆盖情况。')
            timings = [a['elapsed_seconds'] for a in answers if 'elapsed_seconds' in a]
            if timings:
                average = sum(timings) / len(timings)
                st.write(f'平均处理时间：{average:.2f} 秒（{len(timings)} 次记录）')
            st.write('反馈分布：' + (' · '.join(f'{k} {v}' for k, v in Counter(f['rating'] for f in feedback).items()) or '暂无反馈'))
    st.markdown('#### 最近的评价与纠错')
    if feedback:
        st.dataframe([{'评价': f['rating'], '纠错说明': f['comment'], '时间（北京时间）': local_timestamp(f['created'])}
                      for f in feedback[:50]], use_container_width=True, hide_index=True)
    else:
        st.caption('在回答下方提交评价，这里会同步显示。反馈不会自动修改知识库。')


def check_services(config):
    import ollama
    results = []
    started = perf_counter()
    try:
        models = ollama.Client(host=config.OLLAMA_HOST, timeout=5).list().get('models', [])
        names = [m.get('name', m.get('model', '')) for m in models]
        ready = config.OLLAMA_QWEN_MODEL in names
        results.append({'组件': 'Ollama / 当前模型', '状态': '就绪' if ready else '模型未安装',
                        '说明': '检测到 ' + '、'.join(names) if names else '服务在线但没有模型'})
    except Exception:
        results.append({'组件': 'Ollama / 当前模型', '状态': '未连接', '说明': '请启动服务并检查地址；仍可使用原文证据模式。'})
    if config.NEO4J_PASSWORD:
        # Bound HTTP/Bolt probe before py2neo, whose default timeout can be long.
        import socket
        from urllib.parse import urlsplit
        url = urlsplit(config.NEO4J_URL)
        port = url.port or (443 if url.scheme == 'https' else 7474 if url.scheme == 'http' else 7687)
        try:
            with socket.create_connection((url.hostname, port), timeout=3):
                pass
            from py2neo import Graph
            graph = Graph(config.NEO4J_URL, user=config.NEO4J_USER,
                          password=config.NEO4J_PASSWORD, name=config.NEO4J_DBNAME)
            count = graph.run('MATCH (n:疾病) RETURN count(n) AS n').data()[0]['n']
            results.append({'组件': 'Neo4j', '状态': '就绪' if count else '空图谱', '说明': f'疾病节点 {count:,} 个'})
        except Exception:
            results.append({'组件': 'Neo4j', '状态': '未就绪', '说明': '请检查服务、账号与数据库名；可回退本地数据。'})
    else:
        results.append({'组件': 'Neo4j', '状态': '未配置', '说明': '当前使用本地 JSON 回退。'})
    try:
        count = len(dataset(config)['diseases'])
        results.append({'组件': '本地医学数据', '状态': '就绪', '说明': f'{count:,} 个疾病条目'})
    except (OSError, ValueError):
        results.append({'组件': '本地医学数据', '状态': '缺失', '说明': '请检查 DATA_DIR。'})
    paths = [Path(config.MODEL_DIR) / f'{config.NER_CHECKPOINT}.pt',
             Path(config.NER_MODEL_NAME) / 'config.json', Path(config.TMP_DIR) / 'tag2idx.npy']
    results.append({'组件': 'NER 资源文件', '状态': '文件齐全' if all(p.exists() for p in paths) else '文件缺失',
                    '说明': '仅检查文件存在；实际推理在问答时验证。可切换规则识别。'})
    return results, round(perf_counter() - started, 2)


def render_settings(config, base, is_admin, is_test=False):
    if not is_admin:
        st.error('只有管理员可以修改系统连接与全局参数。')
        return
    page_title('SETTINGS / 05', '把运行环境配置清楚',
               '保存后立即用于后续问答，并在重新启动后保留。所有账号共用管理员配置；历史回答保留原有记录。')
    st.caption('优先级：配置中心已保存值 > 启动环境变量 > 默认值。密码保存在本机配置文件，导出模板自动移除。')
    presets = st.columns(3)
    profiles = [
        ('本地离线演示', '规则识别 + 原文证据，无需模型服务', {'ANSWER_ENGINE': 'extractive', 'NER_MODE': 'rules', 'DEFAULT_MODE': MODES[0], 'NEO4J_PASSWORD': ''}),
        ('模型辅助学习', 'NER 自动回退 + Ollama 生成', {'ANSWER_ENGINE': 'auto', 'NER_MODE': 'auto', 'DEFAULT_MODE': MODES[0]}),
        ('指定资料答辩', '限定个人文档范围，展示可追溯引用', {'ANSWER_ENGINE': 'auto', 'NER_MODE': 'auto', 'DEFAULT_MODE': MODES[1]}),
    ]
    for col, (title, detail, values) in zip(presets, profiles):
        with col:
            with st.container(border=True):
                st.markdown(f'**{title}**')
                st.caption(detail)
                if st.button('应用此方案', key=f'profile_{title}', use_container_width=True):
                    save_config(config, values)
                    st.session_state.config_flash = f'已应用：{title}'
                    st.session_state.pop('selected_chat_label', None)
                    st.rerun()
    with st.form('runtime_configuration'):
        a, b = st.columns(2)
        with a:
            st.markdown('#### 模型与回答')
            host = st.text_input('Ollama 服务地址', value=config.OLLAMA_HOST)
            model = st.text_input('默认模型名称', value=config.OLLAMA_QWEN_MODEL)
            ctx = st.number_input('上下文长度', min_value=512, max_value=32768, value=config.OLLAMA_NUM_CTX, step=512)
            temperature = st.slider('生成温度', 0., 2., float(config.OLLAMA_TEMPERATURE), .05)
            engine_options = ['模型生成（失败时展示原文）', '原文证据（不调用生成模型）']
            engine_label = st.selectbox('回答引擎', engine_options,
                                        index=['auto', 'extractive'].index(config.ANSWER_ENGINE))
            engine = ['auto', 'extractive'][engine_options.index(engine_label)]
            ner_options = ['BERT + 规则，失败时使用规则', '规则识别（不加载 NER 权重）']
            ner_label = st.selectbox('实体识别策略', ner_options,
                                     index=['auto', 'rules'].index(config.NER_MODE))
            ner_mode = ['auto', 'rules'][ner_options.index(ner_label)]
        with b:
            st.markdown('#### 知识图谱连接')
            neo_url = st.text_input('Neo4j 服务地址', value=config.NEO4J_URL)
            neo_user = st.text_input('Neo4j 用户名', value=config.NEO4J_USER)
            neo_db = st.text_input('Neo4j 数据库名', value=config.NEO4J_DBNAME)
            password = st.text_input('新 Neo4j 密码（留空保留当前值）', type='password')
            clear_password = st.checkbox('清除已保存的 Neo4j 密码，使用本地数据')
            st.caption('当前密码：' + ('已配置' if config.NEO4J_PASSWORD else '未配置'))
            default_mode = st.selectbox('新会话默认回答依据', MODES, index=MODES.index(config.DEFAULT_MODE))
        st.markdown('#### 文档检索')
        cols = st.columns(4)
        recall = cols[0].number_input('召回最低分', 0., 1., float(config.DOC_MIN_SCORE), .01)
        answer = cols[1].number_input('允许回答最低分', 0., 1., float(config.DOC_ANSWER_SCORE), .01)
        top_k = cols[2].number_input('最多召回片段数', 1, 20, config.DOC_TOP_K)
        per_source = cols[3].number_input('每份资料最多片段数', 1, 20, config.DOC_MAX_PER_SOURCE)
        st.caption('词法得分用于筛选相关片段，不是医学置信度。允许回答最低分应不低于召回最低分。')
        c1, c2 = st.columns(2)
        save = c1.form_submit_button('保存并应用配置', type='primary', use_container_width=True)
        probe = c2.form_submit_button('检测表单中的连接', use_container_width=True)
    values = dict(OLLAMA_HOST=host, OLLAMA_QWEN_MODEL=model, OLLAMA_NUM_CTX=ctx,
                  OLLAMA_TEMPERATURE=temperature, ANSWER_ENGINE=engine, NER_MODE=ner_mode,
                  NEO4J_URL=neo_url, NEO4J_USER=neo_user, NEO4J_DBNAME=neo_db,
                  NEO4J_PASSWORD='' if clear_password else password or config.NEO4J_PASSWORD,
                  DEFAULT_MODE=default_mode, DOC_MIN_SCORE=recall, DOC_ANSWER_SCORE=answer,
                  DOC_TOP_K=top_k, DOC_MAX_PER_SOURCE=per_source)
    if save or probe:
        try:
            from dataclasses import replace
            draft = replace(config, **validate_config(values))
            if save:
                config = save_config(config, values)
                st.success('配置已保存，后续问答将使用新参数。')
            else:
                with st.spinner('检测模型、图谱与本地数据…'):
                    results, duration = check_services(draft)
                st.session_state.service_report = (results, duration)
        except (ValueError, OSError) as exc:
            st.error(str(exc) if isinstance(exc, ValueError) else '配置无法写入，请检查目录权限。')
    if st.session_state.get('service_report'):
        rows, duration = st.session_state.service_report
        st.dataframe(rows, use_container_width=True, hide_index=True)
        st.caption(f'上次表单检测耗时 {duration} 秒；修改参数后请重新检测。')
    with st.expander('配置模板与恢复'):
        if not is_test:
            st.download_button('导出脱敏配置 JSON', json.dumps(public_config(config), ensure_ascii=False, indent=2),
                               file_name='medical-rag-settings.json', mime='application/json')
        with st.form('import_config'):
            raw = st.text_area('粘贴配置 JSON（未提供的字段保持现有值）')
            if st.form_submit_button('校验并导入'):
                try:
                    imported = json.loads(raw)
                    if not isinstance(imported, dict):
                        raise ValueError('请粘贴 JSON 对象。')
                    save_config(config, imported)
                    st.success('配置已导入，切换页面后生效。')
                except (ValueError, TypeError, OSError):
                    st.error('导入失败。请检查 JSON 格式、字段名称及参数范围。')
        if st.button('恢复启动环境配置'):
            save_config(base, public_config(base) | {'NEO4J_PASSWORD': base.NEO4J_PASSWORD})
            st.session_state.config_flash = '已恢复本次启动环境的配置。'
            st.rerun()
