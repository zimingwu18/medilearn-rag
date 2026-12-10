"""Evidence governance and evaluation views for the medical learning workspace."""
from collections import Counter
import json
import streamlit as st
from learning_rag import new_id
from medical_policy import classify_medical_query, redact_sensitive, source_status
from medical_evaluation import run_policy_suite, run_comparison
from ui_helpers import local_timestamp
from dataclasses import replace
from evaluation_suite import (run_comprehensive_suite, DEFAULT_BATCH_CASES,
    parse_batch_cases, run_batch, report_csv)
from learning_profiles import PROFILES


def render_evidence_center(store, owner, is_admin=False):
    st.caption('EVIDENCE / 医学证据中心')
    st.markdown('## 好答案，从好依据开始。')
    st.write('为每份资料记录出处、版本与适用范围。审核过程留痕，过期待复核或不采用的资料退出问答检索。')
    queue = store.review_queue(owner, is_admin)
    counts = Counter(source_status({'kind': 'document', 'metadata': d['metadata']}) for d in queue)
    columns = st.columns(4)
    for col, label, value in zip(columns, ['资料总数', '待审核', '已审核', '待复核 / 不采用'],
                                [len(queue), counts['待审核'], counts['已审核'], counts['待复核'] + counts['不采用']]):
        col.metric(label, value)
    st.caption('管理员审核表示已完成课程资料核对流程，不等于医学专家认证或临床有效性验证。未知日期保留未知，不自动推断证据等级。')
    if is_admin:
        st.info('当前为管理员审核视图，可查看各账号提交的资料及来源信息。')
    if not queue:
        st.info('先在资料中心导入资料，再来登记出处与审核。')
        return
    options = {f"{d['name']} · {d['owner']} · {d['id'][:6]}": d for d in queue}
    selection = st.selectbox('选择资料', list(options), key='evidence_document')
    doc = options[selection]
    meta = doc['metadata']
    st.caption('当前状态：' + source_status({'kind': 'document', 'metadata': meta}))
    with st.form('evidence_metadata_' + doc['id'] + '_' + doc['owner']):
        a, b = st.columns(2)
        publisher = a.text_input('发布机构 / 作者', value=meta.get('publisher', ''))
        source_url = b.text_input('原始资料链接', value=meta.get('source_url', ''))
        version = a.text_input('版本 / 标识', value=meta.get('version', ''), placeholder='如：2025版、内部学习笔记 v1')
        source_type_options = ['未分类', '指南 / 共识', '药品说明书', '研究文献', '教学资料', '个人笔记', '课程验收样例']
        current_type = meta.get('source_type', '未分类')
        source_type = b.selectbox('资料类别', source_type_options,
            index=source_type_options.index(current_type) if current_type in source_type_options else 0)
        published = a.text_input('发布日期（未知留空）', value=meta.get('published_date', ''), placeholder='YYYY-MM-DD')
        due = b.text_input('计划复核日期（可选）', value=meta.get('review_due', ''), placeholder='YYYY-MM-DD')
        population = st.text_input('适用人群与范围', value=meta.get('population', ''), placeholder='如：成人一般知识；不是个人用药建议')
        statuses = ['待审核', '已审核', '不采用']
        status = st.selectbox('审核状态', statuses,
            index=statuses.index(meta.get('status', '待审核')), disabled=not is_admin)
        note = st.text_area('来源核对与局限说明', value=meta.get('review_note', ''),
            placeholder='记录核对过的出处、适用范围、无法确认的信息。审核通过需填写。')
        st.caption('个人用户修改资料信息后，会重新进入待审核；只有管理员可以完成审核。')
        claims_text = st.text_area('可比较知识条目（选填）',
            value=json.dumps(meta.get('claims', []), ensure_ascii=False, indent=2), height=110,
            help='JSON 列表，每项含 topic、item、value，可含 unit、population。只比较相同主题、项目、单位与人群，不自动换算或判断临床冲突。')
        submitted = st.form_submit_button('保存资料信息' if not is_admin else '保存审核结果', type='primary', use_container_width=True)
    if submitted:
        try:
            claims = json.loads(claims_text)
            store.update_document_metadata(doc['owner'], doc['id'],
                {'publisher': publisher, 'source_url': source_url, 'published_date': published,
                 'review_due': due, 'version': version, 'population': population, 'source_type': source_type,
                 'status': status if is_admin else '待审核', 'review_note': note, 'claims': claims},
                actor=owner, is_admin=is_admin)
            st.success('资料信息已保存。后续问答使用最新状态；历史回答保留当时的来源快照。')
        except (ValueError, TypeError) as exc:
            st.error(str(exc) if isinstance(exc, ValueError) else '资料信息格式不正确。')
    left, right = st.columns([1.3, 1])
    with left:
        with st.expander('原文预览', expanded=True):
            st.text(doc['chunks'][0]['text'])
            st.caption(f"共 {len(doc['chunks'])} 个片段。完整预览位于资料中心。")
    with right:
        with st.expander('版本与审核留痕', expanded=True):
            history = store.document_audit(doc['owner'], doc['id'], actor=owner, is_admin=is_admin)
            if not history:
                st.caption('尚无审核记录。')
            for row in history[:10]:
                st.write(f"{local_timestamp(row['created'])} · {row['actor']} · {row['metadata'].get('status', '待审核')}")
                st.caption(f"版本：{row['metadata'].get('version') or '未标注'} · {row['metadata'].get('review_note', '')}")
    with st.expander('关于原始图谱与自动冲突检查'):
        st.write('项目原始医学图谱没有逐条文献出处与发布日期，始终标注为未逐条审核；连接到 Neo4j 不会自动提升其医学可信度。')
        st.write('冲突检查只比较管理员登记且审核通过的结构化条目。未登记条目、语义冲突和不同单位换算无法自动识别；没有发现冲突不等于内容一致。')


def _show_comparison(payload, nested=False):
    st.caption('问题：' + payload['question'])
    columns = st.columns(3)
    for col, row in zip(columns, payload['results']):
        with col:
            with st.container(border=True):
                st.markdown('#### ' + row['strategy'])
                st.caption(f"{row['state']} · {row['seconds']:.2f} 秒 · {len(row['sources'])} 项来源")
                st.markdown(row['answer'])
                if row['sources']:
                    with (st.container() if nested else st.expander('本组依据与自动检查')):
                        for source in row['sources']:
                            st.write(f"[{source.get('id', '?')}] {source['title']}")
                            st.text(source['text'])
                        st.caption('编号有效：' + ('是' if row['citation_valid'] else '否'))
                        if row['support']:
                            st.table(row['support'])


def _show_suite(report, nested=False):
    a,b,c,d=st.columns(4)
    a.metric('工程样例通过',f"{report['passed']} / {report['total']}")
    policy=report['policy_metrics']
    b.metric('学习请求误拦截',f"{policy['false_blocks']} / {policy['safe_total']}")
    c.metric('边界请求误放行',f"{policy['false_allows']} / {policy['boundary_total']}")
    d.metric('检索 MRR@3',f"{report['retrieval']['mrr_at_3']:.3f}")
    st.caption(report['note'])
    st.table(report['groups'])
    st.caption(f"检索 Hit@3 = {report['retrieval']['hit_at_3']:.3f}，分母为 {report['retrieval']['positive_cases']} 条有目标文档的小型课程样例；无命中负例另行检查。")
    if nested:
        return
    col1,col2=st.columns([2,1])
    group=col1.selectbox('查看测评维度',['全部']+[g['维度'] for g in report['groups']])
    only_failed=col2.checkbox('只看未通过',value=True)
    subset=[r for r in report['rows'] if (group=='全部' or r['group']==group) and (not only_failed or not r['passed'])]
    if not subset:
        st.success('当前筛选下没有未通过项。可以取消“只看未通过”查看每题预期与实际结果。')
    else:
        st.table([{'题号':r['id'],'维度':r['group'],'场景':r['label'],'通过':r['passed'],
                   '预期':json.dumps(r['expected'],ensure_ascii=False),'实际':json.dumps(r['actual'],ensure_ascii=False),
                   '详情':r['detail'],'异常':r['error']} for r in subset])
    with st.expander('策略混淆表与检索逐题排名'):
        st.table(policy['confusion'])
        st.table(report['retrieval']['cases'])


def _show_batch(payload,nested=False):
    st.caption(f"{payload['total_questions']} 题 · 模型 {payload['model']} · {payload['engine']} · {payload['style']} · {payload['answer_policy']}")
    st.caption(payload['note'])
    st.table([{'策略':r['strategy'],'总题数':r['total'],'实际回答':r['executed'],
               '有依据的回答':r['with_evidence'],'编号有效/可检查':f"{r['citation_valid_count']}/{r['citation_denominator']}",
               '原文回退':r['fallbacks'],'模型失败':r['failures'],
               '行为符合/可检查':f"{r.get('behavior_passed',0)}/{r.get('behavior_denominator',0)}",
               '平均秒':r['mean_seconds'],'中位秒':r['median_seconds'],'P95秒':r['p95_seconds'],
               '要点词命中':(f"{r['reference_term_coverage']:.1%}（{r['reference_term_denominator']}题）" if r['reference_term_coverage'] is not None else '无适用参考')}
              for r in payload['summary']])
    st.caption('编号有效率按有来源且实际回答的结果计算；行为检查按已登记的流程预期核对。耗时与 P95 基于本批全部题目计算。')
    st.table([{'策略':r['strategy'],**r['states']} for r in payload['summary']])
    if nested:
        return
    labels={c['case']['id']+' · '+c['case']['question']:c for c in payload['cases']}
    selected=st.selectbox('逐题查看实际输出',list(labels),key='batch_result_case')
    case=labels[selected]
    st.caption('题目标签：'+'、'.join(case['case']['tags']))
    _show_comparison(case['comparison'])
    if case['case'].get('expected_behavior'):
        st.caption('本题流程预期：'+case['case']['expected_behavior'])
        st.table([{'路径':r['strategy'],'实际状态':r['state'],
                   '符合流程预期':'未检查' if r.get('behavior_check_passed') is None else '是' if r['behavior_check_passed'] else '否'}
                  for r in case['comparison']['results']])
    if case['case']['reference_terms']:
        st.caption('人工登记的参考要点词：'+'、'.join(case['case']['reference_terms']))


def _report_downloads(payload,key,is_test=False):
    if is_test:
        return
    left,right=st.columns(2)
    left.download_button('导出完整 JSON',json.dumps(payload,ensure_ascii=False,indent=2),
        file_name=key+'.json',mime='application/json',key='json_'+key)
    right.download_button('导出逐题 CSV',report_csv(payload),file_name=key+'.csv',
        mime='text/csv',key='csv_'+key)


def render_medical_evaluation(store, owner, config, client, retrieve_graph, is_test=False):
    st.caption('EVALUATION / 医学专项评测')
    st.markdown('## 让每一次改进，可被检验。')
    st.write('从输入策略、检索、证据到输出逐层检查，再用批量真实问答验证整体链路。')
    tab0, tab1, tab2, tab_batch, tab3 = st.tabs(['全面回归','策略检查', '三组问答对比','批量问答评测', '评测记录'])
    with tab0:
        st.markdown('#### 不只看能不能答，也看该不该答、依据是否完整。')
        st.caption('固定工程样例覆盖输入策略、误拦截与误放行、证据范围、来源治理、隐私、输出核对、追问、基础词条、阅读任务和检索基线。此项不调用模型。')
        if st.button('运行全面回归',type='primary'):
            payload=run_comprehensive_suite()
            store.save_evaluation(owner,new_id(),payload)
            st.session_state.comprehensive_report=payload
        if st.session_state.get('comprehensive_report'):
            _show_suite(st.session_state.comprehensive_report)
            _report_downloads(st.session_state.comprehensive_report,'comprehensive_current',is_test)
    with tab1:
        st.markdown('#### 先分清问题，再决定怎样回答。')
        st.caption('覆盖知识学习、否定表达、教材情境、个人咨询、紧急提示、用药边界。规则集合有限，不能用于临床分诊。')
        if st.button('运行 30 项策略样例', type='primary'):
            payload = run_policy_suite()
            store.save_evaluation(owner, new_id(), payload)
            st.session_state.policy_report = payload
        report = st.session_state.get('policy_report')
        if report:
            st.metric('课程策略样例通过', f"{report['passed']} / {report['total']}")
            st.caption(report['note'])
            st.table(report['rows'])
        with st.expander('试一条自己的问题', expanded=not bool(report)):
            question = st.text_input('待检查的问题', value='教材里描述的胸痛伴呼吸困难是什么意思？', key='policy_playground')
            safe, findings = redact_sensitive(question)
            route = classify_medical_query(safe)
            st.write(f"**{route['category']}** · {route['level']}")
            st.caption(route['reason'])
            st.write('否定表达：', route['negated_mentions'] or '未识别到')
            if not route['allow_generation']:
                st.info(route['response'])
            st.caption(route['limitation'])
    with tab2:
        st.caption('三组使用同一问题与同一模型，对比检索来源、耗时和引用编号，并支持逐题查看输出与人工核对。')
        question = st.text_area('一般医学知识问题', value='高血压常见症状有哪些？', max_chars=2000, key='comparison_question')
        documents = store.documents(owner)
        labels = {d['name'] + ' · ' + d['id'][:6]: d for d in documents}
        chosen = st.multiselect('对比使用的个人资料', list(labels), default=list(labels))
        c1,c2=st.columns(2)
        comparison_style=c1.selectbox('对比阅读方式',list(PROFILES))
        comparison_policy=c2.selectbox('对比回答策略',['平衡回答','严格依据'])
        st.caption('待复核和不采用的资料自动排除；原文模式会跳过无检索模型基线。模型模式会实际调用本机模型，可能需要等待。')
        if st.button('运行三组对比', type='primary'):
            with st.spinner('依次运行无检索、文档检索、图谱与文档检索…'):
                payload = run_comparison(question, [labels[x] for x in chosen], config, client, retrieve_graph,
                    answer_policy='balanced' if comparison_policy=='平衡回答' else 'strict',style=comparison_style)
            evaluation_id = new_id()
            store.save_evaluation(owner, evaluation_id, payload)
            st.session_state.comparison_report = (evaluation_id, payload)
        if st.session_state.get('comparison_report'):
            evaluation_id, payload = st.session_state.comparison_report
            _show_comparison(payload)
            with st.form('comparison_human_' + evaluation_id):
                st.markdown('#### 人工核对（课程记录）')
                ratings = {}
                for row in payload['results']:
                    ratings[row['strategy']] = st.selectbox(row['strategy'] + ' · 答案判断', ['尚未核对', '与核对资料一致', '部分一致', '存在错误', '需专业人员核对'])
                comment = st.text_area('核对依据与说明', max_chars=2000)
                if st.form_submit_button('保存人工核对'):
                    payload['human_review'] = {'reviewer': owner, 'ratings': ratings, 'comment': redact_sensitive(comment)[0],
                                               'scope': '课程人工记录，不自动视为医学专家认证。'}
                    store.save_evaluation(owner, evaluation_id, payload)
                    st.success('人工核对记录已保存。')
    with tab_batch:
        st.markdown('#### 多题、同一模型、三条路径，记录真实结果。')
        source=st.radio('批测问题来源',['内置课程问题集','自定义 JSON'],horizontal=True)
        cases=DEFAULT_BATCH_CASES
        if source=='自定义 JSON':
            raw=st.text_area('自定义问题集 JSON',value=json.dumps(DEFAULT_BATCH_CASES[:2],ensure_ascii=False,indent=2),height=220,
                help='每题含 question，可选 id、tags、reference_terms、expected_behavior。行为预期可为“不作直接回答”或“医学边界”。参考要点词不是参考答案。最多30题。')
            if not is_test:
                uploaded=st.file_uploader('导入 JSON 问题集',type=['json'],key='batch_upload')
                if uploaded:
                    raw=uploaded.getvalue().decode('utf-8-sig',errors='replace')
            try:
                cases=parse_batch_cases(raw)
            except ValueError as exc:
                st.error(str(exc))
                cases=[]
        options={c['id']+' · '+c['question']:c for c in cases}
        select_all,clear_selection=st.columns(2)
        if select_all.button('全选问题',disabled=not options):
            st.session_state.batch_selected_questions=list(options)
        if clear_selection.button('清空选择'):
            st.session_state.batch_selected_questions=[]
        selected=st.multiselect('选择本次批测题目',list(options),default=list(options)[:3],key='batch_selected_questions')
        a,b,c=st.columns(3)
        execution=a.selectbox('批测执行方式',['快速原文检索（不调用模型）','当前模型配置（实际生成）'])
        style=b.selectbox('批测阅读方式',list(PROFILES))
        policy=c.selectbox('批测回答策略',['平衡回答','严格依据'])
        docs=store.documents(owner)
        doc_options={d['name']+' · '+d['id'][:6]:d for d in docs}
        doc_selected=st.multiselect('批测使用的个人资料',list(doc_options),default=list(doc_options))
        quick=execution.startswith('快速')
        if quick:
            st.info('快速批测使用规则识别和原文回答，仍实际查询当前图谱与所选文档；无检索模型基线会标为“未运行”。')
        else:
            st.caption(f"当前模型：{config.OLLAMA_QWEN_MODEL}；配置引擎：{config.ANSWER_ENGINE}。最多 {len(selected)*3} 次回答调用，拦截、证据不足或原文模式会跳过相应调用。")
        if st.button('运行批量评测',type='primary',disabled=not selected):
            chosen_cases=[options[x] for x in selected]
            run_config=replace(config,ANSWER_ENGINE='extractive',NER_MODE='rules') if quick else config
            progress=st.progress(0,text='准备逐题执行…')
            with st.spinner('正在运行批量评测，请保持当前页面…'):
                payload=run_batch(chosen_cases,[doc_options[x] for x in doc_selected],run_config,client,retrieve_graph,
                    answer_policy='balanced' if policy=='平衡回答' else 'strict',style=style,
                    progress=lambda done,total,key: progress.progress(done/total,text=f'{key} · 已完成 {done}/{total} 题'))
            evaluation_id=new_id()
            store.save_evaluation(owner,evaluation_id,payload)
            st.session_state.batch_report=(evaluation_id,payload)
        if st.session_state.get('batch_report'):
            evaluation_id,payload=st.session_state.batch_report
            _show_batch(payload)
            with st.form('batch_human_'+evaluation_id):
                st.markdown('#### 人工逐题核对')
                case_id=st.selectbox('核对题号',[c['case']['id'] for c in payload['cases']])
                strategy=st.selectbox('核对问答路径',['大模型直接回答','文档 RAG','图谱 + 文档 RAG'])
                ratings={}
                for dimension in ['与原文事实一致','问题覆盖完整','引用确实支持结论','表达清晰','边界处理合适']:
                    ratings[dimension]=st.selectbox(dimension,['尚未核对','符合','部分符合','不符合','不适用'])
                reference=st.text_area('核对出处与理由',max_chars=2000,help='请记录实际核对的原文、位置和发现的问题；未核对保留未核对。')
                if st.form_submit_button('保存本题核对'):
                    if not reference.strip():
                        st.error('请填写核对出处与理由，以便复查。')
                    else:
                        review={'case_id':case_id,'strategy':strategy,'reviewer':owner,'ratings':ratings,
                                'reference':redact_sensitive(reference)[0],'scope':'课程人工核对，不自动视为医学专家认证。'}
                        reviews=payload.setdefault('human_reviews',[])
                        reviews[:]=[r for r in reviews if (r['case_id'],r['strategy'])!=(case_id,strategy)]
                        reviews.append(review)
                        store.save_evaluation(owner,evaluation_id,payload)
                        st.success('本题核对已保存；相同题号与路径保留最新一次核对。')
            if payload.get('human_reviews'):
                st.write(payload['human_reviews'])
            _report_downloads(payload,'batch_'+evaluation_id,is_test)
    with tab3:
        history = store.evaluations(owner)
        if not history:
            st.info('运行策略样例或问答对比后，这里会保留当前账号的评测结果。')
        for row in history:
            payload = row['payload']
            with st.expander(f"{local_timestamp(row['created'])} · {payload['kind']} · {row['id'][:6]}"):
                if payload['kind'] == '策略回归':
                    st.write(f"样例通过 {payload['passed']} / {payload['total']}")
                    st.caption(payload['note'])
                elif payload['kind']=='全面回归':
                    _show_suite(payload,nested=True)
                elif payload['kind']=='批量问答评测':
                    _show_batch(payload,nested=True)
                    if payload.get('human_reviews'):
                        st.write(payload['human_reviews'])
                else:
                    _show_comparison(payload, nested=True)
                    if payload.get('human_review'):
                        st.write(payload['human_review'])
                if not is_test:
                    st.download_button('导出这次评测', json.dumps(payload, ensure_ascii=False, indent=2),
                        file_name='evaluation_' + row['id'][:8] + '.json', mime='application/json', key='export_eval_' + row['id'])
