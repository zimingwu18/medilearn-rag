"""Prompt locally for credentials, verify the real graph, then save settings.

No password command-line argument, no database writes, no import or deletion.
"""
import argparse
from dataclasses import replace
from datetime import datetime, timezone, timedelta
from getpass import getpass
import json
from pathlib import Path
import socket
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import settings as startup_settings
from runtime_config import load_config, save_config, validate_config


def inspect_graph(config):
    from py2neo import Graph
    from kg_client import KGClient
    address = urlsplit(config.NEO4J_URL)
    port = address.port or (443 if address.scheme == 'https' else 7474 if address.scheme == 'http' else 7687)
    with socket.create_connection((address.hostname, port), timeout=4):
        pass
    graph = Graph(config.NEO4J_URL, user=config.NEO4J_USER,
                  password=config.NEO4J_PASSWORD, name=config.NEO4J_DBNAME)
    graph.run('RETURN 1 AS ok').data()
    disease_count = graph.run('MATCH (n:疾病) RETURN count(n) AS count').data()[0]['count']
    nodes = graph.run('MATCH (n) RETURN count(n) AS count').data()[0]['count']
    edges = graph.run('MATCH ()-[r]->() RETURN count(r) AS count').data()[0]['count']
    client = KGClient(graph)
    intro = client.get_disease_attribute('高血压', '疾病简介')
    symptoms = client.get_related_entities('高血压', '疾病的症状', '疾病症状')
    return {'checked_at': datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
            'uri': config.NEO4J_URL, 'database': config.NEO4J_DBNAME, 'user': config.NEO4J_USER,
            'connected': True, 'nodes': nodes, 'relationships': edges, 'diseases': disease_count,
            'hypertension_intro_present': bool(intro), 'hypertension_symptom_count': len(symptoms),
            'medical_graph_ready': bool(disease_count and intro and symptoms),
            'sample_evidence': client.evidence}


def main():
    parser = argparse.ArgumentParser(description='验证并保存本机 Neo4j 连接，不修改图谱数据。')
    parser.add_argument('--uri', default='neo4j://127.0.0.1:7687')
    parser.add_argument('--username', default='neo4j')
    parser.add_argument('--database', default='neo4j')
    parser.add_argument('--check-only', action='store_true', help='只检查已保存的连接，无需再次输入密码')
    parser.add_argument('--password-stdin', action='store_true', help='从标准输入读取，适合安全的本机脚本调用')
    args = parser.parse_args()
    base, warning = load_config(startup_settings)
    if warning:
        print(warning)
    if args.check_only:
        config = base
    else:
        password = (sys.stdin.readline().rstrip('\r\n') if args.password_stdin
                    else getpass('输入 Neo4j 数据库密码（不会回显，不是课程系统登录密码）：'))
        if not password:
            print('未输入密码，配置未保存。')
            return 2
        values = validate_config({'NEO4J_URL': args.uri, 'NEO4J_USER': args.username,
                                  'NEO4J_DBNAME': args.database, 'NEO4J_PASSWORD': password})
        config = replace(base, **values)
    if not config.NEO4J_PASSWORD:
        print('尚未保存数据库密码。请先运行“配置Neo4j.cmd”。')
        return 2
    try:
        report = inspect_graph(config)
    except Exception as exc:
        code = getattr(exc, 'code', '') or ''
        if 'Unauthorized' in code or 'Auth' in type(exc).__name__:
            print('数据库认证失败。请确认已在 Desktop 完成密码重置，并使用重置后的数据库密码。')
        else:
            print(f'连接验证失败（{type(exc).__name__}）。请确认实例 Running、地址、用户名及数据库名。')
        print('原有配置未更改，未写入或删除任何图谱数据。')
        return 1
    if not args.check_only:
        config = save_config(config, {'ANSWER_ENGINE': 'auto', 'NER_MODE': 'auto',
                                     'DEFAULT_MODE': '知识图谱（原功能）',
                                     'OLLAMA_QWEN_MODEL': 'qwen2.5:3b'})
        print('连接已验证并保存，已启用图谱与模型问答。')
    output = ROOT / 'artifacts' / 'neo4j_connection_check.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"Neo4j 在线：{report['uri']}，数据库：{report['database']}")
    print(f"节点 {report['nodes']:,}；关系 {report['relationships']:,}；疾病 {report['diseases']:,}")
    if report['medical_graph_ready']:
        print('医学图谱就绪：高血压简介和症状查询均返回在线证据。')
    else:
        print('数据库连接成功，但医学图谱未通过样例检查；请检查是否已导入课程数据，暂勿将回退结果当作在线证据。')
    return 0 if report['medical_graph_ready'] else 3


if __name__ == '__main__':
    raise SystemExit(main())
