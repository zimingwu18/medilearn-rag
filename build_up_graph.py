import os
import re
import json
import logging
import py2neo
from tqdm import tqdm
import argparse
from collections import defaultdict

from config import settings as startup_settings
from runtime_config import load_config

settings, _ = load_config(startup_settings)

logger = logging.getLogger(__name__)
BATCH_SIZE = 500


def batches(items):
    for start in range(0, len(items), BATCH_SIZE):
        yield items[start:start + BATCH_SIZE]


#导入普通实体
def import_entity(client,type,entity):
    logger.info('正在导入 %s 类数据 (%d 个)', type, len(entity))
    for rows in tqdm(list(batches(entity))):
        client.run(f'UNWIND $rows AS name MERGE (n:`{type}` {{名称: name}})', rows=rows)
#导入疾病类实体
def import_disease_data(client,type,entity):
    logger.info('正在导入 %s 类数据 (%d 个)', type, len(entity))
    for rows in tqdm(list(batches(entity))):
        client.run(f'UNWIND $rows AS row MERGE (n:`{type}` {{名称: row.名称}}) SET n += row', rows=rows)

def create_all_relationship(client,all_relationship):
    print("正在导入关系.....")
    grouped = defaultdict(list)
    for type1, name1, relation, type2, name2 in all_relationship:
        grouped[(type1, relation, type2)].append({'left': name1, 'right': name2})
    for (type1, relation, type2), data in grouped.items():
        for rows in tqdm(list(batches(data)), desc=relation):
            client.run(f'UNWIND $rows AS row MATCH (a:`{type1}` {{名称: row.left}}), '
                       f'(b:`{type2}` {{名称: row.right}}) MERGE (a)-[:`{relation}`]->(b)', rows=rows)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format='[%(asctime)s] %(levelname)s %(name)s: %(message)s')
    #连接数据库的一些参数
    parser = argparse.ArgumentParser(description="通过medical.json文件,创建一个知识图谱")
    parser.add_argument('--website', type=str, default=settings.NEO4J_URL, help='neo4j的连接网站')
    parser.add_argument('--user', type=str, default=settings.NEO4J_USER, help='neo4j的用户名')
    parser.add_argument('--password', type=str, default=settings.NEO4J_PASSWORD, help='neo4j的密码')
    parser.add_argument('--dbname', type=str, default=settings.NEO4J_DBNAME, help='数据库名称')
    parser.add_argument('--prepare-only', action='store_true', help='仅生成实体词典与关系文件，不连接或写入Neo4j')
    parser.add_argument('--keep-existing', action='store_true', help='保留现有数据，跳过删除询问，使用 MERGE 增量导入')
    parser.add_argument('--batch-size', type=int, default=500, help='批量写入大小')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size必须大于0')
    BATCH_SIZE = args.batch_size

    #连接...
    client = None if args.prepare_only else py2neo.Graph(args.website, user=args.user, password=args.password, name=args.dbname)

    #将数据库中的内容删光
    if client is not None and not args.keep_existing:
        is_delete = input('注意:是否删除neo4j上的所有实体 (y/n，默认n):')
        if is_delete=='y':
            client.run("match (n) detach delete (n)")

    with open(os.path.join(settings.DATA_DIR, 'medical_new_2.json'),'r',encoding='utf-8') as f:
        all_data = f.read().split('\n')
    
    #所有实体
    all_entity = {
        "疾病": [],
        "药品": [],
        "食物": [],
        "检查项目":[],
        "科目":[],
        "疾病症状":[],
        "治疗方法":[],
        "药品商":[],
    }
    
    # 实体间的关系
    relationship = []
    for i,data in enumerate(all_data):
        if (len(data) < 3):
            continue
        # 修复：原代码使用 eval(data[:-1]) 解析每行 JSON：
        #   1) eval 不安全；
        #   2) 假设每行末尾必是 `,`，遇到最后一行（无尾逗号）会崩；
        #   3) 遇行尾空白也会崩。
        # 改为 rstrip + 去除末尾逗号 + json.loads。
        line = data.rstrip().rstrip(',')
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            logger.warning("跳过无法解析的 JSON 行: %s", line[:80])
            continue

        disease_name = data.get("name","")
        all_entity["疾病"].append({
            "名称":disease_name,
            "疾病简介": data.get("desc", ""),
            "疾病病因": data.get("cause", ""),
            "预防措施": data.get("prevent", ""),
            "治疗周期":data.get("cure_lasttime",""),
            "治愈概率": data.get("cured_prob", ""),
            "疾病易感人群": data.get("easy_get", ""),
        })

        drugs = data.get("common_drug", []) + data.get("recommand_drug", [])
        all_entity["药品"].extend(drugs)  # 添加药品实体
        if drugs:
            relationship.extend([("疾病", disease_name, "疾病使用药品", "药品",durg)for durg in drugs])

        do_eat = data.get("do_eat",[])+data.get("recommand_eat",[])
        no_eat = data.get("not_eat",[])
        all_entity["食物"].extend(do_eat+no_eat)
        if do_eat:
            relationship.extend([("疾病", disease_name,"疾病宜吃食物","食物",f) for f in do_eat])
        if no_eat:
            relationship.extend([("疾病", disease_name, "疾病忌吃食物", "食物", f) for f in no_eat])

        check = data.get("check", [])
        all_entity["检查项目"].extend(check)
        if check:
            relationship.extend([("疾病", disease_name, "疾病所需检查", "检查项目",ch) for ch in check])

        cure_department=data.get("cure_department", [])
        all_entity["科目"].extend(cure_department)
        if cure_department:
            relationship.append(("疾病", disease_name, "疾病所属科目", "科目",cure_department[-1]))

        symptom = data.get("symptom",[])
        # 清洗症状名末尾的省略号（数据集偶尔有 'XXX症状...' 这种值）。
        # 原代码 for i, sy in enumerate(symptom) 但只用 symptom[i]，sy 变量被忽略，逻辑混乱。
        symptom = [s[:-3] if isinstance(s, str) and s.endswith('...') else s for s in symptom]
        all_entity["疾病症状"].extend(symptom)
        if symptom:
            relationship.extend([("疾病", disease_name, "疾病的症状", "疾病症状",sy )for sy in symptom])

        cure_way = data.get("cure_way", [])
        if cure_way:
            # glm 处理数据集偶尔有格式错误：把字符串包成 list，这里展平
            cure_way = [c[0] if isinstance(c, list) else c for c in cure_way]
            cure_way = [s for s in cure_way if isinstance(s, str) and len(s) >= 2]
            all_entity["治疗方法"].extend(cure_way)
            relationship.extend([("疾病", disease_name, "治疗的方法", "治疗方法", cure_w) for cure_w in cure_way])
            

        acompany_with = data.get("acompany", [])
        if acompany_with:
            relationship.extend([("疾病", disease_name, "疾病并发疾病", "疾病", disease) for disease in acompany_with])

        drug_detail = data.get("drug_detail",[])
        for detail in drug_detail:
            lis = detail.split(',')
            if(len(lis)!=2):
                continue
            p,d = lis[0],lis[1]
            all_entity["药品商"].append(d)
            all_entity["药品"].append(p)
            relationship.append(('药品商',d,"生产","药品",p))
    for i in range(len(relationship)):
        if len(relationship[i])!=5:
            print(relationship[i])
    relationship = sorted(set(relationship))
    all_entity = {k:(sorted(set(v)) if k!="疾病" else v)for k,v in all_entity.items()}
    
    # 保存关系 放到data下
    with open(os.path.join(settings.DATA_DIR, 'rel_aug.txt'),'w',encoding='utf-8') as f:
        for rel in relationship:
            f.write(" ".join(rel))
            f.write('\n')

    os.makedirs(os.path.join(settings.DATA_DIR, 'ent_aug'), exist_ok=True)
    for k,v in all_entity.items():
        with open(os.path.join(settings.DATA_DIR, 'ent_aug', f'{k}.txt'),'w',encoding='utf8') as f:
            if(k!='疾病'):
                for i,ent in enumerate(v):
                    f.write(ent+('\n' if i != len(v)-1 else ''))
            else:
                for i,ent in enumerate(v):
                    f.write(ent['名称']+('\n' if i != len(v)-1 else ''))

    logger.info('源数据：%d个疾病，%d个实体，%d个去重关系（实际导入边数取决于端点是否存在）',
                len(all_entity['疾病']), sum(len(v) for v in all_entity.values()), len(relationship))
    if args.prepare_only:
        logger.info('词典与关系文件已生成；未连接Neo4j。')
        raise SystemExit(0)
    for i, label in enumerate(all_entity):
        client.run(f'CREATE CONSTRAINT rag_name_{i} IF NOT EXISTS '
                   f'FOR (n:`{label}`) REQUIRE n.名称 IS UNIQUE')
    #将属性和实体导入到neo4j上,注:只有疾病有属性，特判
    for k in all_entity:
        if k!="疾病":
            import_entity(client,k,all_entity[k])
        else:
            
            import_disease_data(client,k,all_entity[k])
    create_all_relationship(client,relationship)

    

    

    
