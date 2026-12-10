"""Replay saved Qwen answers in isolated MediLearn sessions and capture them.

python scripts/capture_profiles.py
Input: docs/examples/user-mode-comparison.json
"""
from pathlib import Path
import hashlib
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / 'docs/examples/user-mode-comparison.json'
OUTPUT = ROOT / 'docs/images'


def seed_record(folder, password):
    code = """
import json,sys
from pathlib import Path
from learning_rag import LearningStore
from user_data_storage import Credentials, write_credentials, storage_file
record=json.loads(Path(sys.argv[1]).read_text('utf-8'))
password=sys.stdin.read()
store=LearningStore(Path(storage_file).parent/'learning.sqlite3')
accounts={}
for result in record['results']:
    owner='demo_'+result['profile_id']
    accounts[owner]=Credentials(owner,password,False)
    message={'id':'answer_'+result['profile_id'],'role':'assistant',
        'content':result['answer'],'learning_style':result['style'],
        'profile_id':result['profile_id'],'answer_policy_label':'平衡回答（推荐）',
        'model':record['model'],'sources':record['sources'],
        'evidence_status':'同题实测记录 · '+record['model']+' · '+result['state'],
        'elapsed_seconds':result['seconds'],'resolved_query':record['question'],
        'config_snapshot':{'engine':'auto','model':record['model']}}
    store.save_chat(owner,'recorded_'+result['profile_id'],[
        {'id':'question_'+result['profile_id'],'role':'user','content':record['question']},message])
    assert store.chats(owner)[0]['messages'][-1]['content']==result['answer']
write_credentials(storage_file,accounts)
"""
    subprocess.run([sys.executable, '-c', code, str(RECORD)], input=password,
                   text=True, cwd=ROOT, env=dict(os.environ, TMP_DIR=folder),
                   check=True, capture_output=True)


def main():
    from playwright.sync_api import sync_playwright
    record = json.loads(RECORD.read_text('utf-8'))
    assert record['same_evidence'] and len(record['results']) == 3
    for result in record['results']:
        assert hashlib.sha256(result['answer'].encode()).hexdigest() == result['answer_sha256']
        assert result['source_ids'] == ['S1']
    work = ROOT / '.tmp-check'
    work.mkdir(exist_ok=True)
    OUTPUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='profile-records-', dir=work) as folder:
        password = secrets.token_urlsafe(24)
        seed_record(folder, password)
        env = dict(os.environ, TMP_DIR=folder, ANSWER_ENGINE='auto', NER_MODE='rules',
                   NEO4J_PASSWORD='', OLLAMA_HOST='http://127.0.0.1:11434',
                   OLLAMA_QWEN_MODEL=record['model'], HF_HUB_OFFLINE='1',
                   TRANSFORMERS_OFFLINE='1')
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            port = probe.getsockname()[1]
        with open(Path(folder) / 'server.log', 'w', encoding='utf-8') as log:
            server = subprocess.Popen([sys.executable, '-m', 'streamlit', 'run', 'login.py',
                '--server.address', '127.0.0.1', '--server.port', str(port),
                '--server.headless', 'true', '--server.fileWatcherType', 'none'],
                cwd=ROOT, env=env, stdout=log, stderr=log,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            errors = []
            try:
                for _ in range(45):
                    try:
                        if urlopen(f'http://127.0.0.1:{port}/_stcore/health', timeout=1).status == 200:
                            break
                    except OSError:
                        time.sleep(1)
                else:
                    raise RuntimeError('Local record replay server did not start')
                with sync_playwright() as pw:
                    browser = pw.chromium.launch(headless=True)
                    for result in record['results']:
                        context = browser.new_context(viewport={'width': 1512, 'height': 2300}, device_scale_factor=1)
                        page = context.new_page()
                        page.on('pageerror', lambda e: errors.append(str(e)))
                        page.goto(f'http://127.0.0.1:{port}', wait_until='domcontentloaded')
                        page.get_by_role('button', name='登录', exact=True).wait_for(timeout=45000)
                        page.get_by_label('用户名', exact=True).fill('demo_' + result['profile_id'])
                        page.get_by_label('密码', exact=True).fill(password)
                        page.get_by_text('登录后直接进入工作台', exact=True).click()
                        page.get_by_role('button', name='登录', exact=True).click()
                        page.locator('[data-testid="stChatMessage"]').last.wait_for(timeout=45000)
                        selector = page.locator('[data-testid="stSelectbox"]').filter(has=page.get_by_text('辅助学习方式', exact=True))
                        selector.locator('[data-baseweb="select"]').click()
                        page.get_by_role('option', name=result['style'], exact=True).click()
                        title = {'public': '先说结论', 'student': '核心知识', 'research': '证据结论'}[result['profile_id']]
                        page.get_by_role('heading', name=title, exact=True).wait_for()
                        page.wait_for_function('''() => !Array.from(document.querySelectorAll('[data-testid="stStatusWidget"]')).some(el => el.getClientRects().length && /running|stop/i.test(el.innerText))''', timeout=30000)
                        page.get_by_role('button', name='Stop', exact=True).wait_for(state='hidden', timeout=30000)
                        user = page.locator('[data-testid="stChatMessage"]').first
                        position = user.bounding_box()
                        page.locator('section.main').evaluate('(el, y) => el.scrollTop += y - 35', position['y'])
                        page.wait_for_timeout(500)
                        user_box = user.bounding_box()
                        assistant = page.locator('[data-testid="stChatMessage"]').last
                        boundary_box = assistant.get_by_text('本轮边界', exact=True).bounding_box()
                        answer_box = assistant.bounding_box()
                        assert record['question'] in user.inner_text()
                        assert result['style'] in assistant.inner_text()
                        assert page.locator('[data-testid="stException"]').count() == 0
                        top = max(0, user_box['y'] - 10)
                        bottom = boundary_box['y'] - 12 if boundary_box else min(answer_box['y'] + answer_box['height'], 2250)
                        left = max(0, user_box['x'] - 12)
                        width = min(1512 - left, max(user_box['width'], answer_box['width']) + 24)
                        assert 200 < bottom - top < 2300
                        page.screenshot(path=str(OUTPUT / ('user-mode-' + result['profile_id'] + '.png')),
                                        clip={'x': left, 'y': top, 'width': width, 'height': bottom - top})
                        print('CAPTURED', result['profile_id'], result['answer_sha256'], flush=True)
                        context.close()
                    browser.close()
                assert not errors, errors
                print(json.dumps({'question': record['question'], 'model': record['model'],
                                  'profiles': 3, 'same_evidence': True, 'page_errors': errors}, ensure_ascii=False))
            finally:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait(timeout=5)


if __name__ == '__main__':
    main()
