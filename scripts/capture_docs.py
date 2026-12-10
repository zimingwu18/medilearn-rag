"""Capture real docs screenshots from an isolated, synthetic local session.
Install requirements-dev.txt and run: python -m playwright install chromium
"""
from pathlib import Path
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
OUTPUT = ROOT / 'docs' / 'images'
sys.path.insert(0, str(ROOT))

def main():
    from playwright.sync_api import sync_playwright
    work = ROOT / '.tmp-check'
    work.mkdir(exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='docs-', dir=work) as folder:
        env = dict(os.environ, TMP_DIR=folder, ANSWER_ENGINE='extractive',
                   NER_MODE='rules', NEO4J_PASSWORD='', OLLAMA_HOST='http://127.0.0.1:11434',
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        password = secrets.token_urlsafe(24)
        setup = "from user_data_storage import initialize_admin; import sys; initialize_admin('docs_demo',sys.stdin.read())"
        subprocess.run([sys.executable, '-c', setup], input=password, text=True,
                       cwd=ROOT, env=env, check=True, capture_output=True)
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            port = probe.getsockname()[1]
        with open(Path(folder)/'server.log', 'w', encoding='utf-8') as log:
            process = subprocess.Popen([sys.executable, '-m', 'streamlit', 'run', 'login.py',
                '--server.address','127.0.0.1','--server.port',str(port),
                '--server.headless','true','--server.fileWatcherType','none'],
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
                    raise RuntimeError('Isolated Streamlit server did not start')
                with sync_playwright() as pw:
                    browser = pw.chromium.launch(headless=True)
                    page = browser.new_page(viewport={'width':1512,'height':1080},device_scale_factor=1)
                    page.on('pageerror', lambda e: errors.append(str(e)))
                    page.goto(f'http://127.0.0.1:{port}',wait_until='domcontentloaded')
                    page.get_by_role('button',name='登录',exact=True).wait_for(timeout=45000)
                    page.wait_for_timeout(1200)
                    page.get_by_text('播放动态背景',exact=True).click()
                    page.wait_for_timeout(350)
                    page.screenshot(path=str(OUTPUT/'login.png'),full_page=True)
                    page.get_by_label('用户名',exact=True).fill('docs_demo')
                    page.get_by_label('密码',exact=True).fill(password)
                    page.get_by_text('登录后直接进入工作台',exact=True).click()
                    page.get_by_role('button',name='登录',exact=True).click()
                    page.get_by_text('开始一次有依据的探索。',exact=True).wait_for(timeout=45000)
                    def navigate(name):
                        page.locator('[data-testid="stSidebar"]').get_by_text(name,exact=True).click()
                        page.wait_for_timeout(900)
                        assert not page.locator('[data-testid="stException"]').count(), name
                    def shot(name):
                        page.wait_for_function('''() => !Array.from(document.querySelectorAll('[data-testid="stStatusWidget"]')).some(el => el.getClientRects().length && /running|stop/i.test(el.innerText))''', timeout=30000)
                        page.get_by_role('button', name='Stop', exact=True).wait_for(state='hidden', timeout=30000)
                        page.wait_for_timeout(400)
                        page.screenshot(path=str(OUTPUT/name),full_page=True)
                    navigate('资料中心')
                    page.get_by_role('button',name='导入课程演示资料',exact=True).click()
                    page.wait_for_timeout(600)
                    shot('documents.png')
                    navigate('问答工作台')
                    page.locator('[data-testid="stSelectbox"]').filter(has=page.get_by_text('回答依据',exact=True)).locator('[data-baseweb="select"]').click()
                    page.get_by_role('option',name='指定文档',exact=True).click()
                    page.wait_for_timeout(700)
                    question=page.get_by_placeholder('输入医学知识问题，或继续追问…')
                    question.fill('高血压学习可以围绕哪些方面展开？')
                    question.press('Enter')
                    page.get_by_text('原文证据模式：直接展示本轮检索来源，未调用生成模型。',exact=False).wait_for(timeout=30000)
                    page.get_by_text('查看回答依据与原文',exact=False).last.click()
                    page.wait_for_timeout(650)
                    page.set_viewport_size({'width':1512,'height':1700})
                    page.locator('section.main').evaluate('el => el.scrollTop = 0')
                    page.wait_for_timeout(500)
                    shot('workspace.png')
                    page.set_viewport_size({'width':1512,'height':1080})
                    navigate('图谱探索')
                    page.locator('.js-plotly-plot').wait_for(timeout=30000)
                    shot('graph.png')
                    navigate('医学证据中心')
                    page.get_by_text('好答案，从好依据开始。',exact=True).wait_for()
                    shot('evidence.png')
                    navigate('系统配置')
                    shot('settings.png')
                    navigate('学习看板')
                    shot('dashboard.png')
                    sidebar=page.locator('[data-testid="stSidebar"]')
                    if sidebar.get_attribute('aria-expanded') == 'true':
                        sidebar.locator('button').first.click()
                    page.set_viewport_size({'width':390,'height':844})
                    page.wait_for_timeout(700)
                    shot('mobile.png')
                    assert not errors, errors
                    assert not page.locator('[data-testid="stException"]').count()
                    browser.close()
                print(json.dumps({'screenshots':8,'browser_errors':errors,
                                  'scope':'synthetic account and authored notes; no model or database service'},ensure_ascii=False))
            finally:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)

if __name__ == '__main__':
    main()
