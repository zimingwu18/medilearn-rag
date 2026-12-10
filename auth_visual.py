"""Self-contained login animation; no remote assets, tracking or credentials."""
from pathlib import Path
import json
import time
import streamlit as st
import streamlit.components.v1 as components


def is_app_test():
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        context = get_script_run_ctx(suppress_warning=True)
        return bool(context and context.session_id == 'test session id')
    except (ImportError, AttributeError, TypeError):
        return False


def cinematic_html(phase='ambient', reduce=False):
    asset = 'login_background.html' if phase == 'background' else 'login_cinematic.html'
    html = (Path(__file__).parent / 'assets' / asset).read_text(encoding='utf-8')
    return html.replace('__OPTIONS__', json.dumps({'phase': phase, 'reduce': bool(reduce)}))


def render_login_visual(phase='ambient', reduce=False):
    if is_app_test():
        st.caption('MEDILEARN · 动态知识空间')
        return
    components.html(cinematic_html(phase, reduce), height=560 if phase == 'ambient' else 620, scrolling=False)


def render_auth_background(reduce=False):
    css = (Path(__file__).parent / 'assets' / 'auth_fullscreen.css').read_text(encoding='utf-8')
    st.markdown('<style>' + css + '</style>', unsafe_allow_html=True)
    render_login_visual('background', reduce)


def render_login_transition():
    css = (Path(__file__).parent / 'assets' / 'login_transition.css').read_text(encoding='utf-8')
    st.markdown('<style>' + css + '</style>', unsafe_allow_html=True)
    motion = '' if st.session_state.get('auth_motion', True) else ' motion-off'
    st.markdown(f'''<div class="auth-arrival{motion}" aria-label="正在进入学习工作台">
        <div class="arrival-brand"><span class="arrival-mark" aria-hidden="true">+</span>MEDILEARN</div>
        <div class="entry-label">正在进入医学知识空间</div>
        <h1 class="arrival-title"><span class="arrival-word">医学知识，<span class="arrival-sheen" aria-hidden="true">医学知识，</span></span><span class="arrival-word">即刻展开。<span class="arrival-sheen" aria-hidden="true">即刻展开。</span></span></h1>
        <p class="arrival-subtitle">YOUR WORKSPACE IS READY</p><div class="arrival-beam" aria-hidden="true"></div>
        </div>''', unsafe_allow_html=True)
    if not is_app_test():
        time.sleep(2.6)
