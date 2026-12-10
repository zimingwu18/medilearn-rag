"""Streamlit 登录 / 注册入口。

启动方式::

    streamlit run login.py

登录成功后会调用 :func:`webui.main` 进入主界面。
"""

from __future__ import annotations

import streamlit as st
import re

st.set_page_config(
    page_title='医学知识问答与辅助学习系统',
    page_icon='🩺',
    layout='wide',
    initial_sidebar_state='expanded',
)

from user_data_storage import (
    Credentials,
    credentials,
    storage_file,
    write_credentials,
    read_credentials,
)
from ui_helpers import APP_CSS
from webui import main
from auth_visual import render_auth_background, render_login_transition

st.markdown(APP_CSS, unsafe_allow_html=True)

# 初始化会话状态
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
if 'admin' not in st.session_state:
    st.session_state.admin = False
if 'usname' not in st.session_state:
    st.session_state.usname = ""


def login_page() -> None:
    """渲染登录表单并校验。"""
    intro, center = st.columns([1.35, 1], gap='large')
    with intro:
        st.markdown('''<div class="auth-intro"><div class="eyebrow">A SPACE FOR MEDICAL DISCOVERY</div>
        <h1>让知识，<br><span>连接更深的理解。</span></h1>
        <p>在资料与图谱之间，找到可核对的线索。<br>从一个好问题，开始一次有依据的探索。</p>
        <div class="rule"></div><div class="auth-points"><span>医学知识</span><span>证据阅读</span><span>辅助学习</span></div></div>''', unsafe_allow_html=True)
    with center:
        st.markdown('<div class="auth-panel-space"></div>', unsafe_allow_html=True)
        with st.container():
            with st.form("login_form"):
                st.markdown('<div class="auth-panel-kicker">YOUR PERSONAL WORKSPACE</div>', unsafe_allow_html=True)
                st.subheader('欢迎回来')
                st.caption('登录后继续查看个人文档、历史对话与反馈记录。')
                username = st.text_input("用户名", value="", placeholder='请输入用户名')
                password = st.text_input("密码", value="", type="password", placeholder='请输入密码')
                skip_entry = st.checkbox('登录后直接进入工作台', value=False,
                    help='勾选可跳过短暂的入场画面；顶部可关闭动态背景。')
                submit = st.form_submit_button("登录", type='primary', use_container_width=True)

                if submit:
                    username = username.strip()
                    user_cred = read_credentials(storage_file).get(username)
                    if user_cred and user_cred.verify_password(password):
                        st.success("登录成功！")
                        st.session_state.logged_in = True
                        st.session_state.admin = user_cred.is_admin
                        st.session_state.usname = username
                        st.session_state.login_transition_pending = not skip_entry
                        st.rerun()
                    else:
                        st.error("用户名或密码错误，请重新输入。")
        st.markdown('<div class="auth-note">本系统用于医学知识学习，不提供诊断或处方。</div>',
                    unsafe_allow_html=True)


def register_page() -> None:
    """渲染注册表单并写入凭证文件。"""
    if not read_credentials(storage_file):
        st.info('请先在本机终端运行 python scripts/setup_admin.py 初始化管理员，再注册普通账号。')
        return
    st.markdown('''
        <div class="rag-hero">
          <div class="rag-eyebrow">Personal learning workspace</div>
          <h1>创建本地学习账号</h1>
          <p>文档、对话与反馈按用户名隔离保存在当前电脑。</p>
        </div>
    ''', unsafe_allow_html=True)
    _, center, _ = st.columns([1, 1.15, 1])
    with center:
        with st.container(border=True):
            st.subheader('注册')
            st.caption('仅用于本地课程演示，请勿使用其他网站的真实密码。')
            with st.form("register_form"):
                new_username = st.text_input("设置用户名", value="", placeholder='建议使用英文或数字')
                new_password = st.text_input("设置密码", value="", type="password", placeholder='请输入密码')
                is_admin = False
                register_submit = st.form_submit_button("创建账号", use_container_width=True)

                if register_submit:
                    new_username = new_username.strip()
                    if not new_username or not new_password:
                        st.error('用户名和密码不能为空。')
                    elif not re.fullmatch(r'[\w\-]{3,32}', new_username):
                        st.error('用户名需为 3–32 位中文、字母、数字、下划线或连字符。')
                    elif len(new_password) < 8:
                        st.error('密码至少 8 位。')
                    elif new_username in read_credentials(storage_file):
                        st.error("用户名已存在，请使用其他用户名。")
                    else:
                        current_credentials = read_credentials(storage_file)
                        new_user = Credentials(new_username, new_password, is_admin)
                        current_credentials[new_username] = new_user
                        write_credentials(storage_file, current_credentials)
                        st.success(f"用户 {new_username} 注册成功！请登录。")


if __name__ == "__main__":
    if not st.session_state.logged_in:
        # Keep native authentication widgets above a separate, viewport-sized canvas.
        play_background = st.session_state.get('auth_motion', True)
        render_auth_background(reduce=not play_background)
        brand, motion = st.columns([4, 1])
        brand.markdown('<div class="auth-brand"><b>+</b> 医知 · MediLearn <span>KNOWLEDGE, CONSIDERED.</span></div>', unsafe_allow_html=True)
        motion.checkbox('播放动态背景', value=True, key='auth_motion')
        app_mode = st.radio("账号操作", ["登录", "注册"], horizontal=True, label_visibility='collapsed')
        if app_mode == "登录":
            login_page()
        elif app_mode == "注册":
            register_page()
        st.markdown('<div class="auth-foot">MEDILEARN / 医学知识与辅助学习空间 · 本地课程系统</div>', unsafe_allow_html=True)
    else:
        if st.session_state.pop('login_transition_pending', False):
            render_login_transition()
            st.rerun()
        main(st.session_state.admin, st.session_state.usname)
