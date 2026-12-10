"""不加载真实模型的 Streamlit UI 冒烟测试。"""
from pathlib import Path
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

# Windows 受限环境中，Streamlit 在系统沙箱临时目录的退出清理可能被拒绝。
# 在导入 AppTest 前将测试临时文件限定到可写的 tests 目录。
tempfile.tempdir = str(Path(__file__).resolve().parent)

try:
    from streamlit.testing.v1 import AppTest
    STREAMLIT_TESTING = True
except ImportError:
    STREAMLIT_TESTING = False


def fake_modules():
    torch = types.ModuleType('torch')
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch.device = lambda name: name

    transformers = types.ModuleType('transformers')
    transformers.BertTokenizer = object

    ner_model = types.ModuleType('ner_model')

    class FakeOllamaClient:
        def __init__(self, *args, **kwargs):
            pass

        def list(self):
            return {'models': [{'name': 'qwen2.5:3b'}]}

        def generate(self, *args, **kwargs):
            return {'response': '["查询疾病简介"]'}

        def chat(self, *args, **kwargs):
            return iter([{'message': {'content': '测试回答[S1]'}}])

    ollama = types.ModuleType('ollama')
    ollama.Client = FakeOllamaClient

    py2neo = types.ModuleType('py2neo')
    py2neo.Graph = object
    return {
        'torch': torch,
        'transformers': transformers,
        'ner_model': ner_model,
        'ollama': ollama,
        'py2neo': py2neo,
    }


@unittest.skipUnless(STREAMLIT_TESTING, '当前环境没有 streamlit.testing')
class UIAppSmokeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parents[1]
        self.previous_tempdir = tempfile.tempdir
        tempfile.tempdir = str(self.root / 'tests')
        self.addCleanup(setattr, tempfile, 'tempdir', self.previous_tempdir)
        self.temp = tempfile.TemporaryDirectory(dir=self.root / 'tests')
        self.addCleanup(self.temp.cleanup)
        self.app_file = self.root / 'login.py'

    def clean_app_modules(self):
        for name in ('login', 'webui', 'config', 'logging_setup', 'user_data_storage'):
            sys.modules.pop(name, None)

    def test_login_page_renders_without_heavy_models(self):
        self.clean_app_modules()
        with patch.dict(sys.modules, fake_modules()), \
             patch.dict(os.environ, {'TMP_DIR': self.temp.name,
                                     'OLLAMA_QWEN_MODEL': 'qwen2.5:3b'}, clear=False):
            app = AppTest.from_file(str(self.app_file), default_timeout=20).run()
        self.assertEqual(len(app.exception), 0)
        self.assertIn('账号操作', [item.label for item in app.radio])
        self.assertIn('用户名', [item.label for item in app.text_input])
        self.assertIn('登录', [item.label for item in app.button])

    def test_logged_in_workspace_renders_and_handles_a_quick_question(self):
        self.clean_app_modules()
        with patch.dict(sys.modules, fake_modules()), \
             patch.dict(os.environ, {'TMP_DIR': self.temp.name,
                                     'OLLAMA_QWEN_MODEL': 'qwen2.5:3b'}, clear=False):
            app = AppTest.from_file(str(self.app_file), default_timeout=20)
            app.session_state['logged_in'] = True
            app.session_state['admin'] = False
            app.session_state['usname'] = 'ui_test'
            app.run()
            self.assertEqual(len(app.exception), 0)
            self.assertIn('当前模式', [item.label for item in app.metric])
            self.assertIn('高血压是什么？', [item.label for item in app.button])
            self.assertIn('回答依据', [item.label for item in app.selectbox])
            self.assertIn('选择用于回答的文档', [item.label for item in app.multiselect])
            self.assertEqual(len(app.chat_input), 1)

            next(item for item in app.selectbox if item.label == '回答依据').select('指定文档').run()
            next(item for item in app.button if item.label == '高血压是什么？').click().run()
            self.assertEqual(len(app.exception), 0)
            self.assertTrue(any('无法回答' in item.value for item in app.markdown))
            self.assertTrue(any(item.label == '保存反馈' for item in app.button))
            next(item for item in app.button if item.label == '新建对话窗口').click().run()
            self.assertEqual(len(app.exception), 0)
            self.assertIn('高血压是什么？', [item.label for item in app.button])


if __name__ == '__main__':
    unittest.main()

