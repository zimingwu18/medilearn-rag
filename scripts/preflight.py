"""Read-only checks for the lightweight release. Does not contact model services."""
from pathlib import Path
import importlib
import json
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def main():
    failures = []
    def check(name, action):
        try:
            action()
            print('[OK]', name)
        except Exception as error:
            failures.append(name)
            print('[FAIL]', name, type(error).__name__)
    print('Python', sys.version.split()[0], '| baseline: Python 3.11')
    for name in ['streamlit','numpy','pandas','pyarrow','plotly','pypdf','ollama','py2neo']:
        check(name, lambda n=name: importlib.import_module(n))
    def data_check():
        from local_kg import load_medical_json
        assert len(load_medical_json(str(ROOT/'data/medical_new_2.json'))['diseases']) >= 1
    check('Local graph JSONL', data_check)
    check('UI assets', lambda: (ROOT/'assets/login_background.html').read_text('utf-8'))
    check('Lightweight UI import (no torch required)', lambda: importlib.import_module('webui'))
    print('Administrator:', 'configured' if (ROOT/'tmp_data/user_credentials.json').exists() else 'run python scripts/setup_admin.py before registration')
    return bool(failures)

if __name__ == '__main__':
    raise SystemExit(main())
