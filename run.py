"""Loopback-only launcher. Default: extractive answers and dictionary matching."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', action='store_true', help='Enable configured Ollama generation')
    parser.add_argument('--port', type=int, default=8501)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error('Port must be between 1024 and 65535')
    root = Path(__file__).resolve().parent
    env = dict(os.environ)
    env['ANSWER_ENGINE'] = 'auto' if args.model else 'extractive'
    env.setdefault('NER_MODE', 'rules')
    env.setdefault('HF_HUB_OFFLINE', '1')
    env.setdefault('TRANSFORMERS_OFFLINE', '1')
    if not args.model:
        env['NEO4J_PASSWORD'] = ''
    print(f'MediLearn: http://127.0.0.1:{args.port}', flush=True)
    print('Saved Settings override launch defaults. / 已保存的系统配置优先于启动默认值。', flush=True)
    return subprocess.call([sys.executable, '-m', 'streamlit', 'run', 'login.py',
        '--server.address', '127.0.0.1', '--server.port', str(args.port),
        '--server.fileWatcherType', 'none'], cwd=root, env=env)

if __name__ == '__main__':
    raise SystemExit(main())
