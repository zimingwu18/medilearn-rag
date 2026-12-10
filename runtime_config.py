"""Validated local settings; immutable per request, with atomic persistence.

Only an administrator UI may call save_config. Saved settings override startup
environment values. Secrets never enter downloadable configuration templates.
"""
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

FIELDS = ('OLLAMA_HOST', 'OLLAMA_QWEN_MODEL', 'OLLAMA_NUM_CTX',
          'OLLAMA_TEMPERATURE', 'NEO4J_URL', 'NEO4J_USER', 'NEO4J_PASSWORD',
          'NEO4J_DBNAME', 'DOC_MIN_SCORE', 'DOC_ANSWER_SCORE', 'DOC_TOP_K',
          'DOC_MAX_PER_SOURCE', 'ANSWER_ENGINE', 'NER_MODE', 'DEFAULT_MODE')
MODES = ('知识图谱（原功能）', '指定文档', '图谱 + 文档')


def validate_config(values):
    if set(values) - set(FIELDS):
        raise ValueError('配置包含不支持的字段。')
    result = dict(values)
    for field in ('OLLAMA_HOST', 'NEO4J_URL'):
        if field not in result:
            continue
        value = result[field]
        if not isinstance(value, str):
            raise ValueError(f'{field} 必须为地址字符串。')
        parsed = urlsplit(value.strip())
        schemes = ('http', 'https') if field == 'OLLAMA_HOST' else ('http', 'https', 'bolt', 'bolt+s', 'neo4j', 'neo4j+s')
        try:
            valid_port = parsed.port is None or 0 < parsed.port < 65536
        except ValueError:
            valid_port = False
        if (parsed.scheme not in schemes or not parsed.hostname or not valid_port
                or parsed.username or parsed.password or parsed.query or parsed.fragment
                or parsed.path not in ('', '/')):
            raise ValueError(f'{field} 请填写服务根地址，不含用户名、密码或路径。')
        result[field] = value.strip().rstrip('/')
    limits = {'DOC_MIN_SCORE': (0., 1.), 'DOC_ANSWER_SCORE': (0., 1.),
              'OLLAMA_TEMPERATURE': (0., 2.), 'DOC_TOP_K': (1, 20),
              'DOC_MAX_PER_SOURCE': (1, 20), 'OLLAMA_NUM_CTX': (512, 32768)}
    integers = {'DOC_TOP_K', 'DOC_MAX_PER_SOURCE', 'OLLAMA_NUM_CTX'}
    for field, (low, high) in limits.items():
        if field not in result:
            continue
        value = result[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
            raise ValueError(f'{field} 应在 {low} 到 {high} 之间。')
        if field in integers and int(value) != value:
            raise ValueError(f'{field} 必须为整数。')
        result[field] = int(value) if field in integers else float(value)
    for field in ('OLLAMA_QWEN_MODEL', 'NEO4J_USER', 'NEO4J_DBNAME', 'NEO4J_PASSWORD'):
        if field in result:
            if not isinstance(result[field], str) or len(result[field]) > 512:
                raise ValueError(f'{field} 格式不正确。')
            if field != 'NEO4J_PASSWORD' and not result[field].strip():
                raise ValueError(f'{field} 不能为空。')
            if field != 'NEO4J_PASSWORD':
                result[field] = result[field].strip()
    for field, allowed in {'ANSWER_ENGINE': ('auto', 'extractive'),
                           'NER_MODE': ('auto', 'rules'), 'DEFAULT_MODE': MODES}.items():
        if field in result and result[field] not in allowed:
            raise ValueError(f'{field} 选项不支持。')
    if all(f in result for f in ('DOC_MIN_SCORE', 'DOC_ANSWER_SCORE')):
        if result['DOC_ANSWER_SCORE'] < result['DOC_MIN_SCORE']:
            raise ValueError('回答阈值不能低于召回阈值。')
    return result


def config_path(base):
    return Path(base.TMP_DIR) / 'app_settings.json'


def load_config(base):
    path = config_path(base)
    if not path.exists():
        return base, ''
    try:
        values = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(values, dict):
            raise ValueError('配置必须为对象。')
        merged = {f: getattr(base, f) for f in FIELDS}
        merged.update(values)
        return replace(base, **validate_config(merged)), ''
    except (OSError, ValueError, TypeError):
        return base, '本地配置文件无效，当前使用启动配置；请在配置中心重新保存。'


def save_config(base, values):
    merged = {f: getattr(base, f) for f in FIELDS}
    merged.update(values)
    validated = validate_config(merged)
    path = config_path(base)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False) as out:
            temporary = Path(out.name)
            json.dump(validated, out, ensure_ascii=False, indent=2)
        os.replace(temporary, path)
    finally:
        if temporary and temporary.exists():
            temporary.unlink()
    return replace(base, **validated)


def public_config(config):
    return {f: v for f, v in asdict(config).items()
            if f in FIELDS and f != 'NEO4J_PASSWORD'}
