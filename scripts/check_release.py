"""Check publishable files without printing secret values. Limited pattern checks."""
from pathlib import Path
import re
import subprocess
ROOT = Path(__file__).resolve().parents[1]
SKIP = {'.git', '__pycache__', '.pytest_cache', '.tmp-check', '.venv', '.venv-check'}

def publishable_files():
    if (ROOT / '.git').exists():
        result = subprocess.run(['git','ls-files','-z','--cached','--others','--exclude-standard'],
                                cwd=ROOT, capture_output=True, check=True)
        return sorted({ROOT / n.decode('utf-8') for n in result.stdout.split(b'\0')
                       if n and (ROOT / n.decode('utf-8')).is_file()})
    return [p for p in ROOT.rglob('*') if p.is_file() and not any(
        part in SKIP or part.startswith('tmp') and p.relative_to(ROOT).parts[0] == 'tests'
        for part in p.relative_to(ROOT).parts) and not (
        p.relative_to(ROOT).parts[0] == 'tmp_data' and p.name != '.gitkeep')]

def main():
    issues = []
    files = publishable_files()
    patterns = [r'gh[pousr]_[A-Za-z0-9]{20,}', r'github_pat_[A-Za-z0-9_]{20,}',
        r'sk-[A-Za-z0-9_-]{20,}', r'AKIA[A-Z0-9]{16}',
        r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----',
        r"(?i)api_key\s*=\s*[\"'][A-Za-z0-9._-]{20,}[\"']"]
    for p in files:
        rel = p.relative_to(ROOT).as_posix()
        if p.stat().st_size > 10_000_000:
            issues.append((rel, 'oversized release asset'))
        if p.name in {'user_credentials.json','app_settings.json'} or p.suffix in {'.sqlite3','.db','.zip','.pem','.key'}:
            issues.append((rel, 'private or archive file'))
        if p.suffix in {'.py','.md','.txt','.json','.yml','.toml','.ps1','.sh'}:
            text = p.read_text('utf-8', errors='replace')
            for pattern in patterns:
                for m in re.finditer(pattern, text):
                    issues.append((rel, 'possible secret at line '+str(text.count('\n',0,m.start())+1)))
            if p.suffix == '.md':
                links = re.findall(r'!?\[[^\]]*\]\(([^)]+)\)', text)
                links += re.findall(r'<img\s+[^>]*src="([^"]+)"', text)
                for target in links:
                    if target.startswith(('http://','https://','#','mailto:')):
                        continue
                    target = target.split('#')[0]
                    if target and not (p.parent/target).exists():
                        issues.append((rel, 'missing local link: '+target))
    for item in issues:
        print('[FAIL]', *item)
    print(f'Reviewed {len(files)} publishable files; {len(issues)} issue(s).')
    print('Pattern checks cannot establish that all personal data or licensing issues are absent.')
    return bool(issues)

if __name__ == '__main__':
    raise SystemExit(main())
