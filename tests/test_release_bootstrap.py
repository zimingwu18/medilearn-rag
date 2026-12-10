"""Verify first-account security in an isolated subprocess."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
ROOT = Path(__file__).resolve().parents[1]

def test_no_default_admin_and_explicit_bootstrap_refuses_overwrite():
    with tempfile.TemporaryDirectory() as folder:
        code = """
from pathlib import Path
from user_data_storage import credentials, storage_file, initialize_admin, read_credentials
assert not credentials
assert not Path(storage_file).exists()
try:
    initialize_admin('admin', 'short')
    raise AssertionError('Weak password accepted')
except ValueError:
    pass
initialize_admin('release_admin', 'synthetic-test-passphrase')
a = read_credentials(storage_file)['release_admin']
assert a.is_admin and a.verify_password('synthetic-test-passphrase')
assert 'synthetic-test-passphrase' not in Path(storage_file).read_text()
try:
    initialize_admin('another_admin', 'another-synthetic-passphrase')
    raise AssertionError('Existing account overwritten')
except FileExistsError:
    pass
assert len(read_credentials(storage_file)) == 1
"""
        result = subprocess.run([sys.executable, '-c', code], cwd=ROOT,
            env=dict(os.environ, TMP_DIR=folder), capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
