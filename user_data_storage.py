"""Local accounts with salted PBKDF2 hashes and legacy password migration."""

from __future__ import annotations

import json
import os
import hashlib
import hmac
import secrets
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Dict
from config import settings


class Credentials:
    """单个用户的凭证记录。"""

    def __init__(self, username: str, password: str, is_admin: bool = False) -> None:
        self.username = username
        if password.startswith('pbkdf2_sha256$'):
            self.password = password
        else:
            salt = secrets.token_hex(16)
            digest = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt.encode(), 260000).hex()
            self.password = f'pbkdf2_sha256$260000${salt}${digest}'
        self.is_admin = is_admin

    def verify_password(self, password: str) -> bool:
        try:
            _, iterations, salt, expected = self.password.split('$')
            actual = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt.encode(), int(iterations)).hex()
            return hmac.compare_digest(expected, actual)
        except (ValueError, TypeError):
            return False

    def to_dict(self) -> Dict[str, object]:
        return {
            'username': self.username,
            'password': self.password,
            'is_admin': self.is_admin,
        }


def create_folder_if_not_exist(folder: str) -> None:
    """目录不存在则创建。"""
    if not os.path.exists(folder):
        os.makedirs(folder)


def read_credentials(file_path: str) -> Dict[str, Credentials]:
    """读取并反序列化全部用户凭证；文件不存在或损坏时返回空字典。"""
    try:
        with open(file_path, "r", encoding='utf-8') as file:
            data = json.load(file)
        records = {k: Credentials(**v) for k, v in data.items()}
        if any(not v['password'].startswith('pbkdf2_sha256$') for v in data.values()):
            write_credentials(file_path, records)
        return records
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def write_credentials(file_path: str, credentials_dict: Dict[str, Credentials]) -> None:
    """把用户凭证字典写回 JSON 文件。"""
    data = {k: v.to_dict() for k, v in credentials_dict.items()}
    folder = Path(file_path).parent
    folder.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile('w', encoding='utf-8', dir=folder, delete=False) as file:
            temporary = Path(file.name)
            json.dump(data, file, indent=4, ensure_ascii=False)
        os.replace(temporary, file_path)
    finally:
        if temporary and temporary.exists():
            temporary.unlink()


# 文件存储位置
storage_folder = settings.TMP_DIR
storage_file = os.path.join(storage_folder, "user_credentials.json")

# 确保文件夹存在
create_folder_if_not_exist(storage_folder)

# 读取现有的用户数据
credentials: Dict[str, Credentials] = read_credentials(storage_file)

def initialize_admin(username: str, password: str) -> None:
    """Explicit local bootstrap; never replace an existing credential file."""
    import re
    if not re.fullmatch(r'[\w\-]{3,32}', username):
        raise ValueError('Username must contain 3-32 letters, digits, underscores or hyphens.')
    if len(password) < 12:
        raise ValueError('Administrator password must contain at least 12 characters.')
    account = Credentials(username, password, True)
    # Exclusive create prevents overwriting accounts, including simultaneous setup.
    with open(storage_file, 'x', encoding='utf-8') as file:
        json.dump({username: account.to_dict()}, file, ensure_ascii=False, indent=2)
    credentials.clear()
    credentials[username] = account
