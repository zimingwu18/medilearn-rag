"""Create the first administrator interactively, without a default password."""
from pathlib import Path
import getpass
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from user_data_storage import initialize_admin, storage_file

def main():
    if Path(storage_file).exists():
        print('Accounts already exist. No changes made. / 账号已存在，未修改。')
        return 1
    username = input('Administrator username / 管理员用户名 [admin]: ').strip() or 'admin'
    password = getpass.getpass('Password (12+ characters) / 密码（至少12位）: ')
    if password != getpass.getpass('Confirm password / 确认密码: '):
        print('Passwords do not match / 两次密码不一致。')
        return 1
    try:
        initialize_admin(username, password)
    except (ValueError, FileExistsError) as error:
        print(str(error))
        return 1
    print('Administrator created. Run: python run.py / 管理员已创建。')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
