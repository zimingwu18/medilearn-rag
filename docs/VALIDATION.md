# 验证记录 / Validation

日期 / Date: 2026-12-11

## 环境 / Environments

| 环境 / Environment | 配置 / Configuration |
| --- | --- |
| 本地 / Local | Windows x64 · Python 3.11.7 · 独立虚拟环境 / isolated virtual environment |
| CI | GitHub Actions · Ubuntu · Python 3.11 |
| 演示 / Demo | 词典识别 + 原文证据 + 本地 JSON / dictionary matching + retrieved excerpts + local JSON |

## 结果 / Results

| 检查 / Check | 结果 / Result |
| --- | --- |
| 依赖安装 / Dependency installation | Passed |
| `python -m pip check` | Passed |
| `python scripts/preflight.py` | Passed |
| `python -m pytest -q` | **105 passed, 9 skipped** |
| 可选运行时测试 / Optional runtime tests | 安装 PyTorch 与 NER 资源后执行 / enabled with PyTorch and NER assets |
| `build_up_graph.py --prepare-only` | Passed on an isolated dataset copy |
| 浏览器流程 / Browser walkthrough | 登录 → 导入资料 → 问答与引用 → 图谱 → 证据 → 配置 → 看板 → 窄屏 / login → import → Q&A and citations → graph → evidence → settings → dashboard → mobile |
| 页面异常 / Browser errors | **0** |
| 基础页面截图 / Workspace screenshots | **8** |
| 用户模式对比 / User-mode comparison | 同题同证据的三组 Qwen2.5:3b 实测记录回放 / three recorded answers replayed with the same question and evidence |
| 模式截图与结构图 / Mode images | **3** screenshots + **1** presentation overview |
| `python scripts/check_release.py` | Passed |

当前 CI 状态见 [GitHub Actions](https://github.com/zimingwu18/medilearn-rag/actions/workflows/checks.yml)。

Current CI status is available in [GitHub Actions](https://github.com/zimingwu18/medilearn-rag/actions/workflows/checks.yml).

## 复现 / Reproduce

使用虚拟环境解释器执行： / Run with the virtual environment interpreter:

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
python scripts/preflight.py
python -m pytest -q
python -m playwright install chromium
python scripts/capture_docs.py
python scripts/capture_profiles.py
python scripts/check_release.py
```

截图脚本使用独立临时账号与演示资料，输出到 `docs/images/`。完成后自动停止服务并清理临时目录。

The screenshot script uses an isolated temporary account and demo notes, writes images to `docs/images/`, then stops its server and cleans up temporary storage.
