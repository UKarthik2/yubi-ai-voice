"""Cross-platform CLI runner for voiceaudit (shared single entrypoint for Makefile and Windows)."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent


def _python_exe() -> str:
    venv_win = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
    venv_posix = REPO_ROOT / ".venv" / "bin" / "python"
    if venv_win.exists():
        return str(venv_win)
    if venv_posix.exists():
        return str(venv_posix)
    return sys.executable


def _run(cmd: list[str]) -> int:
    env = os.environ.copy()
    src_dir = str(REPO_ROOT / "src")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing}" if existing else src_dir
    env.setdefault("PYTHONHASHSEED", "0")
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=False)
    return int(proc.returncode)


def cmd_test(extra: list[str]) -> int:
    return _run([_python_exe(), "-m", "pytest", *extra])


def cmd_lint(_extra: list[str]) -> int:
    py = _python_exe()
    rc = _run([py, "-m", "ruff", "check", "src", "tests", "run.py"])
    if rc != 0:
        return rc
    return _run([py, "-m", "mypy", "src"])


def cmd_verify_log(extra: list[str]) -> int:
    target = extra[0] if extra else str(REPO_ROOT / "results" / "audit_log.jsonl")
    return _run([_python_exe(), "-m", "voiceaudit.cli", "verify-log", target])


def cmd_run(extra: list[str]) -> int:
    return _run([_python_exe(), "-m", "voiceaudit.cli", "run", *extra])


def cmd_bench(extra: list[str]) -> int:
    return _run([_python_exe(), "-m", "voiceaudit.cli", "bench", *extra])


def cmd_clean(_extra: list[str]) -> int:
    for rel in (".pytest_cache", ".mypy_cache", ".ruff_cache", "build", "dist"):
        target = REPO_ROOT / rel
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
    for pycache in REPO_ROOT.rglob("__pycache__"):
        if ".venv" not in pycache.parts:
            shutil.rmtree(pycache, ignore_errors=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="voiceaudit task runner")
    parser.add_argument(
        "target",
        choices=["run", "test", "bench", "lint", "verify-log", "clean"],
        help="Target task to execute",
    )
    parser.add_argument("args", nargs=argparse.REMAINDER)
    ns = parser.parse_args(argv)

    dispatch = {
        "run": cmd_run,
        "test": cmd_test,
        "bench": cmd_bench,
        "lint": cmd_lint,
        "verify-log": cmd_verify_log,
        "clean": cmd_clean,
    }
    return dispatch[ns.target](ns.args)


if __name__ == "__main__":
    raise SystemExit(main())
