# -*- coding: utf-8 -*-
"""
监控由 IntelliJ IDEA 启动的 Python 脚本，并在这些脚本结束后发送 Telegram 通知。

典型用法：
1. 先启动训练脚本；
2. 再运行：python 飞机测试.py

也可以指定关键词，只监控命令行同时包含这些关键词的脚本：
python 飞机测试.py 2DCNN

如果脚本不是由 IntelliJ 直接启动，可显式放宽父进程限制：
python 飞机测试.py 2DCNN --any-parent
"""

import argparse
import json
import os
import re
import socket
import subprocess
import time
from datetime import datetime
from pathlib import Path

import requests


BOT_TOKEN = os.environ.get(
    "TELEGRAM_BOT_TOKEN",
    "8102152401:AAHK1aQHxbOZfgD-SzkVUm3ykxqr4xMYdHA",
)
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "8333381780")

DEFAULT_IDE_PROCESS_NAMES = tuple(
    name.strip().lower()
    for name in os.environ.get("TRAIN_MONITOR_IDE_PROCESS_NAMES", "idea64.exe,idea.exe").split(",")
    if name.strip()
)
DEFAULT_TARGET_KEYWORDS: tuple[str, ...] = ()
DEFAULT_POLL_SECONDS = int(os.environ.get("TRAIN_MONITOR_POLL_SECONDS", "30"))
DEFAULT_WAIT_FOR_START_SECONDS = int(os.environ.get("TRAIN_MONITOR_WAIT_FOR_START_SECONDS", "600"))
PYTHON_SCRIPT_PATTERN = re.compile(r'"([^"]+\.py)"|(\S+\.py)', re.IGNORECASE)
PYTHON_PROCESS_NAMES = {"python.exe", "pythonw.exe", "py.exe"}
IGNORED_SCRIPT_NAMES = {
    Path(__file__).name.lower(),
    "pydevd.py",
    "pydevconsole.py",
    "pydev_run_in_console.py",
    "_jb_pytest_runner.py",
    "_jb_unittest_runner.py",
}


def send_telegram_message(message: str):
    if not BOT_TOKEN or not CHAT_ID:
        raise RuntimeError("缺少 Telegram 配置：请设置 TELEGRAM_BOT_TOKEN 和 TELEGRAM_CHAT_ID。")

    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": CHAT_ID,
        "text": message,
    }

    response = requests.post(url, json=payload, timeout=20)
    response.raise_for_status()
    print("Telegram 通知已发送。")
    return response.json()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="监控由 IntelliJ IDEA 启动的 Python 脚本，脚本结束后发送 Telegram 通知并退出。",
    )
    parser.add_argument(
        "keywords",
        nargs="*",
        help="可选过滤关键词。多个关键词会全部要求命中；不传则监控全部 IntelliJ Python 脚本。",
    )
    parser.add_argument(
        "--poll",
        type=int,
        default=DEFAULT_POLL_SECONDS,
        help=f"轮询间隔秒数，默认 {DEFAULT_POLL_SECONDS}。",
    )
    parser.add_argument(
        "--wait-start",
        type=int,
        default=DEFAULT_WAIT_FOR_START_SECONDS,
        help=f"等待目标脚本出现的最长秒数，默认 {DEFAULT_WAIT_FOR_START_SECONDS}；设为 0 表示不等待。",
    )
    parser.add_argument(
        "--ide-name",
        action="append",
        default=[],
        help="额外允许的 IDE 进程名，例如 pycharm64.exe。可重复传入。",
    )
    parser.add_argument(
        "--any-parent",
        action="store_true",
        help="不检查 IntelliJ/IDE 父进程链，只按 Python 脚本和关键词匹配。仍会排除监控脚本自己。",
    )
    return parser.parse_args()


def query_windows_processes() -> list[dict]:
    powershell = r"""
$OutputEncoding = [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$items = @(Get-CimInstance Win32_Process |
    Select-Object ProcessId, ParentProcessId, Name, CommandLine)
if ($items.Count -eq 0) {
    "[]"
} elseif ($items.Count -eq 1) {
    "[" + ($items[0] | ConvertTo-Json -Compress -Depth 3) + "]"
} else {
    $items | ConvertTo-Json -Compress -Depth 3
}
"""
    completed = subprocess.run(
        ["powershell", "-NoProfile", "-Command", powershell],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    output = completed.stdout.strip()
    if not output:
        return []
    data = json.loads(output)
    return data if isinstance(data, list) else [data]


def get_pid(process: dict) -> int | None:
    try:
        return int(process.get("ProcessId", -1))
    except (TypeError, ValueError):
        return None


def get_parent_pid(process: dict) -> int | None:
    try:
        return int(process.get("ParentProcessId", -1))
    except (TypeError, ValueError):
        return None


def extract_script_paths(command_line: str) -> list[Path]:
    paths = []
    for quoted_path, bare_path in PYTHON_SCRIPT_PATTERN.findall(command_line):
        paths.append(Path(quoted_path or bare_path))
    return paths


def is_monitor_script_process(process: dict, monitor_pid: int, monitor_script_name: str) -> bool:
    pid = get_pid(process)
    if pid == monitor_pid:
        return True

    command_line = str(process.get("CommandLine") or "")
    script_names = {path.name.lower() for path in extract_script_paths(command_line)}
    return monitor_script_name.lower() in script_names


def is_python_script_process(process: dict) -> bool:
    name = str(process.get("Name") or "").lower()
    command_line = str(process.get("CommandLine") or "")
    script_paths = extract_script_paths(command_line)
    if not script_paths:
        return False

    script_names = {path.name.lower() for path in script_paths}
    if script_names.issubset(IGNORED_SCRIPT_NAMES):
        return False

    return name in PYTHON_PROCESS_NAMES or "python" in name


def has_ide_ancestor(
    process: dict,
    process_by_pid: dict[int, dict],
    ide_process_names: set[str],
    max_depth: int = 30,
) -> bool:
    parent_pid = get_parent_pid(process)
    depth = 0

    while parent_pid is not None and parent_pid > 0 and depth < max_depth:
        parent = process_by_pid.get(parent_pid)
        if parent is None:
            return False

        parent_name = str(parent.get("Name") or "").lower()
        if parent_name in ide_process_names:
            return True

        parent_pid = get_parent_pid(parent)
        depth += 1

    return False


def process_matches(
    process: dict,
    keywords: tuple[str, ...],
    monitor_pid: int,
    monitor_script_name: str,
    process_by_pid: dict[int, dict],
    ide_process_names: set[str],
    require_ide_ancestor: bool,
) -> bool:
    if is_monitor_script_process(process, monitor_pid, monitor_script_name):
        return False

    if not is_python_script_process(process):
        return False

    if require_ide_ancestor and not has_ide_ancestor(process, process_by_pid, ide_process_names):
        return False

    command_line = str(process.get("CommandLine") or "")
    haystack = f"{process.get('Name') or ''} {command_line}".lower()
    return all(keyword.lower() in haystack for keyword in keywords)


def find_matching_processes(
    keywords: tuple[str, ...],
    ide_process_names: set[str],
    require_ide_ancestor: bool = True,
) -> list[dict]:
    monitor_pid = os.getpid()
    monitor_script_name = Path(__file__).name
    processes = query_windows_processes()
    process_by_pid = {
        pid: process
        for process in processes
        if (pid := get_pid(process)) is not None
    }
    return [
        process
        for process in processes
        if process_matches(
            process,
            keywords,
            monitor_pid,
            monitor_script_name,
            process_by_pid,
            ide_process_names,
            require_ide_ancestor,
        )
    ]


def format_duration(seconds: float) -> str:
    seconds = int(max(0, seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}小时{minutes}分{seconds}秒"
    if minutes:
        return f"{minutes}分{seconds}秒"
    return f"{seconds}秒"


def extract_script_name(command_line: str) -> str:
    script_names = [
        path.name
        for path in extract_script_paths(command_line)
        if path.name.lower() not in IGNORED_SCRIPT_NAMES
    ]
    if script_names:
        return script_names[-1]

    parts = command_line.split()
    return Path(parts[-1]).name if parts else ""


def summarize_processes(processes: list[dict]) -> str:
    lines = []
    for process in processes[:5]:
        pid = process.get("ProcessId")
        command_line = str(process.get("CommandLine") or "").strip()
        script_name = extract_script_name(command_line) or str(process.get("Name") or "")
        lines.append(f"PID {pid}: {script_name}")
    if len(processes) > 5:
        lines.append(f"... 另有 {len(processes) - 5} 个匹配进程")
    return "\n".join(lines)


def format_match_scope(keywords: tuple[str, ...], ide_process_names: set[str], require_ide_ancestor: bool) -> str:
    base = f"IDE进程: {', '.join(sorted(ide_process_names))}" if require_ide_ancestor else "父进程: 不限制"
    if keywords:
        return f"{base}; 关键词: {', '.join(keywords)}"
    return f"{base}; 关键词: 全部 Python 脚本"


def wait_for_training_start(
    keywords: tuple[str, ...],
    ide_process_names: set[str],
    require_ide_ancestor: bool,
    poll_seconds: int,
    wait_seconds: int,
) -> list[dict]:
    deadline = time.monotonic() + wait_seconds
    while True:
        matches = find_matching_processes(keywords, ide_process_names, require_ide_ancestor)
        if matches:
            return matches

        if wait_seconds <= 0 or time.monotonic() >= deadline:
            return []

        print(
            f"未发现目标脚本，{poll_seconds} 秒后重试。"
            f"{format_match_scope(keywords, ide_process_names, require_ide_ancestor)}"
        )
        time.sleep(poll_seconds)


def monitor_until_finished(
    initial_processes: list[dict],
    keywords: tuple[str, ...],
    ide_process_names: set[str],
    require_ide_ancestor: bool,
    poll_seconds: int,
) -> list[dict]:
    tracked_pids = {int(process["ProcessId"]) for process in initial_processes}
    observed_by_pid = {int(process["ProcessId"]): process for process in initial_processes}

    while True:
        for process in find_matching_processes(keywords, ide_process_names, require_ide_ancestor):
            pid = get_pid(process)
            if pid is None:
                continue
            tracked_pids.add(pid)
            observed_by_pid[pid] = process

        current_processes = query_windows_processes()
        active_pids = set()
        for process in current_processes:
            try:
                pid = int(process.get("ProcessId", -1))
            except (TypeError, ValueError):
                continue
            if pid in tracked_pids:
                active_pids.add(pid)
        if not active_pids:
            return list(observed_by_pid.values())

        print(f"目标脚本仍在运行，监控 PID: {', '.join(str(pid) for pid in sorted(active_pids))}")
        time.sleep(poll_seconds)


def build_finished_message(
    keywords: tuple[str, ...],
    ide_process_names: set[str],
    require_ide_ancestor: bool,
    initial_processes: list[dict],
    monitor_started_at: datetime,
    finished_at: datetime,
) -> str:
    return "\n".join(
        [
            "IntelliJ 启动的 Python 脚本已全部结束。",
            f"主机: {socket.gethostname()}",
            f"匹配范围: {format_match_scope(keywords, ide_process_names, require_ide_ancestor)}",
            f"监控到的进程数: {len(initial_processes)}",
            summarize_processes(initial_processes),
            f"开始监控: {monitor_started_at.strftime('%Y-%m-%d %H:%M:%S')}",
            f"结束时间: {finished_at.strftime('%Y-%m-%d %H:%M:%S')}",
            f"监控时长: {format_duration((finished_at - monitor_started_at).total_seconds())}",
            "说明: 这是外部进程监控通知，无法读取训练脚本退出码；如需判断训练是否成功，请查看训练日志或模型输出目录。",
        ]
    )


def main() -> int:
    args = parse_args()
    keywords = tuple(args.keywords) if args.keywords else DEFAULT_TARGET_KEYWORDS
    ide_process_names = set(DEFAULT_IDE_PROCESS_NAMES)
    ide_process_names.update(name.lower() for name in args.ide_name if name)
    require_ide_ancestor = not bool(args.any_parent)
    poll_seconds = max(1, int(args.poll))
    wait_start_seconds = max(0, int(args.wait_start))

    print(
        "开始监控 IntelliJ Python 脚本。"
        f"{format_match_scope(keywords, ide_process_names, require_ide_ancestor)}"
    )
    initial_processes = wait_for_training_start(
        keywords,
        ide_process_names,
        require_ide_ancestor,
        poll_seconds,
        wait_start_seconds,
    )
    if not initial_processes:
        message = (
            "Python 脚本监控已退出：未找到匹配进程。\n"
            f"主机: {socket.gethostname()}\n"
            f"匹配范围: {format_match_scope(keywords, ide_process_names, require_ide_ancestor)}\n"
            f"等待时长: {format_duration(wait_start_seconds)}"
        )
        print(message)
        send_telegram_message(message)
        return 1

    monitor_started_at = datetime.now()
    print("已发现训练进程：")
    print(summarize_processes(initial_processes))

    observed_processes = monitor_until_finished(
        initial_processes,
        keywords,
        ide_process_names,
        require_ide_ancestor,
        poll_seconds,
    )
    finished_at = datetime.now()
    message = build_finished_message(
        keywords,
        ide_process_names,
        require_ide_ancestor,
        observed_processes,
        monitor_started_at,
        finished_at,
    )
    print(message)
    send_telegram_message(message)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("监控脚本已手动停止。")
        raise SystemExit(130)
    except Exception as exc:
        error_message = f"训练进程监控脚本异常退出：{exc}"
        print(error_message)
        try:
            send_telegram_message(error_message)
        except Exception as send_exc:
            print(f"异常通知发送失败: {send_exc}")
        raise SystemExit(1)
