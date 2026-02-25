from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path


NO_EXTENSION_LABEL = "[no_extension]"


def get_extension(file_path: Path) -> str:
    if file_path.suffix:
        return file_path.suffix.lower()
    return NO_EXTENSION_LABEL


def count_files(files: list[Path]) -> Counter[str]:
    counter: Counter[str] = Counter()
    for file_path in files:
        counter[get_extension(file_path)] += 1
    return counter


def print_counter(title: str, counter: Counter[str]) -> None:
    print(f"\n{title}")
    print("-" * len(title))
    if not counter:
        print("No files found.")
        return

    print(f"{'Type':<20} {'Count':>8}")
    print(f"{'-' * 20} {'-' * 8}")
    for ext, count in sorted(counter.items(), key=lambda item: (-item[1], item[0])):
        print(f"{ext:<20} {count:>8}")


def collect_top_level_files(base_dir: Path) -> list[Path]:
    return [path for path in base_dir.iterdir() if path.is_file()]


def collect_recursive_files(base_dir: Path) -> list[Path]:
    return [path for path in base_dir.rglob("*") if path.is_file()]


def collect_subdir_stats(base_dir: Path) -> dict[str, Counter[str]]:
    results: dict[str, Counter[str]] = {}
    for subdir in sorted([path for path in base_dir.iterdir() if path.is_dir()], key=lambda p: p.name.lower()):
        files = [path for path in subdir.rglob("*") if path.is_file()]
        results[subdir.name] = count_files(files)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Count file types in current directory and subdirectories."
    )
    parser.add_argument(
        "-p",
        "--path",
        default=".",
        help="Target directory path (default: current directory).",
    )
    args = parser.parse_args()

    base_dir = Path(args.path).resolve()
    if not base_dir.exists() or not base_dir.is_dir():
        raise SystemExit(f"Invalid directory: {base_dir}")

    top_level_counter = count_files(collect_top_level_files(base_dir))
    recursive_counter = count_files(collect_recursive_files(base_dir))
    subdir_stats = collect_subdir_stats(base_dir)

    print(f"Target directory: {base_dir}")
    print_counter("Top-level files only", top_level_counter)
    print_counter("All files (recursive)", recursive_counter)

    print("\nPer subdirectory (recursive)")
    print("---------------------------")
    if not subdir_stats:
        print("No subdirectories found.")
        return

    for subdir_name, counter in subdir_stats.items():
        print_counter(f"[{subdir_name}]", counter)


if __name__ == "__main__":
    main()
