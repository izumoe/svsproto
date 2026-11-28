"""Download full or partial single-singer GTSinger subsets directly from Hugging Face."""

from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from pathlib import Path


def _list_hf_tree(repo: str, subpath: str) -> list[dict]:
    encoded = urllib.parse.quote(subpath.strip("/"), safe="/")
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main/{encoded}?recursive=true"
    req = urllib.request.Request(url, headers={"User-Agent": "svsproto"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_file(repo: str, rel_path: str, dest_path: Path) -> int:
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return dest_path.stat().st_size
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    encoded = urllib.parse.quote(rel_path.lstrip("/"), safe="/")
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{encoded}"
    req = urllib.request.Request(url, headers={"User-Agent": "svsproto"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    dest_path.write_bytes(data)
    return len(data)


def download_gtsinger_subset(
    repo: str,
    language: str,
    singer: str,
    out_dir: Path,
    technique: str | None = None,
    song: str | None = None,
    groups: list[str] | None = None,
    include_speech: bool = False,
    max_utts_per_group: int = 0,
) -> tuple[int, int]:
    """Download paired `.wav` and `.json` files from `GTSinger/GTSinger`."""
    parts = [language, singer]
    if technique:
        parts.append(technique)
    if song:
        parts.append(song)
    subpath = "/".join(parts)

    entries = _list_hf_tree(repo, subpath)
    file_paths = {e["path"] for e in entries if e.get("type") == "file"}

    wav_paths = sorted(p for p in file_paths if p.endswith(".wav"))
    grouped: dict[str, list[str]] = {}
    for wp in wav_paths:
        p_parts = Path(wp).parts
        group_name = p_parts[-2] if len(p_parts) >= 2 else ""
        if not include_speech and "Paired_Speech_Group" in p_parts:
            continue
        if groups and group_name not in groups:
            continue
        json_p = str(Path(wp).with_suffix(".json").as_posix())
        if json_p not in file_paths:
            continue
        group_key = str(Path(wp).parent.as_posix())
        grouped.setdefault(group_key, []).append(wp)

    n_utts = 0
    total_bytes = 0
    for group_key in sorted(grouped):
        items = grouped[group_key]
        if max_utts_per_group > 0:
            items = items[:max_utts_per_group]
        for wp in items:
            jp = str(Path(wp).with_suffix(".json").as_posix())
            total_bytes += _download_file(repo, wp, out_dir / wp)
            total_bytes += _download_file(repo, jp, out_dir / jp)
            n_utts += 1

    return n_utts, total_bytes


def main() -> None:
    parser = argparse.ArgumentParser(description="Download partial or full GTSinger singer subset from Hugging Face.")
    parser.add_argument("--repo", type=str, default="GTSinger/GTSinger")
    parser.add_argument("--language", type=str, default="Chinese")
    parser.add_argument("--singer", type=str, default="ZH-Alto-1")
    parser.add_argument("--technique", type=str, default=None)
    parser.add_argument("--song", type=str, default=None)
    parser.add_argument("--groups", type=str, nargs="*", default=None, help="Filter group dirs (e.g. Control_Group Breathy_Group)")
    parser.add_argument("--include-speech", action="store_true")
    parser.add_argument("--max-utts-per-group", type=int, default=0, help="0 = download all")
    parser.add_argument("--out-dir", type=Path, default=Path("data_raw/gtsinger"))
    args = parser.parse_args()

    n_utts, total_bytes = download_gtsinger_subset(
        repo=args.repo,
        language=args.language,
        singer=args.singer,
        out_dir=args.out_dir,
        technique=args.technique,
        song=args.song,
        groups=args.groups,
        include_speech=args.include_speech,
        max_utts_per_group=args.max_utts_per_group,
    )
    print(f"Downloaded {n_utts} paired utterances ({total_bytes / (1024 * 1024):.2f} MB) into {args.out_dir}")


if __name__ == "__main__":
    main()
