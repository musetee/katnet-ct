#!/usr/bin/env python3
"""Zero-dependency public-release hygiene checker for katnet-ct.

Scans all git-tracked text files (excluding binary assets, .gitignore, and this
script itself) for accidental leaks of local user paths, internal tracking IDs,
private repository slugs, lab server hostnames / PCCT config identifiers, and
secret tokens or private keys.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import subprocess
import sys

SELF_REL_PATH = "scripts/check_hygiene.py"
SKIP_PATHS = frozenset({".gitignore", SELF_REL_PATH})

BINARY_EXTENSIONS = frozenset(
    {
        ".7z",
        ".bin",
        ".bmp",
        ".bz2",
        ".ckpt",
        ".dcm",
        ".eot",
        ".gif",
        ".gz",
        ".ico",
        ".jpeg",
        ".jpg",
        ".mp4",
        ".npy",
        ".npz",
        ".onnx",
        ".otf",
        ".pdf",
        ".png",
        ".pt",
        ".pth",
        ".pyc",
        ".pyo",
        ".safetensors",
        ".so",
        ".tar",
        ".tif",
        ".tiff",
        ".ttf",
        ".wav",
        ".webm",
        ".webp",
        ".whl",
        ".woff",
        ".woff2",
        ".xz",
        ".zip",
    }
)


@dataclass(frozen=True)
class Rule:
    name: str
    pattern: re.Pattern[str]
    redact: bool = False


@dataclass(frozen=True)
class Violation:
    path: str
    line: int
    rule: str
    matched: str


RULES: tuple[Rule, ...] = (
    # Local user home directories on Linux and macOS.
    Rule("local-home-path", re.compile(r"/home/[A-Za-z0-9._-]+/")),
    Rule("local-users-path", re.compile(r"/Users/[A-Za-z0-9._-]+/")),
    # Internal plan, experiment, batch, and issue identifiers.
    Rule("internal-plan-id", re.compile(r"(?<![A-Za-z0-9_])P0[0-9]{2}\b")),
    Rule("internal-exp-id", re.compile(r"(?<![A-Za-z0-9_])E0[0-9]{2}\b")),
    Rule("internal-batch-id", re.compile(r"\bexp-batch-\d+\b", re.IGNORECASE)),
    Rule("internal-katnet-issue", re.compile(r"KatNet#\d+", re.IGNORECASE)),
    Rule("internal-ask-issue", re.compile(r"ask#\d+", re.IGNORECASE)),
    # Private KatNet repositories (allows public musetee/katnet-ct).
    Rule(
        "private-katnet-repo",
        re.compile(r"musetee/katnet(?:-dev|-legacy)?(?![-\w])", re.IGNORECASE),
    ),
    # Lab server hostnames, Tailscale domain, internal paths, and PCCT configs.
    Rule("internal-pcct-config", re.compile(r"cfg_pcct", re.IGNORECASE)),
    Rule("internal-lab-path", re.compile(r"yang_proj", re.IGNORECASE)),
    Rule("tailscale-domain", re.compile(r"\.ts\.net\b", re.IGNORECASE)),
    Rule(
        "internal-lab-host",
        re.compile(r"\b(?:ckm4gpu|ckm416|medma1218|bwuni)\b", re.IGNORECASE),
    ),
    # Secret API tokens and private keys.
    Rule("secret-sk-token", re.compile(r"sk-[A-Za-z0-9]{20,}"), redact=True),
    Rule("secret-github-pat", re.compile(r"ghp_[A-Za-z0-9]{20,}"), redact=True),
    Rule("secret-google-key", re.compile(r"AIza[0-9A-Za-z\-_]{35}"), redact=True),
    Rule("private-key-header", re.compile(r"BEGIN [A-Z ]*PRIVATE KEY"), redact=True),
)


def _format_match(rule: Rule, matched: str) -> str:
    if rule.redact and len(matched) > 8:
        return f"{matched[:6]}...<redacted>"
    return matched


def scan_text(text: str, rel_path: str = "<memory>") -> list[Violation]:
    """Scan a decoded text file line-by-line against all hygiene rules."""
    violations: list[Violation] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for rule in RULES:
            for match in rule.pattern.finditer(line):
                violations.append(
                    Violation(
                        path=rel_path,
                        line=lineno,
                        rule=rule.name,
                        matched=_format_match(rule, match.group(0)),
                    )
                )
    return violations


def resolve_repo_root(explicit_root: Path | None = None) -> Path:
    if explicit_root is not None:
        return explicit_root.resolve()
    out = subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=Path(__file__).resolve().parent,
        text=True,
    )
    return Path(out.strip()).resolve()


def list_tracked_files(repo_root: Path) -> list[str]:
    raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=repo_root)
    return [entry.decode("utf-8", errors="surrogateescape") for entry in raw.split(b"\x00") if entry]


def check_repository(repo_root: Path) -> tuple[int, list[Violation]]:
    tracked = list_tracked_files(repo_root)
    scanned_count = 0
    violations: list[Violation] = []

    for rel_path in tracked:
        norm_rel = rel_path.replace("\\", "/")
        if norm_rel in SKIP_PATHS:
            continue
        file_path = repo_root / norm_rel
        if file_path.suffix.lower() in BINARY_EXTENSIONS or not file_path.is_file():
            continue
        data = file_path.read_bytes()
        if b"\x00" in data:
            continue
        text = data.decode("utf-8", errors="replace")
        scanned_count += 1
        violations.extend(scan_text(text, rel_path=norm_rel))

    return scanned_count, violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check git-tracked text files for public-release hygiene leaks.")
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Repository root directory (defaults to `git rev-parse --show-toplevel`).",
    )
    args = parser.parse_args(argv)

    repo_root = resolve_repo_root(args.root)
    scanned_count, violations = check_repository(repo_root)

    if violations:
        for v in violations:
            print(f"{v.path}:{v.line}: [{v.rule}] {v.matched}", file=sys.stderr)
        print(
            f"Hygiene check failed: {len(violations)} violation(s) across {scanned_count} tracked text files.",
            file=sys.stderr,
        )
        return 1

    print(f"Hygiene check passed: scanned {scanned_count} tracked text files, 0 violations, 0 warnings.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
