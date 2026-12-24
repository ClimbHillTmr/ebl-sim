#!/usr/bin/env python3
"""Fail-Closed Clean-Room Compliance Auditor for EBL-Sim.

Security & Anti-Leakage Design:
  - Stores ZERO proprietary filenames, module names, or token lists in this repository.
  - Rulesets MUST be injected externally at runtime via:
      1) `--ruleset-file <path>`
      2) `EBL_OSS_AUDIT_RULESET_FILE=<path>`
      3) `EBL_OSS_AUDIT_RULESET_JSON='<json>'`
  - Supports exact/case-insensitive filename checks, substring tokens, regular expressions,
    and SHA-256 hash matching (`forbidden_filename_sha256`, `forbidden_token_sha256`).
  - Scans the entire working tree (INCLUDING this script itself — zero self-exemption),
    reachable Git commit messages, and all reachable Git blob objects.
  - Fails closed (`exit 2`) when no ruleset is injected so CI/CLI never silently passes.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

IDENT_SPLIT_RE = re.compile(r"[A-Za-z0-9_\-\u4e00-\u9fff]+")


@dataclass(frozen=True)
class AuditRuleset:
    source_label: str
    forbidden_filenames: tuple[str, ...]
    forbidden_tokens: tuple[str, ...]
    forbidden_regexes: tuple[re.Pattern[str], ...]
    forbidden_filename_sha256: frozenset[str]
    forbidden_token_sha256: frozenset[str]

    @property
    def rule_count(self) -> int:
        return (
            len(self.forbidden_filenames)
            + len(self.forbidden_tokens)
            + len(self.forbidden_regexes)
            + len(self.forbidden_filename_sha256)
            + len(self.forbidden_token_sha256)
        )


def _sha256_lower(text: str) -> str:
    return hashlib.sha256(text.lower().encode("utf-8")).hexdigest()


def load_ruleset(ruleset_file: str | None) -> AuditRuleset:
    raw_json: str | None = None
    source_label = ""

    file_arg = ruleset_file or os.environ.get("EBL_OSS_AUDIT_RULESET_FILE", "").strip()
    env_json = os.environ.get("EBL_OSS_AUDIT_RULESET_JSON", "").strip()

    if file_arg:
        p = Path(file_arg).expanduser()
        if not p.is_file():
            raise RuntimeError(f"Injected ruleset file does not exist: {p}")
        raw_json = p.read_text(encoding="utf-8")
        source_label = f"file:{p.name}"
    elif env_json:
        raw_json = env_json
        source_label = "env:EBL_OSS_AUDIT_RULESET_JSON"
    else:
        raise RuntimeError(
            "FAIL-CLOSED: No compliance ruleset injected. Provide --ruleset-file, "
            "EBL_OSS_AUDIT_RULESET_FILE, or EBL_OSS_AUDIT_RULESET_JSON."
        )

    try:
        payload = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"FAIL-CLOSED: Invalid JSON in compliance ruleset ({source_label}): {exc}") from exc

    if not isinstance(payload, dict):
        raise RuntimeError("FAIL-CLOSED: Compliance ruleset root must be a JSON object.")

    f_names = tuple(str(x).strip() for x in payload.get("forbidden_filenames", []) if str(x).strip())
    f_toks = tuple(str(x).strip() for x in payload.get("forbidden_tokens", []) if str(x).strip())
    f_regs = tuple(
        re.compile(str(pat), flags=re.IGNORECASE)
        for pat in payload.get("forbidden_regexes", [])
        if str(pat).strip()
    )
    f_name_sha = frozenset(
        str(h).strip().lower() for h in payload.get("forbidden_filename_sha256", []) if str(h).strip()
    )
    f_tok_sha = frozenset(
        str(h).strip().lower() for h in payload.get("forbidden_token_sha256", []) if str(h).strip()
    )

    rs = AuditRuleset(
        source_label=source_label,
        forbidden_filenames=f_names,
        forbidden_tokens=f_toks,
        forbidden_regexes=f_regs,
        forbidden_filename_sha256=f_name_sha,
        forbidden_token_sha256=f_tok_sha,
    )
    if rs.rule_count == 0:
        raise RuntimeError("FAIL-CLOSED: Injected compliance ruleset contains 0 active rules.")
    return rs


def check_filename(name: str, label: str, rules: AuditRuleset, errors: list[str]) -> None:
    low_name = name.lower()
    for fn in rules.forbidden_filenames:
        if low_name == fn.lower():
            errors.append(f"[FILE] Forbidden filename matched in {label}")
            return
    if rules.forbidden_filename_sha256 and _sha256_lower(name) in rules.forbidden_filename_sha256:
        errors.append(f"[FILE-HASH] Forbidden filename SHA-256 matched in {label}")


def scan_bytes(raw: bytes, label: str, rules: AuditRuleset, errors: list[str]) -> None:
    if b"\x00" in raw[:8192]:
        return
    txt = raw.decode("utf-8", errors="ignore")
    low = txt.lower()

    for tok in rules.forbidden_tokens:
        if tok.lower() in low:
            digest = _sha256_lower(tok)[:12]
            errors.append(f"[TOKEN:{digest}] Forbidden token matched in {label}")

    for rx in rules.forbidden_regexes:
        if rx.search(txt):
            digest = _sha256_lower(rx.pattern)[:12]
            errors.append(f"[REGEX:{digest}] Forbidden pattern matched in {label}")

    if rules.forbidden_token_sha256:
        seen_words = {m.group(0).lower() for m in IDENT_SPLIT_RE.finditer(txt)}
        for w in seen_words:
            h = hashlib.sha256(w.encode("utf-8")).hexdigest()
            if h in rules.forbidden_token_sha256:
                errors.append(f"[TOKEN-HASH:{h[:12]}] Forbidden token SHA-256 matched in {label}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fail-closed clean-room OSS compliance gate")
    parser.add_argument("--ruleset-file", default=None, help="Path to external JSON compliance ruleset")
    parser.add_argument("--repo-root", default=None, help="Repository root to scan (defaults to script parent)")
    parser.add_argument(
        "--git-rev",
        default="HEAD",
        help="Git revision expression for history/blob scan (default: HEAD; pass --all-refs for standalone clone --all)",
    )
    parser.add_argument(
        "--all-refs",
        action="store_true",
        help="Scan all reachable refs (`git rev-list --all`) instead of `--git-rev`",
    )
    args = parser.parse_args(argv)

    try:
        rules = load_ruleset(args.ruleset_file)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    root = Path(args.repo_root).resolve() if args.repo_root else Path(__file__).resolve().parents[1]
    errors: list[str] = []

    files = [
        p
        for p in sorted(root.rglob("*"))
        if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts
    ]
    for p in files:
        rel = PurePosixPath(p.relative_to(root).as_posix())
        check_filename(p.name, f"worktree:{rel}", rules, errors)
        scan_bytes(p.read_bytes(), f"worktree:{rel}", rules, errors)

    blob_count = 0
    commit_count = 0
    git_marker = root / ".git"
    if git_marker.exists():
        rev_args = ["--all"] if args.all_refs else [args.git_rev]
        rev_ok = subprocess.run(
            ["git", "rev-list", "-n", "1", *rev_args],
            cwd=root,
            capture_output=True,
            text=True,
        )
        if rev_ok.returncode == 0 and rev_ok.stdout.strip():
            commits = subprocess.check_output(
                ["git", "rev-list", *rev_args], cwd=root, text=True
            ).splitlines()
            for csha in commits:
                commit_count += 1
                msg = subprocess.check_output(
                    ["git", "log", "-n", "1", "--format=%B", csha], cwd=root
                )
                scan_bytes(msg, f"git-commit:{csha[:8]}", rules, errors)

            objs = subprocess.check_output(
                ["git", "rev-list", "--objects", *rev_args], cwd=root, text=True
            ).splitlines()
            seen_blobs: set[str] = set()
            for line in objs:
                parts = line.split(" ", 1)
                sha = parts[0]
                path_hint = parts[1] if len(parts) > 1 else ""
                if path_hint:
                    check_filename(PurePosixPath(path_hint).name, f"git-path:{sha[:8]}({path_hint})", rules, errors)
                if sha in seen_blobs:
                    continue
                otype = subprocess.check_output(["git", "cat-file", "-t", sha], cwd=root, text=True).strip()
                if otype == "blob":
                    seen_blobs.add(sha)
                    blob_count += 1
                    raw = subprocess.check_output(["git", "cat-file", "-p", sha], cwd=root)
                    scan_bytes(raw, f"git-blob:{sha[:8]}({path_hint})", rules, errors)

    if errors:
        print(f"FAIL: {len(errors)} compliance violation(s) detected ({rules.source_label}):", file=sys.stderr)
        for e in errors[:60]:
            print(f"  - {e}", file=sys.stderr)
        if len(errors) > 60:
            print(f"  ... and {len(errors) - 60} more violation(s).", file=sys.stderr)
        return 1

    print(
        f"PASS: Clean-room audit passed ({len(files)} worktree files, {commit_count} commits, "
        f"{blob_count} Git blobs, {rules.rule_count} injected rules via {rules.source_label})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
