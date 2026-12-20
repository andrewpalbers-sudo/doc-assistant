"""The README can't drift from the code (T6).

Every shell command in a README code block either sits in the offline block, which this test runs with
the hash embedder and no reranker, or sits in a block whose first line is a `# PC-only` comment.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
SHELL_LANGS = {"bash", "sh", "shell", "console", "powershell", "ps1", "pwsh"}
PC_ONLY = re.compile(r"^#\s*PC-only\b")
OFFLINE_MARK = "export DOCQA_EMBEDDER=hash"
COMMAND_START = re.compile(r"^(python|py|pip|pytest|streamlit|git|copy|cd|export)\b")


def _blocks(text: str) -> list[tuple[str, list[str]]]:
    """(info string, lines) for every fenced code block."""
    blocks, lang, lines = [], None, []
    for line in text.splitlines():
        if line.startswith("```"):
            if lang is None:
                lang, lines = line[3:].strip().lower(), []
            else:
                blocks.append((lang, lines))
                lang = None
        elif lang is not None:
            lines.append(line)
    assert lang is None, "unclosed code block in README"
    return blocks


def _commands(lines: list[str]) -> list[str]:
    """Non-empty, non-comment lines, with trailing `# comments` removed."""
    out = []
    for line in lines:
        s = line.strip()
        if s and not s.startswith("#"):
            out.append(re.sub(r"\s+#\s.*$", "", s))
    return out


def _offline_block(blocks) -> list[str]:
    found = [_commands(lines) for lang, lines in blocks
             if lang in SHELL_LANGS and _commands(lines) and _commands(lines)[0].startswith(OFFLINE_MARK)]
    assert len(found) == 1, "README needs exactly one offline block starting with the hash-embedder export"
    return found[0]


def test_blocks_parse_and_split():
    text = "x\n```bash\n# PC-only: key\npython a.py  # note\n\n```\n```\nplain\n```\n"
    assert _blocks(text) == [("bash", ["# PC-only: key", "python a.py  # note", ""]), ("", ["plain"])]
    assert _commands(_blocks(text)[0][1]) == ["python a.py"]
    with pytest.raises(AssertionError):
        _blocks("```bash\npython a.py\n")


def _unmarked(text: str) -> list[str]:
    """Commands that are neither in the offline block nor in a block marked `# PC-only`."""
    blocks = _blocks(text)
    offline = _offline_block(blocks)
    unmarked = []
    for lang, lines in blocks:
        cmds = _commands(lines)
        if lang not in SHELL_LANGS:
            # a command must not hide in an untagged or non-shell block, where nothing checks it
            unmarked += [c for c in cmds if COMMAND_START.match(c) and lang != "json"]
            continue
        if cmds == offline:
            continue
        first = next((ln.strip() for ln in lines if ln.strip()), "")
        if not PC_ONLY.match(first):
            unmarked += cmds
    return unmarked


def test_every_readme_command_is_offline_or_pc_only():
    unmarked = _unmarked(README.read_text(encoding="utf-8"))
    assert not unmarked, f"README commands neither in the offline block nor marked PC-only: {unmarked}"


OFFLINE = "```bash\nexport DOCQA_EMBEDDER=hash DOCQA_RERANK=0\npython -m docqa docs\n```\n"


@pytest.mark.parametrize("extra, expected", [
    ("```powershell\n# PC-only: key\npython -m docqa ask \"q\"\n```\n", []),
    ("```powershell\npython -m docqa ask \"q\"\n```\n", ['python -m docqa ask "q"']),
    ("```powershell\npython -m docqa docs\n# PC-only: too late\npython -m docqa ask \"q\"\n```\n",
     ["python -m docqa docs", 'python -m docqa ask "q"']),
    ("```\npython -m docqa ask \"q\"\n```\n", ['python -m docqa ask "q"']),
    ("```json\n{\"command\": \"python\"}\n```\n", []),
])
def test_unmarked_commands_are_reported(extra, expected):
    assert _unmarked(OFFLINE + extra) == expected


def test_offline_block_must_exist_once():
    with pytest.raises(AssertionError):
        _unmarked("```bash\npython -m docqa docs\n```\n")
    with pytest.raises(AssertionError):
        _unmarked(OFFLINE + OFFLINE.replace("docs", "search x"))


def _run(cmd: str, env: dict[str, str]) -> subprocess.CompletedProcess:
    argv = shlex.split(cmd)
    if argv[0] == "python":
        argv[0] = sys.executable
    stdin = ""
    if argv[1:4] == ["-m", "docqa", "mcp"]:
        stdin = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}) + "\n"
    return subprocess.run(argv, cwd=ROOT, env=env, input=stdin, capture_output=True, text=True, timeout=300)


def test_offline_block_runs(tmp_path):
    cmds = _offline_block(_blocks(README.read_text(encoding="utf-8")))
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    env["DOCQA_REWRITE"] = "0"  # the offline block must never reach the API
    outputs = {}
    for cmd in cmds:
        if cmd.startswith("export "):
            for pair in shlex.split(cmd)[1:]:
                key, value = pair.split("=", 1)
                env[key] = value
            env["DOCQA_INDEX_DIR"] = str(tmp_path / "idx")  # never write into the repo
            continue
        if cmd == "pytest -q":
            continue  # this test is already running under pytest
        res = _run(cmd, env)
        assert res.returncode == 0, f"{cmd!r} failed:\n{res.stdout}\n{res.stderr}"
        assert res.stdout.strip(), f"{cmd!r} printed nothing"
        outputs[cmd] = res.stdout
    assert env.get("DOCQA_EMBEDDER") == "hash" and env.get("DOCQA_RERANK") == "0"
    assert "pytest -q" in cmds
    ingest = next(out for cmd, out in outputs.items() if " ingest " in f" {cmd} ")
    assert json.loads(ingest.strip().splitlines()[-1])["files"] == 17
    assert any("EVAL GATE PASSED" in out for out in outputs.values())
    mcp = next(out for cmd, out in outputs.items() if cmd.endswith("docqa mcp"))
    names = [t["name"] for t in json.loads(mcp)["result"]["tools"]]
    assert names == ["search_documents", "list_documents", "get_page"]
