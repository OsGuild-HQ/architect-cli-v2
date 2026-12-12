"""Empty-state banner and help text."""

from __future__ import annotations

import subprocess
from pathlib import Path

from textual.content import Content

from architect import __version__

# A dotted "A" mark; every line is the same width so the text beside it lines up.
LOGO = (
    "  ⣠⣶⣶⣄  ",
    " ⣼⡟⠁⠈⢻⣧ ",
    "⢰⣿⣤⣤⣤⣤⣿⡆",
    "⣿⡟    ⢻⣿",
)

HELP_TEXT = """\
Keys
  Enter                 send
  Shift+Enter / Ctrl+J  new line (Shift+Enter needs a terminal that reports it)
  /                     open the command menu (Tab / Shift+Tab to move, Enter to run)
  Tab                   complete @file
  Esc                   cancel the current response, or close a menu
  Ctrl+B                toggle the file tree
  Ctrl+L                new chat
  Ctrl+P                command palette (themes, …)
  Ctrl+C twice / Ctrl+Q quit

Commands
  /model [name]         choose a model, or set one directly
  /new  /clear          start a new chat
  /files                show or hide the file tree
  /help                 show this help
  /quit                 quit

Files
  @path                 attach a file to your message (pick one in the tree to insert it)
  Gitignored files and secrets (.env, keys, credentials) are never sent to the model."""


def git_branch(root: Path) -> str:
    """`main`, `main*` when there are uncommitted changes, or "" outside a repo."""
    try:
        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=root, capture_output=True, text=True, timeout=1.5, check=True,
        ).stdout.strip()  # fmt: skip
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root, capture_output=True, text=True, timeout=1.5, check=True,
        ).stdout.strip()  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return ""
    return f"{branch}*" if dirty else branch


def display_path(root: Path) -> str:
    try:
        return f"~/{root.relative_to(Path.home())}"
    except ValueError:
        return str(root)


def banner(root: Path, branch: str) -> Content:
    beside = (
        "",
        "[b]Architect CLI[/b]",
        f"[dim]v{__version__}[/dim]",
        "",
    )
    lines = [f"[dim]{mark}[/dim]   {text}" for mark, text in zip(LOGO, beside, strict=True)]
    where = "[dim]$path[/dim]" + ("  [dim]$branch[/dim]" if branch else "")
    lines += [
        "",
        "[dim]OSGuild · open-source coding assistant[/dim]",
        where,
        "",
        "[dim]/ commands   @ attach a file   esc cancel   ctrl+c twice to quit[/dim]",
    ]
    return Content.from_markup("\n".join(lines), path=display_path(root), branch=branch)
