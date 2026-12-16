"""Slash commands shown in the command menu."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Command:
    name: str
    action: str
    description: str
    args: str = ""
    hidden: bool = False  # an alias: runs, but is not listed


COMMANDS: tuple[Command, ...] = (
    Command("/model", "model", "Choose a model, or set one directly", args="[name]"),
    Command("/new", "clear", "Start a new chat"),
    Command("/clear", "clear", "Clear the chat and start over"),
    Command("/files", "files", "Show or hide the file tree"),
    Command("/help", "help", "Show keys and commands"),
    Command("/quit", "quit", "Quit Architect"),
    Command("/exit", "quit", "Quit Architect", hidden=True),
)


def find_command(name: str) -> Command | None:
    name = name.lower()
    return next((c for c in COMMANDS if c.name == name), None)


def match_commands(text: str) -> list[Command]:
    """Commands for the menu while the input is a bare `/word` (no spaces, one line)."""
    if not text.startswith("/") or any(ch.isspace() for ch in text):
        return []
    prefix = text.lower()
    return [c for c in COMMANDS if not c.hidden and c.name.startswith(prefix)]
