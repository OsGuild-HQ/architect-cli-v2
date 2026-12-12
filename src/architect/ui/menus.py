"""The slash-command menu, the @file menu, and the /model picker."""

from __future__ import annotations

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.content import Content
from textual.message import Message
from textual.widgets import Input, Static

from architect.models import ModelInfo, format_size, same_model
from architect.ui.commands import Command

COMMAND_COLUMN = 18
NAME_COLUMN = 26
BAR_CELLS = 6
GAUGE_WIDTH = 34
DETAIL_COLUMN = 16


def _pad(text: str, width: int) -> str:
    return text[: width - 1] + "…" if len(text) > width else text.ljust(width)


def render_command_menu(commands: list[Command], index: int) -> Content:
    lines = []
    for i, command in enumerate(commands):
        label = _pad(f"{command.name} {command.args}".rstrip(), COMMAND_COLUMN)
        if i == index:
            lines.append(
                Content.from_markup("● [b]$label[/b] $desc", label=label, desc=command.description)
            )
        else:
            lines.append(
                Content.from_markup(
                    "[dim]○ $label $desc[/dim]", label=label, desc=command.description
                )
            )
    return Content("\n").join(lines)


def render_file_menu(matches: list[str]) -> Content:
    lines = [
        Content.from_markup(
            "● [b]@$path[/b]" if i == 0 else "[dim]○ @$path[/dim]",
            path=path,
        )
        for i, path in enumerate(matches)
    ]
    return Content("\n").join(lines)


def size_bar(model: ModelInfo, largest: int) -> str:
    """Markup for a small meter of the model's size on disk relative to the largest one."""
    if model.size is None or largest <= 0:
        return "[dim]" + "■" * BAR_CELLS + "[/dim]"
    filled = max(1, round(BAR_CELLS * model.size / largest))
    return "■" * filled + "[dim]" + "■" * (BAR_CELLS - filled) + "[/dim]"


class ModelPicker(Vertical):
    """Search and pick a model. Posts Chosen or Closed; the app removes it."""

    VISIBLE_ROWS = 8

    BINDINGS = [
        Binding("up", "move(-1)", show=False),
        Binding("down", "move(1)", show=False),
        Binding("pageup", "move(-8)", show=False),
        Binding("pagedown", "move(8)", show=False),
        Binding("escape", "close", show=False),
    ]

    class Chosen(Message):
        def __init__(self, model: str) -> None:
            super().__init__()
            self.model = model

    class Closed(Message):
        pass

    def __init__(self, current: str, *, id: str | None = None) -> None:
        super().__init__(id=id)
        self.current = current
        self.models: list[ModelInfo] = []
        self.shown: list[ModelInfo] = []
        self.index = 0
        self.top = 0
        self.message = "loading models…"

    def compose(self) -> ComposeResult:
        with Horizontal(id="picker-search"):
            yield Static("/", id="picker-slash")
            yield Input(placeholder="Type to search", id="picker-input", compact=True)
        yield Static("", id="picker-list")
        yield Static("", id="picker-gauge")
        yield Static("", id="picker-details")
        yield Static(
            Content.from_markup(
                "[$success]●[/] [dim]in use     ☁ cloud (runs on ollama.com)[/dim]"
            ),
            id="picker-legend",
        )
        yield Static(
            Content.from_markup("[dim]↑↓ select · type to filter · ↵ confirm · esc cancel[/dim]"),
            id="picker-keys",
        )

    def on_mount(self) -> None:
        self.query_one("#picker-input", Input).focus()
        self._redraw()

    # ── data ────────────────────────────────────────────────────────────

    def set_models(self, models: list[ModelInfo]) -> None:
        if not any(same_model(m.name, self.current) for m in models):
            models = [ModelInfo(name=self.current), *models]
        self.models = models
        self.message = ""
        self._filter("")
        self.index = next(
            (i for i, m in enumerate(self.shown) if same_model(m.name, self.current)), 0
        )
        self._redraw()

    @property
    def selected(self) -> ModelInfo | None:
        return self.shown[self.index] if 0 <= self.index < len(self.shown) else None

    def _filter(self, query: str) -> None:
        query = query.strip().lower()
        self.shown = [m for m in self.models if query in m.name.lower()]
        self.index = 0
        self.top = 0

    # ── events ──────────────────────────────────────────────────────────

    @on(Input.Changed, "#picker-input")
    def _changed(self, event: Input.Changed) -> None:
        event.stop()
        self._filter(event.value)
        self._redraw()

    @on(Input.Submitted, "#picker-input")
    def _submitted(self, event: Input.Submitted) -> None:
        event.stop()
        model = self.selected
        if model is not None:
            self.post_message(self.Chosen(model.name))
        elif event.value.strip():
            # Not in the list (another provider, or not pulled yet): use the typed name.
            self.post_message(self.Chosen(event.value.strip()))

    def action_move(self, step: int) -> None:
        if not self.shown:
            return
        self.index = max(0, min(len(self.shown) - 1, self.index + step))
        self._redraw()

    def action_close(self) -> None:
        self.post_message(self.Closed())

    # ── drawing ─────────────────────────────────────────────────────────

    def _redraw(self) -> None:
        self.query_one("#picker-list", Static).update(self._list())
        model = self.selected
        largest = max((m.size or 0 for m in self.models), default=0)
        self.query_one("#picker-gauge", Static).update(self._gauge(model, largest))
        self.query_one("#picker-details", Static).update(self._details(model))

    def _list(self) -> Content:
        if self.message:
            return Content.from_markup("[dim]$m[/dim]", m=self.message)
        if not self.shown:
            return Content.from_markup(
                "[dim]no matching models — Enter uses the name you typed[/dim]"
            )
        rows = self.VISIBLE_ROWS
        if self.index < self.top:
            self.top = self.index
        elif self.index >= self.top + rows:
            self.top = self.index - rows + 1
        largest = max((m.size or 0 for m in self.models), default=0)
        lines = [Content.from_markup("[dim]↑ more above[/dim]" if self.top > 0 else "")]
        for i, model in enumerate(self.shown[self.top : self.top + rows], self.top):
            lines.append(self._row(model, i == self.index, largest))
        below = self.top + rows < len(self.shown)
        lines.append(Content.from_markup("[dim]↓ more below[/dim]" if below else ""))
        return Content("\n").join(lines)

    def _row(self, model: ModelInfo, selected: bool, largest: int) -> Content:
        name = _pad(model.label, NAME_COLUMN)
        size = "☁ cloud" if model.cloud else format_size(model.size)
        caps = " · ".join(model.capabilities)
        in_use = "  [$success]● in use[/]" if same_model(model.name, self.current) else ""
        if selected:
            markup = f"[b]❯ $name[/b] {size_bar(model, largest)}  [b]$size[/b]  $caps{in_use}"
        else:
            markup = (
                f"[dim]·[/dim] $name {size_bar(model, largest)}  [dim]$size  $caps[/dim]{in_use}"
            )
        return Content.from_markup(markup, name=name, size=_pad(size, 9), caps=caps)

    def _gauge(self, model: ModelInfo | None, largest: int) -> Content:
        if model is None or model.size is None or largest <= 0:
            return Content.from_markup("[dim]" + "─" * GAUGE_WIDTH + "[/dim]")
        knob = round((GAUGE_WIDTH - 1) * model.size / largest)
        return Content.from_markup(
            "─" * knob + "●" + "[dim]" + "─" * (GAUGE_WIDTH - 1 - knob) + "[/dim]"
        )

    def _details(self, model: ModelInfo | None) -> Content:
        if model is None:
            return Content("")
        columns = [
            ("Size", "cloud" if model.cloud else format_size(model.size) or "—"),
            ("Parameters", model.parameters or "—"),
            ("Quantization", model.quantization or "—"),
            ("Context", f"{model.context:,}" if model.context else "—"),
        ]
        labels = "".join(_pad(label, DETAIL_COLUMN) for label, _ in columns)
        values = "".join(_pad(value, DETAIL_COLUMN) for _, value in columns)
        return Content.from_markup("[dim]$labels[/dim]\n$values", labels=labels, values=values)
