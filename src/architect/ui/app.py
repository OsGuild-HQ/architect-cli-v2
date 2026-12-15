"""The Textual application: transcript, input, file tree, and agent wiring.

Threading model: the agent runs on a worker thread. Text deltas go into a
locked buffer that a UI timer drains (no cross-thread call per token). Every
structural change (new response segment, tool line, notice, finish) is
marshalled with `call_from_thread`, so widgets are only touched on the UI loop.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.content import Content
from textual.reactive import reactive
from textual.theme import Theme
from textual.timer import Timer
from textual.widget import Widget
from textual.widgets import DirectoryTree, Static, TextArea

from architect.agent import Agent, AgentCallbacks, RunOutcome
from architect.config import ConfigFile, Settings
from architect.conversation import Conversation
from architect.files import AccessPolicy, IgnoreMatcher, ProjectFiles
from architect.llm import LLM, ChatClient, ToolCall, make_client
from architect.logs import log
from architect.models import ModelInfo, list_models, short_name
from architect.prompts import SYSTEM_PROMPT
from architect.references import current_query, expand_references, match_files
from architect.sessions import DisplayItem, LoadedSession, Session, SessionStore
from architect.tools.executor import ToolExecutor, ToolResult
from architect.ui.banner import HELP_TEXT, banner, git_branch
from architect.ui.commands import Command, find_command, match_commands
from architect.ui.menus import ModelPicker, render_command_menu, render_file_menu
from architect.ui.question_modal import QuestionModal
from architect.ui.widgets import ChatInput, CopyableMarkdown, CopyableStatic, ProjectTree

# Black and white; colour is kept for meaning only (success, warning, error).
THEME = Theme(
    name="architect",
    primary="#ffffff",
    secondary="#8a8a8a",
    accent="#ffffff",
    success="#5fd787",
    warning="#e5c07b",
    error="#ff6b6b",
    foreground="#d4d4d4",
    background="#000000",
    surface="#000000",
    panel="#1c1c1c",
    dark=True,
    variables={
        "scrollbar": "#262626",
        "scrollbar-hover": "#3a3a3a",
        "scrollbar-active": "#5a5a5a",
        "scrollbar-background": "#000000",
        "scrollbar-background-hover": "#000000",
        "scrollbar-background-active": "#000000",
        "scrollbar-corner-color": "#000000",
        "block-cursor-background": "#ffffff",
        "block-cursor-foreground": "#000000",
        "input-cursor-background": "#ffffff",
        "input-cursor-foreground": "#000000",
        "input-selection-background": "#ffffff 25%",
        "footer-key-foreground": "#ffffff",
    },
)

SPINNER_FRAMES = "⣾⣽⣻⢿⡿⣟⣯⣷"
TICK_SECONDS = 0.08
SHOW_CLOCK_AFTER = 3  # seconds
MAX_COMPLETIONS = 5
PLACEHOLDER = "Ask about your code  ·  / for commands  ·  @ to attach a file"


class StreamBuffer:
    """Text deltas written by the worker thread, drained by the UI timer."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._content: list[str] = []
        self._thinking: list[str] = []

    def add_content(self, delta: str) -> None:
        with self._lock:
            self._content.append(delta)

    def add_thinking(self, delta: str) -> None:
        with self._lock:
            self._thinking.append(delta)

    def take(self) -> tuple[str, str]:
        with self._lock:
            content, thinking = "".join(self._content), "".join(self._thinking)
            self._content.clear()
            self._thinking.clear()
        return content, thinking


@dataclass
class Segment:
    """One streamed model response on screen."""

    spinner: Static
    thinking: CopyableStatic
    body: CopyableMarkdown
    has_content: bool = False
    has_thinking: bool = False
    started: float = 0.0


class ArchitectApp(App[None]):
    TITLE = "ARCHITECT"
    CSS_PATH = "styles.tcss"

    BINDINGS = [
        Binding("escape", "cancel", "Cancel"),
        Binding("ctrl+c", "interrupt", "Cancel / Quit", show=False, priority=True),
        Binding("ctrl+b", "toggle_sidebar", "Files"),
        Binding("ctrl+l", "clear_chat", "New chat"),
    ]

    is_streaming: reactive[bool] = reactive(False)

    def __init__(
        self,
        *,
        settings: Settings,
        root: Path,
        store: SessionStore,
        config_file: ConfigFile | None = None,
        resume: LoadedSession | None = None,
        client: ChatClient | None = None,
        warnings: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.settings = settings
        self.root = root.resolve()
        self.store = store
        self.config_file = config_file
        self.startup_warnings = list(warnings or [])
        self.quit_hint: str | None = None
        self.register_theme(THEME)

        self.policy = AccessPolicy(self.root, IgnoreMatcher(self.root), settings.allow_secret_files)
        self.files = ProjectFiles(self.root, self.policy)
        self._buffer = StreamBuffer()
        self._segment: Segment | None = None
        self._last_tool_line: Static | None = None
        self._last_tool_text = ""
        self._status = "thinking"
        self._spinner_index = 0
        self._tick_timer: Timer | None = None
        self._ctrl_c_armed = False
        self._banner: Static | None = None
        self._active_theme = settings.theme
        self._branch = git_branch(self.root)
        self._menu_index = 0
        self._menu_dismissed: str | None = None  # input text the user closed the menu on
        self._picker: ModelPicker | None = None
        self._status_context = ""

        if resume is not None:
            session = Session(resume.path, resume.id)
            conversation = resume.conversation
            self._resume_display: list[DisplayItem] = resume.display
        else:
            session = store.create(
                root_path=self.root, model=settings.model, base_url=settings.base_url
            )
            conversation = Conversation()
            self._resume_display = []

        self.agent = Agent(
            settings=settings,
            llm=LLM(client if client is not None else make_client(settings), settings),
            conversation=conversation,
            session=session,
            make_executor=self._make_executor,
            callbacks=AgentCallbacks(
                on_status=lambda text: self._from_worker(self._set_status, text),
                on_segment=lambda: self._from_worker(self._start_segment),
                on_content=self._buffer.add_content,
                on_thinking=self._buffer.add_thinking,
                on_tool_call=lambda call, desc: self._from_worker(self._show_tool_call, desc),
                on_tool_result=self._tool_result_from_worker,
                on_notice=lambda text: self._from_worker(self._show_notice, text),
            ),
        )

    # ── layout ──────────────────────────────────────────────────────────

    def compose(self) -> ComposeResult:
        with Horizontal(id="layout"):
            with Vertical(id="sidebar"):
                yield ProjectTree(self.root, policy=self.policy, id="tree")
            with Vertical(id="main"):
                yield VerticalScroll(id="chat")
                with Vertical(id="bottom"):
                    with Horizontal(id="input-row"):
                        yield Static("❯", id="prompt-mark")
                        yield ChatInput(
                            id="msg-input",
                            menu_keys=self._handle_input_key,
                            placeholder=PLACEHOLDER,
                            compact=True,
                            highlight_cursor_line=False,
                        )
                    with Horizontal(id="status"):
                        yield Static("", id="status-left")
                        yield Static("", id="status-right")
                    yield Static("", id="menu")

    def on_mount(self) -> None:
        if self.get_theme(self.settings.theme) is not None:
            self.theme = self.settings.theme
        else:
            self.theme = "architect"
        self._active_theme = self.theme
        self.theme_changed_signal.subscribe(self, self._on_theme_changed)
        self.query_one("#sidebar").display = self.settings.show_sidebar
        if self._resume_display:
            self._render_display(self._resume_display)
        else:
            self._show_banner()
        for warning in self.startup_warnings:
            self.notify(warning, severity="warning", timeout=6)
        self._update_status()
        self._refresh_menu()
        self._refresh_files()
        self.chat_input.focus()

    @property
    def chat(self) -> VerticalScroll:
        return self.query_one("#chat", VerticalScroll)

    @property
    def chat_input(self) -> ChatInput:
        return self.query_one("#msg-input", ChatInput)

    @property
    def menu(self) -> Static:
        return self.query_one("#menu", Static)

    # ── thread bridge ───────────────────────────────────────────────────

    def _call_ui(self, callback: Callable[..., Any], *args: Any) -> bool:
        """Run `callback` on the UI loop and wait for it. False if the app is gone."""
        try:
            self.call_from_thread(callback, *args)
            return True
        except RuntimeError:
            return False

    def _from_worker(self, callback: Callable[..., Any], *args: Any) -> None:
        self._call_ui(callback, *args)

    def _tool_result_from_worker(self, call: ToolCall, result: ToolResult) -> None:
        self._from_worker(self._show_tool_result, result)

    def _make_executor(self, cancelled: threading.Event) -> ToolExecutor:
        return ToolExecutor(
            policy=self.policy,
            files=self.files,
            cancelled=cancelled,
            ask=lambda question, options: self._ask_user(question, options, cancelled),
        )

    def _ask_user(
        self, question: str, options: list[str], cancelled: threading.Event
    ) -> str | None:
        """Blocking (worker thread): show the question modal and wait for an answer."""
        answered = threading.Event()
        box: list[str | None] = [None]

        def done(answer: str | None) -> None:
            box[0] = answer
            answered.set()

        def show() -> None:
            self.push_screen(QuestionModal(question, options), done)

        if not self._call_ui(show):
            return None
        while not answered.wait(0.1):
            if cancelled.is_set():
                self._from_worker(self._dismiss_question)
                answered.wait(1.0)
                return None
        return box[0]

    def _dismiss_question(self) -> None:
        if isinstance(self.screen, QuestionModal):
            self.screen.dismiss(None)

    # ── sending ─────────────────────────────────────────────────────────

    @on(ChatInput.Submitted)
    def _on_submitted(self, event: ChatInput.Submitted) -> None:
        self.submit(event.text)

    def submit(self, raw: str) -> None:
        text = raw.strip()
        if not text:
            return
        if self.is_streaming:
            self.notify("Still answering — press Esc to cancel first.", severity="warning")
            return
        name, _, argument = text.partition(" ")
        command = find_command(name) if text.startswith("/") else None
        self.chat_input.load_text("")
        if command is not None:
            self._run_command(command, argument.strip())
            return

        prompt, attachments = expand_references(text, self.policy, self.files.snapshot())
        self._hide_banner()
        self._mount(CopyableStatic(_quote(text), classes="message user"))
        for skipped in (a for a in attachments if not a.attached):
            self._show_notice(f"@{skipped.ref} not attached: {skipped.note}")
        refs = [a.ref for a in attachments if a.attached]

        self.is_streaming = True
        self._status = "thinking"
        self._tick_timer = self.set_interval(TICK_SECONDS, self._tick)
        self._run_agent(prompt, text, refs)

    @work(thread=True, exclusive=True, group="agent", exit_on_error=False)
    def _run_agent(self, prompt: str, display: str, refs: list[str]) -> None:
        try:
            outcome = self.agent.run(prompt, display, refs)
        except Exception as exc:  # a bug, not an API error: keep the UI usable
            log.exception("agent_crashed")
            outcome = RunOutcome(
                status="error", error=f"**Internal error:** {type(exc).__name__}: {exc}"
            )
        self._from_worker(self._finish_run, outcome)

    # ── streaming view (UI thread) ──────────────────────────────────────

    def _mount(self, widget: Widget) -> None:
        follow = self._at_bottom()
        self.chat.mount(widget)
        if follow:
            self.call_after_refresh(self.chat.scroll_end, animate=False)

    def _at_bottom(self) -> bool:
        chat = self.chat
        return chat.max_scroll_y == 0 or chat.scroll_y >= chat.max_scroll_y - 2

    async def _start_segment(self) -> None:
        await self._flush_stream()
        self._finalize_segment()
        segment = Segment(
            spinner=Static("", classes="spinner"),
            thinking=CopyableStatic("", classes="thinking"),
            body=CopyableMarkdown("", classes="message"),
            started=time.monotonic(),
        )
        segment.thinking.display = False
        segment.body.display = False
        self._mount(segment.spinner)
        self._mount(segment.thinking)
        self._mount(segment.body)
        self._segment = segment
        self._render_spinner()

    def _finalize_segment(self) -> None:
        segment = self._segment
        if segment is None:
            return
        segment.spinner.remove()
        if not segment.has_thinking:
            segment.thinking.remove()
        if not segment.has_content:
            segment.body.remove()
        self._segment = None

    async def _flush_stream(self) -> None:
        content, thinking = self._buffer.take()
        segment = self._segment
        if segment is None or not (content or thinking):
            return
        follow = self._at_bottom()
        if thinking:
            segment.has_thinking = True
            segment.thinking.display = True
            segment.thinking.set_text(segment.thinking.raw + thinking)
        if content:
            if not segment.has_content:
                segment.has_content = True
                segment.body.display = True
                segment.spinner.display = False
            await segment.body.append_text(content)
        if follow:
            self.call_after_refresh(self.chat.scroll_end, animate=False)

    async def _tick(self) -> None:
        await self._flush_stream()
        self._spinner_index += 1
        self._render_spinner()

    def _render_spinner(self) -> None:
        if self._segment is not None and self._segment.spinner.display:
            frame = SPINNER_FRAMES[self._spinner_index % len(SPINNER_FRAMES)]
            elapsed = int(time.monotonic() - self._segment.started)
            # Local models can be silent for minutes while they read the prompt;
            # the clock shows it is working, not stuck.
            clock = f"  {elapsed}s" if elapsed >= SHOW_CLOCK_AFTER else ""
            self._segment.spinner.update(f"{frame} {self._status}…{clock}")

    def _set_status(self, text: str) -> None:
        self._status = text
        self._render_spinner()

    async def _show_tool_call(self, description: str) -> None:
        await self._flush_stream()
        self._finalize_segment()
        self._last_tool_text = description
        line = Static(_tool_line(description), classes="tool-line")
        self._last_tool_line = line
        self._mount(line)

    def _show_tool_result(self, result: ToolResult) -> None:
        line = self._last_tool_line
        if line is None:
            return
        base = _tool_line(self._last_tool_text)
        if result.is_error:
            detail = result.content.splitlines()[0] if result.content else "failed"
            mark = Content.from_markup("  [$error]✗ $detail[/]", detail=detail[:100])
        else:
            mark = Content.from_markup("  [$success]✓[/]")
        line.update(base + mark)

    def _show_notice(self, text: str) -> None:
        self._mount(Static(Content.from_markup("[$warning]⚠[/] $t", t=text), classes="note"))

    def _show_info(self, text: str) -> None:
        self._mount(Static(text, classes="info", markup=False))

    async def _finish_run(self, outcome: RunOutcome) -> None:
        await self._flush_stream()
        self._finalize_segment()
        if self._tick_timer is not None:
            self._tick_timer.stop()
            self._tick_timer = None
        if outcome.status == "cancelled":
            self._show_info("cancelled")
        elif outcome.status == "error":
            self._mount(
                CopyableMarkdown(outcome.error or "Unknown error", classes="message error-message")
            )
        elif not outcome.text.strip():
            self._show_notice("the model returned an empty response")
        self.is_streaming = False
        self._update_status()
        self.files.invalidate()
        self._refresh_files()
        self.chat_input.focus()

    # ── transcript helpers ──────────────────────────────────────────────

    def _render_display(self, items: list[DisplayItem]) -> None:
        for item in items:
            if item.kind == "user":
                self.chat.mount(CopyableStatic(_quote(item.text), classes="message user"))
            elif item.kind == "assistant":
                if item.thinking:
                    self.chat.mount(CopyableStatic(item.thinking, classes="thinking"))
                if item.text:
                    self.chat.mount(CopyableMarkdown(item.text, classes="message"))
            elif item.kind == "tool":
                self.chat.mount(Static(_tool_line(item.text), classes="tool-line"))
        self.chat.mount(
            Static(f"resumed session {self.agent.session.id}", classes="info", markup=False)
        )
        self.call_after_refresh(self.chat.scroll_end, animate=False)

    def _show_banner(self) -> None:
        self._banner = Static(banner(self.root, self._branch), classes="banner")
        self.chat.mount(self._banner)

    def _hide_banner(self) -> None:
        if self._banner is not None:
            self._banner.remove()
            self._banner = None

    def _update_status(self) -> None:
        estimate = self.agent.conversation.estimated_tokens(SYSTEM_PROMPT)
        context = f"ctx ~{estimate:,}/{self.settings.max_context_tokens:,}"
        used = (
            f"{self.agent.total_usage.total:,} tokens used"
            if self.agent.total_usage is not None
            else ""
        )
        parts = [self.settings.model, context, *([used] if used else [])]
        self.sub_title = " · ".join([*parts, f"session {self.agent.session.id}"])
        self._status_context = " · ".join([context, *([used] if used else [])])
        self._render_status()

    def _render_status(self) -> None:
        if not self.is_mounted:
            return
        left = Content.from_markup(
            "[b]$model[/b]   [dim]$context[/dim]",
            model=short_name(self.settings.model),
            context=self._status_context,
        )
        kind, _ = self._menu_state()
        if kind == "commands":
            right = "tab next · shift+tab prev · ↵ accept · esc close"
        elif kind == "files":
            right = "tab complete · esc close"
        elif self.is_streaming:
            right = "esc cancel"
        else:
            right = "/ commands · @ files · ctrl+b tree"
        self.query_one("#status-left", Static).update(left)
        self.query_one("#status-right", Static).update(
            Content.from_markup("[dim]$r[/dim]", r=right)
        )

    def watch_is_streaming(self) -> None:
        self._render_status()

    # ── commands ────────────────────────────────────────────────────────

    def _run_command(self, command: Command, argument: str) -> None:
        if command.action == "help":
            self._hide_banner()
            self._mount(CopyableStatic(HELP_TEXT, classes="message"))
        elif command.action == "quit":
            self._quit()
        elif command.action == "files":
            self.action_toggle_sidebar()
        elif self.is_streaming:
            self.notify("Still answering — press Esc to cancel first.", severity="warning")
        elif command.action == "clear":
            self.action_clear_chat()
        elif command.action == "model":
            if argument:
                self._set_model(argument)
            else:
                self._open_model_picker()

    def _set_model(self, name: str) -> None:
        name = short_name(name)
        self.settings = replace(self.settings, model=name)
        self.agent.settings = self.settings
        self.agent.llm.settings = self.settings
        if self.config_file is not None:
            self.config_file.update(model=name)
        note = "saved as default" if self.config_file is not None else "for this session"
        if os.environ.get("OPENAI_MODEL"):
            note += "; OPENAI_MODEL still wins at the next start"
        self._mount(
            Static(
                Content.from_markup("[dim]model →[/dim] [b]$m[/b]  [dim]$n[/dim]", m=name, n=note),
                classes="info",
            )
        )
        log.info("model_switched model=%s", name)
        self._update_status()

    # ── /model picker ───────────────────────────────────────────────────

    def _open_model_picker(self) -> None:
        if self._picker is not None:
            return
        self._picker = ModelPicker(self.settings.model, id="model-picker")
        self.query_one("#bottom").mount(self._picker)
        self.query_one("#status").display = False
        self.menu.display = False
        self._load_models()

    @work(thread=True, exclusive=True, group="models", exit_on_error=False)
    def _load_models(self) -> None:
        models = list_models(self.agent.llm.client, self.settings.base_url)
        self._from_worker(self._models_loaded, models)

    def _models_loaded(self, models: list[ModelInfo]) -> None:
        if self._picker is not None:
            self._picker.set_models(models)

    @on(ModelPicker.Chosen)
    def _model_chosen(self, event: ModelPicker.Chosen) -> None:
        self._close_picker()
        self._set_model(event.model)

    @on(ModelPicker.Closed)
    def _picker_closed(self) -> None:
        self._close_picker()

    def _close_picker(self) -> None:
        if self._picker is not None:
            self._picker.remove()
            self._picker = None
        self.query_one("#status").display = True
        self._refresh_menu()
        self.chat_input.focus()

    # ── files & completion ──────────────────────────────────────────────

    @work(thread=True, exclusive=True, group="files", exit_on_error=False)
    def _refresh_files(self) -> None:
        self.files.refresh()

    def _completion(self) -> tuple[tuple[int, int], tuple[int, int], list[str]] | None:
        row, column = self.chat_input.cursor_location
        line = self.chat_input.get_text_range((row, 0), (row, column))
        query = current_query(line)
        if query is None:
            return None
        start, text = query
        return (
            (row, start),
            (row, column),
            match_files(text, self.files.snapshot(), MAX_COMPLETIONS),
        )

    def _complete(self) -> bool:
        found = self._completion()
        if found is None or not found[2]:
            return False
        start, end, matches = found
        replacement = f"@{matches[0]} "
        self.chat_input.replace(replacement, start, end)
        self.chat_input.move_cursor((start[0], start[1] + len(replacement)))
        return True

    def _menu_state(self) -> tuple[str, list[Any]]:
        """What the menu under the input shows: ("commands", [...]), ("files", [...]) or none."""
        if not self.is_mounted or self._picker is not None:
            return "", []
        text = self.chat_input.text
        if text == self._menu_dismissed:
            return "", []
        commands = match_commands(text)
        if commands:
            return "commands", commands
        found = self._completion()
        if found is not None and found[2]:
            return "files", found[2]
        return "", []

    def _refresh_menu(self) -> None:
        kind, items = self._menu_state()
        if kind == "commands":
            self._menu_index %= len(items)
            self.menu.update(render_command_menu(items, self._menu_index))
        elif kind == "files":
            self.menu.update(render_file_menu(items))
        else:
            self._menu_index = 0
            found = self._completion() if self._picker is None else None
            if found is not None and not found[2]:
                hint = "indexing files…" if not self.files.snapshot() else "no matching files"
                self.menu.update(Content.from_markup("[dim]$h[/dim]", h=hint))
            else:
                self.menu.update("")
        self.menu.display = self._picker is None and bool(str(self.menu.content))
        self._render_status()

    def _handle_input_key(self, key: str) -> bool:
        """Menu keys from the input. True when the menu used the key."""
        kind, items = self._menu_state()
        if kind == "commands":
            if key in ("tab", "down"):
                self._menu_index = (self._menu_index + 1) % len(items)
            elif key in ("shift+tab", "up"):
                self._menu_index = (self._menu_index - 1) % len(items)
            elif key == "enter":
                command = items[self._menu_index]
                self._menu_index = 0
                self.submit(command.name)
                return True
            elif key == "escape":
                self._menu_dismissed = self.chat_input.text
            self._refresh_menu()
            return True
        if kind == "files":
            if key == "tab":
                return self._complete()
            if key == "escape":
                self._menu_dismissed = self.chat_input.text
                self._refresh_menu()
                return True
        return False

    @on(TextArea.Changed, "#msg-input")
    @on(TextArea.SelectionChanged, "#msg-input")
    def _update_menu(self) -> None:
        if self.chat_input.text != self._menu_dismissed:
            self._menu_dismissed = None
        self._refresh_menu()

    @on(DirectoryTree.FileSelected)
    def _on_file_selected(self, event: DirectoryTree.FileSelected) -> None:
        rel = self.policy.relative(Path(event.path)) or str(event.path)
        line = self.chat_input.get_text_range(
            (self.chat_input.cursor_location[0], 0), self.chat_input.cursor_location
        )
        prefix = "" if not line or line.endswith((" ", "\n")) else " "
        self.chat_input.insert(f"{prefix}@{rel} ")
        self.chat_input.focus()

    # ── actions ─────────────────────────────────────────────────────────

    def action_cancel(self) -> None:
        if self.is_streaming:
            self.agent.cancel()
            self._set_status("cancelling")

    def action_interrupt(self) -> None:
        if self.is_streaming:
            self.action_cancel()
            return
        if self._ctrl_c_armed:
            self._quit()
            return
        self._ctrl_c_armed = True
        self.notify("Press Ctrl+C again to quit", timeout=1.5)
        self.set_timer(1.5, self._disarm_ctrl_c)

    def _disarm_ctrl_c(self) -> None:
        self._ctrl_c_armed = False

    def action_toggle_sidebar(self) -> None:
        sidebar = self.query_one("#sidebar")
        sidebar.display = not sidebar.display
        if self.config_file is not None:
            self.config_file.update(show_sidebar=bool(sidebar.display))

    def action_clear_chat(self) -> None:
        if self.is_streaming:
            self.notify(
                "Cancel the current response before starting a new chat.", severity="warning"
            )
            return
        if len(self.agent.conversation) or self.agent.conversation.summary:
            self.agent.clear()
        self.chat.remove_children()
        self._banner = None
        self._segment = None
        self._show_banner()
        self._update_status()

    async def action_quit(self) -> None:
        self._quit()

    def on_unmount(self) -> None:
        # However the app exits, stop the worker: an open question or a stream
        # would otherwise keep its thread (and the process) alive.
        self.agent.cancel()

    def _quit(self) -> None:
        if self.is_streaming:
            self.agent.cancel()
        if self.agent.session.exists:
            self.quit_hint = f"Resume with: architect --resume {self.agent.session.id}"
        self.exit()

    def _on_theme_changed(self, theme: Theme) -> None:
        # The signal also fires for the theme applied at startup; only persist real changes.
        if theme.name == self._active_theme:
            return
        self._active_theme = theme.name
        if self.config_file is not None:
            self.config_file.update(theme=theme.name)


def _quote(text: str) -> str:
    return "\n".join(f"❯ {line}" if line else "❯" for line in text.splitlines())


def _tool_line(description: str) -> Content:
    return Content.from_markup("[dim]→ $d[/dim]", d=description)
