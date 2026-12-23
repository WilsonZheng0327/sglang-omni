#!/usr/bin/env python3
"""Moves SGLive (examples/sglive) to the new file layout. Run it in a checkout that still has the old layout:

    python split.py path/to/checkout

It only moves code. It also works on a branch that adds some: a definition it does not know goes to the file that uses
it, or stays with the definition above it.
"""
import ast
import collections
import re
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve() / "examples" / "sglive"

# Files that move as they are.
MOVES = {
    "gateway/bar.py": "gateway/bar/state.py",
    "gateway/bar_confirmation.py": "gateway/bar/confirmation.py",
    "gateway/bar_image.py": "gateway/bar/image.py",
    "gateway/bar_macos.py": "gateway/bar/macos.py",
    "gateway/bar_pointer.py": "gateway/bar/pointer.py",
    "gateway/bar_subtitle.py": "gateway/bar/subtitle.py",
    "gateway/bar_windows.py": "gateway/bar/windows.py",
    "gateway/accessibility.py": "gateway/desktop/accessibility.py",
    "gateway/macos.py": "gateway/desktop/macos.py",
    "gateway/macos_input.py": "gateway/desktop/macos_input.py",
    "gateway/desktop.py": "gateway/desktop/windows.py",
    "gateway/uia.py": "gateway/desktop/uia.py",
    "gateway/click_review.py": "gateway/executor/click_review.py",
    "gateway/listen_ahead.py": "gateway/session/listen_ahead.py",
    "gateway/memory.py": "gateway/session/memory.py",
}

# module -> (docstring, mixin class or None, mixin docstring, names). A name is a definition or Class.method.
EXECUTOR = {
    "options": ("What the launch arguments and the environment choose for the executor.", None, None,
        "DESKTOP MACOS VIEWPORT STYLE NOTES"),
    "prompts": ("What the executor's model is told: the rules, the action lines and the tools.", None, None,
        "COMPUTER SHORTCUTS GRID_COORDS COMMUNICATION_RULES LINE_RULES BROWSER_LINES DESKTOP_LINES NO_ACTION_NOTE NOTE_PLACE "
        "NOTE_LINES NOTE_RULE CALLS_PER_STEP MAX_LINES BATCH_RULE SYSTEM_PROMPT TOOLS_PROMPT DESKTOP_PROMPT XY DRAG_END_XY tool TOOLS "
        "DESKTOP_RULES uses_pixel_coordinates pixel_coords_sentence tools_prompt tools_definitions"),
    "requests": ("The parts of a Chat Completions request.", None, None,
        "LINE_MAX_TOKENS REASONING_TOKENS executor_headers with_reasoning LineImages line_body data_url request_key sse_payload"),
    "prefill": ("Sends the next step's request early, while a click settles.", None, None,
        "PREFILL PREFILL_AT_S LOADS_TIMEOUT_S LOAD_COUNTS DRAFT finished FramePrefill"),
    "actions": ("Reads the model's replies into actions.", None, None,
        "ENDS_STEP TOOL_CALL TOOL_PARAMETER EXECUTOR_PARAMETERS parse_tool_call LINE_COMMANDS COPIED_NAME DRAG_CONTROL_LINE "
        "DRAG_COORDINATES_LINE is_command POINT_LINE "
        "THOUSANDS split_point parse_action RISKY RISKY_KEY ACTIVATE_KEY presses_focused AIMED same_action"),
    "screen": ("Compares screenshots and words what the model is told about them.", None, None,
        "REPEATED_BATCHES ScreenSample CHANGED_LEVELS CHANGED_PIXELS SMALL_CHANGE_REPEATS looks_same small_change "
        "sequence_feedback no_effect FIELD_NOTE OPENING_NOTE STOPPED_NOTE OPEN_NOTE"),
    "targets": ("Finds the control that a click names, and tells whether it is still the same one.", None, None,
        "GENERIC BOXES KINDS CONTAINERS NAME_WORD name_words name_kind hits_named has_word changed_under same_target "
        "control_key"),
    "page_scripts": ("The JavaScript that reads and marks the page.", None, None,
        "MARK_JS CONTROLS ROW_TEXT CONTROL_TEXT DESCRIBE_JS SNAP_JS CONTROL_JS LAYOUT_JS IN_PLACE_JS INNERMOST_JS "
        "BUTTONS ROLES PRESSED_JS OWN_NAMES_JS FOCUSED_FIELD_JS SUBMITS TEXT_INPUTS"),
    "tabs": ("The browser tabs the executor works in.", None, None, "Tabs"),
    "model": ("Asks the model for the next actions.", "ModelCalls", "The part of the executor that talks to the model.",
        "pixel_to_grid Executor.pixel_coordinates Executor.line_system_prompt Executor.tool_line KEPT_SCREENSHOTS KEPT_TURNS Executor.request Executor.ask_tools_model Executor.ask_model Executor.ask_for_action "
        "Executor.step_text Executor.step_request Executor.deltas Executor.read_chunk Executor.read_text "
        "Executor.read_action Executor.clarified_task Executor.from_pixels"),
    "checks": ("Checks that an action still lands where the model aimed, and asks before a risky one.", "PageChecks",
        "The part of the executor that looks before it acts.",
        "SNAP_RADIUS_PX Unanswered Executor.resolve_control Executor.snap Executor.is_risky Executor.innermost "
        "Executor.read_pressed Executor.read_target Executor.allowed Executor.answered Executor.held Executor.release "
        "Executor.reading Executor.focused Executor.read_focus Executor.left_field Executor.laid_out Executor.place "
        "Executor.listed_place Executor.moved_on Executor.pixel Executor.expected_round"),
    "browser": ("Takes screenshots, and clicks and types in the page.", "BrowserActions",
        "The part of the executor that sees and acts.",
        "CLICK_MARK SETTLE_S released_on_cancel BROWSER_ARROWS normalize_shortcut Executor.stop_loading Executor.screenshot Executor.enter_text "
        "Executor.mark Executor.execute Executor.wait_still Executor.prefilling Executor.screen_note Executor.settle"),
    "executor": ("Runs one request: screenshot, a few actions, look again.", None, None,
        "MAX_STEPS SKIPS_IN_A_ROW DUMP_DIR DUMP_COUNTER IGNORED REVIEW_REPEAT CLICK_SEQUENCE_HINT SENT_NOTE Emit "
        "Confirm Ask StepMetric Executor Executor.<fields> Executor.__post_init__ Executor.page Executor.run main"),
}
SESSION = {
    "options": ("The model servers and other launch options that several parts of a session read.", None, None,
        "ROOT EXECUTOR_URL EXECUTOR_MODEL EXECUTOR_REASONING VISION_MODEL VISION_URL VISION_REASONING ASR_URL ASR_MODEL "
        "FRONT_WS VOCABULARY"),
    "phrases": ("Spoken phrases that need no model: stop, yes, and dictation on and off.", None, None,
        "STOP_WORDS STOP_SENTENCE MISHEARD_STOP YES_WORDS QUESTION_FILLER QUESTION_REPLACEMENT DICTATION_NAMES "
        "DICTATION_PAUSE DICTATION_TAIL_WORDS DICTATION_SEPARATOR DICTATION_ON DICTATION_OFF only_vocabulary is_stop"),
    "speech": ("Finds utterances in the microphone audio and transcribes them.", "Speech",
        "The part of the gateway that listens.",
        "MIC_RATE VAD_RMS NOISE_WINDOW_CHUNKS NOISE_QUIETEST_CHUNKS SPEECH_START_TO_NOISE_RATIO "
        "SPEECH_CONTINUE_TO_NOISE_RATIO VAD_SILENCE_S VAD_TRACE VAD_EARLY_S MAX_CARRIED_BYTES trace Gateway.drop_speech Gateway.hold "
        "Gateway.release Gateway.transcribe_carried Gateway.transcribe Gateway.on_mic"),
    "routing": ("Decides what an utterance means and starts it.", "Routing",
        "The part of the gateway that turns words into a task, a key press or dictation.",
        "SPECULATE Gateway.start_text Gateway.make_executor Gateway.begin_task Gateway.handle_utterance "
        "Gateway.commit_transcript Gateway.route_utterance Gateway.look_task Gateway.revision_note Gateway.dictate "
        "Gateway.fast"),
    "questions": ("Asks the user to confirm an action or to answer the model's question.", "Questions",
        "The part of the gateway that waits for the user's answers.",
        "Gateway.ask_confirm Gateway.current_question_id Gateway.cancel_question Gateway.owns_question Gateway.ask_user "
        "Gateway.answer_question"),
    "bar_control": ("Starts the status bar and handles its buttons and text field.", "BarControl",
        "The part of the gateway that runs the status bar.",
        "BAR_MODULE Gateway.start_bar Gateway.bar_is_available Gateway.schedule_bar_exit Gateway.handle_bar_exit "
        "Gateway.set_composing Gateway.schedule_bar_command Gateway.submit_bar_text Gateway.submit_bar_reply "
        "Gateway.on_input Gateway.handle_bar_command Gateway.receive_mic_state Gateway.close_bar"),
    "front": ("The optional realtime voice, and the screen frames for it and the page.", "Front",
        "The part of the gateway that talks to the realtime voice.",
        "FRONT_FRAME_PERIOD_S MAX_CANCELLED_RESPONSES FRONT_INSTRUCTIONS Gateway.remember_cancelled_response "
        "Gateway.front_send Gateway.close_front Gateway.front_loop Gateway.frame_loop"),
    "gateway": ("One session: its clients, its task and its memory.", None, None,
        "SESSION_LOG MEMORY_RECENT_EVENTS MEMORY_BUDGET_CHARACTERS Gateway Gateway.__init__ Gateway.broadcast "
        "Gateway.record Gateway.summary Gateway.on_executor_event Gateway.stop"),
    # The rest stays in gateway/server.py.
    "../server": (None, None, None,
        "START_URL STATUS_BAR HEADED NATIVE_CLIENT BAR_PACKAGES gateway lifespan app index metrics loopback_peer "
        "loopback_name own_page local_client DUPLICATE_PAGE client_socket"),
}
SPLITS = {"executor": ("gateway/executor.py", "gateway.executor", EXECUTOR, "Executor"),
          "session": ("gateway/server.py", "gateway.session", SESSION, "Gateway")}
# From the files that import the fewest others to those that import the most.
LAYERS = {
    "executor": "options page_scripts prompts requests prefill actions screen targets tabs model checks browser executor".split(),
    "session": "options phrases speech questions bar_control front routing gateway ../server".split(),
}
LAYOUT = """The code is in `gateway/`:

* `server.py`: the web server and its WebSocket.
* `session/`: what one session does. Speech, spoken phrases, routing, questions, the status bar's buttons, the realtime voice, memory and listen-ahead each have a file.
* `executor/`: what one task does. Prompts, action parsing, screenshot comparison, page scripts, model calls, checks before an action, and clicking and typing each have a file. `executor.py` has the loop.
* `desktop/` and `bar/`: the parts for macOS and Windows.

"""
# Topic of docs/settings.md -> how its entries start in the README's list. An unknown entry follows the one above it.
SETTINGS = {
    "Models": ["`--executor-base-url`", "Set `EXECUTOR_API_KEY`", "`--vision-model`", "`--vision-base-url`",
               "`--vision-reasoning`", "`--executor-reasoning`", "The router accepts"],
    "Executor": ["Set `EXPLICIT_CLICK_COUNT=1`", "Set `SGLIVE_CLICK_SEQUENCE_HINT=1`", "Pass `--executor-style",
                 "Set `SGLIVE_REVIEW_REPEAT=1`", "Pass `--executor-notes`"],
    "Speed": ["Set `EXECUTOR_PREFILL=1`", "Set `EXECUTOR_DRAFT=1`", "Set `SPECULATE=1`", "Set `LISTEN_AHEAD=1`"],
    "Voice": ["`--vad-rms`"],
    "Screen, logs and the rest": ["Pass `--desktop`", "`--asr-base-url`", "`--session-log-dir`"],
}
# The few lines that name a place.
EDITS = [
    ("Path(__file__).parent.parent / \"testpage\"", "Path(__file__).parents[2] / \"testpage\"", "gateway/executor/executor.py"),
    ("ROOT = Path(__file__).parent.parent\n", "ROOT = Path(__file__).parents[2]\n", "gateway/session/options.py"),
    ('"gateway.bar_macos"', '"gateway.bar.macos"', "gateway/session/bar_control.py"),
    ('"gateway.bar_windows"', '"gateway.bar.windows"', "gateway/session/bar_control.py"),
    ('Path(server.__file__).with_name("bar_windows.py")', 'Path(server.__file__).parent / "bar" / "windows.py"',
     "tests/test_status_bar.py"),
    ("from gateway import executor\\n", "from gateway.executor import executor\\n", "tests/test_config.py"),
    ("from gateway import server\\n", "from gateway.session import gateway\\n", "tests/test_session_tasks.py"),
    ("print(server.SESSION_LOG.parent)", "print(gateway.SESSION_LOG.parent)", "tests/test_session_tasks.py"),
    ("""    def patch(self, target: object, name: str, value: object) -> None:
        patcher = patch.object(target, name, value, create=True)
        patcher.start()
        self.addCleanup(patcher.stop)
""", """    def patch(self, package: str, name: str, value: object) -> None:
        self.enterContext(patched(package, name, value))
""", "tests/test_listen_prefill.py"),
    ('setattr(gateway, "uia"', 'setattr(gateway.desktop, "uia"', "tests/test_desktop.py"),
    ("`gateway/executor.py`", "`gateway/executor/`", "README.md"),
    ("`gateway/memory.py`", "`gateway/session/memory.py`", "README.md"),
    ("`gateway/bar.py`", "`gateway/bar/`", "README.md"),
    ("## How it works\n", "## How it works\n\n" + LAYOUT, "README.md"),
    ("`gateway/uia.py`", "`gateway/desktop/uia.py`", "docs/RESULTS.md"),
    ("`gateway/memory.py`", "`gateway/session/memory.py`", "docs/RESULTS.md"),
]


PATCHING = '''"""Replaces a name in every module of the executor or of the session that uses it."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from types import ModuleType
from unittest.mock import patch

import pytest

PACKAGES = {
    "executor": ("gateway.executor.",),
    "session": ("gateway.session.", "gateway.server"),
}


def users(package: str, name: str) -> list[ModuleType]:
    """The modules that define or import the name; each has a copy of its own."""
    found = [
        module
        for path, module in sorted(sys.modules.items())
        if path.startswith(PACKAGES[package]) and hasattr(module, name)
    ]
    assert found, f"no module of {package} uses {name}"
    return found


def patch_all(
    monkeypatch: pytest.MonkeyPatch, package: str, name: str, value: object
) -> None:
    for module in users(package, name):
        monkeypatch.setattr(module, name, value)


@contextmanager
def patched(package: str, name: str, *args: object, **kwargs: object) -> Iterator[object]:
    first, *others = users(package, name)
    with ExitStack() as patches:
        value = patches.enter_context(patch.object(first, name, *args, **kwargs))
        for module in others:
            patches.enter_context(patch.object(module, name, value))
        yield value


@contextmanager
def patched_all(package: str, **values: object) -> Iterator[None]:
    with ExitStack() as patches:
        for name, value in values.items():
            patches.enter_context(patched(package, name, value))
        yield
'''


def dotted(path):
    return path.removesuffix(".py").replace("/", ".")


def read(path):
    data = (ROOT / path).read_bytes().decode()
    return data.replace("\r\n", "\n"), "\r\n" in data


def write(path, text, crlf=False):
    file = ROOT / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes((text.replace("\n", "\r\n") if crlf else text).encode())


def bound(node):
    """The names a statement defines."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [node.name]
    targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
    return [name.id for target in targets for name in ast.walk(target) if isinstance(name, ast.Name)]


def segments(nodes, lines, start, end):
    """Each statement with the comments above it."""
    for index, node in enumerate(nodes):
        yield node, "".join(lines[start:node.end_lineno])
        start = node.end_lineno
    assert not "".join(lines[start:end]).strip(), "".join(lines[start:end])


def used(text):
    names = set()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Name):
            names.add(node.id)
    return names


class Split:
    """One old module, cut into its new ones."""

    def __init__(self, key):
        self.path, self.package, self.spec, self.cls = SPLITS[key]
        self.key = key
        source, self.crlf = read(self.path)
        lines = source.splitlines(keepends=True)
        tree = ast.parse(source)
        self.home = {name: module for module, (_, _, _, names) in self.spec.items() for name in names.split()}
        self.imports = {}
        self.body = {module: [] for module in self.spec}
        self.methods = {module: [] for module in self.spec}
        nodes = list(tree.body)
        start = nodes[0].end_lineno
        nodes = nodes[1:]
        self.docstring = ast.get_docstring(tree)
        rest = []
        for node in nodes:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    name = alias.asname or alias.name.split(".")[0]
                    whole = f"import {alias.name}" if isinstance(node, ast.Import) else f"from {node.module} import {alias.name}"
                    self.imports.setdefault(name, []).append(whole + (f" as {alias.asname}" if alias.asname else ""))
                assert not [line for line in lines[start:node.lineno - 1] if line.strip()], "a comment above an import"
                start = node.end_lineno
            else:
                rest.append(node)
        # An import after the first definition would break the ranges below.
        assert all(isinstance(node, (ast.Import, ast.ImportFrom)) for node in nodes[: len(nodes) - len(rest)])
        for node in rest:
            if bound(node) == [self.cls]:
                self.place_new_methods(node)
        self.place_new(rest)
        current = None
        for node, text in segments(rest, lines, start, len(lines)):
            names = bound(node)
            if isinstance(node, ast.If) and "from gateway.macos import" in text:
                current = "../server"
            elif isinstance(node, ast.If) and "__main__" in text:
                current = "executor"
            elif names and names[0] in self.home:
                current = self.home[names[0]]
            elif names:
                print(f"  {names[0]} is new: it stays with the definition above it, in {self.file(current)}")
            for name in names:
                self.home[name] = current
            if names == [self.cls]:
                self.cut_class(node, lines, node.lineno - 1 - len(node.decorator_list), text)
            else:
                self.body[current].append(text)

    def place_new_methods(self, cls):
        current = self.home[self.cls]
        for child in cls.body:
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = f"{self.cls}.{child.name}"
                if name not in self.home:
                    self.home[name] = current
                    print(f"  {name} is new: it stays with the method above it, in {self.file(current)}")
                current = self.home[name]

    def place_new(self, nodes):
        """A new definition goes to the lowest file that uses it, which every other user may import from."""
        users = collections.defaultdict(set)
        for node in nodes:
            for name in bound(node)[:1]:
                parts = [(name, node)]
                if name == self.cls:
                    parts = [(f"{name}.{part.name}" if hasattr(part, "name") else name, part) for part in node.body]
                for user, part in parts:
                    for read_name in used(textwrap.dedent(ast.unparse(part))):
                        users[read_name].add(user)
        new = [name for node in nodes for name in bound(node)[:1] if name not in self.home]
        order = LAYERS[self.key]
        for _ in new:  # a new definition may only be used by another new one
            for name in new:
                homes = {self.home[user] for user in users[name] - {name} if user in self.home}
                if name.endswith("_JS") and self.key == "executor":
                    homes = {"page_scripts"}
                if homes and name not in self.home:
                    self.home[name] = min(homes, key=order.index)
                    print(f"  {name} is new: it goes to {self.file(self.home[name])}")

    def cut_class(self, node, lines, first, text):
        module = self.home[self.cls]
        mixins = [spec[1] for spec in self.spec.values() if spec[1]]
        for name, spec in self.spec.items():
            if spec[1]:
                self.home[spec[1]] = name
        head = text[: text.index(f"class {self.cls}:")] + f"class {self.cls}({', '.join(mixins)}):\n"
        parts, current = [head], module
        for child, body in segments(node.body, lines, node.lineno, node.end_lineno):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                current = self.home[f"{self.cls}.{child.name}"]
                (parts if current == module else self.methods[current]).append(body)
            else:
                parts.append(body)
        self.body[module].append("".join(parts))

    def file(self, module):
        return "gateway/server.py" if module == "../server" else f"{self.package.replace('.', '/')}/{module}.py"

    def name(self, module):
        return dotted(self.file(module))

    def write(self):
        (ROOT / self.path).unlink()
        self.bindings, self.reads = {}, {}
        for module, (docstring, mixin, mixin_docstring, _) in self.spec.items():
            body = "".join(self.body[module])
            if mixin:
                methods = "".join(self.methods[module]).lstrip("\n")
                body += f'\n\nclass {mixin}:\n    """{mixin_docstring}"""\n\n{methods}'
            names = used(body)
            self.reads[module] = set().union(*(
                used(ast.unparse(node)) for node in ast.parse(body).body if not isinstance(node, (ast.Assign, ast.AnnAssign))
            ))
            inside = {name for node in ast.parse(body).body for name in bound(node)}
            lines = []
            for name in sorted(names - inside):
                if name in self.home and self.home[name] != module:
                    lines.append(f"from {self.name(self.home[name])} import {name}")
                elif name in self.imports:
                    lines += self.imports[name]
            self.bindings[module] = inside | {re.split(r" as | import |^import ", line)[-1].split(".")[0] for line in lines}
            self.bindings[module] |= {name for name in names if f"import {name}" in body or f", {name}" in body and "import DesktopPage" in body}
            text = f'"""{docstring or self.docstring}"""\n\nfrom __future__ import annotations\n\n' + "\n".join(lines) + "\n\n" + body.lstrip("\n")
            write(self.file(module), text, self.crlf and module == "../server")

    def modules_with(self, name):
        found = [module for module in self.spec if name in self.bindings[module]]
        return sorted(found, key=lambda module: module not in ("executor", "../server"))

    def readers(self, name):
        """The modules a patch of this name has to reach: those that read it in a function."""
        found = [module for module in self.modules_with(name) if name in self.reads[module]]
        # listen_ahead.py reads these from options.py.
        if self.key == "session" and self.home.get(name) == "options" and name.startswith("EXECUTOR_"):
            found.append("options")
        return found or self.modules_with(name)


# ---- everything that imports the old modules ----
def rename_modules():
    """Old dotted module -> new one, for the files that move whole."""
    return {dotted(old): dotted(new) for old, new in MOVES.items()}


def move_settings():
    """The README's list of settings goes to docs/settings.md, by topic."""
    text, crlf = read("README.md")
    head, rest = text.split("\n### Settings\n", 1)
    first = rest.index("\n* `--executor-base-url`") + 1
    last = rest.index("\n\n", first)
    entries = re.split(r"\n(?=\* )", rest[first:last])
    topics, topic = {name: [] for name in SETTINGS}, None
    for entry in entries:
        found = [name for name, starts in SETTINGS.items() if entry[2:].startswith(tuple(starts))]
        if not found:
            print(f"  this setting is new: {entry[:60]}... goes to {topic}, as the one above it")
        topic = found[0] if found else topic
        topics[topic].append(entry)
    page = "# Settings\n\nThe README shows [how to pass these](../README.md#settings). Defaults are in `python -m gateway --help`.\n"
    for name, entries in topics.items():
        page += f"\n## {name}\n\n" + "\n\n".join(entries) + "\n"
    page = page.replace("(#desktop-setup)", "(../README.md#desktop-setup)")
    page = page.replace("(default `results/sessions` in this folder)", "(default `results/sessions` in `examples/sglive`)")
    link = "What each setting does: [docs/settings.md](docs/settings.md)"
    rest = rest[:first].replace("switches written as `NAME=1` below", "switches written as `NAME=1` in [docs/settings.md](docs/settings.md)") + link + rest[last:]
    write("README.md", head + "\n### Settings\n" + rest, crlf)
    write("docs/settings.md", page)


class Importer:
    """Rewrites one file's imports, patches and module attributes."""

    def __init__(self, path, splits):
        self.path, self.splits = path, splits
        self.text, self.crlf = read(path)
        self.tree = ast.parse(self.text)
        self.offsets = [0]
        for line in self.text.encode().splitlines(keepends=True):
            self.offsets.append(self.offsets[-1] + len(line))
        self.edits = []
        self.needed = {}  # line -> import statements

    def span(self, node):
        return self.offsets[node.lineno - 1] + node.col_offset, self.offsets[node.end_lineno - 1] + node.end_col_offset

    def scope(self, node):
        """The line of the function around the node, or None at the top of the module."""
        around = [item for item in ast.walk(self.tree) if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                  and item.lineno < node.lineno <= item.end_lineno]
        around = [item for item in around if any(
            isinstance(part, ast.ImportFrom) and (part.module or "").startswith("gateway") for part in ast.walk(item))]
        return max((item.lineno for item in around), default=None)

    def replace(self, node, text):
        self.edits.append((*self.span(node), text))

    def taken(self, statement):
        """Names this file uses for something else."""
        names = set()
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Load)):
                names.add(node.id)
            elif isinstance(node, ast.arg):
                names.add(node.arg)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, (ast.Import, ast.ImportFrom)) and not (getattr(node, "module", "") or "").startswith("gateway"):
                names |= {(alias.asname or alias.name).split(".")[0] for alias in node.names}
        return names

    def run(self):
        renamed = rename_modules()
        aliases = {}  # local name -> Split
        statements = []
        for node in ast.walk(self.tree):
            if not isinstance(node, ast.ImportFrom) or not (node.module or "").startswith("gateway"):
                continue
            lines = []
            for alias in node.names:
                full = f"{node.module}.{alias.name}"
                suffix = f" as {alias.asname}" if alias.asname else ""
                split = next((s for s in self.splits if full == dotted(s.path)), None)
                owner = next((s for s in self.splits if node.module == dotted(s.path)), None)
                if split:
                    aliases[alias.asname or alias.name] = split
                    lines.append((split, None))
                elif owner:
                    modules = owner.modules_with(alias.name)
                    home = owner.home.get(alias.name) or modules[0]
                    lines.append(f"from {owner.name(home)} import {alias.name}{suffix}")
                elif full in renamed:
                    package, _, name = renamed[full].rpartition(".")
                    local = alias.asname or alias.name
                    lines.append(f"from {package} import {name}" + (f" as {local}" if local != name else ""))
                elif node.module in renamed:
                    lines.append(f"from {renamed[node.module]} import {alias.name}{suffix}")
                else:
                    lines.append(f"from {node.module} import {alias.name}{suffix}")
            statements.append((node, lines))
        taken = self.taken(None) - set(aliases)
        self.modules = {}  # (split, module) -> local name
        self.placed = collections.defaultdict(set)  # function with an import of its own -> the names it needs

        def local(split, module):
            if (split.key, module) not in self.modules:
                name = module.split("/")[-1]
                if name in taken or name in [v for k, v in self.modules.items()] or (name in aliases and name != module):
                    name = f"{split.package.split('.')[-1]}_{name}" if name != "server" else name
                self.modules[split.key, module] = name
            return self.modules[split.key, module]

        self.patch_all = False
        handled = set()
        for node in ast.walk(self.tree):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            function = ast.unparse(node.func)
            target = node.args[0]
            if not isinstance(target, ast.Name) or target.id not in aliases:
                continue
            split = aliases[target.id]
            if function == "monkeypatch.setattr" and not isinstance(node.args[1], ast.Constant):
                handled.add(id(target))
                self.patch_all = True
                self.replace(node.func, "patch_all")
                self.replace(target, f'monkeypatch, "{split.key}"')
            elif function == "self.patch":
                handled.add(id(target))
                self.replace(target, f'"{split.key}"')
            elif function == "patch.object" and not isinstance(node.args[1], ast.Constant):
                handled.add(id(target))
                self.patch_all = True
                self.replace(node.func, "patched")
                self.replace(target, f'"{split.key}"')
            elif function in ("monkeypatch.setattr", "patch.object"):
                name = node.args[1].value
                modules = split.readers(name)
                assert modules, (self.path, node.lineno, name)
                handled.add(id(target))
                if len(modules) == 1:
                    self.replace(target, local(split, modules[0]))
                elif function == "monkeypatch.setattr":
                    self.patch_all = True
                    self.replace(node.func, "patch_all")
                    self.replace(target, f'monkeypatch, "{split.key}"')
                else:
                    self.patch_all = True
                    self.replace(node.func, "patched")
                    self.replace(target, f'"{split.key}"')
            elif function == "patch.multiple":
                handled.add(id(target))
                self.patch_all = True
                self.replace(node.func, "patched_all")
                self.replace(target, f'"{split.key}"')
        for loop in ast.walk(self.tree):
            if not isinstance(loop, ast.For) or not isinstance(loop.iter, ast.Tuple):
                continue
            items = loop.iter.elts
            if not all(isinstance(item, ast.Name) and item.id in aliases for item in items):
                continue
            for item in items:
                handled.add(id(item))
                self.replace(item, f'"{aliases[item.id].key}"')
            self.patch_all = True
            for node in ast.walk(loop):
                if isinstance(node, ast.Call) and ast.unparse(node.func) == "monkeypatch.setattr":
                    assert ast.unparse(node.args[0]) == loop.target.id
                    self.replace(node.func, "patch_all")
                    self.replace(node.args[0], f"monkeypatch, {loop.target.id}")
        self.direct = set()
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in aliases:
                if node.attr == "Gateway":
                    handled.add(id(node.value))
                    self.direct.add("from gateway.session.gateway import Gateway")
                    self.replace(node, "Gateway")
                    continue
                if id(node.value) in handled:
                    continue
                split = aliases[node.value.id]
                modules = split.modules_with(node.attr)
                if node.attr == "__file__":
                    home = "../server"
                else:
                    assert modules, (self.path, node.lineno, node.attr)
                    home = split.home.get(node.attr) or modules[0]
                self.replace(node.value, local(split, home))
                self.placed[self.scope(node)].add(local(split, home))
                handled.add(id(node.value))
        left = [node for node in ast.walk(self.tree) if isinstance(node, ast.Name) and node.id in aliases
                and id(node) not in handled]
        for node in left:
            print(f"  look at {self.path}:{node.lineno}: {self.text.splitlines()[node.lineno - 1].strip()}")
        for node, lines in statements:
            if any(isinstance(line, tuple) and line[0].key == "session" for line in lines):
                lines += sorted(self.direct)
            indent = " " * node.col_offset
            out = []
            for line in lines:
                if isinstance(line, tuple):
                    scope = self.scope(node)
                    for (key, module), name in sorted(self.modules.items()):
                        if key == line[0].key and (scope is None or name in self.placed[scope]):
                            package, _, last = line[0].name(module).rpartition(".")
                            out.append(f"from {package} import {last}" + (f" as {name}" if name != last else ""))
                    if any(n.id == line[0].key for n in left):
                        out.append(f"from gateway import {line[0].key}")
                else:
                    out.append(line)
            noqa = self.text.splitlines()[node.lineno - 1].partition("  # noqa")
            if noqa[1]:
                out = [f"{line}  # noqa: E402" for line in out]
                start, end = self.span(node)
                end_of_line = self.text.encode().index(b"\n", end)
                self.edits.append((start, end_of_line, f"\n{indent}".join(out)))
            else:
                self.replace(node, f"\n{indent}".join(out) or "pass")
        data = self.text.encode()
        for start, end, text in sorted(self.edits, reverse=True):
            data = data[:start] + text.encode() + data[end:]
        text = data.decode()
        names = "|".join(sorted(map(re.escape, renamed), key=len, reverse=True))
        if self.path.startswith("tests/"):
            text = re.sub(rf'"({names})(?=[."])', lambda match: f'"{renamed[match[1]]}', text)
        if self.patch_all:
            helpers = [name for name in ("patch_all", "patched", "patched_all") if re.search(rf"\b{name}\(", text)]
            line = next(l for l in text.splitlines() if l.startswith("from gateway"))
            text = text.replace(line, f"{line}\nfrom patching import {', '.join(helpers)}", 1)
        if text != self.text:
            write(self.path, text, self.crlf)


def check_imports():
    """Stop if two files import each other."""
    graph = {}
    for file in (ROOT / "gateway").rglob("*.py"):
        found = set()
        for node in ast.parse(file.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.ImportFrom) and node.module.startswith("gateway"):
                for alias in node.names:
                    name = f"{node.module}.{alias.name}"
                    found.add(name if (ROOT / f"{name.replace('.', '/')}.py").exists() else node.module)
        graph[dotted(file.relative_to(ROOT).as_posix())] = found
    done = set()

    def visit(name, path):
        if name in path:
            sys.exit("These files import each other: " + ", ".join(path[path.index(name):]))
        elif name not in done:
            for other in graph.get(name, ()):
                visit(other, [*path, name])
            done.add(name)

    for name in graph:
        visit(name, [])


def main():
    splits = [Split(key) for key in SPLITS]
    for old, new in MOVES.items():
        (ROOT / new).parent.mkdir(parents=True, exist_ok=True)
    for split in splits:
        split.write()
    for old, new in MOVES.items():
        (ROOT / old).rename(ROOT / new)
    write("tests/patching.py", PATCHING)
    move_settings()
    for file in sorted(ROOT.rglob("*.py")):
        path = file.relative_to(ROOT).as_posix()
        if path.startswith(("gateway/", "tests/", "bench/")):
            Importer(path, splits).run()
    for old, new, path in EDITS:
        text, crlf = read(path)
        assert old in text, (old, path)
        write(path, text.replace(old, new), crlf)
    check_imports()
    files = [str(file) for folder in ("gateway", "tests", "bench") for file in sorted((ROOT / folder).rglob("*.py"))]
    for tool in (["autoflake==2.3.1", "--remove-all-unused-imports", "--in-place"], ["isort==5.13.2", "-q"], ["black==24.10.0", "-q"]):
        subprocess.run(["uvx", *tool, *files], check=True, cwd=ROOT.parents[1])


if __name__ == "__main__":
    main()
