"""Agentic prompts for the DSpark acceptance measurement (tools/dspark_accept.py gen): coding-agent turns with tool
results in context, the shape of AgentX traffic (reasoning, then tool calls that often copy from the context)."""

SYSTEM = "You are a coding agent working in a Linux repository. Use the tools to inspect and change files."

TOOLS = [
    {"type": "function", "function": {
        "name": "bash", "description": "Run a shell command and return its output.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "str_replace", "description": "Replace the exact text old_str in the file at path with new_str.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "old_str": {"type": "string"}, "new_str": {"type": "string"}},
            "required": ["path", "old_str", "new_str"]}}},
    {"type": "function", "function": {
        "name": "write_file", "description": "Write content to the file at path (overwrites).",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                       "required": ["path", "content"]}}},
]

DATES_PY = '''"""Date helpers used by the importer."""
from datetime import datetime, timezone

FORMATS = ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%d/%m/%Y")


def parse_date(text: str) -> datetime:
    """Parse a date in one of FORMATS; naive results are UTC."""
    text = text.strip()
    for fmt in FORMATS:
        try:
            dt = datetime.strptime(text, fmt)
        except ValueError:
            continue
        return dt.replace(tzinfo=timezone.utc)
    raise ValueError(f"unrecognized date: {text!r}")


def to_iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def days_between(a: str, b: str) -> int:
    return abs((parse_date(b) - parse_date(a)).days)
'''

PYTEST_OUT = '''============================= test session starts ==============================
collected 14 items

tests/test_dates.py ....F.F.                                              [ 57%]
tests/test_importer.py ......                                             [100%]

=================================== FAILURES ===================================
____________________________ test_parse_iso_with_z _____________________________

    def test_parse_iso_with_z():
>       dt = parse_date("2026-11-30T08:15:00Z")

tests/test_dates.py:31:
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

text = '2026-11-30T08:15:00Z'

    def parse_date(text: str) -> datetime:
        """Parse a date in one of FORMATS; naive results are UTC."""
        text = text.strip()
        for fmt in FORMATS:
            try:
                dt = datetime.strptime(text, fmt)
            except ValueError:
                continue
            return dt.replace(tzinfo=timezone.utc)
>       raise ValueError(f"unrecognized date: {text!r}")
E       ValueError: unrecognized date: '2026-11-30T08:15:00Z'

utils/dates.py:16: ValueError
__________________________ test_days_between_offsets ___________________________

    def test_days_between_offsets():
>       assert days_between("2026-01-01T00:00:00+02:00", "2026-01-03") == 2

tests/test_dates.py:44:
E       ValueError: unrecognized date: '2026-01-01T00:00:00+02:00'
=========================== short test summary info ============================
FAILED tests/test_dates.py::test_parse_iso_with_z - ValueError: unrecognized date: '2026-11-30T08:15:00Z'
FAILED tests/test_dates.py::test_days_between_offsets - ValueError: unrecognized date: '2026-01-01T00:00:00+02:00'
========================= 2 failed, 12 passed in 0.41s =========================
'''

CONFIG_PY = '''import os
from dataclasses import dataclass, field


@dataclass
class Settings:
    host: str = "127.0.0.1"
    port: int = 8080
    workers: int = 4
    log_level: str = "info"
    cache_dir: str = "/tmp/cache"
    allowed_origins: list = field(default_factory=list)

    @classmethod
    def from_env(cls) -> "Settings":
        s = cls()
        s.host = os.environ.get("APP_HOST", s.host)
        s.port = int(os.environ.get("APP_PORT", s.port))
        s.workers = int(os.environ.get("APP_WORKERS", s.workers))
        s.log_level = os.environ.get("APP_LOG_LEVEL", s.log_level)
        s.cache_dir = os.environ.get("APP_CACHE_DIR", s.cache_dir)
        return s
'''

GREP_OUT = '''src/server/app.py:12:from .config import Settings
src/server/app.py:40:    settings = Settings.from_env()
src/server/app.py:41:    app = create_app(settings.host, settings.port, settings.workers)
src/server/cli.py:8:from .config import Settings
src/server/cli.py:27:    s = Settings.from_env()
src/server/cli.py:28:    if args.port:
src/server/cli.py:29:        s.port = args.port
tests/test_config.py:3:from server.config import Settings
tests/test_config.py:10:    monkeypatch.setenv("APP_PORT", "9000")
tests/test_config.py:11:    assert Settings.from_env().port == 9000
'''


def _call(cid, name, args):
    return {"id": cid, "function": {"name": name, "arguments": args}}


CASES = [
    dict(name="ag_fix_dates", tools=TOOLS, messages=[
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "tests/test_dates.py has two failing tests. Fix utils/dates.py so they pass."},
        {"role": "assistant", "content": "", "reasoning_content": "First run the tests to see the failures.",
         "tool_calls": [_call("c1", "bash", {"command": "python -m pytest -q tests/test_dates.py"})]},
        {"role": "tool", "tool_call_id": "c1", "content": PYTEST_OUT},
        {"role": "assistant", "content": "", "reasoning_content": "Look at the implementation.",
         "tool_calls": [_call("c2", "bash", {"command": "cat utils/dates.py"})]},
        {"role": "tool", "tool_call_id": "c2", "content": DATES_PY}]),
    dict(name="ag_cors_setting", tools=TOOLS, messages=[
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "Add an APP_ALLOWED_ORIGINS environment variable (comma-separated) to Settings."
                                    " Keep the existing style."},
        {"role": "assistant", "content": "", "reasoning_content": "Find where Settings is defined and used.",
         "tool_calls": [_call("c1", "bash", {"command": "grep -rn Settings src tests"})]},
        {"role": "tool", "tool_call_id": "c1", "content": GREP_OUT},
        {"role": "assistant", "content": "", "reasoning_content": "Read the config module.",
         "tool_calls": [_call("c2", "bash", {"command": "cat src/server/config.py"})]},
        {"role": "tool", "tool_call_id": "c2", "content": CONFIG_PY}]),
    dict(name="ag_write_test", tools=TOOLS, messages=[
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "Write pytest tests for utils/dates.py covering to_iso and days_between."},
        {"role": "assistant", "content": "", "reasoning_content": "Read the module first.",
         "tool_calls": [_call("c1", "bash", {"command": "cat utils/dates.py"})]},
        {"role": "tool", "tool_call_id": "c1", "content": DATES_PY}]),
    dict(name="ag_explore", tools=TOOLS, messages=[
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "The server ignores --port when APP_PORT is set. Investigate and explain why,"
                                    " then fix it."},
        {"role": "assistant", "content": "", "reasoning_content": "Search for the port handling.",
         "tool_calls": [_call("c1", "bash", {"command": "grep -rn Settings src tests"})]},
        {"role": "tool", "tool_call_id": "c1", "content": GREP_OUT}]),
    dict(name="chat_design", tools=None, messages=[
        {"role": "user", "content": "Explain the trade-offs between a ring buffer and a linked list for a bounded"
                                    " log queue in a high-throughput server, with a short C sketch of the ring"
                                    " buffer."}]),
    dict(name="chat_sql", tools=None, messages=[
        {"role": "user", "content": "Given tables orders(id, customer_id, total, created_at) and customers(id,"
                                    " name, country), write a SQL query for the top 5 countries by revenue in 2025"
                                    " and explain it briefly."}]),
]


def _file_lines(path, a, b):
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "..", path)) as f:
        return "".join(f.readlines()[a:b])


def long_cases():
    """Long agentic contexts (~8-10k tokens of tool output) whose answers copy code from far back: the drafter-window
    trade-off (does the drafter need context beyond 1-4k tokens?)."""
    src = _file_lines("neuron/engine/neuron_ops.py", 0, 620)
    return [
        dict(name="lg_rename", tools=TOOLS, messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "In ergo/neuron/engine/neuron_ops.py rename the helper `_rope` to "
                                        "`apply_interleaved_rope` and `_gate` to `residual_gate`, updating every call "
                                        "site. Use str_replace for each edit."},
            {"role": "assistant", "content": "", "reasoning_content": "Read the file first.",
             "tool_calls": [_call("c1", "bash", {"command": "sed -n 1,620p ergo/neuron/engine/neuron_ops.py"})]},
            {"role": "tool", "tool_call_id": "c1", "content": src}]),
        dict(name="lg_explain", tools=TOOLS, messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Explain what block_body does step by step, quoting the relevant lines, and "
                                        "point out where the attention output buffer a_out is written."},
            {"role": "assistant", "content": "", "reasoning_content": "Read the file first.",
             "tool_calls": [_call("c1", "bash", {"command": "sed -n 1,620p ergo/neuron/engine/neuron_ops.py"})]},
            {"role": "tool", "tool_call_id": "c1", "content": src}]),
    ]
