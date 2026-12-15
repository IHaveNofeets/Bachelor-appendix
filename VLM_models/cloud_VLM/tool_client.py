"""Backend "tools": the Anthropic Messages API (needs ANTHROPIC_API_KEY) with a set of tools given by --tools-path.
The model may call the tools before it answers; every call is executed here and its result is sent back, until the model
gives its final answer. Same CallResult interface as api_client.Client, plus `tool_calls` (a trace of every call).

Tools file (--tools-path: one .json/.yaml file, or a folder of them). Each file is one tool, a list of tools, or {"tools": [...]}:

    {"name": "zoom", "description": "...", "input_schema": {"type": "object", "properties": {...}, "required": [...]},
     "command": ["{python}", "tools/zoom_tool.py"], "timeout_s": 60}

  * custom tool: needs `command`. It runs with the call's input as JSON on stdin, in the folder of the tools file. Its stdout is
    the result: plain text, or JSON: {"content": [<API content blocks>]}, or {"image_path": "...", "text": "..."} for an image.
    A non-zero exit code is reported to the model as a tool error. "{python}" in the command is this Python.
    Environment of the command: WEBSITEAPI_IMAGE (the image that was sent), WEBSITEAPI_SAMPLE, WEBSITEAPI_DATASET.
  * server tool: an entry with a `type` (e.g. {"type": "web_search_20250305", "name": "web_search"}) is passed to the API
    unchanged and executed by Anthropic."""
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import anthropic
import yaml

from api_client import CallResult, Client, encode_image

OUT_LIMIT = 100_000  # chars of tool output sent back to the model
LOCAL_KEYS = ("command", "timeout_s", "cwd")


class LocalTool:
    def __init__(self, spec: dict, base: Path):
        self.name = spec["name"]
        self.command = [sys.executable if c == "{python}" else str(c) for c in spec["command"]]
        self.timeout_s = float(spec.get("timeout_s", 60))
        self.cwd = Path(spec["cwd"]) if spec.get("cwd") else base
        self.api = {k: v for k, v in spec.items() if k not in LOCAL_KEYS}  # what the API gets


def load_tools(path):
    """Returns (tool definitions for the API, {name: LocalTool}). Raises SystemExit with a clear message on a bad file."""
    p = Path(path)
    files = sorted(f for f in p.iterdir() if f.suffix.lower() in (".json", ".yaml", ".yml")) if p.is_dir() else [p]
    if not files or not all(f.exists() for f in files):
        raise SystemExit(f"--tools-path {path}: no .json/.yaml tool files found")
    api, local = [], {}
    for f in files:
        try:
            data = yaml.safe_load(f.read_text(encoding="utf-8"))  # JSON is YAML too
        except (OSError, yaml.YAMLError) as e:
            raise SystemExit(f"{f}: cannot read ({e})")
        items = data.get("tools", [data]) if isinstance(data, dict) else data
        for spec in items or []:
            if not isinstance(spec, dict) or not spec.get("name"):
                raise SystemExit(f"{f}: every tool needs a name")
            if spec["name"] in {t["name"] for t in api}:
                raise SystemExit(f"{f}: tool name '{spec['name']}' is used twice")
            if spec.get("type") and spec["type"] != "custom":  # server tool: the API runs it
                api.append(spec)
                continue
            missing = [k for k in ("description", "input_schema", "command") if not spec.get(k)]
            if missing or not isinstance(spec["command"], list):
                raise SystemExit(f"{f}: tool '{spec['name']}' needs description, input_schema and command (a list) - missing: "
                                 f"{missing or 'command is not a list'}")
            tool = LocalTool(spec, f.parent.resolve())
            api.append(tool.api)
            local[tool.name] = tool
    return api, local


def _result_blocks(stdout: str):
    """Tool stdout -> content for a tool_result block."""
    text = (stdout or "").strip()
    try:
        data = json.loads(text)
    except ValueError:
        return text[:OUT_LIMIT] or "(no output)"
    if isinstance(data, dict) and isinstance(data.get("content"), list):
        return data["content"]
    if isinstance(data, dict) and data.get("image_path"):
        blocks = [encode_image(Path(data["image_path"])).block]
        return ([{"type": "text", "text": str(data["text"])}] if data.get("text") else []) + blocks
    return text[:OUT_LIMIT]


class ToolClient(Client):
    def __init__(self, *args, tools_path, max_rounds=25):
        super().__init__(*args)
        self.api_tools, self.local = load_tools(tools_path)
        self.max_rounds = int(max_rounds)

    # ---- one tool call -------------------------------------------------------------------------
    def run_tool(self, block, ctx):
        """Returns (tool_result block, trace entry) for one tool_use block."""
        t0, tool = time.time(), self.local.get(block.name)
        content, is_error = None, False
        if tool is None:
            content, is_error = f"unknown tool '{block.name}'", True
        else:
            env = {**os.environ, "WEBSITEAPI_IMAGE": str((ctx or {}).get("image", "")),
                   "WEBSITEAPI_SAMPLE": str((ctx or {}).get("sample", "")), "WEBSITEAPI_DATASET": str((ctx or {}).get("dataset", ""))}
            try:
                p = subprocess.run(tool.command, input=json.dumps(block.input), capture_output=True, text=True, encoding="utf-8",
                                   cwd=tool.cwd, env=env, timeout=min(tool.timeout_s, max(self.max_time_s, 1)))
                if p.returncode:
                    content, is_error = (p.stderr or p.stdout or f"exit code {p.returncode}").strip()[-2000:], True
                else:
                    content = _result_blocks(p.stdout)
            except subprocess.TimeoutExpired:
                content, is_error = f"timed out after {tool.timeout_s}s", True
            except Exception as e:  # missing executable, bad image path, ...
                content, is_error = f"{type(e).__name__}: {e}", True
        shown = content if isinstance(content, str) else json.dumps(
            [b if b.get("type") == "text" else {"type": b.get("type")} for b in content if isinstance(b, dict)])
        trace = {"name": block.name, "input": json.dumps(block.input), "is_error": is_error,
                 "duration_s": round(time.time() - t0, 2), "output": shown}  # full; run.py shortens it for meta.json
        return {"type": "tool_result", "tool_use_id": block.id, "content": content, **({"is_error": True} if is_error else {})}, trace

    # ---- one API request, with the retries of the plain api backend ----------------------------
    def _round(self, system, messages, retries):
        for attempt in range(self.max_retries + 1):
            try:
                with self.client.messages.stream(
                    model=self.model, max_tokens=self.max_tokens, output_config={"effort": self.effort},
                    system=[{"type": "text", "text": system}], messages=messages, tools=self.api_tools,
                ) as stream:
                    return stream.get_final_message(), stream.request_id
            except anthropic.APIStatusError as e:
                if e.status_code != 429 and e.status_code < 500:
                    raise RuntimeError(f"{e.status_code}: {e.message}")
                err, retry_after = f"{e.status_code}: {e.message}", e.response.headers.get("retry-after")
            except anthropic.APIConnectionError as e:
                err, retry_after = f"{type(e).__name__}: {e}", None
            if attempt == self.max_retries:
                raise RuntimeError(f"retries exhausted: {err}")
            delay = min(self.backoff_base_s * 2 ** attempt + random.uniform(0, 1), self.backoff_max_s)
            try:
                delay = max(delay, float(retry_after)) if retry_after else delay
            except ValueError:
                pass
            retries.append({"attempt": attempt + 1, "error": err[:300], "wait_s": round(delay, 1)})
            time.sleep(delay)

    # ---- the tool loop -------------------------------------------------------------------------
    def call(self, system: str, messages: list, ctx=None) -> CallResult:
        t0, msgs, retries, trace, request_id = time.time(), list(messages), [], [], None
        usage = {"input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
        for _ in range(self.max_rounds + 1):
            if time.time() - t0 > self.max_time_s:
                return CallResult("timeout", usage=usage, retries=retries, tool_calls=trace, request_id=request_id,
                                  error=f"no final answer after {self.max_time_s}s")
            try:
                msg, request_id = self._round(system, msgs, retries)
            except RuntimeError as e:
                return CallResult("error", usage=usage, retries=retries, tool_calls=trace, request_id=request_id, error=str(e))
            u = msg.usage
            usage["input_tokens"] += u.input_tokens
            usage["output_tokens"] += u.output_tokens
            usage["cache_creation_input_tokens"] += u.cache_creation_input_tokens or 0
            usage["cache_read_input_tokens"] += u.cache_read_input_tokens or 0
            content = [b.model_dump(mode="json", exclude_none=True) for b in msg.content]
            if msg.stop_reason == "tool_use":
                results = []
                for b in msg.content:
                    if b.type == "tool_use":
                        r, tr = self.run_tool(b, ctx)
                        results.append(r)
                        trace.append(tr)
                msgs += [{"role": "assistant", "content": content}, {"role": "user", "content": results}]
                continue
            if msg.stop_reason == "pause_turn":  # a server tool needs more time: send the turn back as it is
                msgs.append({"role": "assistant", "content": content})
                continue
            status = {"refusal": "refusal", "max_tokens": "truncated"}.get(msg.stop_reason, "ok")
            text = "".join(b.text for b in msg.content if b.type == "text")
            return CallResult(status, text=text, usage=usage, stop_reason=msg.stop_reason, request_id=request_id,
                              retries=retries, tool_calls=trace)
        return CallResult("error", usage=usage, retries=retries, tool_calls=trace, request_id=request_id,
                          error=f"no final answer after {self.max_rounds} tool rounds")
