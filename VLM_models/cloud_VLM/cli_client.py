"""Backend that sends the request through Claude Code's headless mode (`claude -p`), so it runs
on a Claude subscription login instead of an API key. Same CallResult interface as api_client.Client.

The request is isolated from Claude Code itself: --system-prompt-file replaces its system prompt,
--tools "" disables every tool, no MCP servers or settings are loaded, and it runs in an empty
temp folder so no CLAUDE.md is picked up. Images go in inline as content blocks (stream-json)."""
import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path

from api_client import CallResult

TRANSIENT = re.compile(r"overload|529|50\d|timed? ?out|connection|ECONN|socket", re.I)
LIMIT = re.compile(r"usage limit|limit reached|limit will reset|out of (extra )?usage", re.I)


def find_claude(cmd: str = "") -> str:
    for c in (cmd, shutil.which("claude"), str(Path.home() / ".local/bin/claude.exe"),
              str(Path.home() / ".local/bin/claude")):
        if c and (Path(c).is_file() or shutil.which(c)):
            return c
    raise SystemExit("claude CLI not found - install Claude Code or set claude_cmd in config.yaml")


class CliClient:
    def __init__(self, model, max_tokens, effort, max_time_s, max_retries=6,
                 backoff_base_s=5.0, backoff_max_s=120.0, claude_cmd="", tools=""):
        self.model, self.max_tokens, self.effort = model, max_tokens, effort
        self.max_time_s = max_time_s
        self.max_retries, self.backoff_base_s, self.backoff_max_s = max_retries, backoff_base_s, backoff_max_s
        self.exe = find_claude(claude_cmd)
        self.tools = ",".join(t.strip() for t in str(tools or "").replace(" ", ",").split(",") if t.strip())  # Claude Code tools; "" = none
        self.limit_resets_at = None  # set when the subscription usage limit is hit

    def call(self, system: str, messages: list, ctx=None) -> CallResult:
        retries = []
        for attempt in range(self.max_retries + 1):
            res = self._run(system, messages)
            res.retries = retries
            if res.status != "error" or not TRANSIENT.search(res.error or "") or attempt == self.max_retries:
                return res
            delay = min(self.backoff_base_s * 2 ** attempt + random.uniform(0, 1), self.backoff_max_s)
            retries.append({"attempt": attempt + 1, "error": (res.error or "")[:300], "wait_s": round(delay, 1)})
            time.sleep(delay)

    def _run(self, system: str, messages: list) -> CallResult:
        with tempfile.TemporaryDirectory(prefix="websiteAPI_cli_") as cwd:
            prompt_file = Path(cwd) / "system.txt"
            prompt_file.write_text(system, encoding="utf-8")
            cmd = [self.exe, "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
                   "--model", self.model, "--effort", self.effort,
                   "--system-prompt-file", str(prompt_file),
                   "--tools", self.tools, *(["--allowedTools", self.tools] if self.tools and self.tools != "default" else []),
                   "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence"]
            stdin = "".join(json.dumps({"type": "user", "message": _ttl_1h(m)}) + "\n" for m in messages)
            env = {**os.environ, "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(self.max_tokens)}
            env.pop("ANTHROPIC_API_KEY", None)  # always use the subscription login
            try:
                p = subprocess.run(cmd, input=stdin, capture_output=True, text=True, encoding="utf-8",
                                   cwd=cwd, env=env, timeout=self.max_time_s)
            except subprocess.TimeoutExpired as e:
                return CallResult("timeout", text=_texts(e.stdout), error=f"no answer after {self.max_time_s}s")
        return self._parse(p)

    def _parse(self, p) -> CallResult:
        result, limited, request_id, limits, calls, pending = None, False, None, {}, [], {}
        for line in (p.stdout or "").splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("type") == "result":
                result = e
            elif e.get("type") == "assistant":
                request_id = e.get("message", {}).get("id") or request_id
                for b in e.get("message", {}).get("content") or []:
                    if isinstance(b, dict) and b.get("type") == "tool_use":
                        c = {"name": b.get("name"), "input": json.dumps(b.get("input"), ensure_ascii=False),
                             "is_error": False, "duration_s": None, "output": "", "_t": e.get("timestamp")}
                        pending[b.get("id")] = c
                        calls.append(c)
            elif e.get("type") == "user":
                for b in (e.get("message", {}).get("content") or []):
                    if isinstance(b, dict) and b.get("type") == "tool_result" and b.get("tool_use_id") in pending:
                        c, out = pending[b["tool_use_id"]], b.get("content")
                        if isinstance(out, list):
                            out = "".join(x.get("text", "[" + str(x.get("type")) + "]") for x in out if isinstance(x, dict))
                        c["output"], c["is_error"] = str(out or ""), bool(b.get("is_error"))
            elif e.get("type") == "rate_limit_event":
                info = e.get("rate_limit_info") or {}
                limits.update(_windows(info))
                if info.get("status") == "rejected":
                    limited = True
                    if info.get("resetsAt"):
                        self.limit_resets_at = datetime.fromtimestamp(info["resetsAt"]).isoformat(timespec="minutes")
        limits = limits or None
        for c in calls:
            c.pop("_t", None)
        if result is None:
            err = (p.stderr or p.stdout or "").strip()[-500:] or f"claude exited with code {p.returncode}"
            return CallResult("limit" if LIMIT.search(err) else "error", error=err, limits=limits)

        text = result.get("result") or ""
        u = result.get("usage") or {}
        usage = {"input_tokens": u.get("input_tokens", 0), "output_tokens": u.get("output_tokens", 0),
                 "cache_creation_input_tokens": u.get("cache_creation_input_tokens", 0),
                 "cache_read_input_tokens": u.get("cache_read_input_tokens", 0)}
        stop = result.get("stop_reason")
        if result.get("is_error"):
            status = "limit" if limited or LIMIT.search(text) else "error"
            return CallResult(status, text=text, usage=usage, stop_reason=stop, request_id=request_id,
                              error=f"{result.get('subtype')}: {text[:300]}", limits=limits, tool_calls=calls)
        status = {"refusal": "refusal", "max_tokens": "truncated"}.get(stop, "ok")
        res = CallResult(status, text=text, usage=usage, stop_reason=stop, request_id=request_id, limits=limits, tool_calls=calls)
        res.cost_usd = result.get("total_cost_usd")  # API list-price equivalent; not billed on a subscription
        return res


def _windows(info: dict) -> dict:
    """Usage windows of one rate_limit_event: {name: {utilization (0..1), resetsAt (epoch s), status}}."""
    wins = info.get("unifiedWindows") or {}
    if not wins and info.get("rateLimitType"):
        wins = {info["rateLimitType"]: info}
    out = {}
    for name, w in wins.items():
        if isinstance(w, dict) and w.get("utilization") is not None:
            out[name] = {"utilization": w["utilization"], "resetsAt": w.get("resetsAt"), "status": w.get("status")}
    kind = info.get("rateLimitType")
    if info.get("status") == "rejected" and kind:  # the window that blocked the request is full
        out[kind] = {"utilization": 1.0, "resetsAt": info.get("resetsAt") or out.get(kind, {}).get("resetsAt"),
                     "status": "rejected"}
    return out


def _ttl_1h(message: dict) -> dict:
    """Claude Code places 1h cache breakpoints itself, and the API rejects a 5m breakpoint
    before a 1h one, so the reference breakpoint is sent with a 1h TTL too."""
    content = [{**b, "cache_control": {"type": "ephemeral", "ttl": "1h"}} if "cache_control" in b else b
               for b in message["content"]]
    return {**message, "content": content}


def _texts(stdout) -> str:
    if isinstance(stdout, bytes):
        stdout = stdout.decode("utf-8", "replace")
    out = []
    for line in (stdout or "").splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("type") == "assistant":
            out += [b.get("text", "") for b in e["message"].get("content", []) if b.get("type") == "text"]
    return "".join(out)
