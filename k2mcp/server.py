"""
Model Context Protocol server over stdio: newline-delimited JSON-RPC 2.0.

Written against the MCP specification directly (initialize, ping, tools/list,
tools/call) so the app gains no dependency. Requests are handled one at a time
in order; a long tool (Monte Carlo) blocks the next request until it is done.

stdout carries protocol messages only. Anything K2 code prints, and every log
record, goes to stderr, or a stray print would corrupt the stream.
"""

from __future__ import annotations

import contextlib
import json
import logging
import sys
import traceback

PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
SERVER_NAME = "k2-aerosim"

INSTRUCTIONS = (
    "K2 AeroSim: rocket design and flight analysis. The server holds one rocket. "
    "Start with open_project (a .k2 or .ork path) or load_example_rocket, then "
    "get_design. run_flight flies it on the 6DOF engine the app uses; "
    "run_monte_carlo, solve_ballast, solve_airbrake and apogee_sensitivity use the "
    "batch engine. All values are SI (m, kg, s, N, Pa, K); stability is in calibers. "
    "Report K2's numbers; do not recompute physics. Competition rule limits must come "
    "from the user's rulebook (rules_json), not from memory."
)

# JSON-RPC error codes
PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL = (
    -32700, -32600, -32601, -32602, -32603)

logger = logging.getLogger("K2.MCP")


class Server:
    def __init__(self, out=None, session_factory=None):
        self._out = out if out is not None else sys.stdout.buffer
        self._session_factory = session_factory
        self._session = None
        self._tools = None

    # ── lazy heavy imports: initialize answers before Qt and numpy load ──
    @property
    def tools(self) -> dict:
        if self._tools is None:
            from k2mcp.tools import build_tools
            self._tools = {t.name: t for t in build_tools()}
        return self._tools

    @property
    def session(self):
        if self._session is None:
            if self._session_factory is not None:
                self._session = self._session_factory()
            else:
                from k2mcp.session import K2Session
                self._session = K2Session()
        return self._session

    # ── transport ─────────────────────────────────────────────────────
    def send(self, msg: dict) -> None:
        self._out.write(json.dumps(msg, ensure_ascii=False, default=str).encode("utf-8")
                        + b"\n")
        self._out.flush()

    def serve(self, inp=None) -> None:
        inp = inp if inp is not None else sys.stdin.buffer
        for raw in iter(inp.readline, b""):
            line = raw.strip()
            if not line:
                continue
            reply = self.handle_line(line)
            if reply is not None:
                self.send(reply)

    def handle_line(self, line: bytes):
        try:
            msg = json.loads(line.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            return _error(None, PARSE_ERROR, f"parse error: {exc}")
        if isinstance(msg, list):          # batches (2025-03-26 only); answer each
            replies = [r for r in (self.handle(m) for m in msg) if r is not None]
            return replies or None
        return self.handle(msg)

    # ── dispatch ──────────────────────────────────────────────────────
    def handle(self, msg):
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            return _error(msg.get("id") if isinstance(msg, dict) else None,
                          INVALID_REQUEST, "not a JSON-RPC 2.0 message")
        method = msg.get("method")
        mid = msg.get("id")
        if method is None:                 # a response to us; we send no requests
            return None
        is_notification = "id" not in msg
        params = msg.get("params") or {}
        try:
            if method == "initialize":
                result = self._initialize(params)
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": [self._describe(t) for t in self.tools.values()]}
            elif method == "tools/call":
                result = self._call(params)
            elif method.startswith("notifications/"):
                return None
            else:
                return None if is_notification else _error(
                    mid, METHOD_NOT_FOUND, f"method not found: {method}")
        except _RpcError as exc:
            return None if is_notification else _error(mid, exc.code, str(exc))
        except Exception as exc:           # a bug in the server, not in the request
            logger.exception("Request %s failed", method)
            return None if is_notification else _error(mid, INTERNAL, f"{type(exc).__name__}: {exc}")
        return None if is_notification else {"jsonrpc": "2.0", "id": mid, "result": result}

    def _initialize(self, params: dict) -> dict:
        asked = params.get("protocolVersion")
        version = asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0]
        try:
            from core.version import __version__
        except Exception:
            __version__ = "unknown"
        return {"protocolVersion": version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": SERVER_NAME, "title": "K2 AeroSim",
                               "version": __version__},
                "instructions": INSTRUCTIONS}

    @staticmethod
    def _describe(t) -> dict:
        return {"name": t.name, "description": t.description, "inputSchema": t.schema,
                "annotations": {"readOnlyHint": t.read_only, "destructiveHint": False,
                                "openWorldHint": False}}

    def _call(self, params: dict) -> dict:
        from k2mcp.session import ToolError
        name = params.get("name")
        args = params.get("arguments") or {}
        tool = self.tools.get(name)
        if tool is None:
            raise _RpcError(INVALID_PARAMS, f"unknown tool: {name}")
        if not isinstance(args, dict):
            raise _RpcError(INVALID_PARAMS, "arguments must be an object")
        allowed = set(tool.schema.get("properties", {}))
        extra = sorted(set(args) - allowed)
        missing = [k for k in tool.schema.get("required", []) if k not in args]
        if extra or missing:
            why = "; ".join(filter(None, (
                f"unknown argument(s) {extra}" if extra else "",
                f"missing argument(s) {missing}" if missing else "")))
            return _tool_result({"error": why}, error=True)
        try:
            # Keep stray prints from K2 code off the protocol stream.
            with contextlib.redirect_stdout(sys.stderr):
                result = tool.call(self.session, **args)
        except ToolError as exc:
            return _tool_result({"error": str(exc)}, error=True)
        except Exception as exc:
            logger.error("Tool %s failed:\n%s", name, traceback.format_exc())
            return _tool_result({"error": f"{type(exc).__name__}: {exc}"}, error=True)
        return _tool_result(result)


class _RpcError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def _error(mid, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": message}}


def _tool_result(payload: dict, error: bool = False) -> dict:
    return {"content": [{"type": "text",
                         "text": json.dumps(payload, ensure_ascii=False, indent=1,
                                            default=str)}],
            "structuredContent": payload,
            "isError": error}


def main(argv=None) -> int:
    import os
    os.environ.setdefault("QT_API", "pyqt6")
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if sys.stdin is None or sys.stdout is None:
        # K2.exe is a windowed (GUI-subsystem) program: started without pipes
        # it has no standard streams, and there is no protocol to speak.
        return 2
    if sys.stderr is None:
        # A client that pipes stdin/stdout but not stderr: logs and stray
        # native output go to a file in the user's data folder instead.
        from core.paths import user_data_dir
        sys.stderr = open(user_data_dir() / "k2_mcp.log", "a", encoding="utf-8",
                          errors="replace", buffering=1)
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr,
                        format="%(asctime)s %(name)s %(levelname)s: %(message)s")
    # The protocol gets a private copy of stdout; file descriptor 1 itself is
    # pointed at stderr, so output from native code (Qt, VTK, the solvers)
    # cannot reach the protocol stream either, nor can Python prints.
    sys.stdout.flush()
    out = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    try:
        Server(out=out).serve()
    except KeyboardInterrupt:
        pass
    return 0
