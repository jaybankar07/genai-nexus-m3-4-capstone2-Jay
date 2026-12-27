"""One long-lived stdio connection to the MCP server, usable from synchronous code."""
import asyncio
import atexit
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any

from mcp import Client
from mcp.client.stdio import StdioServerParameters

ROOT = Path(__file__).resolve().parents[1]
TIMEOUT = 30


class OpsClient:
    def __init__(self) -> None:
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, daemon=True).start()
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self._done = asyncio.run_coroutine_threadsafe(self._serve(), self._loop)
        if not self._ready.wait(TIMEOUT) or self._error:
            raise RuntimeError(f"MCP server did not start: {self._error or 'timed out'}")
        atexit.register(self.close)
        self.tools = {t.name: t for t in self._run(self._client.list_tools()).tools}

    async def _serve(self) -> None:
        env = {k: v for k, v in os.environ.items() if k not in ("GEMINI_API_KEY", "GOOGLE_API_KEY")}
        params = StdioServerParameters(command=sys.executable, args=["-m", "server"], env=env, cwd=str(ROOT))
        try:
            self._stop = asyncio.Event()
            async with Client(params, read_timeout_seconds=TIMEOUT) as client:
                self._client = client
                self._ready.set()
                await self._stop.wait()
        except BaseException as exc:
            self._error = exc
            self._ready.set()

    def _run(self, coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine, self._loop).result(TIMEOUT)

    def call(self, name: str, args: dict) -> tuple[bool, Any]:
        """Return (ok, data); data is the error message when ok is False."""
        try:
            result = self._run(self._client.call_tool(name, args))
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"
        text = "".join(getattr(block, "text", "") for block in result.content)
        if result.is_error:
            return False, text.removeprefix(f"Error executing tool {name}: ")
        data = result.structured_content
        if data is None:
            try:
                data = json.loads(text)
            except ValueError:
                data = text
        if isinstance(data, dict) and set(data) == {"result"}:
            data = data["result"]
        return True, data

    def documents(self) -> str:
        """All policy and runbook resources as one text."""
        resources = self._run(self._client.list_resources()).resources
        texts = [self._run(self._client.read_resource(str(r.uri))).contents[0].text for r in resources]
        return "\n\n".join(texts)

    def close(self) -> None:
        if not self._done.done():
            self._loop.call_soon_threadsafe(self._stop.set)
            try:
                self._done.result(10)
            except Exception:
                pass
