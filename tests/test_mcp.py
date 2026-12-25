import asyncio
import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")
from mcp import ClientSession, StdioServerParameters  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VICTIM = "benchmarks/masked/test_checkout.py::test_full_price"


def talk(script):
    async def main():
        params = StdioServerParameters(
            command=sys.executable, args=["-m", "flint.mcp_server"],
            env={"FLINT_ALLOWED_ROOTS": str(ROOT), "PATH": "/usr/bin:/bin"})
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await script(session)
    return asyncio.run(main())


def test_find_and_explain_over_the_protocol():
    async def script(session):
        names = {t.name for t in (await session.list_tools()).tools}
        found = await session.call_tool("find_polluter", {
            "repository": str(ROOT), "victim": VICTIM,
            "scope": ["benchmarks/masked"], "budget_seconds": 60})
        import json
        body = json.loads(found.content[0].text)
        detail = await session.call_tool("explain", {"report_id": body["report_id"]})
        return names, body, detail.content[0].text

    names, body, detail = talk(script)
    assert names == {"list_tests", "find_polluter", "replay_order", "shared_state", "explain"}
    assert body["polluters"][0]["test"].endswith("::test_apply_coupon")
    assert "skeptic" in detail


def test_errors_reach_the_client_with_a_reason():
    async def script(session):
        return [await session.call_tool("list_tests", {"repository": r, "scope": s})
                for r, s in (("/", ["."]), (str(ROOT), ["@/etc/hostname"]))]

    outside, argfile = talk(script)
    assert outside.is_error and "FLINT_ALLOWED_ROOTS" in outside.content[0].text
    assert argfile.is_error and "Scope" in argfile.content[0].text


def test_repositories_outside_the_allowed_roots_are_refused():
    from flint.mcp_server import allowed, scoped
    with pytest.raises(ValueError):
        allowed("/")
    with pytest.raises(ValueError):
        scoped(ROOT, ["--co"])
    with pytest.raises(ValueError):
        scoped(ROOT, ["../elsewhere"])
    with pytest.raises(ValueError):
        scoped(ROOT, ["@args.txt"])
