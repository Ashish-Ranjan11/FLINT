"""MCP server: lets any MCP client hand FLINT a flaky test.

Only repositories under FLINT_ALLOWED_ROOTS (path-separator separated, default:
the directory the server was started in) can be opened, since investigating a
repository runs its test code.
"""
import functools
import os
import uuid
from collections import OrderedDict
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from flint.access import Analyzer, normalize_node, overlap
from flint.network.agents import as_markdown
from flint.network.live import PytestBackend, investigate

server = MCPServer("flint")
REPORTS = OrderedDict()
KEEP = 50
MAX_BUDGET = 1800


def tool(function):
    """Register a tool whose expected errors reach the client with their reason."""
    @functools.wraps(function)
    def call(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except (ValueError, RuntimeError, OSError) as exc:
            raise ToolError(str(exc)) from exc
    return server.tool()(call)


def allowed(repository):
    root = Path(repository).resolve()
    roots = [Path(p).resolve() for p in
             os.environ.get("FLINT_ALLOWED_ROOTS", os.getcwd()).split(os.pathsep) if p]
    if not any(root == r or root.is_relative_to(r) for r in roots):
        raise ValueError(f"{root} is outside FLINT_ALLOWED_ROOTS")
    if not root.is_dir():
        raise ValueError(f"{root} is not a directory")
    return root


def scoped(root, scope):
    for item in scope:
        if item.startswith(("-", "@")) or not (root / item.split("::")[0]).resolve().is_relative_to(root):
            raise ValueError(f"Scope must be a path inside the repository: {item}")
    return list(scope)


@tool
def list_tests(repository: str, scope: list[str] = ["."]) -> list[str]:
    """Collect the pytest test ids in a repository."""
    root = allowed(repository)
    return PytestBackend(root).batch([], scoped(root, scope))[0]["collected"]


@tool
def find_polluter(repository: str, victim: str, scope: list[str] = ["."],
                  budget_seconds: float = 120, find_all: bool = False,
                  suggest_fix: bool = False) -> dict:
    """Find which earlier test makes `victim` fail. Runs tests, within the budget.

    With suggest_fix, also returns a patch that was tested on a copy of the repository.
    """
    root = allowed(repository)
    report = investigate(root, victim, scoped(root, scope), min(budget_seconds, MAX_BUDGET),
                         "all" if find_all else "first", fix=suggest_fix)
    key = uuid.uuid4().hex[:8]
    REPORTS[key] = report
    while len(REPORTS) > KEEP:
        REPORTS.popitem(last=False)
    return {"report_id": key, **{k: v for k, v in report.items() if k != "log"}}


@tool
def replay_order(repository: str, order: list[str]) -> dict:
    """Run tests in exactly this order in a new process; reports the last one's result."""
    root = allowed(repository)
    if not order:
        raise ValueError("Give at least one test")
    nodes = [normalize_node(root, n) for n in order]
    rows = PytestBackend(root).batch([nodes], sorted({n.split("::")[0] for n in nodes}))
    return {"observed": nodes[-1], "status": rows[1]["status"] if len(rows) > 1 else "ERROR"}


@tool
def shared_state(repository: str, candidate: str, victim: str) -> dict:
    """State that `candidate` writes and `victim` reads, from source. Runs nothing."""
    root = allowed(repository)
    analyzer = Analyzer(root)
    a, b = analyzer.profile(candidate), analyzer.profile(victim)
    if a is None or b is None:
        return {"analysed": False, "shared": []}
    return {"analysed": True, "shared": sorted(
        {w.label() for w in a.writes for r in b.reads if overlap(w, r)})}


@tool
def explain(report_id: str) -> dict:
    """The step-by-step evidence log and a Markdown summary of an earlier report."""
    if report_id not in REPORTS:
        raise ValueError("Unknown report id")
    report = REPORTS[report_id]
    return {"summary": as_markdown(report), "log": report["log"]}


def main():
    server.run()


if __name__ == "__main__":
    main()
