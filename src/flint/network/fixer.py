"""Finds what a polluter leaves behind and changes the tests so that it does not."""
import ast
import re
import shutil
import stat
import tempfile
import time
from pathlib import Path

from flint.fixes import add_to_source, can_write, fixture, label, narrow_scope, patch
from flint.network.agents import Agent

ORIGINS = {"project": 0, "library": 1, "stdlib": 2}
TOP_LEVEL = {".git", ".venv", "venv", ".tox", "node_modules", "out"}


MAX_FILES, MAX_BYTES = 50_000, 1_000_000_000


class CannotFix(Exception):
    pass


def copy_project(root, target):
    files = size = 0

    def skip(folder, names):
        nonlocal files, size
        skipped = []
        for name in names:
            path = Path(folder) / name
            mode = path.lstat().st_mode
            if (name == "__pycache__" or (Path(folder) == root and name in TOP_LEVEL)
                    or not (stat.S_ISREG(mode) or stat.S_ISDIR(mode) or stat.S_ISLNK(mode))):
                skipped.append(name)
            elif stat.S_ISREG(mode):
                files, size = files + 1, size + path.lstat().st_size
        if files > MAX_FILES or size > MAX_BYTES:
            raise CannotFix("the project is too large to copy")
        return skipped
    shutil.copytree(root, target, symlinks=True, ignore=skip)


def read(path):
    try:
        text = path.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        text = "\ufeff"
    if text.startswith("\ufeff"):
        raise CannotFix(f"{path.name} is not plain UTF-8")
    return text


def editable(root, path):
    """A regular file inside root that is not reached through a symlink."""
    target = root / path
    return target.suffix == ".py" and target.is_file() and target.resolve() == root.resolve() / path


def write(root, path, text):
    if not editable(root, path):
        raise CannotFix(f"{path} is a link")
    (root / path).write_bytes(text.encode("utf-8"))


def defines(source, nodeid):
    name = nodeid.split("::")[-1].split("[")[0]
    return any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name
               for n in ast.walk(ast.parse(source)))


class Fixer(Agent):
    name = "fixer"

    def __init__(self, backend, max_changes=80, max_fixtures=6):
        self.backend, self.max_changes, self.max_fixtures = backend, max_changes, max_fixtures

    def act(self, case):
        polluter, victim = case.tests[case.polluters[0]], case.tests[case.victim]
        started = time.perf_counter()
        self.deadline = started + case.ledger.left
        self.causes = []
        try:
            case.fix = self._fix(case, polluter, victim)
        except (CannotFix, RuntimeError, OSError, shutil.Error, SyntaxError, ValueError) as exc:
            case.fix = self._without_fix(str(exc)[:300])
        case.ledger.charge(self.name, time.perf_counter() - started)
        case.note(self.name, case.fix["status"].lower(), state=case.fix.get("state", []))

    def _without_fix(self, reason):
        if self.causes:
            return {"status": "CAUSE_ONLY", "state": [label(c) for c in self.causes[0]], "reason": reason}
        return {"status": "NOT_FOUND", "reason": reason}

    def _left(self):
        left = self.deadline - time.perf_counter()
        if left <= 0:
            raise RuntimeError("the budget ran out")
        return left

    def _run(self, jobs, backend=None):
        files = sorted({n.split("::")[0] for job in jobs for n in job["nodes"]})
        rows = (backend or self.backend).batch(jobs, files, deadline=self._left())[1:]
        return rows + [{"status": "ERROR", "seconds": []}] * (len(jobs) - len(rows))

    def _fix(self, case, polluter, victim):
        nodes = [polluter, victim]
        changes, preload, shared = self._trace(nodes)
        self.causes = self._causes(nodes, changes, preload) if changes else []
        candidates = self._restoring(polluter) + self._narrowing(shared)
        if not candidates:
            return self._without_fix("no change to the tests can be written for this" if self.causes
                                     else "nothing reachable from modules explains the failure")
        reason = "no change to the tests repaired it"
        with tempfile.TemporaryDirectory(prefix="flint-fix-") as tmp:
            copy = Path(tmp).resolve() / self.backend.root.name
            copy_project(self.backend.root, copy)
            checker = type(self.backend)(copy, self.backend.python, self.backend.timeout)
            if [r["status"] for r in self._run([{"nodes": nodes}, {"nodes": [victim]}], checker)] \
                    != ["FAIL", "PASS"]:
                return self._without_fix("a copy of the project does not behave like the original")
            alone = self._alone(checker, nodes)
            normal = self._suite(case, checker)
            for candidate in candidates:
                before = {path: read(copy / path) for path in candidate["edits"]}
                for path, text in candidate["edits"].items():
                    write(copy, path, text)
                if self._repairs(checker, nodes):
                    broken = self._broken(normal, self._suite(case, checker))
                    if self._alone(checker, nodes) != alone:
                        broken = "a test file fail when it is run alone"
                    if not broken:
                        edits = candidate.pop("edits")
                        return {"status": "VERIFIED", **candidate, "suite_checked": normal is not None,
                                "still_failing_after": self._others(case, checker),
                                "patch": "".join(patch(p, before[p], t) for p, t in edits.items())}
                    reason = f"the best candidate makes {broken}"
                for path, text in before.items():
                    write(copy, path, text)
        return self._without_fix(reason)

    def _restoring(self, polluter):
        """Fixtures that put the changed state back after each test, class or module."""
        path = polluter.split("::")[0]
        if not self.causes or not editable(self.backend.root, path):
            return []
        source = read(self.backend.root / path)
        if not defines(source, polluter):  # doctests and generated tests
            return []
        taken = set(re.findall(r"\w+", source))
        for folder in (self.backend.root / path).parents:
            if folder.is_relative_to(self.backend.root) and (folder / "conftest.py").is_file():
                taken.update(re.findall(r"\w+", (folder / "conftest.py").read_text(errors="replace")))
        found = []
        for group in [g for g in self.causes if all(can_write(c) for c in g)][:self.max_fixtures]:
            for scope in ("function", "class", "module"):
                text = fixture(group, str(self.backend.root / path), scope, taken)
                found.append({"kind": "restore", "state": [label(c) for c in group], "file": path,
                              "fixture": text, "edits": {path: add_to_source(source, text)}})
        return found

    def _narrowing(self, shared):
        """Give each test its own copy of a fixture object that both tests use."""
        single = []
        for item in shared:
            path = Path(item["file"])
            if not path.is_relative_to(self.backend.root) \
                    or not editable(self.backend.root, path.relative_to(self.backend.root)):
                continue
            changed = narrow_scope(read(path), item["name"])
            if changed:
                single.append((item["name"], path.relative_to(self.backend.root).as_posix()))
        groups = [[s] for s in single] + ([single] if len(single) > 1 else [])
        found = []
        for group in groups:
            edits = {}
            for name, path in group:
                edits[path] = narrow_scope(edits.get(path) or read(self.backend.root / path), name)
            found.append({"kind": "narrow", "state": [f"fixture {name}" for name, _ in group],
                          "file": group[0][1], "edits": edits})
        return found

    def _trace(self, nodes):
        """Changes made by the polluter, if undoing them repairs the victim."""
        preload = []
        for _ in range(2):
            rows = self._run([{"nodes": nodes, "undo": u, "preload": preload}
                              for u in ("all", "project", "library")])
            for row, origin in zip(rows, ("all", "project", "library")):
                if row["status"] == "PASS":
                    changes = [c for c in row["changes"] if origin in ("all", c["origin"])]
                    changes.sort(key=lambda c: (ORIGINS[c["origin"]], len(c["path"]), c["id"]))
                    return changes, preload, rows[0].get("shared", [])
            imported = rows[0].get("imported", [])
            if not imported:
                break
            preload = imported
        return None, preload, rows[0].get("shared", [])

    def _causes(self, nodes, changes, preload):
        """Single changes that repair the victim on their own, or one reduced set."""
        def repaired(sets):
            rows = self._run([{"nodes": nodes, "undo": [c["id"] for c in s], "preload": preload}
                              for s in sets])
            return [r["status"] == "PASS" for r in rows]

        singles = [[c] for c in changes[:self.max_changes]]
        good = [s for s, ok in zip(singles, repaired(singles)) if ok]
        if good:
            return good
        current, size = list(changes), max(1, len(changes) // 2)
        while True:
            chunks = [current[i:i + size] for i in range(0, len(current), size)]
            rest = [[c for c in current if c not in chunk] for chunk in chunks]
            ok = repaired(rest) if len(chunks) > 1 else [False]
            if any(ok):
                current = rest[ok.index(True)]
                size = min(size, max(1, len(current) // 2))
            elif size > 1:
                size //= 2
            else:
                break
        return [current] if len(current) <= 4 else []

    def _repairs(self, backend, nodes):
        jobs = [{"nodes": nodes}, {"nodes": nodes}, {"nodes": nodes[1:]}]
        return all(r["status"] == "PASS" for r in self._run(jobs, backend))

    def _alone(self, backend, nodes):
        """Each test with only its own file collected, as when one file is run."""
        return [self._run([{"nodes": [n]}], backend)[0]["status"] for n in nodes]

    def _others(self, case, backend):
        victim = case.tests[case.victim]
        others = [case.tests[p] for p in case.polluters[1:]]
        rows = self._run([{"nodes": [p, victim]} for p in others], backend) if others else []
        return [p for p, r in zip(others, rows) if r["status"] != "PASS"]

    def _suite(self, case, backend):
        """Outcome of every test in one ordinary run, or None if it does not finish."""
        rows = self._run([{"nodes": case.tests, "every": True}] * 2, backend)
        if any("statuses" not in r for r in rows):
            return None
        return {t: a if a == b else "FLAKY"
                for t, a, b in zip(case.tests, rows[0]["statuses"], rows[1]["statuses"])}

    @staticmethod
    def _broken(before, after):
        if before is None:
            return None
        if after is None:
            return "the full run crash or hang"
        return next((f"{t} fail" for t in before if before[t] == "PASS" and after[t] != "PASS"), None)
