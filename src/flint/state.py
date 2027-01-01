"""Record the state reachable from imported modules, compare it later, put it back.

Runs inside the project's own interpreter, so only the standard library is used.
"""
import collections
import importlib
import os
import sys
import sysconfig
import time
import types

IGNORED = {"_pytest", "pytest", "pluggy", "flint", "iniconfig", "py", "__main__", "gc", "importlib",
           "_frozen_importlib", "_frozen_importlib_external", "zipimport", "linecache", "tokenize"}
SKIPPED_NAMES = {"__warningregistry__", "__builtins__", "__annotations__", "__cached__", "__doc__",
                 "__spec__", "__loader__", "__weakref__", "__dict__"}
SIMPLE = (int, float, complex, str, bytes, bool, type(None))
DEPTH = {"project": 8, "library": 4, "stdlib": 3}
MAX_OBJECTS = 200000
MAX_SECONDS = 5.0


def _origin(module, root):
    file = getattr(module, "__file__", None)
    if not isinstance(file, str):
        return "stdlib"
    file = os.path.realpath(file)
    if "site-packages" in file or "dist-packages" in file:
        return "library"
    if file.startswith(os.path.realpath(root) + os.sep):
        return "project"
    if file.startswith(os.path.realpath(sysconfig.get_paths()["stdlib"])):
        return "stdlib"
    return "library"


def _same(a, b):
    return a is b or (type(a) is type(b) and isinstance(a, SIMPLE) and a == b)


def _same_items(a, b):
    return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))


class Change:
    """One restorable difference. `where` is a module name plus an access path."""

    def __init__(self, node, name=None, missing=False):
        self.node, self.name, self.missing = node, name, missing

    @property
    def id(self):
        return "|".join((self.node.module, self.node.path, self.node.kind, self.name or ""))

    def describe(self):
        value = self.node.saved.get(self.name) if self.name else None
        return {"id": self.id, "module": self.node.module, "path": self.node.path,
                "kind": self.node.kind, "name": self.name, "missing": self.missing,
                "origin": self.node.origin, "file": self.node.file,
                "raw": (isinstance(self.node.target, type) and hasattr(type(value), "__get__")
                        and not isinstance(value, types.FunctionType))}

    def undo(self):
        node, target = self.node, self.node.target
        if node.kind == "attr":
            if self.missing:
                delattr(target, self.name)
            else:
                setattr(target, self.name, node.saved[self.name])
        elif node.kind == "list":
            target[:] = node.saved
        elif node.kind == "deque":
            target.clear()
            target.extend(node.saved)
        elif node.kind == "modules":
            target.update(node.saved)
        elif node.kind == "cache":
            target.cache_clear()
        else:
            target.clear()
            target.update(node.saved)


class Node:
    __slots__ = ("target", "kind", "saved", "module", "path", "origin", "file")

    def __init__(self, target, kind, saved, module, path, origin, file):
        self.target, self.kind, self.saved = target, kind, saved
        self.module, self.path, self.origin, self.file = module, path, origin, file

    def changes(self):
        now = self.target
        if self.kind == "attr":
            current = dict(vars(now))
            for name in list(self.saved) + [n for n in current if n not in self.saved]:
                if name in SKIPPED_NAMES or not isinstance(name, str) or name.startswith("_abc_"):
                    continue
                if name not in self.saved:
                    if not isinstance(current[name], types.ModuleType):
                        yield Change(self, name, missing=True)
                elif name not in current or not _same(current[name], self.saved[name]):
                    yield Change(self, name)
            return
        if self.kind == "modules":
            changed = any(now.get(k) is not v for k, v in self.saved.items())
        elif self.kind == "cache":
            changed = now.cache_info() != self.saved
        elif self.kind == "set":
            changed = set(now) != self.saved
        elif self.kind in ("list", "deque"):
            changed = not _same_items(list(now), self.saved)
        else:
            current = dict(now.items())
            changed = (list(current) != list(self.saved)
                       or not _same_items(list(current.values()), list(self.saved.values())))
        if changed:
            yield Change(self)


class Snapshot:
    def __init__(self, root):
        self.nodes, self.seen = [], set()
        self.deadline = time.monotonic() + MAX_SECONDS
        self.before = set(sys.modules)
        self._special("sys", ".modules", sys.modules, "modules")
        self._special("os", ".environ", os.environ, "dict")
        self.seen.add(id(getattr(os.environ, "_data", None)))  # posix.environ
        roots = []
        for name, module in list(sys.modules.items()):
            if not isinstance(module, types.ModuleType) or name.split(".")[0] in IGNORED:
                continue
            origin = _origin(module, root)
            leaf = name.split(".")[-1]
            is_test = leaf.startswith("test") or leaf.endswith("_test") or leaf == "conftest"
            rank = {"project": 0, "library": 2, "stdlib": 3}[origin] + (is_test and origin == "project")
            roots.append((rank, len(name), name, origin, module))
        for _, _, name, origin, module in sorted(roots, key=lambda r: r[:3]):
            self._walk(module, name, origin)

    def _special(self, module, path, target, kind):
        self.seen.add(id(target))
        self.nodes.append(Node(target, kind, dict(target.items()), module, path, "stdlib", None))

    def _walk(self, module, name, origin):
        file = getattr(module, "__file__", None)
        queue = collections.deque([(module, "", 0)])
        while queue:
            if len(self.nodes) > MAX_OBJECTS or time.monotonic() > self.deadline:
                return
            target, path, depth = queue.popleft()
            if id(target) in self.seen or isinstance(target, SIMPLE):
                continue
            if isinstance(target, types.ModuleType) and depth:
                continue
            owner = getattr(target if isinstance(target, (type, types.FunctionType)) else type(target),
                            "__module__", None)
            if isinstance(owner, str) and owner.split(".")[0] in IGNORED:
                continue
            try:
                kind, saved, children = self._read(target)
            except Exception:  # odd descriptors and proxies
                continue
            if kind is None and not children:
                continue
            self.seen.add(id(target))
            if kind:
                self.nodes.append(Node(target, kind, saved, name, path, origin, file))
            if depth < DEPTH[origin]:
                queue.extend((child, path + step, depth + 1) for step, child in children)

    @staticmethod
    def _read(target):
        """(kind, saved copy, [(access step, child)])"""
        cls = type(target)
        if isinstance(target, dict):
            saved = dict(dict.items(target))
            return "dict", saved, [("[%r]" % (k,), v) for k, v in saved.items()
                                   if isinstance(k, (str, int))]
        if cls is list:
            return "list", list(target), [("[%d]" % i, v) for i, v in enumerate(target[:200])]
        if cls is tuple:
            return None, None, [("[%d]" % i, v) for i, v in enumerate(target[:200])]
        if cls is collections.deque:
            return "deque", list(target), []
        if cls is set:
            return "set", set(target), []
        if hasattr(cls, "cache_info") and hasattr(cls, "cache_clear"):
            return "cache", target.cache_info(), [(".__wrapped__", target.__wrapped__)]
        if cls in (staticmethod, classmethod):
            return None, None, [(".__func__", target.__func__)]
        if not hasattr(target, "__dict__"):
            return None, None, []
        saved = dict(vars(target))
        children = [("." + k, v) for k, v in saved.items()
                    if isinstance(k, str) and k.isidentifier() and k not in SKIPPED_NAMES]
        if cls is types.FunctionType:
            children += [(".__defaults__[%d]" % i, v) for i, v in enumerate(target.__defaults__ or ())]
            for i, cell in enumerate(target.__closure__ or ()):
                try:
                    children.append((".__closure__[%d].cell_contents" % i, cell.cell_contents))
                except ValueError:
                    pass
        return "attr", saved, children

    def changes(self):
        found = []
        for node in self.nodes:
            try:
                found.extend(node.changes())
            except Exception:
                continue
        return found

    def imported(self):
        return sorted(n for n in sys.modules if n not in self.before and n.split(".")[0] not in IGNORED)


def preload(names):
    for name in names:
        try:
            importlib.import_module(name)
        except Exception:
            pass


def undo(changes, wanted):
    """wanted: "all", an origin, or a list of ids."""
    done = 0
    for change in changes:
        if (wanted == "all" or change.node.origin == wanted
                or (isinstance(wanted, list) and change.id in wanted)):
            try:
                change.undo()
                done += 1
            except Exception:
                continue
    return done
