"""Approximate read/write profiles of test functions, taken from the AST."""
import ast
import hashlib
from dataclasses import dataclass
from pathlib import Path

MAX_SOURCE_BYTES = 1_000_000
MUTATION_METHODS = frozenset({
    "add", "append", "clear", "discard", "extend", "insert", "pop", "popitem",
    "remove", "reverse", "setdefault", "sort", "update",
})


def normalize_node(root, nodeid):
    file, _, selector = nodeid.partition("::")
    path = (Path(root) / file).resolve()
    if not selector or not path.is_relative_to(Path(root).resolve()):
        raise ValueError(f"Not a test inside the repository: {nodeid}")
    return path.relative_to(Path(root).resolve()).as_posix() + "::" + selector


@dataclass(frozen=True, order=True)
class Resource:
    module: str
    name: str
    path: tuple = ()

    def child(self, part):
        return Resource(self.module, self.name, self.path + (part,))

    def label(self):
        return self.module + "::" + self.name + "".join("/" + p for p in self.path)


def _key(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, int, bool, type(None))):
        # Never pass literal application values to the model or the report.
        encoded = repr((type(node.value).__name__, node.value)).encode()
        return "key#" + hashlib.sha256(encoded).hexdigest()[:16]
    return "*"


def _module_name(root, file):
    parts = list(file.relative_to(root).with_suffix("").parts)
    if parts and parts[0] == "src":
        parts = parts[1:]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


class Bindings(ast.NodeVisitor):
    """Approximate Python lexical local/global bindings without nested scopes."""
    def __init__(self, fn):
        self.locals = {
            arg.arg for arg in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs
        }
        for arg in (fn.args.vararg, fn.args.kwarg):
            if arg:
                self.locals.add(arg.arg)
        self.globals = set()
        for node in fn.body:
            self.visit(node)
        self.locals -= self.globals

    def visit_Name(self, node):
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.locals.add(node.id)

    def visit_Global(self, node):
        self.globals.update(node.names)

    def visit_Import(self, node):
        for alias in node.names:
            self.locals.add(alias.asname or alias.name.split(".")[0])

    def visit_ImportFrom(self, node):
        for alias in node.names:
            self.locals.add(alias.asname or alias.name)

    def visit_FunctionDef(self, node):
        self.locals.add(node.name)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        self.locals.add(node.name)

    def visit_Lambda(self, node):
        pass


class Module:
    def __init__(self, root, file):
        self.name = _module_name(root, file)
        self.tree = ast.parse(file.read_bytes(), filename=str(file))
        self.names = set()
        self.imported_objects = {}
        self.imported_modules = {}
        self.helpers = {}
        self.classes = set()
        for stmt in self.tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.helpers[stmt.name] = stmt
            elif isinstance(stmt, ast.ClassDef):
                self.classes.add(stmt.name)
            elif isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                for target in targets:
                    self.names.update(n.id for n in ast.walk(target)
                                      if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
            elif isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    bound = alias.asname or alias.name.split(".")[0]
                    self.imported_modules[bound] = alias.name if alias.asname else bound
            elif isinstance(stmt, ast.ImportFrom) and stmt.level == 0 and stmt.module:
                for alias in stmt.names:
                    if alias.name != "*":
                        self.imported_objects[alias.asname or alias.name] = Resource(stmt.module, alias.name)

    def find(self, selector):
        current = self.tree
        for name in selector.split("[", 1)[0].split("::"):
            found = [
                x for x in getattr(current, "body", [])
                if isinstance(x, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                and x.name == name
            ]
            if len(found) != 1:
                return None
            current = found[0]
        return current if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef)) else None


class Accesses(ast.NodeVisitor):
    def __init__(self, module, fn, depth=0, stack=()):
        self.module = module
        self.bindings = Bindings(fn)
        self.depth = depth
        self.stack = stack + (fn.name,)
        self.reads = {}
        self.writes = {}
        self.helpers = set()
        for node in fn.body:
            self.visit(node)

    def resolve(self, node):
        if isinstance(node, ast.Name):
            if node.id in self.bindings.locals:
                return None
            if node.id in self.module.imported_objects:
                return self.module.imported_objects[node.id]
            if (node.id in self.module.names or node.id in self.bindings.globals
                    or node.id in self.module.classes or node.id in self.module.helpers):
                return Resource(self.module.name, node.id)
            return None
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name):
                name = node.value.id
                if name not in self.bindings.locals and name in self.module.imported_modules:
                    return Resource(self.module.imported_modules[name], node.attr)
            base = self.resolve(node.value)
            return base.child("attr:" + node.attr) if base else None
        if isinstance(node, ast.Subscript):
            base = self.resolve(node.value)
            return base.child(_key(node.slice)) if base else None
        if isinstance(node, ast.Call) and self.attribute_call(node) == "getattr":
            base = self.resolve(node.args[0])
            return base.child("attr:" + node.args[1].value) if base else None
        return None

    def attribute_call(self, node):
        """Name of the builtin when this is getattr/setattr/delattr with a literal name."""
        if (isinstance(node.func, ast.Name) and node.func.id in ("getattr", "setattr", "delattr")
                and node.func.id not in self.bindings.locals
                and node.func.id not in self.module.names
                and node.func.id not in self.module.helpers
                and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)):
            return node.func.id
        return None

    def record(self, resource, node, write=False):
        if resource:
            table = self.writes if write else self.reads
            table.setdefault(resource, set()).add(node.lineno)

    def access(self, node):
        resource = self.resolve(node)
        if resource:
            self.record(resource, node, isinstance(node.ctx, (ast.Store, ast.Del)))
        return resource

    def visit_Name(self, node):
        self.access(node)

    def visit_Attribute(self, node):
        # Do not also record an ancestor read when a specific member is accessed.
        if not self.access(node):
            self.visit(node.value)

    def visit_Subscript(self, node):
        if not self.access(node):
            self.visit(node.value)
        self.visit(node.slice)

    def visit_AugAssign(self, node):
        self.record(self.resolve(node.target), node.target)
        self.visit(node.target)
        self.visit(node.value)

    def visit_Call(self, node):
        builtin = self.attribute_call(node)
        base = self.resolve(node.args[0]) if builtin else None
        if base:
            self.record(base.child("attr:" + node.args[1].value), node, builtin != "getattr")
            for arg in node.args[2:]:
                self.visit(arg)
            return
        if isinstance(node.func, ast.Name):
            name = node.func.id
            if (name in self.module.helpers and name not in self.bindings.locals
                    and name not in self.stack and self.depth < 3):
                nested = Accesses(self.module, self.module.helpers[name], self.depth + 1, self.stack)
                self.helpers.update(nested.helpers | {name})
                for own, other in ((self.reads, nested.reads), (self.writes, nested.writes)):
                    for resource, lines in other.items():
                        own.setdefault(resource, set()).update(lines)
            else:
                self.visit(node.func)
        elif isinstance(node.func, ast.Attribute):
            receiver = self.resolve(node.func.value)
            if receiver:
                method = node.func.attr
                relevant = receiver
                if method in {"get", "pop", "setdefault"} and node.args:
                    relevant = receiver.child(_key(node.args[0]))
                self.record(relevant, node)
                if method in MUTATION_METHODS:
                    self.record(relevant, node, write=True)
            else:
                self.visit(node.func)
        else:
            self.visit(node.func)
        for arg in node.args:
            self.visit(arg)
        for keyword in node.keywords:
            self.visit(keyword.value)

    def visit_FunctionDef(self, node):
        pass

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_ClassDef = visit_FunctionDef
    visit_Lambda = visit_FunctionDef


class Analyzer:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.cache = {}

    def profile(self, nodeid):
        try:
            nodeid = normalize_node(self.root, nodeid)
            file, selector = nodeid.split("::", 1)
            path = self.root / file
            if file not in self.cache:
                self.cache[file] = Module(self.root, path) if path.stat().st_size <= MAX_SOURCE_BYTES else None
            module = self.cache[file]
            fn = module.find(selector) if module else None
            return Accesses(module, fn) if fn else None
        except (OSError, SyntaxError, UnicodeError, ValueError, RecursionError):
            return None


def overlap(write, read):
    if (write.module, write.name) != (read.module, read.name):
        return 0
    for a, b in zip(write.path, read.path):
        if a != b and "*" not in (a, b):
            return 0
    if write.path == read.path and "*" not in write.path:
        return 2
    return 1
