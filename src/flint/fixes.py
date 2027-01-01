"""Turn state changes into a pytest fixture and a patch."""
import ast
import difflib
import re


def split_lines(text):
    """Like splitlines(keepends=True), but form feeds and the like do not end a line."""
    return re.findall(r"[^\n]*\n|[^\n]+", text)


def expression(change):
    return change["module"] + change["path"]


def label(change):
    return expression(change) + (f".{change['name']}" if change["name"] else "")


def can_write(change):
    parts = change["module"].split(".") + ([change["name"]] if change["name"] else [])
    return all(p.isidentifier() for p in parts) and "<" not in change["path"]


def _lines(change, own_file, suffix):
    """(setup lines, teardown lines) for one change."""
    saved, target = f"saved{suffix}", f"target{suffix}"
    if change["file"] and change["file"] == own_file:
        setup = ["import sys", f"{target} = sys.modules[__name__]{change['path']}"]
    else:
        setup = [f"import {change['module']}", f"{target} = {expression(change)}"]
    kind, name = change["kind"], change["name"]
    if kind == "attr" and change["missing"]:
        return setup, [f"if {name!r} in vars({target}):", f"    del {target}.{name}"]
    if kind == "attr":
        value = f"vars({target})[{name!r}]" if change["raw"] else f"{target}.{name}"
        return setup + [f"{saved} = {value}"], [f"{target}.{name} = {saved}"]
    if kind == "cache":
        return setup, [f"{target}.cache_clear()"]
    copy = {"list": "list", "deque": "list", "set": "set"}.get(kind, "dict")
    setup.append(f"{saved} = {copy}({target})")
    if kind == "list":
        return setup, [f"{target}[:] = {saved}"]
    if kind == "modules":
        return setup, [f"{target}.update({saved})"]
    return setup, [f"{target}.clear()", f"{target}.{'extend' if kind == 'deque' else 'update'}({saved})"]


def fixture(changes, own_file, scope="function", taken=()):
    last = changes[0]["name"] or re.findall(r"\w+", expression(changes[0]))[-1]
    name = "restore_" + re.sub(r"\W+", "_", last).strip("_").lower()
    base, number = name, 2
    while name in taken:
        name, number = f"{base}_{number}", number + 1
    setup, teardown = [], []
    for i, change in enumerate(changes):
        a, b = _lines(change, own_file, "" if len(changes) == 1 else str(i + 1))
        setup += [line for line in a if line not in setup]
        teardown += b
    where = 'autouse=True' if scope == "function" else f'scope="{scope}", autouse=True'
    body = [f"@pytest.fixture({where})", f"def {name}():"]
    body += ["    " + line for line in setup + ["yield"] + teardown]
    return "\n".join(body) + "\n"


def add_to_source(source, text):
    """Append the fixture, importing pytest at the top when the file does not."""
    newline = "\r\n" if "\r\n" in source else "\n"
    lines = split_lines(source)
    tree = ast.parse(source)
    if not any(isinstance(n, ast.Import) and any(a.name == "pytest" and not a.asname for a in n.names)
               for n in tree.body):
        at = 0
        for node in tree.body:
            is_doc = isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
            is_future = isinstance(node, ast.ImportFrom) and node.module == "__future__"
            if not (is_doc or is_future):
                first = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
                at = first - 1
                break
            at = node.end_lineno
        lines.insert(at, "import pytest" + newline)
    if lines and not lines[-1].endswith(("\n", "\r")):
        lines[-1] += newline
    return "".join(lines) + (newline * 2) + text.replace("\n", newline)


def narrow_scope(source, name):
    """The same source with fixture `name` created anew for every test, or None."""
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for call in node.decorator_list:
            if not (isinstance(call, ast.Call) and ast.unparse(call.func).endswith("fixture")):
                continue
            keywords = {k.arg: k.value for k in call.keywords}
            given = keywords.get("name")
            if (given.value if isinstance(given, ast.Constant) else node.name) != name:
                continue
            value = keywords.get("scope") or (call.args[0] if call.args else None)
            if value is None or value.lineno != value.end_lineno:
                return None
            lines = split_lines(source)
            line = lines[value.lineno - 1].encode()
            lines[value.lineno - 1] = (
                line[:value.col_offset] + b'"function"' + line[value.end_col_offset:]).decode()
            return "".join(lines)
    return None


def patch(path, before, after):
    out = []
    for line in difflib.unified_diff(split_lines(before), split_lines(after),
                                     f"a/{path}", f"b/{path}"):
        out.append(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n")
    return "".join(out)
