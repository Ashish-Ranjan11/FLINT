"""Write pytest suites with shared-state bugs, then measure roles by running them.

Each suite is built around one mechanism (dictionary key, class attribute, list,
environment variable, imported module, function cache, dynamic attribute). Four
more are kept for final checks: a counter behind `global`, a nested object, an
opaque client whose state only changes inside its methods, and a store module that
is only reached through its functions. The
generator never records which test pollutes what: the labels come from replays.
"""
import argparse
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

KINDS = ("dict_key", "class_attr", "registry", "environ", "module", "cache", "dynamic")
RESERVED = ("counter", "nested", "opaque", "store")
NOUNS = "order invoice user token session report cart theme locale quota route parser queue ledger badge feed".split()
VERBS = "export load render parse apply update check sync merge build submit restore clear switch".split()


class Suite:
    def __init__(self, kind, rng):
        self.kind, self.rng = kind, rng
        self.nouns = rng.sample(NOUNS, 4)
        self.names, self.tests, self.head, self.helpers = set(), [], ["import os"], []

    def name(self, hint=None):
        while True:
            parts = [self.rng.choice(VERBS), self.rng.choice(self.nouns)]
            if hint and self.rng.random() < 0.6:
                parts[1] = hint
            if self.rng.random() < 0.5:
                parts.append(self.rng.choice(("ok", "twice", "empty", "large", "strict", "fast")))
            name = "_".join(parts)
            if name not in self.names:
                self.names.add(name)
                return name
            self.names.add(name)
            parts.append(str(len(self.names)))
            name = "_".join(parts)
            if name not in self.names:
                self.names.add(name)
                return name

    # Expressions to read, dirty and clean slot s.
    def access(self, s):
        k, up = self.kind, s.upper()
        return {
            "dict_key": (f'CONFIG["{s}"]', f'CONFIG["{s}"] = {{v}}', f'CONFIG["{s}"] = 0'),
            "class_attr": (f"Service.{s}", f"Service.{s} = {{v}}", f"Service.{s} = 0"),
            "registry": (f"len({up})", f"{up}.append({{v}})", f"{up}.clear()"),
            "environ": (f'int(os.environ.get("APP_{up}", "0"))',
                        f'os.environ["APP_{up}"] = str({{v}})', f'os.environ.pop("APP_{up}", None)'),
            "module": (f"state.{s}", f"state.{s} = {{v}}", f"state.{s} = 0"),
            "cache": (f"lookup_{s}()", f"lookup_{s}.value = {{v}}", f"lookup_{s}.value = 0"),
            "dynamic": (f'getattr(Service, "{s}")', f'setattr(Service, "{s}", {{v}})',
                        f'setattr(Service, "{s}", 0)'),
            "counter": (f"{up}", f"global {up}\n    {up} = {{v}}", f"global {up}\n    {up} = 0"),
            "nested": (f"APP.settings.{s}", f"APP.settings.{s} = {{v}}", f"APP.settings.{s} = 0"),
            "store": (f'store.fetch("{s}")', f'store.save("{s}", {{v}})', f'store.save("{s}", 0)'),
            "opaque": (f"CLIENT.{s}()", f"CLIENT.use_{s}({{v}})", f"CLIENT.use_{s}(0)"),
        }[k]

    def header(self):
        s, k = self.nouns, self.kind
        if k == "dict_key":
            self.head.append("CONFIG = {" + ", ".join(f'"{n}": 0' for n in s) + "}")
        elif k in ("class_attr", "dynamic"):
            self.head.append("class Service:\n" + "\n".join(f"    {n} = 0" for n in s))
        elif k == "registry":
            self.head += [f"{n.upper()} = []" for n in s]
        elif k == "module":
            self.head.append("import state")
        elif k == "store":
            self.head.append("import store")
        elif k == "counter":
            self.head += [f"{n.upper()} = 0" for n in s]
        elif k == "nested":
            fields = ", ".join(f"{n}=0" for n in s)
            self.head.append("from types import SimpleNamespace\n"
                             f"APP = SimpleNamespace(settings=SimpleNamespace({fields}))")
        elif k == "opaque":
            methods = "".join(
                f"\n    def use_{n}(self, value):\n        self._{n} = value\n"
                f"\n    def {n}(self):\n        return getattr(self, \"_{n}\", 0)\n" for n in s)
            self.head.append("class Client:" + methods + "\n\nCLIENT = Client()")
        elif k == "cache":
            self.head += [f"def lookup_{n}():\n    return lookup_{n}.value\nlookup_{n}.value = 0" for n in s]

    def add(self, body, hint=None):
        name = self.name(hint)
        self.tests.append((name, body))
        return name

    def body(self, role, slot):
        rng = self.rng
        read, dirty, clean = self.access(slot)
        value = rng.randint(1, 9)
        if self.kind == "counter" and role in ("dirty", "clean", "restore"):
            return self.counter_body(role, slot, value)
        line = dirty.format(v=value)
        if role in ("dirty", "clean") and rng.random() < 0.35:
            helper = f"_{rng.choice(('prepare', 'setup', 'use', 'make', 'reset' if role == 'clean' else 'seed'))}_{len(self.helpers)}"
            self.helpers.append(f"def {helper}():\n    {line if role == 'dirty' else clean}")
            line = clean = f"{helper}()"
        if role == "dirty":
            check = "" if rng.random() < 0.3 else f"\n    assert {read} > 0"
            return line + check
        if role == "clean":
            use = dirty.format(v=value) + f"\n    assert {read} > 0\n    " if rng.random() < 0.5 else ""
            return use + clean
        if role == "restore":
            return f"{line}\n    try:\n        assert {read} > 0\n    finally:\n        {clean}" if clean != line \
                else f"{clean}\n    assert True"
        if role == "victim":
            return f"assert {read} == 0"
        if role == "reader":
            return f"assert {read} >= 0"
        a, b = rng.randint(1, 99), rng.randint(1, 99)
        return rng.choice((
            f"values = [{a}, {b}]\n    assert sum(values) == {a + b}",
            f'text = "{slot}"\n    assert text.upper().lower() == text',
            f"CONFIG = {{\"{slot}\": {a}}}\n    assert CONFIG[\"{slot}\"] == {a}",
        ))

    def counter_body(self, role, slot, value):
        """`global` may appear once per function, so these are spelled out."""
        name = slot.upper()
        lines = [f"global {name}"]
        if role != "clean" or self.rng.random() < 0.5:
            lines += [f"{name} = {value}", f"assert {name} > 0"]
        if role == "restore":
            return "\n    ".join(lines[:2] + ["try:", f"    assert {name} > 0", "finally:", f"    {name} = 0"])
        if role == "clean":
            lines.append(f"{name} = 0")
        return "\n    ".join(lines)

    def build(self, size):
        self.header()
        rng = self.rng
        victims = []
        for slot in self.nouns[:rng.randint(2, 3)]:
            victims.append(self.add(self.body("victim", slot), slot))
            for _ in range(rng.choice((1, 1, 1, 2, 2, 3))):
                self.add(self.body("dirty", slot), slot)
            for _ in range(rng.choice((0, 1, 1, 2, 3, 5))):
                self.add(self.body("clean", slot), slot)
            for _ in range(rng.randint(0, 3)):
                self.add(self.body("restore", slot), slot)
        while len(self.tests) < size:
            slot = rng.choice(self.nouns)
            role = rng.choices(("plain", "reader", "dirty_other"), (6, 2, 1))[0]
            if role == "dirty_other":  # touches state no victim looks at
                slot, role = self.nouns[3], "dirty"
            self.add(self.body(role, slot), slot if rng.random() < 0.5 else None)
        rng.shuffle(self.tests)
        text = "\n\n".join(self.head) + "\n\n\n" + "\n\n\n".join(
            self.helpers + [f"def test_{n}():\n    {b}" for n, b in self.tests]) + "\n"
        return text, [f"test_suite.py::test_{v}" for v in victims]


def replay(folder, sequences):
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        jobs, out = Path(tmp) / "jobs", Path(tmp) / "out"
        jobs.write_text("".join(json.dumps({"id": i, "nodes": s}) + "\n"
                                for i, s in enumerate(sequences)))
        subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "flint.forkserver", "-p",
             "no:cacheprovider", "--rootdir", str(folder), "--flint-jobs", str(jobs),
             "--flint-results", str(out)],
            cwd=folder, check=True, stdout=subprocess.DEVNULL,
            env={"PATH": "/usr/bin:/bin", "PYTHONPATH": f"{root}/src:{folder}"})
        return [json.loads(line) for line in out.read_text().splitlines()]


def measure(folder, victims, rng, groups=40):
    tests = replay(folder, [])[0]["collected"]
    index = {t: i for i, t in enumerate(tests)}
    record = {"tests": tests, "victims": []}
    for victim in victims:
        others = [t for t in tests if t != victim]
        rows = replay(folder, [[victim]] + [[c, victim] for c in others])[1:]
        assert rows[0]["status"] == "PASS"
        polluters = [c for c, r in zip(others, rows[1:]) if r["status"] == "FAIL"]
        if not polluters:
            continue
        rest = [c for c in others if c not in polluters]
        rows = replay(folder, [[polluters[0], c, victim] for c in rest])[1:]
        cleaners = [c for c, r in zip(rest, rows) if r["status"] == "PASS"]
        orders = [rng.sample(others, min(len(others), rng.choice((2, 4, 8, 16, 32))))
                  for _ in range(groups)]
        seen = replay(folder, [o + [victim] for o in orders])[1:]
        record["victims"].append({
            "victim": index[victim], "polluters": [index[t] for t in polluters],
            "cleaners": [index[t] for t in cleaners],
            "groups": [{"order": [index[t] for t in o], "failed": r["status"] == "FAIL"}
                       for o, r in zip(orders, seen)]})
    return record


def agreement(record):
    agree = total = 0
    for v in record["victims"]:
        for g in v["groups"]:
            state = False
            for i in g["order"]:
                state = True if i in v["polluters"] else False if i in v["cleaners"] else state
            agree += state == g["failed"]
            total += 1
    return agree, total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-kind", type=int, default=20)
    parser.add_argument("--output", default="out/suites")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--kinds", nargs="+", choices=KINDS + RESERVED, default=KINDS)
    args = parser.parse_args()
    root = Path(args.output).resolve()
    agree = total = 0
    for kind in args.kinds:
        for k in range(args.per_kind):
            rng = random.Random(f"{args.seed}:{kind}:{k}")
            folder = root / f"{kind}_{k:02d}"
            if (folder / "roles.json").exists():  # resume an interrupted run
                a, t = agreement(json.loads((folder / "roles.json").read_text()))
                agree, total = agree + a, total + t
                continue
            folder.mkdir(parents=True, exist_ok=True)
            suite = Suite(kind, rng)
            text, victims = suite.build(rng.choice((40, 60, 90, 140)))
            (folder / "test_suite.py").write_text(text)
            if kind == "module":
                (folder / "state.py").write_text("".join(f"{n} = 0\n" for n in suite.nouns))
            if kind == "store":
                (folder / "store.py").write_text(
                    "_rows = {}\n\n\ndef save(name, value):\n    _rows[name] = value\n\n\n"
                    "def fetch(name):\n    return _rows.get(name, 0)\n")
            record = measure(folder, victims, rng)
            record["kind"] = kind
            # the bodies take microseconds, so sample durations
            gen = np.random.default_rng(rng.randrange(2**32))
            record["seconds"] = [round(float(x), 4) for x in
                                 np.clip(gen.lognormal(-1.5, 1.2, len(record["tests"])), 0.005, 30)]
            (folder / "roles.json").write_text(json.dumps(record))
            a, t = agreement(record)
            agree, total = agree + a, total + t
        print(kind, "done", flush=True)
    print(f"Role model agrees with {agree}/{total} replayed group runs")


if __name__ == "__main__":
    main()
