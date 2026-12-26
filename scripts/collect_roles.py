"""Measure polluter and cleaner roles for known order-dependent tests.

Input is IDoFT's py-data.csv. For every project we check out the listed commit,
build a virtualenv, and then replay:

  solo      [t]            every test on its own
  pairs     [c, v]         every candidate before every victim
  triples   [p, c, v]      every candidate between a known polluter and victim
  groups    random ordered subsets before the victim, kept aside to test whether
            roles measured on pairs predict longer runs

A victim is kept only if its own baseline never drifts while this is going on.
Project code, setup scripts included, runs offline as an unprivileged user.

Needs Linux, root, uv, and an unprivileged user called "runner". The list is at
https://github.com/TestingResearchIllinois/idoft (py-data.csv).
"""
import argparse
import collections
import concurrent.futures
import csv
import json
import os
import random
import re
import shutil
import subprocess
import time
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
SENTINEL_EVERY = 25


def slug(url):
    return "__".join(url.rstrip("/").split("/")[-2:]).lower()


def sh(cmd, cwd=None, timeout=600, env=None):
    try:
        done = subprocess.run(cmd, cwd=cwd, timeout=timeout, env=env, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        return done.returncode, done.stdout
    except subprocess.TimeoutExpired:
        return -1, "timeout"


BACKENDS = ("setuptools<66", "wheel", "pip<24", "poetry-core", "flit-core", "hatchling",
            "setuptools-scm<8", "hatch-vcs", "pbr")
EXTRAS = {"test", "tests", "testing", "dev", "all"}


def sandboxed(work, repo, command, timeout):
    """Run project code: no network, unprivileged user, nothing from our environment."""
    env = {
        "PATH": f"{work}/venv/bin:/usr/bin:/bin", "HOME": str(work / "home"),
        "TMPDIR": str(work / "tmp"), "LANG": "C.UTF-8",
        "PYTHONPATH": f"{work}/plugin:{repo}:{repo}/src", "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1", "MPLBACKEND": "Agg", "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1", "SETUPTOOLS_SCM_PRETEND_VERSION": "1.0", "PBR_VERSION": "1.0",
    }
    (work / "tmp").mkdir(exist_ok=True)
    sh(["chown", "-R", "runner", str(work)])
    return sh(["setpriv", "--reuid=runner", "--regid=runner", "--clear-groups",
               "unshare", "-rn", *command], cwd=repo, timeout=timeout, env=env)


def poetry_dependencies(repo):
    try:
        poetry = tomllib.loads((repo / "pyproject.toml").read_text())["tool"]["poetry"]
    except (OSError, KeyError, ValueError):
        return []
    tables = [poetry.get("dependencies", {}), poetry.get("dev-dependencies", {})]
    tables += [g.get("dependencies", {}) for g in poetry.get("group", {}).values()]
    wanted = []
    for table in tables:
        for name, version in table.items():
            if isinstance(version, dict):  # path and git entries have no version
                version = version.get("version")
            if name.lower() == "python" or not isinstance(version, str):
                continue
            caret = re.fullmatch(r"\^(\d+)(?:\.(\d+))?.*", version)
            if caret:
                major, minor = int(caret[1]), int(caret[2] or 0)
                top = f"{major + 1}" if major else f"0.{minor + 1}"
                version = f">={version[1:]},<{top}"
            elif version[:1] == "~":
                version = f"~={version.lstrip('~=')}"
            elif version[:1].isdigit():
                version = f"=={version}"
            wanted.append(name + ("" if version == "*" else version))
    return wanted


def requirements(py, repo, work):
    """What the installed project asks for, plus plain lines of its requirement files."""
    listing = """
import importlib.metadata as m, json
print(json.dumps([[d.metadata["Name"], d.requires or []] for d in m.distributions()
                  if d.read_text("direct_url.json")]))
"""
    _, out = sandboxed(work, repo, [py, "-c", listing], 60)
    wanted = []
    try:
        for _, requires in json.loads(out.strip().splitlines()[-1]):
            for line in requires:
                extra = re.search(r"extra\s*==\s*['\"]([\w-]+)", line)
                if not extra or extra.group(1) in EXTRAS:
                    wanted.append(re.sub(r"\s*(and\s*)?\(?extra\s*==\s*['\"][\w-]+['\"]\)?", "", line)
                                  .strip().rstrip(";").strip())
    except (ValueError, IndexError):
        pass
    wanted += poetry_dependencies(repo)
    for path in sorted(repo.glob("*require*.txt")) + sorted(repo.glob("requirements/*.txt")):
        if path.is_symlink():
            continue
        for line in path.read_text(errors="replace").splitlines():
            line = line.split(" #")[0].split("--hash")[0].strip().rstrip("\\").strip()
            if re.match(r"[A-Za-z0-9]", line) and "://" not in line and "@" not in line:
                wanted.append(line)
    return [w for w in dict.fromkeys(wanted) if not re.match(r"pytest\b(?!-)", w)]


def prepare(url, sha, work, python):
    repo = work / "repo"
    if not (repo / ".git").exists():
        repo.mkdir(parents=True, exist_ok=True)
        sh(["git", "init", "-q"], cwd=repo)
        code, log = sh(["git", "fetch", "-q", "--depth", "1", url, sha], cwd=repo)
        if code:
            return None, "clone: " + log[-200:]
        sh(["git", "-c", "core.hooksPath=/dev/null", "checkout", "-q", "FETCH_HEAD"], cwd=repo)
    py = str(work / "venv/bin/python")
    if not Path(py).exists():
        (work / "home").mkdir(exist_ok=True)
        env = {**os.environ, "UV_LINK_MODE": "copy"}
        sh(["uv", "venv", "-q", "--python", python, str(work / "venv")], env=env)
        # Only wheels are fetched, so nothing from a package runs during a download.
        fetch = ["uv", "pip", "install", "-q", "--python", py, "--only-binary", ":all:"]
        for item in ("pytest>=6,<8", "pytest-mock", "mock", "six", *BACKENDS):
            sh(fetch + [item], cwd="/", env=env)
        project = repo / "pyproject.toml"
        if project.is_file() and not project.is_symlink():
            text = project.read_text(errors="replace")
            project.write_text(re.sub(r"(['\"])poetry\.masonry\.api", r"\1poetry.core.masonry.api", text))
        code, log = sandboxed(work, repo, [
            py, "-m", "pip", "install", "-q", "--no-deps", "--no-index",
            "--no-build-isolation", "-e", "."], 180)
        if code:
            (work / "install.log").write_text(log)
        wanted = requirements(py, repo, work)
        code, _ = sh(fetch + ["pytest>=6,<8", *wanted], cwd="/", timeout=420, env=env)
        if code:
            for item in wanted[:80]:
                sh(fetch + [item], cwd="/", timeout=120, env=env)
        sh(fetch + ["pytest>=6,<8"], cwd="/", env=env)
    return repo, None


class Replayer:
    def __init__(self, work, repo, timeout):
        self.work, self.repo, self.timeout = work, repo, timeout
        self.plugin = work / "plugin"
        (self.plugin / "flint").mkdir(parents=True, exist_ok=True)
        (self.plugin / "flint/__init__.py").write_text("")
        shutil.copy(HERE / "src/flint/forkserver.py", self.plugin / "flint/forkserver.py")
        (work / "home").mkdir(exist_ok=True)
        self.calls = 0

    def run(self, sequences, args, limit):
        self.calls += 1
        jobs, out = self.work / f"jobs{self.calls}.jsonl", self.work / f"res{self.calls}.jsonl"
        jobs.write_text("".join(
            json.dumps({"id": i, "nodes": s}) + "\n" for i, s in enumerate(sequences)))
        out.write_text("")
        code, log = sandboxed(self.work, self.repo, [
            str(self.work / "venv/bin/python"), "-m", "pytest", "-q", "--rootdir", str(self.repo),
            "-p", "flint.forkserver", "-p", "no:cacheprovider", "-p", "no:randomly",
            "-p", "no:xdist", "-p", "no:cov", "--continue-on-collection-errors",
            "-o", "addopts=", f"--flint-jobs={jobs}", f"--flint-results={out}",
            f"--flint-timeout={self.timeout}", *args], limit)
        lines = []
        for line in out.read_text().splitlines():
            try:
                lines.append(json.loads(line))
            except ValueError:
                break
        jobs.unlink()
        out.unlink()
        return lines, log


def with_sentinels(jobs, victim):
    out = []
    for i, job in enumerate(jobs):
        if i % SENTINEL_EVERY == 0:
            out.append(("sentinel", [victim]))
        out.append(job)
    out.append(("sentinel", [victim]))
    return out


def replay_tagged(replayer, victim, jobs, args, limit):
    tagged = with_sentinels(jobs, victim)
    lines, _ = replayer.run([nodes for _, nodes in tagged], args, limit)
    if len(lines) != len(tagged) + 1:
        return None, "incomplete"
    results, drift = [], False
    for (tag, _), line in zip(tagged, lines[1:]):
        if tag == "sentinel":
            drift |= line["status"] != "PASS"
        else:
            results.append(line)
    return results, "drift" if drift else None


def study(url, sha, listed, root, python, max_tests, max_victims, limit):
    started = time.time()
    name = slug(url)
    record = {"project": name, "url": url, "sha": sha, "victims": []}
    work = root / name
    work.mkdir(parents=True, exist_ok=True)
    repo, error = prepare(url, sha, work, python)
    if error:
        return {**record, "error": error}
    replayer = Replayer(work, repo, timeout=15)
    files = sorted({n.split("::")[0] for n in listed})
    tops = sorted({f.split("/")[0] if "/" in f else f for f in files})
    args = [t for t in tops if (repo / t).exists()]
    if not args:
        return {**record, "error": "listed test files missing"}
    lines, log = replayer.run([], args, 240)
    if not lines or not lines[0].get("collected"):
        return {**record, "error": "collect: " + log[-300:]}
    tests = lines[0]["collected"]
    if len(tests) > max_tests:
        # Keep the neighbourhood of the victims: their own files first.
        near = [t for t in tests if t.split("::")[0] in files]
        far = [t for t in tests if t.split("::")[0] not in files]
        random.Random(0).shuffle(far)
        keep = set((near + far)[:max_tests])
        tests = [t for t in tests if t in keep]
    lines, _ = replayer.run([[t] for t in tests], args, limit)
    solo = {t: r for t, r in zip(tests, lines[1:])}
    tests = [t for t in tests if solo.get(t, {}).get("status") in ("PASS", "FAIL")
             and solo[t]["seconds"]]
    record["tests"] = tests
    record["seconds"] = [solo[t]["seconds"][-1] for t in tests]
    record["solo"] = [solo[t]["status"] for t in tests]
    victims = [t for t in tests if t in listed and solo[t]["status"] == "PASS"]
    record["listed"] = len(listed)
    record["runnable_victims"] = len(victims)
    random.Random(1).shuffle(victims)
    rng = random.Random(name)
    for victim in victims[:max_victims]:
        if time.time() - started > limit:
            record["truncated"] = True
            break
        others = [t for t in tests if t != victim]
        pairs, issue = replay_tagged(
            replayer, victim, [("pair", [c, victim]) for c in others], args, limit)
        entry = {"victim": victim, "issue": issue}
        record["victims"].append(entry)
        if issue:
            continue
        status = [r["status"] for r in pairs]
        polluters = [c for c, s in zip(others, status) if s == "FAIL"]
        entry["polluters"] = polluters
        entry["odd"] = [c for c, s in zip(others, status) if s not in ("PASS", "FAIL")]
        if not polluters:
            entry["issue"] = "no single-test polluter"
            continue
        # Prefer the quickest polluters, and confirm they reproduce.
        chosen = sorted(polluters, key=lambda c: solo[c]["seconds"][-1])[:2]
        again, issue = replay_tagged(
            replayer, victim, [("p", [c, victim]) for c in polluters[:60] for _ in range(2)],
            args, limit)
        if issue or any(r["status"] != "FAIL" for r in again):
            entry["issue"] = "unstable polluter"
            continue
        entry["cleaners"] = {}
        for p in chosen:
            middle = [c for c in others if c != p]
            triples, issue = replay_tagged(
                replayer, victim, [("t", [p, c, victim]) for c in middle], args, limit)
            if issue:
                entry["issue"] = issue
                break
            entry["cleaners"][p] = [c for c, r in zip(middle, triples) if r["status"] == "PASS"]
        if entry["issue"]:
            continue
        groups = []
        for _ in range(60):
            size = min(len(others), rng.choice((2, 4, 8, 16, 32, 64)))
            groups.append(rng.sample(others, size))
        seen, issue = replay_tagged(
            replayer, victim, [("g", g + [victim]) for g in groups], args, limit)
        if issue:
            entry["issue"] = issue
            continue
        index = {t: i for i, t in enumerate(tests)}
        entry["groups"] = [
            {"order": [index[t] for t in g], "status": r["status"]}
            for g, r in zip(groups, seen)]
    record["minutes"] = round((time.time() - started) / 60, 1)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--idoft", required=True, help="path to py-data.csv")
    parser.add_argument("--work", default="/tmp/flint-roles")
    parser.add_argument("--output", default="data/roles")
    parser.add_argument("--python", default="3.8")
    parser.add_argument("--projects", type=int, default=0)
    parser.add_argument("--only", default=None)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--max-tests", type=int, default=400)
    parser.add_argument("--max-victims", type=int, default=6)
    parser.add_argument("--limit", type=float, default=600)
    args = parser.parse_args()
    wanted = collections.defaultdict(set)
    with open(args.idoft, newline="") as fp:
        for row in list(csv.reader(fp))[1:]:
            if len(row) > 3 and re.search(r"OD-Vic", row[3]):
                wanted[(row[0].rstrip("/"), row[1])].add(row[2])
    todo = sorted(wanted.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    if args.only:
        todo = [t for t in todo if args.only in t[0][0]]
    if args.projects:
        todo = todo[:args.projects]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(args.work)
    root.mkdir(parents=True, exist_ok=True)

    def one(item):
        (url, sha), listed = item
        target = out / f"{slug(url)}-{sha[:7]}.json"
        if target.exists():
            return
        try:
            record = study(url, sha, listed, root, args.python,
                           args.max_tests, args.max_victims, args.limit)
        except Exception as exc:  # one odd project must not stop the sweep
            record = {"project": slug(url), "url": url, "sha": sha, "error": repr(exc)}
        target.write_text(json.dumps(record))
        good = [v for v in record.get("victims", []) if not v["issue"]]
        print(f"{record['project']:45} tests={len(record.get('tests', []))} "
              f"usable={len(good)}/{len(record.get('victims', []))} "
              f"{record.get('minutes', '')} {record.get('error', '')[:120]!r}", flush=True)
        # Feature extraction needs the sources later; the environments are large.
        for part in ("venv", "home", "plugin", "tmp"):
            shutil.rmtree(root / slug(url) / part, ignore_errors=True)

    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(one, todo))


if __name__ == "__main__":
    main()
