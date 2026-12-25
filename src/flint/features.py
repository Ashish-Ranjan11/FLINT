"""Features for a (candidate, victim) pair of tests."""
import ast
import re

import numpy as np

from flint.access import overlap

RESET = {"reset", "clear", "restore", "clean", "cleanup", "default", "teardown", "init"}
CHANGE = {"set", "add", "update", "register", "override", "patch", "configure", "enable", "write"}

NAMES = (
    "exact_writes", "broad_writes", "write_lines", "candidate_writes", "candidate_reads",
    "victim_reads", "shared_reads", "both_read_and_write", "literal_match", "restores",
    "calls_reset", "reset_words", "change_words", "name_overlap", "same_file", "same_class",
    "same_module_state", "distance", "is_before", "log_seconds", "analysed", "helpers",
    "source_lines", "write_rarity", "uses_environ", "victim_uses_environ", "dynamic_access",
)


def words(text):
    return {w.lower() for w in re.findall(r"[A-Z]?[a-z]+|[A-Z]+", text.replace("_", " "))} - {"test"}


class SuiteFeatures:
    def __init__(self, analyzer, tests, seconds):
        self.tests, self.seconds = list(tests), np.asarray(seconds, float)
        self.profiles = [analyzer.profile(t) for t in self.tests]
        self.facts = [self._facts(analyzer, t, p) for t, p in zip(self.tests, self.profiles)]
        self.writers = {}
        for p in self.profiles:
            for key in {(w.module, w.name) for w in (p.writes if p else ())}:
                self.writers[key] = self.writers.get(key, 0) + 1

    def _facts(self, analyzer, nodeid, profile):
        file, selector = nodeid.split("::", 1)
        module = analyzer.cache.get(file)
        node = module.find(selector) if module else None
        text = ast.unparse(node) if node else ""
        for helper in sorted(profile.helpers) if profile else ():
            text += "\n" + ast.unparse(module.helpers[helper])
        called = {w for name in re.findall(r"(\w+)\(", text) for w in words(name)}
        return {
            "text": text, "called": called, "literals": set(re.findall(r"'([^'\n]{1,60})'", text)),
            "words": words(selector.split("[")[0]), "file": file,
            "class": selector.split("::")[0] if "::" in selector else "",
            "environ": "environ" in text, "restores": "finally" in text or "monkeypatch" in text,
            "dynamic": bool(re.search(r"\b(setattr|getattr|globals|vars|importlib|__dict__)\b", text)),
        }

    def row(self, candidate, victim):
        a, b = self.profiles[candidate], self.profiles[victim]
        fa, fb = self.facts[candidate], self.facts[victim]
        exact = broad = lines = 0
        rarity = 0.0
        roots_a = {(r.module, r.name) for r in (a.writes if a else ())}
        roots_b = {(r.module, r.name) for r in (b.reads if b else ())}
        reads_a = {(r.module, r.name) for r in (a.reads if a else ())}
        if a and b:
            for write, at in a.writes.items():
                tier = max((overlap(write, read) for read in b.reads), default=0)
                if tier:
                    exact += tier == 2
                    broad += tier == 1
                    lines += len(at)
                    rarity = max(rarity, 1 / self.writers[(write.module, write.name)])
        union = fa["words"] | fb["words"]
        return (
            exact, broad, lines, len(a.writes) if a else 0, len(a.reads) if a else 0,
            len(b.reads) if b else 0, len(reads_a & roots_b), len(reads_a & roots_a & roots_b),
            len(fa["literals"] & fb["literals"]), fa["restores"], len(fa["called"] & RESET),
            len(fa["words"] & RESET), len(fa["words"] & CHANGE),
            len(fa["words"] & fb["words"]) / max(1, len(union)), fa["file"] == fb["file"],
            fa["class"] == fb["class"] != "", len(roots_a & roots_b),
            abs(candidate - victim) / max(1, len(self.tests)), candidate < victim,
            float(np.log10(self.seconds[candidate] + 1e-4)), bool(a and b),
            len(a.helpers) if a else 0, fa["text"].count("\n"), rarity, fa["environ"],
            fb["environ"], fa["dynamic"],
        )

    def rows(self, victim, candidates):
        return np.array([self.row(c, victim) for c in candidates], float)
