# Suggested fixes

`flint VICTIM --scope PATH --fix` looks for what the polluter left behind and writes a change to the tests that stops it.

## How it works

1. The state reachable from imported modules is recorded before the polluter runs: module and class attributes, instances, dictionaries, lists, sets, function caches, mutable defaults, `os.environ` and `sys.modules`.
2. After the polluter, everything that changed is put back. If the victim still fails, the cause is not in reach.
3. The changes are then put back one at a time to find the one that matters.
4. That becomes an autouse fixture in the polluter's file, for each test, class or module, whichever works first. If both tests share a wider pytest fixture, creating it for every test is tried as well.
5. Each candidate is applied to a temporary copy of the project. It is accepted if
   - the victim passes after the polluter, twice, and still passes alone,
   - both test files behave as before when run on their own,
   - no test that passed in a full run stops passing, teardown included.

The checkout is not changed. The patch goes to `out/network.patch`, with paths relative to `--root`.

## Result

One random victim from each of the 95 IDoFT projects in [the main evaluation](masked_polluters.md). 20 projects were used while writing this, and the other 75 were run once at the end.

| | Development (20) | Test (75) |
|:--|--:|--:|
| Correct polluter found | 20 | 75 |
| **Fix passed every check** | **18** | **50 (67%)** |
| Cause found, but no fix passed | 0 | 6 |
| No cause found | 2 | 19 |

The 95% interval for the test projects is 55% to 76%. In 2 of the 50, a full run does not finish even without the change, so the other tests could not be compared.

- 46 fixes restore state and 4 narrow a fixture.
- 25 of the 50 are for victims without any cleaner, where a fix cannot be borrowed from another test.
- The median time was 10 seconds, the longest 156.
- In 7 test projects a fix was found and refused because another test relied on the pollution or stopped working.

## Limits

- State inside extension modules, `__slots__`, generators, subclass registries and open files is not recorded.
- The fixture stops the damage after the test. Sometimes the better fix is in the code under test.
- "Passed every check" means the tests behave. Nobody has reviewed the 50 patches or sent them to the projects.
- With `--goal all`, one polluter is fixed at a time. The report lists the others that still fail.

## Reproduce

```bash
python scripts/evaluate_fixes.py --roles out/roles --part test
```

`out/roles` comes from `scripts/collect_roles.py`.
