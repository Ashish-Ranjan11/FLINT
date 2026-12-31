# Masked polluters

A victim passes alone and fails in the suite. Some earlier test, the polluter, changed state it depends on. A third test may reset that state, which hides the polluter from any search that treats a passing group as clean.

## Method

1. Source analysis lists the state each test writes and the victim reads: module variables, class and function attributes, imported modules, `os.environ`, and literal `setattr` calls.
2. XGBoost turns that into polluter and cleaner probabilities, calibrated on suites it was not trained on.
3. 30% of the weight stays on a flat prior, because the analysis cannot see state hidden behind method calls.
4. The planner compares two actions by information per second. A sweep runs isolated `[test, victim]` pairs in one process. A group runs many tests and the victim once, which is cheaper when the victim is slow.
5. A suspect is re-run, and the victim is run alone, before anything is reported.

## Real projects

[IDoFT](https://github.com/TestingResearchIllinois/idoft) lists 804 order-dependent victims in 179 Python projects. Each project was checked out at the listed commit, and every candidate was run before the victim to find out what pollutes it. Up to 5 victims and 300 tests were used per project.

95 projects gave 208 usable victims. 46 projects could not be installed or collected with prebuilt packages on Python 3.8, and the rest had no victim that reproduced with a single polluter.

- 79 of the 208 victims (38%), in 37 projects, have at least one cleaner that can hide the polluter.
- Roles measured on pairs predicted 12,331 of 12,457 longer runs (99.0%).

Time to a confirmed polluter, as a share of testing every candidate one by one. Lower is better. Means are taken per project, and the model never saw the project it is scored on.

| Search | 0.05s start | 1s start | 5s start | 1s start, 20s victim |
|:--|--:|--:|--:|--:|
| One by one, random order | 50.0% | 50.7% | 50.7% | 50.7% |
| One by one, XGBoost order | 40.3% | 40.9% | 41.0% | 41.1% |
| Binary splitting | 82.8% | 63.8% | 61.1% | 60.5% |
| Splitting, then one by one | 73.9% | 50.9% | 47.9% | 47.2% |
| Bisection, given a failing order | 50.9% | 37.8% | 36.4% | 36.1% |
| Pairs in one process, suite order | 30.7% | 21.4% | 20.6% | 57.7% |
| Pairs in one process, XGBoost order | 25.0% | 20.6% | 20.3% | 40.1% |
| FLINT without a model | 28.8% | 21.3% | 20.5% | 40.5% |
| **FLINT** | **25.7%** | **20.7%** | **20.3%** | **35.8%** |

A search that finds nothing within the one-by-one time counts as 100%. FLINT found a polluter for 90% to 95% of victims, binary splitting for 39% to 57%.

- When the victim is quick, running isolated pairs in one process does nearly all the work. It is as good as FLINT, even in suite order once start-up takes a second or more.
- When the victim is slow, FLINT beats every search that is not told a failing order, by 4.3 points over the closest one (95% interval 1.0 to 7.8). It ties with bisection, which is.
- A model trained only on generated suites barely transferred: average precision 0.27, against 0.16 for guessing. Adding other real projects raised it to 0.41. A random forest reached 0.42 and logistic regression 0.37.
- The table uses models trained on generated suites plus the other projects. With the generated-only model, FLINT needed 20.5% to 28.1%, and 45.7% with a slow victim.
- FLINT underestimates what it leaves behind: 0.08 predicted against 0.21 actual polluters per search.
- Durations and roles are measured. The searches in the table are replayed from them.

The shipped model is trained on all generated suites and all 95 projects.

### Live check

`flint` was also run for real on 12 of the 95 projects, drawn at random, with one random victim each. It named a measured polluter in all 12, spending 2.5 to 8.5 seconds after a survey of 1 to 29 seconds. 7 of the 12 victims can be masked. The shipped model was trained on these projects too, so this checks the tool from end to end and is not another accuracy estimate.

## Generated suites

An earlier check on code written by `scripts/generate_suites.py`, with a model that had only seen generated suites. These suites are easier than real projects.

### Setup

- Training: 140 generated suites, 7 kinds of shared state.
- Final test: 88 new suites, 216 victims, 11 kinds of state, 4 of them never trained on. The code was frozen and the set was scored once.
- Roles come from running the tests. They predicted all 8,640 longer runs replayed as a check.
- Test durations are sampled, and searches are replayed from the measured roles.

### Results

Time to a confirmed polluter, as a share of testing every candidate one by one. Lower is better.

| Search | 0.05s start | 1s start | 5s start | 1s start, 20s victim |
|:--|--:|--:|--:|--:|
| One by one, random order | 44.4% | 44.8% | 44.9% | 45.0% |
| Binary splitting | 98.6% | 88.8% | 73.6% | 68.7% |
| Splitting, then one by one | 90.3% | 66.7% | 41.2% | 32.8% |
| Bisection, given a failing order | 69.8% | 39.8% | 22.0% | 16.3% |
| Pairs in one process, XGBoost order | 8.6% | 6.7% | 5.4% | 13.3% |
| FLINT without a model | 22.3% | 15.0% | 8.9% | 18.6% |
| **FLINT** | **7.7%** | **6.9%** | **5.6%** | **7.7%** |

A search that finds nothing counts as 100%. FLINT found a polluter for 99% to 100% of victims, binary splitting for 6% to 40%.

### Notes

- Most of the gain comes from the learned ordering. Running pairs in XGBoost order is as good as FLINT when the victim is quick. FLINT is clearly ahead when the victim is slow: 5.6 points, 95% interval 2.6 to 8.8.
- Modelling cleaners did not make the search faster. The same planner without cleaners scored the same within error. Cleaners still explain why splitting fails, and the medic uses them to suggest a fix.
- XGBoost had the best log loss (0.136, against 0.203 for logistic regression and 0.260 for a random forest) but not the best ranking (average precision 0.74, against 0.78 and 0.80).
- On state hidden behind methods the model does not work (average precision 0.03 to 0.05). FLINT then takes about 17% to 19% of the one-by-one time.
- An earlier version trusted the model completely and found nothing in the hidden-state suites of a first blind set. The flat share was added because of that, and the results above use a second set.

## Reproduce

```bash
python -m pip install -e ".[learn,mcp]"
python scripts/generate_suites.py --per-kind 20

# real projects: a few hours, needs Linux and root (see the script)
python scripts/collect_roles.py --idoft py-data.csv --output out/roles --work out/work \
  --max-victims 5 --max-tests 300 --limit 300
python scripts/evaluate_real.py --roles out/roles --sources out/work --retrain out/suites
python scripts/check_live.py --roles out/roles
python scripts/train_prior.py --roles out/roles --sources out/work

# generated suites
python scripts/generate_suites.py --per-kind 8 --seed 2028 --output out/final \
  --kinds store counter nested opaque dict_key class_attr registry environ module cache dynamic
python scripts/evaluate_masking.py --test out/final
```
