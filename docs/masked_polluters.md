# Masked polluters

A victim passes alone and fails in the suite. Some earlier test, the polluter, changed state it depends on. A third test may reset that state, which hides the polluter from any search that treats a passing group as clean.

## Method

1. Source analysis lists the state each test writes and the victim reads: module variables, class and function attributes, imported modules, `os.environ`, and literal `setattr` calls.
2. XGBoost turns that into polluter and cleaner probabilities, calibrated on suites it was not trained on.
3. 30% of the weight stays on a flat prior, because the analysis cannot see state hidden behind method calls.
4. The planner compares two actions by information per second. A sweep runs isolated `[test, victim]` pairs in one process. A group runs many tests and the victim once, which is cheaper when the victim is slow.
5. A suspect is re-run, and the victim is run alone, before anything is reported.

## Test setup

- Training: 140 generated suites, 7 kinds of shared state.
- Final test: 88 new suites, 216 victims, 11 kinds of state, 4 of them never trained on. The code was frozen and the set was scored once.
- Roles come from running the tests. They predicted all 8,640 longer runs replayed as a check.
- Test durations are sampled, and searches are replayed from the measured roles.

## Results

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

## Notes

- Most of the gain comes from the learned ordering. Running pairs in XGBoost order is as good as FLINT when the victim is quick. FLINT is clearly ahead when the victim is slow: 5.6 points, 95% interval 2.6 to 8.8.
- Modelling cleaners did not make the search faster. The same planner without cleaners scored the same within error. Cleaners still explain why splitting fails, and the medic uses them to suggest a fix.
- XGBoost had the best log loss (0.136, against 0.203 for logistic regression and 0.260 for a random forest) but not the best ranking (average precision 0.74, against 0.78 and 0.80).
- On state hidden behind methods the model does not work (average precision 0.03 to 0.05). FLINT then takes about 17% to 19% of the one-by-one time.
- An earlier version trusted the model completely and found nothing in the hidden-state suites of a first blind set. The flat share was added because of that, and the results above use a second set.
- All suites here are generated. Real projects have not been measured yet.

## Reproduce

```bash
python -m pip install -e ".[learn,mcp]"
python scripts/generate_suites.py --per-kind 20
python scripts/generate_suites.py --per-kind 8 --seed 2028 --output out/final \
  --kinds store counter nested opaque dict_key class_attr registry environ module cache dynamic
python scripts/evaluate_masking.py --test out/final
python scripts/train_prior.py
```
