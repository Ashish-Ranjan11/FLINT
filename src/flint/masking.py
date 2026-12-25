"""Order-aware beliefs about which tests pollute a victim and which clean up.

Every candidate has one hidden role towards the victim: neutral, polluter or
cleaner. A run [t1, ..., tk, victim] starts clean and the last non-neutral test
decides what the victim sees. So a passing group does not clear its members: a
later cleaner may have hidden an earlier polluter.
"""
import numpy as np

NEUTRAL, POLLUTER, CLEANER = 0, 1, 2
FLOOR = 1e-9


def outcome(roles, order):
    state = False
    for i in order:
        if roles[i] != NEUTRAL:
            state = roles[i] == POLLUTER
    return state


def best_order(marginals, group):
    """Order that maximises the chance of a failure, for independent roles.

    Swapping neighbours i, j changes that chance by P_j(1-N_i) - P_i(1-N_j), so
    sorting by P / (P + C), ascending, is optimal.
    """
    group = np.asarray(group)
    p, c = marginals[group, POLLUTER], marginals[group, CLEANER]
    return group[np.argsort(p / (p + c + 1e-300), kind="stable")]


def scan(m):
    """Suffix/prefix quantities for a sequence of role marginals m (k x 3)."""
    neutral, pol = m[:, NEUTRAL], m[:, POLLUTER]
    tail = np.append(np.cumprod(neutral[::-1])[::-1], 1.0)  # all of i.. neutral
    after = np.append(np.cumsum((pol * tail[1:])[::-1])[::-1], 0.0)  # i.. decides FAIL
    before = np.empty(len(m) + 1)
    before[0] = 0.0
    for i in range(len(m)):
        before[i + 1] = pol[i] + neutral[i] * before[i]
    return tail, after, before


def failure_probability(marginals, order):
    return float(scan(marginals[np.asarray(order)])[1][0])


def bernoulli_entropy(p):
    p = min(max(p, FLOOR), 1 - FLOOR)
    return float(-p * np.log2(p) - (1 - p) * np.log2(1 - p))


class Beliefs:
    """Role marginals kept consistent with every run seen so far.

    Loopy belief propagation: messages from earlier runs are updated again after
    each new one.
    """

    def __init__(self, prior, noise=0.01, sweeps=6, premise=None):
        prior = np.clip(np.asarray(prior, float), 1e-6, 1)
        self.prior = prior / prior.sum(1, keepdims=True)
        self.noise, self.sweeps = noise, sweeps
        self.runs, self.messages = [], []
        # premise: P(at least one candidate is a polluter)
        self.premise = premise
        self.premise_message = np.zeros(len(self.prior))
        self.marginals = self.prior.copy()
        if premise is not None:
            self._propagate()

    def observe(self, order, failed):
        if len(order) == 1:
            hit = np.array([self.noise, 1 - self.noise, self.noise])
            row = self.prior[order[0]] * (hit if failed else 1 - hit)
            self.prior[order[0]] = np.clip(row / row.sum(), 1e-9, 1)
            self._propagate()
            return
        self.runs.append((np.asarray(order), bool(failed)))
        self.messages.append(np.zeros((len(order), 3)))
        self._propagate()

    def settle(self, test, role):
        self.prior[test] = 1e-6
        self.prior[test, role] = 1 - 2e-6
        self._propagate()

    def _apply_premise(self, log):
        log[:, POLLUTER] -= self.premise_message
        m = np.exp(log - log.max(1, keepdims=True))
        clear = np.log(np.clip(1 - m[:, POLLUTER] / m.sum(1), 1e-300, 1))
        none = np.exp(clear.sum() - clear)
        otherwise = self.premise * (1 - none) + (1 - self.premise) * none
        self.premise_message = np.log(self.premise) - np.log(np.clip(otherwise, FLOOR, 1))
        log[:, POLLUTER] += self.premise_message

    def _propagate(self):
        log = np.log(self.prior)
        log[:, POLLUTER] += self.premise_message
        for (order, _), message in zip(self.runs, self.messages):
            log[order] += message
        for _ in range(self.sweeps if len(self.runs) > 1 else 1):
            shift = 0.0
            if self.premise is not None:
                self._apply_premise(log)
            for k in range(len(self.runs) - 1, -1, -1):
                order, failed = self.runs[k]
                cavity = log[order] - self.messages[k]
                m = np.exp(cavity - cavity.max(1, keepdims=True))
                m /= m.sum(1, keepdims=True)
                tail, after, before = scan(m)
                fail = np.stack([
                    after[1:] + tail[1:] * before[:-1],
                    after[1:] + tail[1:],
                    after[1:],
                ], 1)
                like = fail if failed else 1 - fail
                like = self.noise + (1 - 2 * self.noise) * np.clip(like, 0, 1)
                fresh = np.log(like)
                fresh -= fresh.max(1, keepdims=True)
                if self.messages[k].any():  # damping
                    fresh = 0.3 * self.messages[k] + 0.7 * fresh
                shift = max(shift, float(np.abs(fresh - self.messages[k]).max()))
                log[order] = cavity + fresh
                self.messages[k] = fresh
            if shift < 1e-3:
                break
        m = np.exp(log - log.max(1, keepdims=True))
        self.marginals = m / m.sum(1, keepdims=True)

    def observe_sweep(self, cleared, culprit=None):
        """Pairs run one after another: every cleared test passed on its own."""
        hit = np.array([self.noise, 1 - self.noise, self.noise])
        for tests, like in ((cleared, 1 - hit), ([] if culprit is None else [culprit], hit)):
            if len(tests):
                rows = self.prior[list(tests)] * like
                self.prior[list(tests)] = np.clip(rows / rows.sum(1, keepdims=True), 1e-9, 1)
        self._propagate()

    def information(self, order):
        """Mutual information, in bits, between the roles and this run's result.

        Given the roles the result is fixed up to noise, so this is H(Y) - H(noise).
        """
        q = self.noise + (1 - 2 * self.noise) * failure_probability(self.marginals, order)
        return bernoulli_entropy(q) - bernoulli_entropy(self.noise)


def sweep_sizes(count):
    size, sizes = 1, []
    while size < count:
        sizes.append(size)
        size = max(size + 1, int(size * 1.4))
    return sizes + [count]


def choose_group(beliefs, seconds, open_tests, overhead, victim_seconds, budget):
    """Combined run with the most information per second: (order, rate)."""
    m = beliefs.marginals
    p, c = m[open_tests, POLLUTER], m[open_tests, CLEANER]
    fixed = overhead + victim_seconds
    worth = p / (seconds[open_tests] + fixed / 8)
    best, best_rate = None, 0.0
    for score in (worth, worth * (1 - c) ** 4):
        ranked = open_tests[np.argsort(-score, kind="stable")]
        for size in sweep_sizes(len(ranked)):
            group = ranked[:size]
            price = fixed + float(seconds[group].sum())
            if price > budget:
                break
            order = best_order(m, group)
            rate = beliefs.information(order) / price
            if rate > best_rate:
                best, best_rate = order, rate
    return best, best_rate


def choose_sweep(beliefs, seconds, open_tests, overhead, victim_seconds, budget):
    """Pairs [t, victim] in one process, stopping at the first failure.

    Nothing can be masked here, but the victim runs once per candidate. The rate
    divides the entropy of "which test fails first, if any" by the expected cost.
    """
    p = beliefs.marginals[open_tests, POLLUTER]
    step = seconds[open_tests] + victim_seconds
    rank = np.argsort(-p / step, kind="stable")
    p, step = np.clip(p[rank], FLOOR, 1 - FLOOR), step[rank]
    reach = np.concatenate([[1.0], np.cumprod(1 - p)])
    here = p * reach[:-1]
    gained = np.cumsum(-here * np.log2(np.clip(here, 1e-300, 1)))
    none = reach[1:]
    entropy = gained - none * np.log2(np.clip(none, 1e-300, 1))
    expected = overhead + np.cumsum(reach[:-1] * step)
    noise = bernoulli_entropy(beliefs.noise)
    rate = np.where(overhead + np.cumsum(step) <= budget, (entropy - noise) / expected, 0.0)
    last = int(np.argmax(rate))
    if rate[last] <= 0:
        return None, 0.0
    return open_tests[rank[:last + 1]], float(rate[last])


def choose_run(beliefs, seconds, open_tests, overhead, victim_seconds, budget, sweeps=False):
    """Best next action as ("group" or "sweep", order), or None."""
    open_tests = np.asarray(open_tests)
    if not len(open_tests):
        return None
    args = (beliefs, seconds, open_tests, overhead, victim_seconds, budget)
    group, group_rate = choose_group(*args)
    if sweeps:
        sweep, sweep_rate = choose_sweep(*args)
        if sweep is not None and sweep_rate >= group_rate:
            return "sweep", sweep
    return None if group is None else ("group", group)
