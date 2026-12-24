"""On-policy CPU control. See PROTOCOL.md. No model files or network required."""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.stats import t

BITS = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(float)
ARMS = ('binary', 'ordered', 'shuffled', 'reversed')
SEEDS, K, STEPS, LR, EPS = 256, 16, 50, 0.25, 1e-4


def probabilities(theta, model):
    logits = theta @ BITS.T if model == 'bits' else theta
    mass = np.exp(logits - logits.max(axis=1, keepdims=True))
    return mass / mass.sum(axis=1, keepdims=True)


def advantages(actions, arm, ranks):
    correct = actions == 15
    r = correct.astype(float)
    if arm != 'binary':
        costs = 4 - BITS[actions].sum(axis=2)
        costs[~correct.any(axis=1)] = 0
        # Put correct positions last. Assign the sorted multiset of failure
        # costs to a random order or decreasing order of failure severity.
        if arm in ('shuffled', 'reversed'):
            key = ranks if arm == 'shuffled' else ranks - costs
            order = np.argsort(np.where(correct, 2., key), axis=1)
            sorted_costs = np.sort(np.where(correct, 5., costs), axis=1)
            perm = np.empty_like(costs)
            np.put_along_axis(perm, order, sorted_costs, axis=1)
            costs = np.where(correct, 0., perm)
        r -= costs
    return (r - r.mean(axis=1, keepdims=True)) / (r.std(axis=1, keepdims=True) + EPS)


def gradient(a, adv, prob, model):
    features = BITS if model == 'bits' else np.eye(16)
    score = features[a] - (prob @ features)[:, None, :]
    return (adv[:, :, None] * score).mean(axis=1)


def diagnostic(model):
    a = np.arange(16)[None, :]
    param = np.zeros((1, 4 if model == 'bits' else 16))
    prob = probabilities(param, model)
    result = {}
    balanced = []
    for arm in ARMS:
        w = advantages(a, 'ordered' if arm == 'shuffled' else arm, a / 16.)
        if arm == 'shuffled':
            w[0, :-1] = w[0, :-1].mean()
        g = gradient(a, w, prob, model)
        j = gradient(a, (a == 15).astype(float), prob, model)
        slope = (j * g).sum()
        step = 1e-5
        fd = (probabilities(param + step*g, model) - probabilities(param - step*g, model))[0, -1] / (2*step)
        np.testing.assert_allclose(slope, fd, atol=1e-10)
        if model == 'categorical':
            # At uniform logits the success score is 15/256 and each failure scores -1/256.
            np.testing.assert_allclose(slope, w[0, -1] / (16 * a.shape[1]), atol=1e-14)
        result[arm] = float(slope)
    if model == 'categorical':
        for arm in ('ordered', 'shuffled', 'reversed'):
            w = advantages(a, arm, np.random.default_rng(120).random(a.shape))
            g = gradient(a, w, prob, model)
            balanced.append([probabilities(param+t*g, model)[0, -1] for t in (.1, .25, 1., 5.)])
        np.testing.assert_allclose(balanced[0], balanced[1], atol=1e-14, rtol=0)
        np.testing.assert_allclose(balanced[0], balanced[2], atol=1e-14, rtol=0)
    return result


def check_assignment():
    rng = np.random.default_rng(882)
    a = rng.integers(16, size=(200, K))
    a[0] = 15
    a[1] = 0
    a[2] = np.arange(16)
    ref = advantages(a, 'ordered', None)
    for arm in ('shuffled', 'reversed'):
        w = advantages(a, arm, rng.random(a.shape))
        np.testing.assert_allclose(np.sort(ref), np.sort(w), atol=1e-12)
        np.testing.assert_allclose(w[a == 15], ref[a == 15], atol=1e-12)
        assert not w[:2].any()
        if arm == 'reversed':
            for row, x, y in zip(a, ref, w):
                f = row != 15
                dx = x[f, None] - x[f]
                dy = y[f, None] - y[f]
                assert (dx*dy <= 0).all()


def run(model, uniforms, ranks, lr=LR):
    endpoints, curves = {}, {}
    for arm in ARMS:
        theta = np.zeros((SEEDS, 4 if model == 'bits' else 16))
        prob = probabilities(theta, model)
        curves[arm] = {'0': float(prob[:, -1].mean())}
        for step in range(STEPS):
            a = (uniforms[:, step, :, None] >= np.cumsum(prob, axis=1)[:, None, :-1]).sum(axis=2)
            adv = advantages(a, arm, ranks[:, step])
            theta += lr * gradient(a, adv, prob, model)
            prob = probabilities(theta, model)
            if step+1 in (1, 10, 25, 50):
                curves[arm][str(step+1)] = float(prob[:, -1].mean())
        endpoints[arm] = prob[:, -1].copy()
    def paired(control):
        diff = endpoints['ordered'] - endpoints[control]
        delta = float(diff.mean())
        width = float(t.ppf(.975, SEEDS - 1) * diff.std(ddof=1) / np.sqrt(SEEDS))
        return delta, [delta-width, delta+width]

    delta, interval = paired('shuffled')
    # Secondary comparison on the same endpoints, added after the original analysis.
    vs_binary, binary_interval = paired('binary')
    return dict(curves=curves, ordered_minus_shuffled=delta, ci95=interval,
                ordered_minus_binary=vs_binary, ordered_minus_binary_ci95=binary_interval,
                initial_enumerated_slopes=diagnostic(model),
                endpoints={name: x.tolist() for name, x in endpoints.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    dest = parser.parse_args().output
    check_assignment()
    data = np.stack([np.random.Generator(np.random.PCG64(seed)).random((2, STEPS, K))
                     for seed in range(SEEDS)])
    results = {m: run(m, data[:, 0], data[:, 1]) for m in ('bits', 'categorical')}
    for name, result in results.items():
        print(name, {key: value for key, value in result.items() if key != 'endpoints'})
    # Exploratory follow-up, disjoint seeds. Vary one parameter at a time.
    alt = np.stack([np.random.default_rng(seed).random((2, STEPS, K))
                    for seed in range(SEEDS, 2*SEEDS)])
    results['sensitivity'] = {}
    for k, lr in ((8, LR), (K, LR/2), (K, LR*2)):
        name = f'k{k}_lr{lr}'
        results['sensitivity'][name] = {}
        for model in ('bits', 'categorical'):
            result = run(model, alt[:, 0, :, :k], alt[:, 1, :, :k], lr)
            print(name, model, 100*result['ordered_minus_shuffled'], np.array(result['ci95'])*100)
            results['sensitivity'][name][model] = result
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(results, indent=2, allow_nan=False)+'\n', encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
