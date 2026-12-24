"""Join archived records by prompt and sample. No guessing missing scores."""
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path
from statistics import mean, median
import argparse
import csv
import json
import math

ROOT = Path(__file__).resolve().parents[1]
HIST = ROOT / 'historical/inputs'


def coverage(counts, k):
    return dict(groups=len(counts), mixed=sum(0 < v < k for v in counts),
                opportunity=sum(0 < v < k-1 for v in counts))


def history():
    with (HIST/'training_history.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    counts = []
    for step, row in enumerate(rows, 1):
        n = float(row['train/reward']) * 16
        assert int(row['training_step']) == step and n.is_integer() and 0 <= n <= 16
        assert (float(row['train/cr_head_aux_skip_rate']) == 1) == (n in (0, 16))
        counts.append(int(n))
    assert len(counts) == 2000
    return {**coverage(counts, 16), 'blocks_of_500':
            [coverage(counts[i:i+500], 16) for i in range(0, len(counts), 500)]}


def evaluation(name):
    rows = json.loads((HIST/(name+'.json')).read_text(encoding='utf-8'))['per_problem']
    assert len({x['unique_id'] for x in rows}) == len(rows) == 500
    for row in rows:
        assert len(row['samples']) == 8
        assert sum(x['correct'] for x in row['samples']) == row['n_correct']
    counts = [r['n_correct'] for r in rows]
    return {**coverage(counts, 8), 'correct': sum(counts),
            'any_correct': sum(n > 0 for n in counts),
            'one_parsed_answer': sum(len({x['prediction'] for x in r['samples']}) == 1 for r in rows)}


def signs():
    with (ROOT/'offline/results/rollout_results.jsonl').open(encoding='utf-8') as f:
        saved = {(r['group_id'], r['sample_idx']): r for r in map(json.loads, f)
                 if (r['normalization'], r['scope'], r['rule']) == ('std', 'primary', 'learned')}
    groups = defaultdict(list)
    for r in json.loads((HIST/'geometry_records.json').read_text(encoding='utf-8'))['records']:
        groups[r['group_id']].append(r)
    assert len(groups) == 500 and len(saved) == 4000
    flips, pairs, wins, eligible, possible = [], 0, 0, 0, set()
    diagnostic_groups = set()
    for group, rows in groups.items():
        assert sorted(r['sample_idx'] for r in rows) == list(range(8))
        yes = [x for x in rows if x['correct']]
        no = [x for x in rows if not x['correct']]
        if not (yes and no):
            continue
        eligible += len(no)
        p = len(yes)/8
        avg = mean(x['deployed_distance'] for x in no)
        refs = [x['diagnostic_distance'] for x in yes if x['diagnostic_distance'] is not None]
        assert len(refs) == (len(yes) if len(yes) > 1 else 0)
        if refs:
            diagnostic_groups.add(group)
        for a, b in product(refs, no):
            pairs += 1
            wins += (a < b['diagnostic_distance']) + .5*(a == b['diagnostic_distance'])
        for x in no:
            z = saved[group, x['sample_idx']]
            d = x['deployed_distance']
            margin = (1-p)*avg - d
            assert z['binary_advantage'] < 0 and math.isclose(z['shaped_reward'], -.1*d)
            assert (.1*margin > p) == (z['shaped_advantage'] > 0)
            if margin > 0:
                possible.add(group)
            if z['shaped_advantage'] > 0:
                flips.append(dict(group_id=group, sample_idx=x['sample_idx'], correct_count=len(yes)))
    return dict(eligible_failures=eligible, positive_failures=len(flips),
                positive_groups=len({x['group_id'] for x in flips}), possible_groups=len(possible),
                by_correct_count=dict(sorted(Counter(str(x['correct_count']) for x in flips).items())),
                outside_diagnostic=sum(x['group_id'] not in diagnostic_groups for x in flips),
                diagnostic_groups=len(diagnostic_groups), pairs=pairs, wins=wins,
                within_auc=wins/pairs, records=flips)


def replay():
    raw = json.loads((ROOT/'replay/run/result.json').read_text())
    names, k = raw['direction_names'], raw['direction_gram']
    l = names.index('learned')
    r = names.index('residual_learned')
    draws = [names.index(f'shuffle_{i:02d}') for i in range(32)]
    v = raw['exact_expected_squared_residual_norm']['learned']
    def compare(indices, expected_sq):
        values = [math.sqrt((k[i][i]+k[j][j]-2*k[i][j])/k[l][l]) for i,j in indices]
        return dict(count=len(values), median=median(values), exact_rms=math.sqrt(expected_sq/k[l][l]))
    return dict(learned_shuffle=compare(((l, j) for j in draws), v+k[r][r]),
                shuffle_shuffle=compare(combinations(draws, 2), 2*v))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    dest = parser.parse_args().output
    old, fresh = evaluation('G7'), evaluation('G7_redecode')
    audit = dict(training=history(), original=old, later=fresh, signs=signs(), replay=replay())
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(audit, indent=2, allow_nan=False)+'\n', encoding='utf-8', newline='\n')
    print(json.dumps(audit, indent=2).split('"records"')[0], audit['replay'])
