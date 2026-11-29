"""Recompute v185 tables and curve data from frozen per-window scores on CPU."""
import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from pd_screening.calibration import threshold

ROOT = Path(__file__).resolve().parent
SEEDS = (611013, 611014, 611015)
FIELDS = ['retention', 'fpr', 'ba', 'auc']


def metadata(split):
    return json.loads((ROOT / f'metadata/{split}_contexts.json').read_text('utf-8'))


def scores(wave, split, method, seed):
    with np.load(ROOT / f'scores/{wave}/{split}/{method}_{seed}.npz', allow_pickle=False) as z:
        out = {k: z[k].copy() for k in z.files}
    assert list(out['tags']) == [e['tag'] for e in metadata(split)]
    assert out['query'].shape == (32, 64) and out['calibration'].shape == (32, 4, 128)
    return out


def metrics(pred, q, entry, energy):
    labels, energies = np.array(entry['y']), np.array(entry['energy_db'])
    normal = labels == 0
    event = (labels == 1) & (energies == energy)
    fp, tp = int(pred[normal].sum()), int(pred[event].sum())
    fpr, retention = fp/normal.sum(), tp/event.sum()
    auc = roc_auc_score(np.r_[np.zeros(normal.sum()), np.ones(event.sum())], np.r_[q[normal], q[event]])
    return dict(tp=tp, fp=fp, positives=int(event.sum()), negatives=int(normal.sum()),
                retention=retention, fpr=fpr, ba=(retention+1-fpr)/2, auc=auc)


def interval(frame, field):
    parent = frame.groupby(['site', 'record'])[field].mean().reset_index()
    rng = np.random.default_rng(20261128)
    boot = np.zeros(10000)
    for _, group in parent.groupby('site'):
        x = group[field].to_numpy()
        boot += x[rng.integers(0, len(x), size=(10000, len(x)))].sum(1)
    lo, hi = np.quantile(boot/len(parent), [.025, .975])
    return dict(mean=float(parent[field].mean()), low=float(lo), high=float(hi), parents=len(parent))


def save(out, name, rows):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    frame.to_csv(out/name, index=False)
    return frame


def base(out):
    rows = []
    groups = [('measured', 'main', ('proposed', 'pd_cnn', 'bilstm', 'modern', 'quant', 'mantis_query', 'synthetic', 'measured')),
              ('measured', 'design', ('proposed', 'candidate', 'mean', 'global')),
              ('simulated', 'main', ('proposed',))]
    for wave, split, methods in groups:
        for method in methods:
            for seed in SEEDS:
                v = scores(wave, split, method, seed)
                for j, entry in enumerate(metadata(split)):
                    q = v['query'][j]
                    for n in (32, 128):
                        for alpha in (.01, .05):
                            for bank in range(4):
                                tau = threshold(v['calibration'][j, bank, :n], alpha)
                                for energy in (0, 5):
                                    rows.append(dict(waveform=wave, split=split, method=method, seed=seed,
                                        record=entry['record'], site=entry['site'], condition=entry['condition'],
                                        N=n, alpha=alpha, bank=bank, energy_db=energy,
                                        **metrics(q > tau, q, entry, energy)))
    frame = save(out, 'base_records.csv', rows)
    keys = ['waveform', 'split', 'method', 'condition', 'N', 'alpha', 'energy_db']
    summary = save(out, 'base_summary.csv', frame.groupby(keys)[FIELDS].mean().reset_index())
    primary = summary[(summary.waveform == 'measured') & (summary.N == 128) &
                      (summary.alpha == .05) & (summary.energy_db == 5)]
    save(out, 'main_primary.csv', primary[(primary.split == 'main') &
         primary.method.isin(['proposed', 'pd_cnn', 'bilstm', 'modern', 'quant', 'mantis_query'])])
    save(out, 'training_source_primary.csv', primary[(primary.split == 'main') &
         primary.method.isin(['proposed', 'synthetic', 'measured'])])
    save(out, 'ablation_primary.csv', primary[primary.split == 'design'])
    comparisons = []
    for split, others in [('main', ['pd_cnn', 'bilstm', 'modern', 'quant', 'mantis_query', 'synthetic', 'measured']),
                          ('design', ['candidate', 'mean', 'global'])]:
        f = frame[(frame.waveform == 'measured') & (frame.split == split) &
                  (frame.condition == 'nuisance_shift') & (frame.N == 128) &
                  (frame.alpha == .05) & (frame.energy_db == 5)]
        a = f[f.method == 'proposed'].groupby(['site', 'record'])[FIELDS].mean()
        for other in others:
            b = f[f.method == other].groupby(['site', 'record'])[FIELDS].mean()
            d = (a-b).reset_index()
            for field in FIELDS:
                comparisons.append(dict(split='downstream' if split == 'design' else split,
                    method_a='proposed', method_b=other, metric=field, **interval(d, field)))
    save(out, 'paired_intervals.csv', comparisons)
    return summary


def downstream(out):
    rows, matches = [], []
    for backend in ('pd_cnn', 'legacy_mantis'):
        for seed in SEEDS:
            front, back = (scores('measured', 'design', m, seed) for m in ('proposed', backend))
            for j, entry in enumerate(metadata('design')):
                for bank in range(4):
                    fc, bc = front['calibration'][j, bank], back['calibration'][j, bank]
                    ft, bt = threshold(fc), threshold(bc)
                    target = int(((fc > ft) & (bc > bt)).sum())
                    raised = max(bt, float(np.sort(bc)[127-target]))
                    achieved = int((bc > raised).sum())
                    assert achieved == target
                    matches.append(dict(backend=backend, seed=seed, record=entry['record'],
                        condition=entry['condition'], bank=bank, cascade_calibration_fp=target,
                        raised_calibration_fp=achieved, original_threshold=bt, raised_threshold=raised))
                    fq, bq = front['query'][j], back['query'][j]
                    for strategy, pred in dict(original=bq > bt, raised=bq > raised,
                                                cascade=(fq > ft) & (bq > bt)).items():
                        for energy in (0, 5):
                            rows.append(dict(backend=backend, strategy=strategy, seed=seed,
                                site=entry['site'], record=entry['record'], condition=entry['condition'],
                                N=128, alpha=.05, bank=bank, energy_db=energy,
                                **metrics(pred, bq, entry, energy)))
    frame = save(out, 'downstream_records.csv', rows)
    save(out, 'downstream_calibration_matches.csv', matches)
    keys = ['backend', 'strategy', 'condition', 'N', 'alpha', 'energy_db']
    summary = save(out, 'downstream_summary.csv', frame.groupby(keys)[FIELDS].mean().reset_index())
    save(out, 'downstream_primary.csv', summary[(summary.condition == 'nuisance_shift') & (summary.energy_db == 5)])
    ci = []
    for backend, f in frame[(frame.condition == 'nuisance_shift') & (frame.energy_db == 5)].groupby('backend'):
        a = f[f.strategy == 'cascade'].groupby(['site', 'record'])[FIELDS].mean()
        for other in ('original', 'raised'):
            b = f[f.strategy == other].groupby(['site', 'record'])[FIELDS].mean()
            for field in ('retention', 'fpr', 'ba'):
                ci.append(dict(backend=backend, comparison='cascade_minus_'+other,
                               metric=field, **interval((a-b).reset_index(), field)))
    save(out, 'downstream_intervals.csv', ci)


def interventions(out):
    rows = []
    entries = {e['tag']: e for e in metadata('design')}
    for stage in ('replacement', 'timing'):
        for seed in SEEDS:
            with np.load(ROOT / f'scores/{stage}/{seed}.npz', allow_pickle=False) as z:
                v = {k: z[k].copy() for k in z.files}
            for j, tag in enumerate(v['tags']):
                entry = entries[str(tag)]
                for k, intervention in enumerate(v['conditions']):
                    q = v['query'][j, k]
                    for bank in range(4):
                        policies = {'recalibrated': threshold(v['calibration'][j, k, bank])}
                        if stage == 'replacement':
                            policies['original_threshold'] = threshold(v['calibration'][j, 0, bank])
                        for policy, tau in policies.items():
                            for energy in (0, 5):
                                rows.append(dict(stage=stage, seed=seed, site=entry['site'], record=entry['record'],
                                    condition=entry['condition'], intervention=int(intervention), N=128,
                                    alpha=.05, bank=bank, energy_db=energy, policy=policy,
                                    **metrics(q > tau, q, entry, energy)))
    f = save(out, 'intervention_records.csv', rows)
    f['reference'] = np.where(f.intervention == 0, 'original', 'other_record')
    r = f[f.stage == 'replacement'].groupby(
        ['seed', 'site', 'record', 'condition', 'reference', 'N', 'alpha', 'bank', 'energy_db', 'policy'])[FIELDS].mean().reset_index()
    save(out, 'reference_replacement_summary.csv', r.groupby(
        ['condition', 'reference', 'N', 'alpha', 'energy_db', 'policy'])[FIELDS].mean().reset_index())
    t = f[f.stage == 'timing']
    save(out, 'reference_timing_summary.csv', t.groupby(
        ['condition', 'intervention', 'N', 'alpha', 'energy_db'])[FIELDS].mean().reset_index())
    ci = []
    for offset, group in t[(t.condition == 'nuisance_shift') & (t.energy_db == 5)].groupby('intervention'):
        for field in ('retention', 'fpr'):
            ci.append(dict(offset=int(offset), metric=field, **interval(group, field)))
    save(out, 'reference_timing_intervals.csv', ci)
    parents = r[(r.condition == 'nuisance_shift') & (r.energy_db == 5) & (r.policy == 'recalibrated')]
    save(out, 'figure5_parent_values.csv', parents.groupby(['site', 'record', 'reference']).auc.mean().unstack('reference').reset_index())


def scans(out):
    rows = []
    with np.load(ROOT / 'metadata/calibration_subsets.npz', allow_pickle=False) as z:
        subsets = {k: z[k].copy() for k in z.files}
    for method in ('proposed', 'pd_cnn', 'bilstm', 'modern', 'quant', 'mantis_query'):
        for seed in SEEDS:
            v = scores('measured', 'main', method, seed)
            for j, entry in enumerate(metadata('main')):
                q = v['query'][j]
                labels, energies = np.array(entry['y']), np.array(entry['energy_db'])
                cal = v['calibration'][j].ravel()[subsets[str(entry['record'])]]
                for n in (16, 32, 64, 96, 128, 192, 256, 384, 512):
                    ordered = np.sort(cal[:, :n], axis=1)
                    for alpha in (.005, .01, .02, .025, .03, .05, .075, .1):
                        rank = (n+1)*(1-Fraction(str(alpha)))
                        k = (rank.numerator+rank.denominator-1)//rank.denominator
                        cuts = ordered[:, k-1] if k <= n else np.full(20, np.inf)
                        for scheme, sl in [('legacy_nested', slice(0, 4)), ('shuffled_nested', slice(4, 20))]:
                            fpr = float((q[labels == 0][None, :] > cuts[sl, None]).mean())
                            for energy in (0, 5):
                                retention = float((q[(labels == 1) & (energies == energy)][None, :] > cuts[sl, None]).mean())
                                rows.append(dict(method=method, seed=seed, site=entry['site'], record=entry['record'],
                                    condition=entry['condition'], N=n, alpha=alpha, energy_db=energy,
                                    scheme=scheme, retention=retention, fpr=fpr, ba=(retention+1-fpr)/2))
    f = save(out, 'calibration_scan_records.csv', rows)
    save(out, 'calibration_scan_summary.csv', f.groupby(
        ['method', 'condition', 'N', 'alpha', 'energy_db', 'scheme'])[['retention', 'fpr', 'ba']].mean().reset_index())


def verify(out):
    counts = {}
    comparisons = [
        ('main_primary.csv', ['method', 'condition'], FIELDS),
        ('training_source_primary.csv', ['method', 'condition'], FIELDS),
        ('ablation_primary.csv', ['method', 'condition'], FIELDS),
        ('reference_replacement_summary.csv', ['condition', 'reference', 'N', 'alpha', 'energy_db', 'policy'], FIELDS),
        ('reference_timing_summary.csv', ['condition', 'intervention', 'N', 'alpha', 'energy_db'], FIELDS),
        ('reference_timing_intervals.csv', ['offset', 'metric'], ['mean', 'low', 'high']),
        ('calibration_scan_summary.csv', ['method', 'condition', 'N', 'alpha', 'energy_db', 'scheme'], ['retention', 'fpr', 'ba'])]
    for filename, keys, values in comparisons:
        expected, actual = (pd.read_csv(p) for p in (ROOT / 'expected' / filename, out / filename))
        joined = actual.merge(expected, on=keys, suffixes=('_new', '_old'), validate='one_to_one')
        assert len(joined) == len(actual) == len(expected), filename
        for field in values:
            assert np.allclose(joined[field+'_new'], joined[field+'_old'], rtol=0, atol=2e-12), (filename, field)
        counts[filename] = len(joined)
    actual = pd.read_csv(out / 'downstream_summary.csv')
    for name, backend, mapping in [('cnn', 'pd_cnn', {'cnn_original': 'original', 'cnn_raised': 'raised', 'cascade': 'cascade'}),
                                   ('mantis', 'legacy_mantis', {'backend_original': 'original', 'backend_raised': 'raised', 'cascade': 'cascade'})]:
        expected = pd.read_csv(ROOT / f'expected/{name}_downstream_summary.csv')
        expected['strategy'] = expected.strategy.map(mapping)
        a = actual[actual.backend == backend]
        j = a.merge(expected, on=['strategy', 'condition', 'N', 'alpha', 'energy_db'], suffixes=('_new', '_old'), validate='one_to_one')
        assert len(j) == len(a) == len(expected)
        for field in ('retention', 'fpr', 'ba'):
            assert np.allclose(j[field+'_new'], j[field+'_old'], rtol=0, atol=2e-12)
        counts[name+'_downstream'] = len(j)
    expected = pd.read_csv(ROOT / 'expected/paired_intervals.csv')
    actual = pd.read_csv(out / 'paired_intervals.csv')
    j = actual.merge(expected, on=['split', 'method_a', 'method_b', 'metric'], suffixes=('_new', '_old'), validate='one_to_one')
    assert len(j) == len(actual)
    for field in ('mean', 'low', 'high'):
        assert np.allclose(j[field+'_new'], j[field+'_old'], rtol=0, atol=2e-12), field
    expected_ds = pd.read_csv(ROOT/'expected/downstream_intervals.csv')
    actual_ds = pd.read_csv(out/'downstream_intervals.csv')
    ds = actual_ds.merge(expected_ds, on=['backend', 'comparison', 'metric'], suffixes=('_new', '_old'), validate='one_to_one')
    assert len(ds) == len(expected_ds) == 8
    for field in ('mean', 'low', 'high'):
        assert np.allclose(ds[field+'_new'], ds[field+'_old'], rtol=0, atol=2e-12), ('downstream interval', field)
    tables = json.loads((ROOT / 'metadata/paper_tables.json').read_text('utf-8'))
    frames = {name: pd.read_csv(out/name) for name in ('main_primary.csv', 'training_source_primary.csv', 'ablation_primary.csv', 'downstream_primary.csv')}
    table_cells = 0
    for item in tables:
        f = frames[item['file']]
        for key, value in item['select'].items():
            f = f[f[key] == value]
        assert len(f) == 1, item
        actual_values = [f'{100*float(f.iloc[0][m]):.2f}' for m in item['metrics']]
        assert actual_values == item['values'], (item, actual_values)
        table_cells += len(actual_values)
    report = dict(status='PASS', manuscript_version=185, checked_archived_rows=counts,
                  manuscript_numeric_cells=table_cells, paired_intervals_checked=len(j),
                  downstream_paired_intervals_checked=len(ds),
                  new_training=False, new_inference=False)
    (out/'verification.json').write_text(json.dumps(report, indent=2), 'utf-8')
    print(json.dumps(report, indent=2))


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--output', type=Path, default=Path('outputs/reproduced'))
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    for name, fn in [('base', base), ('downstream', downstream), ('reference interventions', interventions), ('calibration scans', scans)]:
        print(name, flush=True)
        fn(a.output)
    verify(a.output)


if __name__ == '__main__':
    main()
