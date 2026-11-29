"""Validate prepared inputs, provenance roles, exact masks and paired energies."""
import argparse
import json
from pathlib import Path
import numpy as np


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def read(path):
    return json.loads(path.read_text('utf-8-sig'))


def validate(root):
    split = read(root/'metadata/pd_source_split.json')
    template_sets = [set(split['templates'][k]) for k in ('train', 'validation', 'evaluation')]
    assert list(map(len, template_sets)) == [37, 19, 38]
    assert all(not a & b for i, a in enumerate(template_sets) for b in template_sets[i+1:])
    report = dict(measured_PD_segments=[37, 19, 38], training=[], evaluation=[])
    backgrounds = {}
    for name, size in [('train', 13824), ('validation', 4608)]:
        mixed, synthetic, measured = [load(root/f'training/{arm}/{name}.npz')
                                      for arm in ('mixed75', 'synthetic', 'measured')]
        assert mixed['x'].shape == (size, 512)
        assert np.array_equal(mixed['y'], np.tile([0, 1], size//2))
        mask = mixed['measured_mask']
        assert not mask[mixed['y'] == 0].any()
        assert int(mask.sum()) == int(mixed['y'].sum() * .75)
        expected = synthetic['x'].copy()
        expected[mask] = measured['x'][mask]
        assert np.array_equal(expected, mixed['x'])
        for other in (synthetic, measured):
            for key in ('refs', 'context', 'y'):
                assert np.array_equal(mixed[key], other[key])
            assert np.array_equal(mixed['x'][mixed['y'] == 0], other['x'][mixed['y'] == 0])
        assert all(np.isfinite(mixed[k]).all() for k in ('x', 'refs'))
        entries = read(root/f'metadata/{name}_contexts.json')
        backgrounds[name] = {e['record'] for e in entries}
        report['training'].append(dict(split=name, windows=size, normal=int((mixed['y']==0).sum()),
            measured_PD=int(mask.sum()), simulated_PD=int(mixed['y'].sum()-mask.sum()),
            background_recordings=len(backgrounds[name])))
    maximum_gap = 0.
    for name in ('main', 'design'):
        entries = read(root/f'evaluation/measured/{name}/manifest.json')
        assert len(entries) == 32
        backgrounds[name] = {e['record'] for e in entries}
        used = set()
        for entry in entries:
            a = load(root/f'evaluation/measured/{name}/{entry["tag"]}.npz')
            b = load(root/f'evaluation/simulated/{name}/{entry["tag"]}.npz')
            assert a['x'].shape == (64, 512) and a['refs'].shape == (8, 512)
            assert a['calibration'].shape == (4, 128, 512)
            assert np.isfinite(a['x']).all() and np.isfinite(a['calibration']).all()
            assert np.array_equal(a['y'], np.tile([0, 1], 32))
            assert np.array_equal(a['x'][::2], b['x'][::2])
            for key in ('refs', 'calibration', 'y', 'snr', 'pair'):
                assert np.array_equal(a[key], b[key]), key
            used.update(a['pd_template_id'][1::2])
            for neg in range(0, 64, 2):
                old = b['x'][neg+1].astype(float) - b['x'][neg].astype(float)
                new = a['x'][neg+1].astype(float) - a['x'][neg].astype(float)
                peak = int(np.argmax(abs(old)))
                assert int(np.argmax(abs(new))) == peak
                sl = slice(peak-5, peak+35)
                gap = abs(float(10*np.log10(np.dot(new[sl], new[sl])/np.dot(old[sl], old[sl]))))
                maximum_gap = max(maximum_gap, gap)
        assert used == template_sets[2], (name, used ^ template_sets[2])
        report['evaluation'].append(dict(split=name, background_recordings=len(backgrounds[name]),
            contexts=len(entries), windows=64*len(entries), held_out_PD_segments=len(used)))
    assert [len(backgrounds[k]) for k in ('train', 'validation', 'main', 'design')] == [36, 12, 16, 16]
    assert all(not a & b for i, a in enumerate(backgrounds.values()) for b in list(backgrounds.values())[i+1:])
    with np.load(root/'pd_library/shape_comparison.npz', allow_pickle=False) as z:
        roles = {t: i for i, group in enumerate(template_sets) for t in group}
        rr = np.array([roles[t] for t in z['ids']])
        assert not np.any((z['similarity'] >= .995) & (rr[:, None] != rr[None, :]))
    assert maximum_gap < 1e-4
    report.update(status='PASS', all_background_groups_disjoint=True,
                  exact_75_percent_masks=True, maximum_paired_energy_error_db=maximum_gap)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--data', type=Path, default=Path('../pd_screening_data_v2'))
    a = p.parse_args()
    print(json.dumps(validate(a.data), indent=2))
