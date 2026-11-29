"""Replay baseline subtraction, stored edge taper and 100-to-40 MS/s resampling."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy import signal


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--data', type=Path, default=Path('../pd_screening_data_v2'))
    p.add_argument('--output', type=Path, default=Path('outputs/rebuilt_templates'))
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    n, beta = signal.kaiserord(80, 4e6/(200e6/2))
    n += 1-n % 2
    taps = signal.firwin(n, 18e6, fs=200e6, window=('kaiser', beta))
    rows = json.loads((a.data/'pd_library/manifest.json').read_text('utf-8'))
    maximum = 0.
    for row in rows:
        with np.load(a.data/f'pd_library/templates/{row["id"]}.npz', allow_pickle=False) as z:
            corrected = z['raw']-z['estimated_baseline']
            np.testing.assert_allclose(corrected, z['corrected'], rtol=0, atol=1e-15)
            tapered = corrected*z['taper_weight']
            np.testing.assert_allclose(tapered, z['tapered'], rtol=0, atol=1e-15)
            padded = np.pad(tapered, (75, 75+(-(len(tapered)+150)) % 5))
            out = signal.resample_poly(padded, 2, 5, window=taps, padtype='constant')
            assert out.shape == z['output'].shape
            error = float(np.max(abs(out-z['output'])))
            maximum = max(maximum, error)
            assert error < 1e-12, (row['id'], error)
            np.savez_compressed(a.output/(row['id']+'.npz'), output=out, output_time_us=z['output_time_us'])
    print(json.dumps(dict(status='PASS', templates=len(rows), max_absolute_difference=maximum), indent=2))


if __name__ == '__main__':
    main()
