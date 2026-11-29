"""Reconstruct the exact mixed inputs from packaged endpoint arrays and masks."""
import argparse
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--data', type=Path, default=Path('../pd_screening_data_v2'))
    p.add_argument('--output', type=Path, default=Path('outputs/rebuilt_mixed75'))
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    for split in ('train', 'validation'):
        with np.load(a.data / f'training/mixed75/{split}.npz', allow_pickle=False) as z:
            mixed = {k: z[k].copy() for k in z.files}
        with np.load(a.data / f'training/synthetic/{split}.npz', allow_pickle=False) as z:
            x = z['x'].copy()
        with np.load(a.data / f'training/measured/{split}.npz', allow_pickle=False) as z:
            x[mixed['measured_mask']] = z['x'][mixed['measured_mask']]
        assert np.array_equal(x, mixed['x'])
        assert mixed['measured_mask'].sum() == mixed['y'].sum() * .75
        np.savez_compressed(a.output / (split+'.npz'), **mixed)
        print(split, len(x), 'windows; exact mixed reconstruction PASS')


if __name__ == '__main__':
    main()
