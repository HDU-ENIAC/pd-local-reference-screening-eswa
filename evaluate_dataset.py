"""Replay frozen model inference on prepared contexts; never train or select."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pd_screening.model import LogPowerSTFT, normalize_reference
from pd_screening.variants import LocalVariant

ROOT = Path(__file__).resolve().parent
LOCAL = ('proposed', 'synthetic', 'measured', 'candidate', 'mean', 'global')


@torch.no_grad()
def predict(net, method, x, refs, device, batch=32):
    if method == 'bilstm':
        v = x.astype(float)
        x = ((v-v.mean(1, keepdims=True)) / np.maximum(v.std(1, keepdims=True), 1e-8)).astype('float32')
    else:
        x, refs, _ = normalize_reference(x, refs)
    if method in ('mantis_query', 'legacy_mantis'):
        x = x.copy()
        x -= np.median(x, axis=-1, keepdims=True)
    tf = LogPowerSTFT().to(device)
    if method in LOCAL:
        r = tf(torch.from_numpy(refs).to(device))[None]
    values = []
    for start in range(0, len(x), batch):
        a = torch.from_numpy(x[start:start+batch]).to(device)
        if method in LOCAL:
            q = tf(a)
            out = net.window_scores(q, r, torch.zeros(len(q), dtype=torch.long, device=device))
        elif method == 'pd_cnn':
            out = net(tf(a))
        elif method == 'modern':
            z = net(a[:, :, None], None, None, None)
            out = z[:, 1] - z[:, 0]
        else:
            z = net(a)
            out = z[:, 1] - z[:, 0]
        values.append(out.float().cpu().numpy())
    return np.concatenate(values)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--models', type=Path, default=Path('../pd_screening_models_v2'))
    parser.add_argument('--method', default='proposed', choices=LOCAL+('pd_cnn', 'bilstm', 'modern', 'mantis_query', 'legacy_mantis'))
    parser.add_argument('--seed', type=int, default=611013, choices=(611013, 611014, 611015))
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--output', type=Path, default=Path('outputs/fresh_scores'))
    parser.add_argument('--check-archived', action='store_true')
    parser.add_argument('--archive', type=Path, help='Frozen NPZ; inferred from the data directory if omitted')
    a = parser.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    if a.method in LOCAL:
        net = LocalVariant(a.method)
    else:
        from baseline_adapters import make
        net = make(a.method)
    path = ROOT / f'checkpoints/{a.seed}.pt' if a.method == 'proposed' else a.models / a.method / f'{a.seed}.pt'
    net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    net.to(a.device).eval()
    entries = json.loads((a.data / 'manifest.json').read_text('utf-8'))
    if a.limit:
        entries = entries[:a.limit]
    queries, calibrations = [], []
    for entry in entries:
        with np.load(a.data / (entry['tag']+'.npz'), allow_pickle=False) as z:
            values = predict(net, a.method, np.concatenate([z['x'], z['calibration'].reshape(-1, 512)]), z['refs'], a.device)
        queries.append(values[:64])
        calibrations.append(values[64:].reshape(4, 128))
        print(entry['tag'], flush=True)
    scores = dict(query=np.stack(queries), calibration=np.stack(calibrations), tags=np.array([e['tag'] for e in entries]))
    np.savez_compressed(a.output / f'{a.method}_{a.seed}.npz', **scores)
    check = dict(contexts=len(entries), complete=not a.limit, method=a.method, seed=a.seed, device=a.device)
    if a.check_archived:
        archive = a.archive or ROOT / 'scores' / a.data.parent.name / a.data.name / f'{a.method}_{a.seed}.npz'
        with np.load(archive, allow_pickle=False) as z:
            indices = [list(z['tags']).index(e['tag']) for e in entries]
            error = max(float(np.max(abs(scores[k]-z[k][indices]))) for k in ('query', 'calibration'))
        check['max_absolute_score_difference'] = error
        assert error < 3e-4, check
    (a.output / 'check.json').write_text(json.dumps(check, indent=2), 'utf-8')
    print(json.dumps(check, indent=2))


if __name__ == '__main__':
    main()
