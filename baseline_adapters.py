"""Portable inference adapters; training protocols are documented separately."""
from pathlib import Path
import inspect
import json
import sys
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent


class PDCNN(nn.Module):
    def __init__(self):
        super().__init__()
        import timm
        self.backbone = timm.create_model('resnetv2_50.a1h_in1k', pretrained=False,
                                         num_classes=0, global_pool='avg')
        self.head = nn.Sequential(nn.Dropout(.7), nn.Linear(2048, 1))
        self.register_buffer('input_mean', torch.tensor(0.))
        self.register_buffer('input_std', torch.tensor(1.))

    def forward(self, tf):
        x = (tf-self.input_mean) / self.input_std
        x = F.interpolate(x[:, None], size=(224, 224), mode='bilinear', align_corners=False)
        return self.head(self.backbone(x.expand(-1, 3, -1, -1))).flatten()


class CNNBiLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv1d(1, 32, 3), nn.ReLU(), nn.MaxPool1d(2),
                                 nn.Dropout(.3), nn.Conv1d(32, 64, 3), nn.ReLU(),
                                 nn.MaxPool1d(2), nn.Dropout(.3))
        self.rnn1 = nn.LSTM(64, 64, batch_first=True, bidirectional=True)
        self.norm1 = nn.LayerNorm(128, eps=1e-3)
        self.rnn2 = nn.LSTM(128, 32, batch_first=True, bidirectional=True)
        self.norm2 = nn.LayerNorm(64, eps=1e-3)
        self.drop = nn.Dropout(.3)
        self.head = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))

    def forward(self, x):
        z, _ = self.rnn1(self.cnn(x[:, None]).transpose(1, 2))
        _, (h, _) = self.rnn2(self.drop(self.norm1(z)))
        return self.head(self.drop(self.norm2(torch.cat((h[0], h[1]), dim=1))))


class Mantis(nn.Module):
    def __init__(self):
        super().__init__()
        from mantis.architecture import MantisV2
        cfg = json.loads((ROOT / 'metadata/mantis_config.json').read_text('utf-8'))
        cfg = {k: v for k, v in cfg.items() if k in inspect.signature(MantisV2).parameters}
        cfg.update(device='cpu', pre_training=False, return_transf_layer=2, output_token='combined')
        self.encoder = MantisV2(**cfg)
        self.encoder.return_transf_layer = -1
        self.encoder.output_token = 'cls_token'
        self.encoder.hidden_dim = 256
        self.encoder.prj.requires_grad_(False)
        self.head = nn.Sequential(nn.BatchNorm1d(256), nn.Linear(256, 2))

    def forward(self, x):
        return self.head(self.encoder(x[:, None]))


def make(method):
    if method == 'pd_cnn':
        return PDCNN()
    if method == 'bilstm':
        return CNNBiLSTM()
    if method in ('mantis_query', 'legacy_mantis'):
        return Mantis()
    if method == 'modern':
        sys.path.insert(0, str(ROOT / 'vendor/moderntcn'))
        from models.ModernTCN import Model
        cfg = json.loads((ROOT / 'metadata/moderntcn_config.json').read_text('utf-8'))
        return Model(SimpleNamespace(**cfg))
    raise ValueError(method)
