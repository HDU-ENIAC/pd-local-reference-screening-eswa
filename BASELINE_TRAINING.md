# Training settings

The proposed scorer and its reference ablations are runnable through `train.py`. Baseline inference and frozen-score result reproduction are provided; baseline optimization drivers are not included as a complete retraining pipeline.

Local models/ablations: same released initial states and batch indices, FP32,
microbatch4, effective batch64, 4200 updates, AdamW 0.001, weight decay0.0001,
clip5, optimizer reset at3600, frozen BN buffers, final checkpoint only.
Mantis: upstream pretrained initialization, all6 blocks, fixed4200 updates,
AdamW2e-4/weight-decay.05, original warmup/cosine schedule, clip5, final checkpoint.
PD CNN: ImageNet ResNet50V2, dropout.7, source-only input mean/std, 600 head-only
updates then full-network Adam1e-4; <=12600 updates, source macro-pAUC0-.05
selection, original LR reduction and stopping logic. BF16 autocast as before.
ModernTCN: original architecture and constant Adam.001, clip4, <=21600 updates,
source record-macro AUC selection, original continuation-equivalent batch stream.
CNN-BiLSTM: original z-score architecture, Adam.001/eps1e-7, source CE selection,
patience5, LR half after3 stale checks, original30-to60 epoch extension rule.
No task-specific old simulated-only weights warm-start these baseline fits.


The downstream MantisV2 checkpoint is the earlier simulated-PD-trained detector, not the main-comparison mixed-trained checkpoint. The CNN backend reuses the main PD CNN checkpoint. Neither backend is selected on downstream test performance here.
