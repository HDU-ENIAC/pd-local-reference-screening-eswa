# Third-party notices

Author-owned code and model contributions are MIT licensed. This does not
relicense upstream components or data.

| Component | Provenance | Terms and release handling |
| --- | --- | --- |
| Shared encoder residual-block implementation | PyTorch/torchvision ResNet BasicBlock design | The retained torchvision BSD-3-Clause notice is in `licenses/` |
| ModernTCN inference sources | https://github.com/luodhhh/ModernTCN | Three unmodified required files under `vendor/moderntcn/`; original MIT notice retained |
| MantisV2 architecture and pretrained initialization | https://github.com/vfeofanov/mantis and https://huggingface.co/paris-noah/MantisV2 | Architecture installed separately as mantis-tsfm 1.1.0; pretrained model card specifies Apache-2.0; license text retained |
| PD CNN pretrained initialization | https://huggingface.co/timm/resnetv2_50.a1h_in1k | Apache-2.0 in the timm model card; package installed separately; upstream license text retained |
| QUANT | https://github.com/angus924/quant | GPL-3.0 upstream code and fitted classifier are not bundled; numerical outputs are retained for result replay |

The adapted MantisV2 and CNN checkpoints retain upstream pretrained parameters.
Their upstream terms and notices continue to apply alongside the authors' MIT
terms for original contributions. Adaptations include binary classification
heads, input handling and task fine-tuning; these are not unmodified upstream
model releases. `pd_screening_models_v2/manifest.json` distinguishes the mixed
main-comparison Mantis model from the fixed simulated-trained downstream model.

The Mantis pretrained checkpoint is `paris-noah/MantisV2`, revision
`8f6ca35cb54ab14b120618943c6fca5ddf5a76a6`. The manuscript cites Feofanov et al.,
Mantis: Lightweight foundation model for time series classification, ICML 2026,
PMLR 306, https://proceedings.mlr.press/v306/feofanov26a.html.

Other scientific baselines: QUANT (Dempster et al., 2024), ModernTCN (Luo and
Wang, ICLR 2024), PD spectrogram CNN (Klein et al., 2025) and CNN-BiLSTM
(de Sousa et al., 2026). The adapters implement the task adaptation described
in the manuscript; no upstream dataset is claimed as author-owned software.

PyTorch, NumPy, SciPy, pandas, scikit-learn, Matplotlib, timm, torchvision,
einops and mantis-tsfm keep their respective licenses. Their installed packages
are not bundled here. Data source and derived-content licenses are documented
separately in the data archive: antenna CC0, cable PD CC BY 4.0, and authors'
original data organization/documentation CC BY 4.0 within their rights.
