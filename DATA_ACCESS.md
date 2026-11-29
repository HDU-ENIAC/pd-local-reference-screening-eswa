# Data and model downloads

This release uses the two accompanying archives:

1. [04_pd_screening_data_v2.zip](https://zenodo.org/records/24648747/files/04_pd_screening_data_v2.zip?download=1), extracted as `pd_screening_data_v2/`.
2. [05_pd_screening_models_v2.zip](https://zenodo.org/records/24648747/files/05_pd_screening_models_v2.zip?download=1), extracted as `pd_screening_models_v2/`.

Use the v2 archives with the v185 code. The data and model weights were published
on November 29, 2026: https://doi.org/10.5281/zenodo.24648747.
The earlier version DOI https://doi.org/10.5281/zenodo.24540220 does not identify
the new measured-PD mixed-training arrays.

Data contain prepared numerical waveforms, references, calibration windows,
exact measured/simulated training masks, the 94 selected cable PD segments,
recording manifests and source-experiment split metadata. The measured and
simulated evaluation directories share normal candidates, references and
calibration arrays; only the added event component differs.

The code ZIP already contains the three main model checkpoints and the frozen
scores needed for result reproduction. The separate model archive adds training
controls, ablations and neural baselines. This keeps large model files outside
the GitHub file-size limit and separates data licensing from software licensing.

Original antenna data: Klein et al., Scientific Data 10, 544 (2023),
https://doi.org/10.1038/s41597-023-02451-1.
Original cable PD data: Duarte et al., Mendeley Data (2025),
https://doi.org/10.17632/3mdgxv6zt7.1.

Processed segments, split membership and injected-window provenance are included
in this release. These files support prepared-input training and inference;
they are not a promise that every input can be regenerated from raw provider
downloads by a single bundled script.
