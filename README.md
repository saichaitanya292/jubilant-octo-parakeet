# Heterogeneous Threat Knowledge Discovery

Reproducibility repository for two experiments using the TON_IoT Linux telemetry:

- **Experiment 2**: heterogeneous host fusion using process, memory, and disk telemetry.
- **Experiment 4**: PID/window temporal behavioral knowledge discovery with post-hoc ground-truth interpretation.

## Data

Download TON_IoT from the official source and place the following processed files in `data/`:

- `Linux_process_1.csv`
- `linux_memory1.csv`
- `linux_disk_1.csv`
- `GroundTruth_Linux_process.csv`
- `GroundTruth_Linux_memory.csv`
- `GroundTruth_Linux_disk.csv`

Raw/processed dataset files are intentionally excluded from Git.

## Environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Experiment 2

```bash
python exp2/exp2_linux_heterogeneous_fusion.py --data-dir data --output results/exp2_metrics.json
```

The script performs 60-second modality aggregation, modality availability encoding, robust scaling, chronological splitting, normal-only Isolation Forest fitting, threshold calibration from training-normal scores, and binary evaluation.

## Experiment 4

```bash
python exp4/exp4_episode_knowledge_discovery.py --data-dir data --output-dir results/exp4
```

The script performs PID-level 60-second aggregation, modality-specific robust normalization, temporal delta/rolling features, PCA, unsupervised MiniBatchKMeans discovery, and **post-discovery only** ground-truth interpretation. `label` and `type` are never used as discovery features.

## Reproducibility note

These scripts implement the Exp 2 and Exp 4 methodology used in the manuscript. Exact numerical reproduction also depends on the same TON_IoT file versions, preprocessing environment, split dates/order, and random seed. Results should be reported from archived experiment outputs when preparing the manuscript.

## Citation

If this repository is archived with Zenodo, replace the placeholder in `CITATION.cff` with the Zenodo DOI and final article metadata.

## License

MIT for the repository code. TON_IoT data remain subject to the dataset provider's terms and are not redistributed here.
