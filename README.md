# Vision Product Retrieval

A **v0.1 product-code recognition and verification prototype** that uses DINOv2 embeddings to compare an individual product crop against a reference gallery.

**Repository:** `vision-product-retrieval`  
**Technology:** Python 3.10+, PyTorch, DINOv2, YAML, CSV manifests  
**Visibility:** Public  

[Tiếng Việt — Hướng dẫn đầy đủ](README.vi.md)

This version addresses single-crop product retrieval; it does not perform tray detection, tray counting, Excel integration, GUI control or PLC communication.

## Features

- Preprocess product crops and extract visual embeddings with DINOv2.
- Build a reference gallery organized by product code.
- Rank candidate product codes and verify an operator-selected code.
- Return one of five outcomes: MATCH, MISMATCH, REVIEW, UNKNOWN or NOT_REGISTERED.
- Audit manifest splits and evaluate Recall@K, MRR, false acceptance/rejection, review and unknown-rejection rates.
- Reject incompatible galleries when model or preprocessing configuration changes.

## Pipeline

```mermaid
flowchart LR
    A[Reference crops] --> B[DINOv2 encoder]
    B --> C[Gallery]
    D[Query crop] --> E[DINOv2 encoder]
    E --> F[Similarity ranking]
    C --> F
    F --> G[Verification decision]
```

## Quick start

Use the GitHub **Code** menu to copy the current clone URL, clone the repository, and open its root folder. Follow the environment and project-specific instructions below.

Requires Python 3.10 or later. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

The first encode operation can download DINOv2 weights through PyTorch Hub. For offline work, prepare the required model cache in advance.

Prepare a local CSV manifest at `data/manifests/local_data.csv` and independent product crops under `data/crops/`. The manifest schema and examples are in the [Vietnamese guide](README.vi.md). Keep gallery, query and unknown splits independent at the physical-part and capture-session level.

Using the activated virtual environment:

```bash
python -m product_retrieval --config configs/experiment.yaml validate-manifest
python -m product_retrieval --config configs/experiment.yaml build-gallery
python -m product_retrieval --config configs/experiment.yaml search data/crops/A001/query.jpg --top-k 5
python -m product_retrieval --config configs/experiment.yaml verify data/crops/A001/query.jpg --selected-code A001
python -m product_retrieval --config configs/experiment.yaml evaluate
```

Replace the example crop path and code with your own registered samples.

## Repository structure

| Path | Purpose |
| --- | --- |
| [src/product_retrieval/](src/product_retrieval/) | Encoder, preprocessing, manifest, retrieval, verification, evaluation and CLI |
| [configs/experiment.yaml](configs/experiment.yaml) | Model, retrieval, threshold and path configuration |
| [data/](data/) | Local image and gallery workspace (placeholder folders only) |
| [outputs/](outputs/) | Generated metrics, predictions and difficult-pair reports |
| [tests/](tests/) | Automated tests using local mock models |

## Validation and scope

Default similarity thresholds are starting points, not production acceptance criteria. Tune them on independent validation data, lock them, and report final performance on a held-out test set. Rebuild the gallery when changing encoder, feature type, image size or preprocessing.

Reports are written to `outputs/metrics.json`, `outputs/predictions.csv` and `outputs/difficult_pairs.csv`.

```bash
python -m pytest -q
```

The repository's unit tests use mock encoders and do not require downloading DINOv2 weights. Keep real product crops, manifests, local galleries and generated reports out of public commits.

## Verification checklist

Run the manifest audit before building the gallery. Check a known matching crop, a different product, an unregistered code and an unknown crop; report Recall@K, MRR and false accept/reject rates on held-out sessions.

These are recommended verification steps, not a claim that this README update executed builds, tests or device integration. Record the environment, inputs and observed results before relying on the project.

## License and attribution

No root-level license file was found during this review. Do not assume permission to redistribute; retain original credits and check licenses in nested projects, external libraries and assets.
