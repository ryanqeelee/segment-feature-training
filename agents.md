<!-- aipos_training/AGENTS.md -->
<!-- Contributor guide for coordinated multi-agent work on EoMT training -->
<!-- This file exists to align maintainers on repeatable, high-impact delivery -->
<!-- RELEVANT FILES:README.md,configs/instance_eomt.yml,scripts/train_segmentation.py,src/models/instance/eomt_head.py -->
# Repository Guidelines

## Project Structure & Module Organization
`src/` contains reusable modules; start with `src/training/` for loops and schedulers and `src/data/` for loaders.
`src/models/instance/` houses the true EoMT head alongside the refreshed Mask2Former stack (multi-scale decoder + Hungarian matcher); keep new heads under 300 LOC.
Pipelines and utilities sit in `scripts/` (training, data prep) and `utils/` (logging, metrics).
Configs live in `configs/`, checkpoints in `checkpoints/`, and experiment logs under `logs/`.
Use `tests/` for runnable smoke scripts like `tests/visualize_instances.py` and add new scenarios there.

## Build, Test, and Development Commands
Initialize and install once:
```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```
Train EoMT with paper settings:
```bash
python scripts/train_segmentation.py --config configs/instance_eomt.yml --no-dry-run
```
Train the updated Mask2Former baseline (DINOv3-ViTB16 frozen, 6 decoder layers, 64 queries):
```bash
python scripts/train_segmentation.py --config configs/instance_mask2former.yml --no-dry-run
```
Always activate the virtual environment before any script:
```bash
source venv/bin/activate
```
Resume work or inspect output with `--resume checkpoints/eomt/best_model.pth` and `tail -f logs/eomt_*.log`.
Run static checks using `black src tests`, `flake8 src tests`, and `mypy src`.

## Coding Style & Naming Conventions
Follow Python 4-space indentation, type hints for all public callables, and concise docstrings.
Every file, including notebooks and docs, starts with the four-line header comment block shown here.
Prefer descriptive `snake_case` for functions, `PascalCase` for classes, and keep module names short.
Avoid extraneous dependencies; prefer custom implementations that keep parameter counts ≤400K.
Document complex tensor ops with inline comments referencing the CVPR 2025 EoMT design.

## Testing Guidelines
Use `pytest` for unit and integration tests; name files `test_*.py` and mirror module paths.
Target coverage above 85% on new logic and include negative cases for attention masks and query injection.
Add dataset heavy checks behind `@pytest.mark.slow` and gate them in CI.

## Mask2Former Tracking (Sep 28, 2025)
- Baseline config: `configs/instance_mask2former.yml` (DINOv3-ViTB16 frozen, 6-layer decoder, 64 queries, LR 4e-4, batch 12).
- Current training run resumed from epoch 16 with gradient clipping=0.5; latest validation mAP ≈0.23 at epoch 20.
- Target remains ≥0.80 mAP on the augmented MVTec-D2S split (historical 2018 baseline). Continue long training and consider LR decay / partial backbone unfreeze if mAP plateaus.
- Use `scripts/visualize_eomt_predictions.py` with Mask2Former checkpoints for qualitative review (`outputs/mask2former/grid.png`).

## Commit & Pull Request Guidelines
Structure commits as `[tag] concise statement`, following existing tags like `[feat]`, `[fix]`, `[ref]`.
Write bodies that explain APPU impact, parameter deltas, and verification steps.
Pull requests link to relevant issues, list config or script updates, attach metric snapshots, and flag reviewer roles needed.
Never push directly to `main`; wait for ML Technical Reviewer and Code Quality Reviewer approvals.
