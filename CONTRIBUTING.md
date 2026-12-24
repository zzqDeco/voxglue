# VoxGlue Branch & Contribution Workflow

This repository enforces clean GitButler (`but`) trunk + stacked-feature branch management.

## Branch Rules

1. **`main` is the stable trunk**: Only tested, verified milestones are merged onto `main` (`but merge <branch> --no-ff`). Never develop directly on `main`.
2. **Semantic feature/fix branches**: Every independent workstream lives on its own descriptive branch:
   - `feat/<scope>` — new model architectures, training loops, or data pipelines (e.g., `feat/v3-base-8m-moe`, `feat/v3-open-data-pipeline`).
   - `fix/<scope>` — targeted bug fixes and hyperparameter corrections.
   - `release/vX.Y.Z` — permanent immutable release archives if cut.
3. **Stacked branches for layered changes**: Keep model architecture (`feat/v3-base-8m-moe`) and data/orchestration tooling (`feat/v3-open-data-pipeline`) in separate stacked branches via `but branch new <child> --above <parent>` so each layer can be reviewed, tested, and reverted independently.
4. **Never commit weights or datasets**: Model weights (`*.pt`, `*.ckpt`, `*.onnx`, `*.aimodel`), audio stems (`*.wav`, `*.flac`, `*.opus`), and shard archives (`*.tar.gz`) remain strictly ignored and stored only in Google Drive / release artifacts.
5. **Verification before commit**: Always run the CPU-only smoke test suite (`tests/test_voxglue_smoke.py`) before committing or merging to `main` (zero local GPU/CPU training runs on developer laptops).
