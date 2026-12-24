# VoxGlue Pretrained Weights License (`CC BY-NC-SA 4.0`)

VoxGlue uses a **dual-licensing** model separating software source code from pretrained neural weights:

- **Source code (`src/`, `configs/`, `notebooks/`, `tests/`)**: licensed under **Apache-2.0** (see [`LICENSE`](LICENSE)).
- **Pretrained weights / exported model packs (`*.pt`, `*.pth`, `*.onnx`, `*.aimodel`, `*.aimodelc`)**: licensed under **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (`CC BY-NC-SA 4.0`)** whenever trained on academic/non-commercial multitrack corpora.

## Dataset Provenance & Attribution

When VoxGlue weights are trained on the supported public research corpora, downstream users must preserve the corresponding attribution and non-commercial restriction:

| Dataset | Role | License | Attribution |
| :--- | :--- | :--- | :--- |
| **MUSDB18 / MUSDB18-HQ** | Primary open-access multitrack training corpus | Academic / educational / non-commercial research | Zafar Rafii, Antoine Liutkus, Fabian-Robert Stöter, Stylianos Ioannis Mimilakis, Rachel Bittner (`Zenodo 1117372 / 3338373`) |
| **MoisesDB** (optional) | Multi-genre granular stem training | `CC BY-NC-SA 4.0` | Igor Pereira, Felipe Araújo, Filip Korzeniowski, Richard Vogl (Moises AI) |
| **MedleyDB 1.0 / 2.0** (optional) | Raw vocal microphone stem pairing | `CC BY-NC-SA 4.0` | Rachel M. Bittner et al. (NYU MARL) |

## Distribution Rules

1. **Never commit model weights or copyrighted audio to Git.** Publish checkpoints separately (for example, via GitHub Releases or Hugging Face) together with SHA-256 checksums and `model-manifest.json`.
2. **Host-app integration (`nonCommercialOnly: true`).** Any consumer app importing a VoxGlue model pack compiled from NC corpora must mark `"nonCommercialOnly": true` in `model-manifest.json` and require explicit user-visible license and attribution acceptance before enabling inference.
3. **Commercial alternative.** If you train `VoxGlue` exclusively on `CC0`, `CC BY 4.0`, or your own cleared recordings using the Apache-2.0 codebase, those custom weights may be distributed under a license of your choosing.
