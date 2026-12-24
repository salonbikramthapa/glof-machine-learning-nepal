# Contributing to Nepal historical PDGL classification

Contributions to reproducible geospatial machine learning research are welcome. This repository studies historical ICIMOD potentially dangerous glacial lake (PDGL) membership. It does not forecast future flood probability or timing, establish causation, or establish that an unlisted lake is safe.

## Getting started

1. Read the [README](README.md), [roadmap](ROADMAP.md) and existing GitHub issues.
2. Use the data-independent aggregate results where possible. For a full reproduction, obtain inputs under provider terms, preserving exact versions and attribution.
3. Follow the Python 3.11 setup instructions and keep the modelling and GUI environments separate.
4. Discuss larger changes in an issue before beginning implementation.

## How to contribute

- Fix or clarify documentation, installation steps and error messages.
- Verify cross-platform compatibility and report installation issues.
- Propose and implement data-independent tests using synthetic or otherwise permitted inputs.
- Improve accessibility and explanation of aggregate results.
- Suggest reproducibility and scientific transparency improvements.

Fork the repository, create a focused branch, make a small and reviewable change, and open a pull request explaining the problem, approach, tests or reproduction steps, and any changed research assumptions. Include a related issue reference if one exists.

For issue reports, include a specific description, relevant file or notebook, expected versus observed behavior, operating system/Python version where relevant, and a minimal reproduction. Remove secrets and personal paths.

## Scientific integrity

- Keep the historical classification cohort and later lake-change analysis separate.
- Preserve the frozen evaluation protocol, input versions, boundary definitions, training/test isolation, and climate-cell grouping. Changes to predictors, thresholds, tuning, or data must be explicitly described as separate experiments.
- Never select hyperparameters using existing held-out scores; do not treat unlisted lakes as confirmed safe lakes.
- Keep aggregate reports and limitations accurate and avoid presenting results as operational disaster warnings.
- Supply tests or reproduction evidence with functional changes.

## Source rights and data safety

By submitting original code or associated software documentation, you agree that your contribution may be distributed under the project's [MIT License](LICENSE). Only submit material you have permission to contribute. Clearly identify any third-party components and their terms; do not relicense them.

Never attach restricted provider data, raw geospatial/climate files, lake-level predictions, fitted models, credentials or secrets. Use permitted aggregate evidence or clearly marked synthetic fixtures instead. Respect provider access controls and retain citation and attribution details.

Please be respectful, constructive and evidence-based. Maintenance capacity may be limited; review and release timing is not guaranteed.
