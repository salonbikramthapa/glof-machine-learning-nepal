# Project roadmap

This is an early-stage research project. The following priorities are proposed development goals, not commitments to a particular release date or claims of adoption.

## Phase 1 — Reproducibility and community readiness

- [ ] Verify Python 3.11 modelling setup on Linux and Windows alongside the recorded macOS environment.
- [ ] Document which notebooks, scripts and app views require externally acquired inputs.
- [ ] Build an offline smoke-test workflow using synthetic or permitted aggregate results.
- [ ] Maintain accurate licensing, third-party notices and provider attribution.

## Phase 2 — Verification and research transparency

- [ ] Add automated checks for inventory joins, expected columns, climate units and boundary-screening assumptions.
- [ ] Test train/test isolation, nested validation and climate-cell grouping without exposing restricted data.
- [ ] Improve explanations of class imbalance, metrics, uncertainty, the majority baseline and comparative methodology.
- [ ] Provide a guide to reading aggregate results without retraining.
- [ ] Keep changes to the frozen protocol documented as independent experiments.

## Phase 3 — Responsible usability

- [ ] Improve Streamlit navigation and accessible aggregate result labels.
- [ ] Explore a data-independent demo mode with clearly identified synthetic examples.
- [ ] Explain required input files, missing-data errors and scientific limitations.
- [ ] Evaluate additional research questions only with separately specified protocols and appropriately acquired inputs.

## Scope

The supervised target is historical ICIMOD PDGL membership, not confirmed safe/unsafe status or future flood probability. Later lake-change records are separate from the historical classification cohort. The project does not provide operational emergency warnings. Raw data, lake-level tables and predictions and fitted models remain outside the source-only repository.

See [CONTRIBUTING.md](CONTRIBUTING.md) for ways to help.
