# Changelog

## Unreleased
- Removed the sample CST element-pattern file and its `file_element.yaml` example. Loading your own CST ASCII or HFSS CSV pattern (`element: file`) works as before.

## 1.2.0
- Entire interface, messages, documentation and code comments in English.
- Compact sidebar labels with explanations moved to help tooltips.
- Ruff linting added to CI.

## 1.1.2
- Fixed the 2-D PSL for beams steered near the horizon: the main-lobe shoulder was counted as a sidelobe.
- Endfire grating-lobe warning now also checks the Azimuth and Elevation cuts.

## 1.1.1
- Fixed `-h` help for run, sweep and synth (a literal `%` in a help string).

## 1.1.0
- Beam steering by Azimuth/Elevation (definitions A and B) alongside θ/φ.
- Azimuth and Elevation pattern cuts, metrics, sweeps and scan curves.
- Seven Az/El validation checks (32 in total).

## 1.0.1
- Secure GUI defaults: no usage statistics, localhost only, no e-mail prompt, Deploy button hidden.

## 1.0.0
- First release: GUI and CLI, exact directivity, grating-lobe limits, tapers, patch model, pattern files,
  sweeps, inverse design, Monte Carlo, export, 25 validation checks.
