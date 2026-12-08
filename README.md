# Phased Array Designer (padesigner)

[![Open the live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://phased-array-designer.streamlit.app)

**Live demo:** <https://phased-array-designer.streamlit.app>. Enter a frequency and element counts in the browser and get the pattern, directivity, beamwidth and grating-lobe limits. No install needed. A sleeping app takes about 30 s to wake up.

A quick-design tool for planar phased-array antennas. Enter the frequency and the number of elements, and it computes the
pattern, directivity, beamwidth, sidelobes and grating-lobe limits, usually in well under a second.
The same engine runs behind a **web GUI (Streamlit)** and a **CLI**, and every result is backed by
**32 validation checks against closed-form theory and independent computations**.

![GUI main screen](docs/gui_main.png)

Full documentation: **[User manual](docs/USER_MANUAL.md)** · [Changelog](CHANGELOG.md)

## Features

| Area | What it does |
|---|---|
| Inputs | Frequency (optional band), element counts Nx and Ny, spacing (automatic or fixed), rectangular or equilateral triangular lattice, **beam steering (Azimuth/Elevation or θ/φ)**, per-axis taper (uniform, Chebyshev, Taylor), element model, efficiency and feed loss |
| Element models | Isotropic, cos^q, **rectangular patch (transmission-line model + cavity-model pattern)**, **pattern files exported from CST or HFSS** |
| Metrics | Directivity (steering direction and beam peak), realized gain, scan loss, HPBW and FNBW (Az/El cuts, scan and orthogonal planes), PSL (per cut and full 2-D), beam-peak direction and pointing error (Az/El), taper efficiency, grating-lobe-free scan limit (all azimuths, φ0 plane, band upper edge), positions and levels of visible grating lobes |
| Plots | Azimuth and Elevation cuts (or scan/orthogonal planes), (u, v) 2-D pattern, 3-D pattern, per-element amplitude and phase maps, grating-lobe limit versus frequency |
| Sweeps | Az0, El0, steering angle θ0, frequency (phases fixed at f0, so beam squint is included), Nx, Ny |
| Inverse design | Target gain, per-axis HPBW and PSL → smallest array and taper that meet them (verified numerically before reporting) |
| Manufacturing errors | Monte Carlo of random per-channel phase and amplitude errors → distributions of PSL, gain and pointing error, shown next to theory |
| Patch calculator | W, L, εeff, ΔL, slot conductances, edge input resistance, 50 Ω inset depth, bandwidth estimate |
| Export | result.json, pattern_cuts.csv, **excitation.csv (port excitations for CST/HFSS)**, config.yaml, PNG figures, and the CLI command that reproduces the result |
| Warnings | Grating lobes, endfire grating-lobe tails, patch larger than the spacing, tight spacing (mutual coupling), Chebyshev edge spikes, transmission-line model validity range |

## Install and run

```bash
git clone https://github.com/every1320/phased-array-designer.git
cd phased-array-designer
pip install -e .            # or: pip install -r requirements.txt
padesign gui                # web GUI with secure settings applied, http://localhost:8501
streamlit run app.py        # from the repository folder; applies .streamlit/config.toml
padesign validate           # validation against theory (32 checks, about 2 s)
python -m pytest            # full test suite (engine, CLI, GUI)
```

Requires Python 3.10 or later. Dependencies: numpy, scipy, matplotlib, pyyaml, streamlit, plotly.

Use a virtual environment (`python -m venv .venv`). A virtual environment stores absolute paths, so if you move or copy
the project folder, delete `.venv` and create it again in the new location.

## Security and offline operation

All computation runs locally. While the program is running, it makes no outbound network connections.

| Item | Streamlit default | This program |
|---|---|---|
| Usage statistics (`browser.gatherUsageStats`) | On → sent to `data.streamlit.io` | **Off** |
| Accepted connections (`server.address`) | 0.0.0.0 (other PCs on the network can connect) | **localhost (this PC only)** |
| External IP lookup | Attempted | **Not performed** |
| E-mail prompt on first run | Shown | **Off** |
| Deploy (cloud) button | Shown | **Hidden** |

- `padesign gui` enforces these values through command-line arguments and environment variables, so they apply from any folder.
- `streamlit run app.py` picks up `.streamlit/config.toml` only when run from the repository folder. If the settings are
  missing, the GUI shows a warning at the top; when they are in place, the sidebar shows "🔒 Secure mode".
- The CLI (`padesign run` and the others) does not use the network. A test checks that the sources import no networking modules.
- Measured: a headless browser recorded every request for 15 s after opening the GUI. With the secure settings all 143
  requests went to localhost; with Streamlit's defaults, statistics were sent to `data.streamlit.io`.
- The only step that reaches the internet is **installation (`pip install`)**. On a restricted network, use an approved
  package mirror or distribution.
- Keep results built from non-public data (measured element patterns, measurements, design specs) off public repositories and cloud demos.

## Beam-steering coordinates (Azimuth / Elevation)

The array lies in the xy plane with broadside along +z. **The x axis (Nx direction) is horizontal = Azimuth**, and
**the y axis (Ny direction) is vertical = Elevation**. The GUI uses Az/El input by default; you can switch to θ/φ
(spherical) input in the sidebar, and the current beam direction carries over.

| Az/El definition | Direction cosines | Notes |
|---|---|---|
| A (default) | u = cosEl·sinAz, v = sinEl, w = cosEl·cosAz | Same as azel in the MATLAB Phased Array Toolbox |
| B | u = sinAz, v = cosAz·sinEl, w = cosAz·cosEl | Used by some measurement systems |

- Relation to spherical coordinates: u = sinθ0·cosφ0, v = sinθ0·sinφ0 → cosθ0 = cosEl·cosAz (both definitions).
  Example: Az 30°, El 20° = θ0 35.53°, φ0 36.05° (definition A) / 30.64° (definition B).
- The two definitions agree when only Az or only El is nonzero; with both, they diverge as the angles grow. Match the
  definition used by your measurement system or simulator.
- The Azimuth cut holds El at El0 and the Elevation cut holds Az at Az0 (columns az_cut_db and el_cut_db in pattern_cuts.csv).
- To steer the other way, enter negative Az or El. Each must be within ±89°, and the combined angle from broadside within 89°.

## CLI examples

```bash
# 27 GHz, 16 x 16 patch array, Taylor 30 dB, steered to Az 30° / El 10°, Az scan performance, save figures
padesign run --f0 27 --nx 16 --ny 16 --element patch --er 3.0 --h 0.25 \
             --taper-x taylor --sll-x 30 --taper-y taylor --sll-y 30 --az 30 --el 10 --scan -o out

# Steering with θ/φ instead (cannot be combined with --az/--el); Az/El definition B
padesign run --theta0 30 --phi0 90 -o out
padesign run --az 30 --el 10 --azel-conv B -o out

# Elevation sweep with Az fixed at 15°; negative ranges work as typed
padesign sweep el0 -30:30:5 --az 15 --nx 16 --ny 8

# Scan axis: az0 (El0 fixed) | el0 (Az0 fixed) | theta0 (φ0 plane)
padesign run --az 0 --el 0 --scan --scan-axis el0 -o out

# Run from a config file (create a template with: padesign init config.yaml)
padesign run -c examples/patch_band_taylor.yaml -o out

# Frequency sweep (phases fixed at f0 → shows beam squint)
padesign sweep freq 26:30:0.5 -c examples/patch_band_taylor.yaml

# Inverse design: realized gain 25 dBi, sidelobes at or below -25 dB
padesign synth --gain 25 --sll 25 --f0 28 --band 26.5 29.5 --scan-max 45 --element patch

# Patch dimensions
padesign patch --f0 27 --er 3.0 --h 0.25
```

`padesign <command> -h` lists every option. Command-line options override values from a `-c` config file.

## Method

**Far field.** With element (m, n) at x = x_m + off_n, y = y_n (odd rows of a triangular lattice use off = dx/2),

F(θ, φ) = E(θ, φ) · Σ_m Σ_n W_mn · exp{jk[(x_m + off_n)u + y_n v]},  u = sinθcosφ, v = sinθsinφ

Taper and steering phase separate by axis, so the sum is evaluated with Horner's method in O(Nx + Ny); general excitations
with random errors use a matrix product.

**Directivity (exact).** Radiated power is computed without numeric integration:

∫|F|² dΩ = Σ_Δ C(Δ) · K(Δ),  C(Δ) = 2-D autocorrelation of the excitation (FFT),  K(Δ) = ∫ E(θ,φ) e^{jkΔ·ŝ} dΩ

Expanding the element pattern in a Fourier series in φ, E = Σ_n a_n(θ) e^{jnφ}, gives
K(Δ) = 2π Σ_n j^n e^{jnψ} ∫ a_n(θ) J_n(k|Δ| sinθ) sinθ dθ, which leaves only 1-D Gauss-Legendre integrals.
For an isotropic element K = 4π sinc(k|Δ|). The result matches fine numeric integration to within 1e-5 dB for every element
model, including patches and pattern files, runs several times (patch) to hundreds of times (isotropic) faster than numeric
integration for a 64 × 64 array, and carries no error from a finite integration grid.

**Grating lobes.** For reciprocal-lattice vectors g (in direction-cosine units), a main beam at p has grating lobes at p − g.
The all-azimuth scan limit is sinθ_max = min|g| − 1; the limit within one azimuth plane is the smallest positive root of
|s·e − g| = 1 (rectangular and triangular lattices alike).

**PSL.** Taken from principal-plane cuts (0.005–0.1° steps) and from a (u, v) 2-D grid. The 2-D main-lobe region extends
from the beam peak along radial rays to the first null (or to the horizon if no null comes first), so it also works for
non-separable patterns and triangular lattices.

**Patch.** Balanis Ch. 14 transmission-line model (W, εeff, ΔL, L), slot conductances G1 and G12 by numeric integration,
inset feed R(y0) = R(0)cos²(πy0/L), and the Jackson-Alexopoulos bandwidth approximation. The element pattern uses the
two-slot cavity model (infinite ground plane).

**Manufacturing errors.** Independent per-element phase errors N(0, σφ²) and amplitude errors N(0, σA²) [dB]; the
main-lobe region is fixed from the error-free pattern. The mean gain change is shown next to the theoretical value
ρ + (1 − ρ)/N_eff, ρ = exp(−(σφ² + s²)).

## Validation

`padesign validate` output (32/32 passed, 2.0 s). You can also run it from the GUI's Validation tab.

| # | Check | Computed | Reference | Tolerance | Result |
|---|---|---|---|---|---|
| 1 | Isotropic 8-element linear array directivity, d=0.5λ (exact) | 9.0309 | 9.0309 | 1e-06 dBi | PASS |
| 2 | Isotropic 8-element linear array directivity, d=0.5λ (numeric) | 9.03087 | 9.0309 | 0.005 dBi | PASS |
| 3 | Isotropic 8-element linear array directivity, d=0.7λ (exact) | 10.3581 | 10.3581 | 1e-06 dBi | PASS |
| 4 | Isotropic 8-element linear array directivity, d=0.7λ (numeric) | 10.358 | 10.3581 | 0.005 dBi | PASS |
| 5 | Planar array directivity, 8×8 Taylor 30 dB, 0.6λ, (30°, 20°) | 19.8203 | 19.8203 | 1e-06 dBi | PASS |
| 6 | Planar array directivity, 6×7 triangular lattice, (45°, 60°) | 17.1976 | 17.1976 | 1e-06 dBi | PASS |
| 7 | Patch 8×4 directivity (30°, 25°): exact Fourier-Bessel vs numeric | 20.1338 | 20.1338 | 0.003 dBi | PASS |
| 8 | Uniform 8-element first null (d=λ/2) = asin(1/(N d/λ)) | 14.478 | 14.4775 | 0.002 ° | PASS |
| 9 | Uniform 16-element HPBW (d=λ/2, exact) | 6.35873 | 6.35873 | 0.002 ° | PASS |
| 10 | Chebyshev 8-element 25 dB design PSL | -25 | -25 | 0.01 dB | PASS |
| 11 | Taylor 32-element 30 dB (n̄=5) PSL | -30.2034 | -30 | 0.5 dB | PASS |
| 12 | Rectangular lattice grating-lobe-free scan (0.6λ) = asin(λ/d - 1) | 41.8103 | 41.8103 | 1e-09 ° | PASS |
| 13 | Triangular lattice grating-lobe-free scan (dx = 2λ/(√3(1+sinθ))) | 45 | 45 | 1e-09 ° | PASS |
| 14 | Triangular lattice, steered 2° past the limit: grating-lobe level (isotropic, 0 dB expected) | 4.82164e-15 | 0 | 0.05 dB | PASS |
| 15 | Steering accuracy (isotropic 32×32, 37°) | 37 | 37 | 0.002 ° | PASS |
| 16 | Patch width W (Balanis Example 14.1: 1.186 cm) | 11.8503 | 11.86 | 0.005 (relative) | PASS |
| 17 | Effective permittivity εeff (Example 14.1: 1.972) | 1.97153 | 1.972 | 0.002 (relative) | PASS |
| 18 | Length extension ΔL (Example 14.1: 0.081 cm) | 0.811046 | 0.81 | 0.01 (relative) | PASS |
| 19 | Patch length L (Example 14.1: 0.906 cm) | 9.05343 | 9.06 | 0.005 (relative) | PASS |
| 20 | Slot conductance G1 (W ≪ λ): (W/λ)²/90 | 1.11104e-06 | 1.11111e-06 | 0.002 (relative) | PASS |
| 21 | Slot conductance G1 (W ≫ λ): W/(120λ) | 0.248311 | 0.25 | 0.03 (relative) | PASS |
| 22 | cos^q element directivity = 2(q+1) | 6.4345 | 6.43453 | 0.005 dBi | PASS |
| 23 | CST-format pattern file → array directivity (vs cos^1.2) | 23.0602 | 23.0603 | 0.02 dBi | PASS |
| 24 | Fast array factor vs direct sum (triangular lattice, max relative error) | 5.17829e-16 | 0 | 1e-10 | PASS |
| 25 | Az 30°, El 20° → θ0 (definition A, cosθ = cosEl·cosAz) | 35.5313 | 35.5313 | 1e-09 ° | PASS |
| 26 | Az 30°, El 20° → φ0 (definition A, closed form) | 36.0524 | 36.0524 | 1e-09 ° | PASS |
| 27 | Az 30°, El 20° → θ0 (definition B, cosθ = cosEl·cosAz) | 35.5313 | 35.5313 | 1e-09 ° | PASS |
| 28 | Az 30°, El 20° → φ0 (definition B, closed form) | 30.6423 | 30.6423 | 1e-09 ° | PASS |
| 29 | Az/El → θ/φ → Az/El round-trip max error (2000 points, definitions A and B) | 3.10862e-13 | 0 | 1e-09 ° | PASS |
| 30 | Beam peak = commanded Az/El (16×16 isotropic, Az 25°, El -15°, definitions A and B) | 1.8275e-10 | 0 | 0.001 ° | PASS |
| 31 | Az-only or El-only steering = same direction via θ/φ (max difference in directivity and HPBW) | 0 | 0 | 1e-09 | PASS |
| 32 | Monte Carlo mean gain change vs theory (σφ 10°, σA 1 dB) | -0.187571 | -0.188817 | 0.03 dB | PASS |

## Run time (2-core cloud VM; one full analysis: 2 directivity evaluations + 4 cuts + 2-D map + grating lobes)

| Array | cos^q element | Patch element |
|---|---|---|
| 8 × 8 | 0.02 s | 0.05 s |
| 32 × 32 | 0.09 s | 0.38 s |
| 64 × 64 | 0.33 s | 1.58 s |
| 128 × 128 | 1.24 s | 7.98 s |

Monte Carlo, 300 trials: 0.2 s (8 × 8), 0.6 s (16 × 16), 5.3 s (32 × 32). Inverse design: about 0.6 s.

## Model limitations

- The model is array factor × element pattern, so **mutual coupling, active reflection (scan blindness), surface waves and
  finite-ground-plane effects are not included.** Exporting the embedded-element pattern from CST or HFSS and loading it as
  a pattern-file element captures coupling to first order.
- Patch dimensions and input resistance come from the transmission-line approximation; the tool warns outside
  h/λ0 = 0.003–0.05 and εr = 2.2–12. Confirm final dimensions with EM simulation.
- Directivity is lossless; realized gain includes only the radiation efficiency and feed loss you enter.
- Inverse-design targets (gain, beamwidth, PSL) are evaluated at broadside.

## Project layout

```
src/padesigner/
  config.py      input definitions, validation, automatic spacing
  lattice.py     lattice geometry, reciprocal lattice, grating-lobe limits
  steering.py    Azimuth/Elevation ↔ θ/φ ↔ direction-cosine conversions (definitions A and B)
  taper.py       uniform, Chebyshev, Taylor
  element.py     element patterns (isotropic, cos^q, patch, CST/HFSS files)
  patch.py       patch dimensions, input resistance, bandwidth
  model.py       array factor, exact directivity, cuts and 2-D patterns, main-lobe region
  analysis.py    metrics, warnings, sweeps
  synth.py       inverse design
  montecarlo.py  manufacturing errors
  validation.py  validation checks against theory
  export.py, plots.py, cli.py, gui.py
tests/           pytest (validation checks, engine, CLI, GUI)
examples/        example config files
app.py           Streamlit entry point
.streamlit/      secure GUI settings (statistics off, localhost only)
```

## Deployment (Streamlit Community Cloud)

Push the repository to GitHub, then point Streamlit Community Cloud at `app.py` to get a web demo that needs no
installation. Dependencies are read from `requirements.txt`. Use only example data in a public demo.

## Screenshots

| Inverse design | Validation |
|---|---|
| ![Inverse design](docs/gui_synth.png) | ![Validation](docs/gui_validation.png) |

![Sweep](docs/gui_sweep.png)

## License

Released under the [MIT License](LICENSE).
