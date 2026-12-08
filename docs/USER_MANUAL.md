# Phased Array Designer v1.2.0 User Manual

*Updated 2026-12-05 · Jaeyoung Kim*

## 1. Overview

Phased Array Designer (padesigner) computes the pattern, directivity, beamwidth, sidelobes and grating-lobe limits of a planar phased-array antenna from the frequency and the number of elements, usually in under a second. The same engine runs behind a web GUI (Streamlit) and a command-line interface (CLI).

- **Model:** array factor × element pattern. Directivity uses an exact method (autocorrelation + Fourier-Bessel integrals) instead of numeric integration.
- **Beam steering:** Azimuth/Elevation or θ/φ (spherical). The GUI defaults to Az/El.
- **Element models:** isotropic, cos^q approximation, rectangular patch (analytic), and pattern files exported from CST or HFSS.
- **Extras:** parameter sweeps, inverse design from target specs, Monte Carlo of manufacturing errors, patch calculator, 32 validation checks, export to JSON, CSV, YAML and PNG.
- **Security:** all computation is local; the GUI accepts connections from this PC only and sends no usage statistics.

| Item | Details |
| --- | --- |
| Version | 1.2.0 |
| Requirements | Windows, macOS or Linux; Python 3.10 or later |
| Dependencies | numpy, scipy, matplotlib, pyyaml, streamlit (1.33 or later), plotly |
| License | MIT |

Mutual coupling, active reflection and surface waves are not modeled, so confirm final designs with EM simulation (Section 13).

## 2. Installation

Install into a virtual environment. It lives inside the project folder, so deleting the folder later removes the libraries too, and your existing Python setup stays untouched.

1. **Check Python:** run `py --version` in a command prompt. Version 3.10 or later is required. If nothing appears, install Python from python.org and tick "Add python.exe to PATH" on the first screen.
2. **Get the code:** run `git clone https://github.com/every1320/phased-array-designer.git` (or on GitHub choose Code → Download ZIP and extract it; that folder is named `phased-array-designer-main`) and open a command prompt in that folder.
3. **Create the environment and install:** run the commands below.
4. **Check:** `padesign --version` should print `padesigner 1.2.0`.

```
cd phased-array-designer
py -m venv .venv
.venv\Scripts\activate
python -m pip install -e .
padesign --version
```

- On macOS or Linux, use `python3` instead of `py` and `source .venv/bin/activate` instead of `.venv\Scripts\activate`.
- A virtual environment stores absolute paths. If you move or copy the project folder, delete `.venv` and repeat step 3 in the new location.
- When you put a new version in a new folder, repeat step 3 there: an editable (`-e`) install points to the folder it was installed from.

**On a restricted network**

- `pip install` downloads packages from PyPI. It is the only step that reaches the internet, so use an approved package mirror if your network requires one.
- Keep results built from non-public data (measured element patterns, measurements, design specs) on your own PC rather than on public sites.

## 3. Starting and stopping

Start the GUI with `padesign gui`. It applies the secure settings (no usage statistics, this PC only) and opens a browser.

```
cd phased-array-designer
.venv\Scripts\activate
padesign gui
```

| Item | Details |
| --- | --- |
| Address | http://localhost:8501 (opens automatically) |
| Health check | The sidebar shows "🔒 Secure mode: no telemetry · localhost only" |
| Different port | `padesign gui --port 8600` |
| No automatic browser | `padesign gui --headless` (open the address yourself) |
| Stop | Press `Ctrl + C` in the command prompt |

- If `padesign` is not found, `py -m padesigner gui` does the same thing.
- If you use `streamlit run app.py`, run it from the `phased-array-designer` folder. From any other folder the secure settings are not applied and the GUI shows "Check security settings" at the top.
- The CLI prints results and saves files without a browser (Section 9), for example `padesign run --nx 16 --ny 16 --az 30 --el 10`.

## 4. Quick start

This example steers a 27 GHz, 16 × 8 patch array to Az 30°, El 10°. Results recompute as soon as you change a value.

1. Run `padesign gui`.
2. Under **Frequency and array**, set Center frequency f0 to 27, Nx to 16 and Ny to 8. Leave **Auto spacing** ticked.
3. Open **Element model** and choose "Rectangular patch (analytic)". Check Substrate εr = 3.0 and Thickness h = 0.25 mm.
4. Under **Beam steering**, move Azimuth Az0 to 30 and Elevation El0 to 10.
5. Read the metric cards at the top and the Azimuth and Elevation cuts in the **Pattern** tab.
6. Save the results from the **Export** tab.

Expected results for this example (if you see the same values, the installation is working):

| Metric | Value |
| --- | --- |
| Auto spacing dx, dy | 5.950 mm (0.536λ, based on a 60° max scan) |
| Steering Az 30°, El 10° | θ0 31.47°, φ0 19.43° (definition A) |
| Directivity (steering direction) | 25.98 dBi |
| HPBW Azimuth / Elevation | 6.94° / 11.84° |
| Beam peak | Az 29.84°, El 9.76° (pulled slightly toward broadside by the patch element pattern) |
| PSL (2-D) | −12.70 dB |

The same calculation from the CLI: `padesign run --nx 16 --ny 8 --element patch --az 30 --el 10`.

## 5. Inputs

All inputs are in the sidebar. Hover over the ? icon next to a label for a short explanation. Out-of-range values are listed as input errors and nothing is computed. Beam steering is covered in Section 6.

| Group | Input | Range | Default | Description |
| --- | --- | --- | --- | --- |
| Frequency and array | Center frequency f0 | 0.1–1000 GHz | 27 | Reference frequency for the phases and the patch dimensions |
| Frequency and array | Use a band (fmin–fmax) | must contain f0 | off (26.5–29.5 when on) | Auto spacing and grating-lobe checks use the band upper edge fmax |
| Frequency and array | Nx, Ny | 1–256 each, 2–16384 in total | 8, 8 | Nx = elements along x (horizontal, Azimuth); Ny = along y (vertical, Elevation) |
| Frequency and array | Max scan angle θmax | 0–89° | 60° | Sets the automatic spacing and the scan warnings |
| Frequency and array | Auto spacing / dx, dy | greater than 0 (mm) | auto | Auto = largest spacing with no grating lobe, d = λ/(1 + sin θmax); untick to enter dx and dy |
| Amplitude taper | x-axis taper, y-axis taper | Uniform · Chebyshev · Taylor | Uniform | Set per axis |
| Amplitude taper | SLL | 13–80 dB | 25 | Design sidelobe level, entered as a positive number |
| Amplitude taper | n̄ | 2–20 | 4 | Taylor: number of near-in sidelobes held at the design level |
| Element model | Element pattern | cos^q · patch · isotropic · pattern file | cos^q | Single-element pattern multiplied by the array factor |
| Element model | Exponent q | 0–20 | 1.2 | Power pattern cos^q(θ) |
| Element model | Substrate εr, Thickness h | 1–30, 0.001–100 mm | 3.0, 0.25 mm | Patch dimensions come from the transmission-line model at f0 |
| Element model | E-plane direction | x · y | x | Patch resonant direction; with x, an Azimuth scan is an E-plane scan |
| Element model | Pattern file, Value column | CST ASCII, HFSS CSV / 0 = auto | – | Measured or simulated pattern with θ, φ and dB columns; an embedded-element pattern adds coupling to first order |
| Lattice and efficiency | Lattice | Rectangular · Triangular | Rectangular | Triangular shifts odd rows by dx/2 with row pitch dy = dx·√3/2 |
| Lattice and efficiency | Radiation efficiency | 1–100 % | 100 | Applied to realized gain only |
| Lattice and efficiency | Feed loss | 0–60 dB | 0 | Applied to realized gain only |
| Manufacturing errors | Phase error σφ, Amplitude error σA | 0–180°, 0–20 dB (RMS) | 0, 0 | Used by the Monte Carlo in the Manufacturing errors tab |
| Manufacturing errors | Trials, Random seed | 10–20000, 0 or more | 300, 1 | The same seed reproduces the same result |
| Config file | Load a YAML config | – | – | Upload an exported config.yaml and press "Apply loaded config" to restore every input |

## 6. Beam-steering coordinates

Azimuth steers along the x axis (Nx, horizontal) and Elevation along the y axis (Ny, vertical). The array lies in the xy plane with broadside along +z.

**Input modes**

- **Az / El (GUI default):** Azimuth Az0 and Elevation El0 sliders (±89°, 0.5° steps). Enter negative values to steer the other way.
- **θ / φ:** θ0 is the angle from broadside (+z, 0–89°); φ0 is the azimuth of the scan plane, measured from +x toward +y (−180–180°).
- Switching modes carries the current beam direction over, rounded to the slider step (0.5° or 1°).
- Under the sliders the sidebar shows the same direction in the other mode.
- Each of Az and El must be within ±89°, and the combined angle from broadside θ0 must also be within 89°.

**Az/El definitions A and B**

Instruments and tools define Az/El differently, so two definitions are supported. u, v and w are the x, y and z components of the beam direction (direction cosines).

    A (default, MATLAB azel):   u = cosEl·sinAz,   v = sinEl,   w = cosEl·cosAz
    B:   u = sinAz,   v = cosAz·sinEl,   w = cosAz·cosEl
    u = sinθ0·cosφ0,   v = sinθ0·sinφ0   ⇒   cosθ0 = cosEl·cosAz

| Az, El | θ0 (A and B) | φ0 (definition A) | φ0 (definition B) |
| --- | --- | --- | --- |
| 30°, 0° | 30.00° | 0.00° | 0.00° |
| −30°, 0° | 30.00° | 180.00° | 180.00° |
| 0°, 20° | 20.00° | 90.00° | 90.00° |
| 0°, −20° | 20.00° | −90.00° | −90.00° |
| 30°, 20° | 35.53° | 36.05° | 30.64° |
| 30°, −20° | 35.53° | −36.05° | −30.64° |
| 45°, 10° | 45.86° | 14.00° | 9.85° |

- The definitions agree when only Az or only El is nonzero and diverge as both grow. When comparing with measurements or HFSS/CST results, use the same definition as that tool.
- θ0 is not the root-sum-square of Az and El: Az 30°, El 20° gives θ0 = 35.53°, not √(30² + 20²) = 36.06°.
- In the Pattern tab, the **Azimuth cut** holds El at El0 and sweeps Az over −90–90°; the **Elevation cut** holds Az at Az0 and sweeps El.
- For an array facing the sky (for example a satellite terminal), elevation above the horizon is 90° − θ0, so use θ/φ input there.

## 7. Reading the results

The eight metric cards at the top hold the key results; the full list is in the table in the Pattern tab and in result.json. The line under the cards gives the commanded steering, the actual beam peak and the pointing error in Az/El.

| Metric | Meaning | How to read it |
| --- | --- | --- |
| Directivity (steering direction) | Directivity toward the commanded direction [dBi] | Lossless. Slightly below the beam-peak value when the element pattern pulls the beam toward broadside |
| Directivity (beam peak) | Directivity at the actual beam peak [dBi] | A large gap from the value above means significant squint |
| Realized gain | D + 10·log10(radiation efficiency) − feed loss [dBi] | Includes only the efficiency and loss you enter |
| Scan loss | D (steering) − D (broadside) [dB] | Negative; grows with scan angle |
| HPBW (Azimuth and Elevation cuts) | −3.01 dB (half-power) beamwidth in each cut [°] | Measured on the Az scale in the Azimuth cut and on the El scale in the Elevation cut |
| HPBW (scan and orthogonal planes) | Beamwidth in the φ0 plane and in the great circle orthogonal to it [°] | Shown on the cards in θ/φ mode |
| FNBW | Width between the first nulls on either side of the main beam [°] | Size of the main-lobe region |
| PSL (per cut) | Highest sidelobe in that cut relative to the main beam [dB] | More negative is better |
| PSL (2-D) | Highest lobe outside the main beam over all of visible (u, v) space [dB] | At least as high as any cut PSL; the strictest measure |
| Pointing error (Az, El) | Beam peak − commanded direction [°] | Caused by the element pattern or by frequency squint |
| Taper efficiency | Directivity reduction from the amplitude taper [dB] | 0 dB for uniform |
| Element directivity | Directivity of a single element [dBi] | Sanity check for the element model |
| Grating-lobe-free scan limit | Largest scan angle before a grating lobe enters visible space [°] | Given for all azimuths, the φ0 plane and the band upper edge |
| Grating lobes in visible space, peak level | Grating lobes visible at the current steering [count, dB] | Should be 0 |
| Aperture, spacing dx and dy | Array size and element spacing [mm, λ] | Marked "(auto)" in the CLI when computed automatically |

- With definition A and El0 ≠ 0, the Azimuth cut follows a cone, so a beamwidth read on the Az scale is about 1/cos(El0) times the true angular width. This matches how an instrument's Az scan reports it.
- A value shown as "–" is undefined for the current conditions (for example the peak grating-lobe level when there is none).

## 8. Tabs

Results are organized in eight tabs. Every tab refreshes when a sidebar input changes; tabs with a button (Scan & sweep, Inverse design, Manufacturing errors, Validation) compute when you press it.

| Tab | What it shows | How to use it |
| --- | --- | --- |
| Pattern | Azimuth and Elevation cuts (scan and orthogonal planes in θ/φ mode), the (u, v) 2-D pattern, a 3-D pattern, the full metric table and visible grating lobes | Dotted lines mark the commanded direction. The circle on the 2-D map is visible space (u² + v² ≤ 1) and + is the beam peak. "Display floor" sets the range from −30 to −80 dB |
| Array & excitation | Amplitude [dB] and phase [°] of every element, as maps and a table | Phases are referenced to f0 (0–360°). "Download per-element excitation CSV" gives a file you can use for CST or HFSS port excitations |
| Scan & sweep | Grating-lobe-free scan limit versus frequency (f0 ± 20 %) and parameter sweeps | In Az/El mode the plot adds curves for the Az direction (El = 0) and the El direction (Az = 0). Choose a parameter (Az0, El0, θ0, frequency, Nx, Ny), start, stop and step, then press "Run sweep" (up to 200 points) |
| Inverse design | Smallest array and taper that meet the targets | Tick any of Gain target (realized gain or directivity), x-axis and y-axis HPBW targets and Sidelobe target, then press "Run inverse design". "Apply this design to the inputs" copies Nx, Ny and the tapers to the sidebar and resets steering to 0° |
| Manufacturing errors | Distributions of PSL, gain and pointing error under random channel errors | Set σφ or σA above 0 under "Manufacturing errors" in the sidebar, then press "Run Monte Carlo". Shows the 95th-percentile PSL, the mean gain change (theory in the tooltip), the 95th-percentile pointing error and cumulative distributions |
| Patch calculator | Rectangular patch W, L, εeff, ΔL, slot conductances, edge input resistance, inset depth and bandwidth estimate | Enter resonant frequency, εr, thickness and matching impedance (50 Ω by default). Works independently of the array |
| Validation | Results of the 32 validation checks | Press "Run validation"; it finishes in about 2 s (Section 13) |
| Export | Result files and the CLI command that reproduces the result | Download Result JSON, Pattern cuts CSV, Excitation CSV and Config YAML one by one, or press "Build ZIP with all files and figures" |

- A frequency sweep keeps the phases set at f0 and changes only the frequency, so beam squint and directivity changes at the band edges appear as they would in hardware.
- Inverse-design targets are evaluated at broadside; frequency, band, max scan angle, element, lattice, efficiency and spacing come from the sidebar.
- The Monte Carlo keeps the main-lobe region of the error-free pattern, and the same seed always gives the same result.

## 9. CLI commands and options

The CLI has the form `padesign <command> [options]` and gives the same numbers as the GUI. `padesign <command> -h` lists every option.

| Command | What it does | Example |
| --- | --- | --- |
| run | One analysis: prints metrics and saves files | `padesign run --nx 16 --ny 8 --az 30 --el 10 -o out` |
| sweep | Varies one parameter and computes metrics | `padesign sweep el0 -30:30:5 --az 15` |
| synth | Recommends element counts and tapers from targets | `padesign synth --gain 25 --sll 25 --f0 28` |
| patch | Rectangular patch dimensions | `padesign patch --f0 27 --er 3 --h 0.25` |
| validate | Runs the 32 validation checks | `padesign validate` |
| init | Writes an example config file with comments | `padesign init config.yaml` |
| gui | Starts the web GUI with secure settings | `padesign gui --port 8600` |

**Design options (run, sweep, synth)**

| Option | Meaning |
| --- | --- |
| `-c FILE` | YAML config file; command-line options override its values |
| `--f0`, `--band FMIN FMAX` | Center frequency and band [GHz] |
| `--nx`, `--ny`, `--dx`, `--dy` | Element counts and spacing [mm] (spacing is automatic if omitted) |
| `--lattice`, `--scan-max` | rect or tri; target max scan angle [°] |
| `--az`, `--el`, `--azel-conv` | Steering Azimuth and Elevation [°]; Az/El definition A or B |
| `--theta0`, `--phi0` | Steering θ0 and φ0 [°]; cannot be combined with `--az`/`--el` |
| `--taper-x`, `--sll-x`, `--nbar-x` (and y) | Taper type, design SLL [dB, positive], Taylor n̄ |
| `--element`, `--q` | isotropic, cos, patch or file; cos^q exponent |
| `--er`, `--h`, `--eplane` | Patch substrate εr, thickness [mm], E-plane direction |
| `--element-file`, `--element-column` | Element pattern file and its value column (1-based) |
| `--eff`, `--feed-loss` | Radiation efficiency [%], feed loss [dB] |
| `--sigma-phase`, `--sigma-amp`, `--trials`, `--seed` | Monte Carlo errors [° RMS, dB RMS], trials and seed |

**Command-specific options**

| Command | Option | Meaning |
| --- | --- | --- |
| run | `--scan`, `--scan-axis az0\|el0\|theta0` | Also compute performance versus scan angle. The axis defaults to az0 for Az/El input and theta0 for θ/φ input |
| run | `--freq` | Analysis frequency [GHz] (phases stay referenced to f0) |
| run, sweep | `-o FOLDER`, `--no-png`, `--no-files` | Output folder (default padesign_out), skip figures, skip files |
| sweep | `PARAMETER VALUES` | Parameter az0, el0, theta0, freq, nx or ny. Values as `start:stop:step` or `24,26,28`; negative ranges such as `-30:30:5` work as typed |
| synth | `--gain`, `--directivity` | Target gain [dBi] (realized gain by default; `--directivity` uses directivity) |
| synth | `--hpbw-x`, `--hpbw-y`, `--sll` | Per-axis HPBW limits [°]; sidelobe target [dB, positive] |
| patch | `--f0`, `--er`, `--h`, `--z0`, `--json` | Resonant frequency, εr, thickness, matching impedance [Ω], also print JSON |
| init | `PATH`, `--force` | File to write (default config.yaml); overwrite an existing file |
| gui | `--port`, `--headless` | Port (default 8501); do not open a browser |

The bottom of the GUI's Export tab shows the CLI command that reproduces the current screen, ready to copy into a batch job.

## 10. Config file (YAML) and exported files

One config file holds every input, so loading it in the GUI or running `padesign run -c` gives the same result. `padesign init config.yaml` writes a commented example.

```
f0_ghz: 27.0
nx: 16
ny: 8
dx_mm: null          # null = automatic spacing
scan_max_deg: 60.0
steer_mode: az_el    # az_el | theta_phi
az0_deg: 30.0
el0_deg: 10.0
azel_conv: A         # A | B
taper_x: taylor
sll_x_db: 25.0
element: patch
patch_er: 3.0
patch_h_mm: 0.25
```

- Keys you leave out take their default values. An unknown key is reported as an error.
- If `steer_mode` is omitted, az0_deg/el0_deg select Az/El mode and theta0_deg/phi0_deg select θ/φ mode. Giving both pairs without steer_mode is an error.
- An exported config.yaml lists both sets of angles; only the pair named by steer_mode is used as input, and the other pair is the computed equivalent.

**Exported files**

| File | Contents |
| --- | --- |
| result.json | All inputs, spacing, every metric, grating lobes, warnings, patch dimensions, Monte Carlo summary |
| pattern_cuts.csv | angle_deg, scan_plane_db, orthogonal_db, az_cut_db, el_cut_db (dB relative to each cut's maximum) |
| excitation.csv | ix, iy, x_mm, y_mm, amplitude_lin, amplitude_db, phase_deg (per-element excitation) |
| config.yaml | Config that reproduces the result |
| scan.csv, sweep.csv | Scan performance and sweep results (when those features are used) |
| pattern_cuts.png, uv_map.png, excitation.png | Pattern cuts, 2-D pattern, per-element amplitude and phase |
| scan.png, sweep.png, montecarlo.png | Scan, sweep and Monte Carlo figures (when those features are used) |
| synth_config.yaml | Design recommended by `padesign synth` |

- In pattern_cuts.csv, angle_deg means θ in the φ0 plane for scan_plane, the angle from the beam for orthogonal, Az for az_cut and El for el_cut. A value of −200 marks a null.

## 11. Warnings

A yellow warning means the result was computed but the design has a problem or the model is near its limits. A red "Please check the inputs" message means an input is out of range and nothing was computed.

| Warning | Cause | What to do |
| --- | --- | --- |
| N grating lobe(s) in visible space | The spacing is too large for the current steering | Turn on Auto spacing, or reduce the spacing or the steering angle. A triangular lattice also helps |
| Spacing too large at the band upper edge | Spacing was set from f0, or the fixed spacing is too large | Tick "Use a band" with Auto spacing so the spacing is based on fmax |
| Steering direction beyond the max scan angle | The combined angle θ0 of Az and El exceeds θmax | Raise θmax (the automatic spacing shrinks) or reduce the steering |
| Endfire sidelobe above −10 dB | The tail of a grating lobe just outside visible space | Reduce the element spacing or the scan angle |
| A lobe larger than the main beam in the scan plane | Grating lobe or element-pattern effect | Check the spacing and steering angle first |
| Chebyshev edge amplitude exceeds the inner ones | A known property of Chebyshev tapers with many elements | Use a Taylor taper |
| Spacing below 0.3λ | Strong mutual coupling makes the array-factor model less accurate | Confirm with EM simulation |
| Patch larger than the element spacing | The patch does not fit | Use a higher-εr substrate or a larger spacing |
| Outside the transmission-line model range | h/λ0 outside 0.003–0.05 or εr outside 2.2–12 | Confirm the patch dimensions with EM simulation |
| Linear array computed with a rectangular lattice | Nx or Ny is 1, so a triangular lattice has no meaning | Information only |
| Analysis frequency X GHz (beam squint included) | The analysis frequency differs from f0 | Information only |
| Check security settings (top of the GUI) | `streamlit run` was started outside the project folder | Close the GUI and start it with `padesign gui` |

## 12. Troubleshooting

| Symptom | Fix |
| --- | --- |
| `'pip' is not recognized as an internal or external command` | Use `py -m pip install -e .`. If `py` is missing too, install Python and tick "Add python.exe to PATH" |
| `'padesign' is not recognized` | The virtual environment is not active. Run `.venv\Scripts\activate` first, or use `py -m padesigner gui` |
| `Fatal error in launcher: Unable to create process` after moving the folder | The virtual environment still points to the old location. Delete `.venv` and create it again (Section 2) |
| Connection errors or time-outs during installation | A firewall or proxy is blocking PyPI. Ask your network administrator for a package mirror or proxy address |
| The browser does not open | Open the address shown in the command prompt (default http://localhost:8501). If the port is busy, use `padesign gui --port 8600` |
| After an update, `padesign --version` still shows the old version | Run `python -m pip install -e .` again in the new folder and check `padesign --version` |
| Red "Please check the inputs" | Check the listed items against Section 5. For example, Az 89°, El 89° is 89.98° from broadside and is not computed |
| CLI: "θ0/φ0 and Az0/El0 cannot be given together" | Use either `--az/--el` or `--theta0/--phi0` |
| The beam peak is slightly off the commanded direction | Expected: the element pattern is stronger toward broadside and pulls the beam that way. With an isotropic element the error is 0 |
| Results differ from HFSS or CST | Mutual coupling is not modeled, and the Az/El definitions may differ. Load the embedded-element pattern as a pattern file and match definition A or B |
| Hard to set an exact angle with a slider | Click the slider and use the arrow keys (0.5° steps). For values off the 0.5° grid, use the CLI or a config file |
| A pattern file gives odd results | If the file has several value columns, set "Value column" explicitly (1-based) |

## 13. Validation and model limitations

All 32 validation checks against closed-form theory and independent computations pass (about 2 s). Run them any time with `padesign validate` or from the GUI's Validation tab.

| Area | Checks | Reference | Tolerance |
| --- | --- | --- | --- |
| Directivity (linear, planar, triangular lattice, patch) | 7 | Exact pairwise sums, fine numeric integration | 1e-6 dBi (exact), 0.003–0.005 dBi (vs numeric) |
| Nulls, beamwidth, taper PSL | 4 | asin(1/(Nd/λ)), half-power width, Chebyshev and Taylor design SLL | 0.002°; PSL 0.01 dB (Chebyshev), 0.5 dB (Taylor) |
| Grating-lobe limits and steering accuracy | 4 | asin(λ/d − 1), triangular-lattice formula, commanded direction | scan limit 1e-9°, grating-lobe level 0.05 dB, steering 0.002° |
| Patch dimensions and slot conductance | 6 | Balanis Example 14.1, G1 approximations | 0.2–3 % relative |
| Element models, pattern files, fast evaluation | 3 | cos^q directivity 2(q+1), CST-format file, direct sum | 0.005–0.02 dBi, 1e-10 relative |
| Az/El steering | 7 | Closed forms such as cosθ0 = cosEl·cosAz, round trip, beam-peak position | 1e-9°, beam position 0.001° |
| Manufacturing errors | 1 | Mean gain change ρ + (1 − ρ)/N | 0.03 dB |

**Model limitations**

- The model is array factor × element pattern, so **mutual coupling, active reflection (scan blindness), surface waves and finite-ground-plane effects are not included**. Loading an embedded-element pattern from CST or HFSS as a pattern file captures coupling to first order.
- Patch dimensions and input resistance come from the transmission-line approximation; confirm final dimensions with EM simulation.
- Directivity is lossless; realized gain includes only the radiation efficiency and feed loss you enter.
- Phases are continuous. Phase-shifter quantization is not modeled; approximate it with the phase error in the Manufacturing errors tab (6-bit: σφ ≈ 5.625°/√12 ≈ 1.6°).
- Inverse-design targets are evaluated at broadside.

**Run time** (2-core PC, one full analysis)

| Array | cos^q element | Patch element |
| --- | --- | --- |
| 8 × 8 | 0.02 s | 0.05 s |
| 32 × 32 | 0.09 s | 0.38 s |
| 64 × 64 | 0.33 s | 1.58 s |
| 128 × 128 | 1.24 s | 7.98 s |

## 14. Uninstalling

With a virtual environment, emptying the pip cache and deleting the project folder and two cache folders leaves nothing behind. None of these caches contain design data or results.

```
cd phased-array-designer
.venv\Scripts\activate
python -m pip cache purge
deactivate
cd ..
rmdir /s /q phased-array-designer
rmdir /s /q %USERPROFILE%\.streamlit
rmdir /s /q %USERPROFILE%\.matplotlib
```

| Left outside the folder | Location | Contents |
| --- | --- | --- |
| pip download cache | %LOCALAPPDATA%\pip\cache | Package files downloaded during installation (hundreds of MB) |
| Streamlit machine ID | %USERPROFILE%\.streamlit | One random ID file (never sent, because usage statistics are off) |
| matplotlib font cache | %USERPROFILE%\.matplotlib | Font list |

- If you use Streamlit or matplotlib for other work, you can skip the last two lines; the caches are rebuilt on the next run.
- If you installed without a virtual environment, run `py -m pip uninstall padesigner` before deleting the folder. Dependencies (numpy, streamlit and so on) must be removed separately.
- If you installed Python only for this program, remove it from Windows Settings → Apps.
