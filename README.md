# HfV2 Single Crystal Diffraction Analysis

Analysis of HfV2 single crystal X-ray diffraction data from the QM2 beamline at Cornell's CHESS facility.

## Installation

Requires [uv](https://github.com/astral-sh/uv).

```bash
uv sync
```

---

## Workflow

### 1. Find spots on an image

Locate Bragg peaks across the full detector image:

```bash
uv run python -m hfv2_analysis.analyze HfV2_PIL10_006_00001.cbf
```

Adjust sensitivity or restrict to a region:

```bash
# Lower threshold to find weaker spots
uv run python -m hfv2_analysis.analyze HfV2_PIL10_006_00001.cbf -t 3.0

# Restrict search to a region of interest (xmin/xmax = columns, ymin/ymax = rows)
uv run python -m hfv2_analysis.analyze HfV2_PIL10_006_00001.cbf \
    --xmin 350 --xmax 450 --ymin 1800 --ymax 1900
```

### 2. Integrate a peak in a region of interest

Once you have identified an ROI containing a peak of interest, integrate its intensity.

**Auto-tune** — let the algorithm search for the best integration parameters and print the
suggested manual command:

```bash
uv run python -m hfv2_analysis.analyze HfV2_PIL10_006_00001.cbf \
    --xmin 350 --xmax 450 --ymin 1800 --ymax 1900 \
    --auto-integrate --auto-integrate-max-evals 220
```

Use `--auto-integrate-jobs N` to parallelise the search across N CPU cores.

**Manual** — use explicit integration parameters (e.g. taken from an auto-tune run):

```bash
uv run python -m hfv2_analysis.analyze HfV2_PIL10_006_00001.cbf \
    --xmin 350 --xmax 450 --ymin 1800 --ymax 1900 \
    --integrate-roi \
    --integration-threshold-sigma 2.200 \
    --integration-bg-size 11 \
    --integration-closing-size 5 \
    --integration-smooth-sigma 0.600 \
    --integration-grow-pixels 20 \
    --integration-ellipse-bias 1.0 \
    --integration-ellipse-scale 1.200
```

Key parameters:
- `--integration-threshold-sigma` — detection sensitivity (lower = larger boundary)
- `--integration-bg-size` — local background window (larger = smoother)
- `--integration-ellipse-bias` / `--integration-ellipse-scale` — blend contour toward a fitted ellipse

### 3. Temperature ramp — batch integration across datasets

Run the same peak integration over every CBF file in `datasets/`, parse the temperature
from each filename, and produce a temperature vs. integrated signal plot:

```bash
# Minimal — ROI bounds only, integration parameters use defaults
uv run python scripts/temperature_scan.py datasets/ \
    --xmin 350 --xmax 450 --ymin 1800 --ymax 1900

# Full — explicit integration parameters
uv run python scripts/temperature_scan.py datasets/ \
    --xmin 350 --xmax 450 --ymin 1800 --ymax 1900 \
    --integration-threshold-sigma 2.200 \
    --integration-bg-size 11 \
    --integration-closing-size 5 \
    --integration-smooth-sigma 0.600 \
    --integration-grow-pixels 20 \
    --integration-ellipse-bias 1.0 \
    --integration-ellipse-scale 1.200
```

Output (written to `datasets/results/` by default):
- `temperature_scan.csv` — table of (temperature K, integrated signal)
- `temperature_scan.png` — temperature vs. integrated signal curve
- `temperature_scan_roi_grid.png` — grid of ROI panels with integration contours for each temperature
