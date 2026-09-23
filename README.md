# Peak Analysis

General utilities for diffraction spot finding and ROI peak integration.

## Installation

Requires [uv](https://github.com/astral-sh/uv).

```bash
uv sync
```

## Workflow

### 1. Find spots on a diffraction image

```bash
uv run python -m peak_analysis.analyze sample.cbf
```

Optional tuning:

```bash
# Lower threshold to detect weaker peaks
uv run python -m peak_analysis.analyze sample.cbf -t 3.0

# Restrict detection to a region (xmin/xmax=columns, ymin/ymax=rows)
uv run python -m peak_analysis.analyze sample.cbf \
    --xmin 350 --xmax 450 --ymin 1800 --ymax 1900
```

### 2. Integrate a peak in a region of interest

Auto-tune integration parameters first:

```bash
uv run python -m peak_analysis.analyze sample.cbf \
    --xmin 350 --xmax 450 --ymin 1800 --ymax 1900 \
    --auto-integrate --auto-integrate-max-evals 220
```

Then run manually with explicit parameters:

```bash
uv run python -m peak_analysis.analyze sample.cbf \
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

### 3. Temperature ramp batch integration

Run over all CBF files in `datasets/`, parse temperature from filename prefix,
and generate temperature vs integrated signal outputs.

```bash
# Minimal: ROI bounds only
uv run python scripts/temperature_scan.py datasets/ \
    --xmin 350 --xmax 450 --ymin 1800 --ymax 1900

# Full: explicit integration parameters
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

Default outputs in `datasets/results/`:
- `temperature_scan.csv`
- `temperature_scan.png`
- `temperature_scan_roi_grid.png`
