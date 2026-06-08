# HfV2 Single Crystal Diffraction Analysis

Analysis of Hafnium Vanadium (HfV2) single crystal X-ray diffraction data from the QM2 beamline at Cornell's CHESS facility.

## Data

- **Sample**: HfV2 single crystal
- **Beamline**: QM2 at CHESS (Cornell High Energy Synchrotron Source)
- **Format**: CBF (Crystallographic Binary File)
- **File**: `HfV2_PIL10_006_00001.cbf`

## Installation

This project uses [uv](https://github.com/astral-sh/uv) for package management.

```bash
# Install uv if you don't have it
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment and install dependencies
uv sync

# Or with dev dependencies (pytest, ipython)
uv sync --group dev
```

### Optional: Full DIALS Installation

For advanced crystallographic analysis (indexing, refinement, integration), install DIALS:

```bash
# Download and install DIALS (creates its own environment)
curl https://dials.github.io/installation.sh | bash

# Activate DIALS environment
source dials-installer/dials-*/dials_env.sh
```

## Usage

### Command Line

```bash
# Run the full analysis
uv run python -m hfv2_analysis.analyze HfV2_PIL10_006_00001.cbf

# Specify output directory
uv run python -m hfv2_analysis.analyze HfV2_PIL10_006_00001.cbf -o results/

# Adjust spot finding threshold (default: 5.0 sigma)
uv run python -m hfv2_analysis.analyze HfV2_PIL10_006_00001.cbf -t 3.0

# Improve separation of nearby peaks and suppress diffuse artifacts
uv run python -m hfv2_analysis.analyze HfV2_PIL10_006_00001.cbf \
    --min-distance 6 --min-prominence 2.5

# Search only inside a region of interest with explicit x/y bounds
uv run python -m hfv2_analysis.analyze HfV2_PIL10_006_00001.cbf \
    --xmin 100 --xmax 1200 --ymin 150 --ymax 900

# Integrate peak intensity inside ROI using auto-detected boundary
uv run python -m hfv2_analysis.analyze HfV2_PIL10_006_00001.cbf \
    --xmin 350 --xmax 450 --ymin 1800 --ymax 1900 --integrate-roi

# Tune integration boundary sensitivity/morphology
# Lower threshold sigma -> larger boundary, larger bg-size -> smoother background,
# larger closing-size -> stronger gap filling.
uv run python -m hfv2_analysis.analyze HfV2_PIL10_006_00001.cbf \
    --xmin 350 --xmax 450 --ymin 1800 --ymax 1900 \
    --integrate-roi \
    --integration-threshold-sigma 1.5 \
    --integration-bg-size 21 \
    --integration-closing-size 5 \
    --integration-smooth-sigma 1.2 \
    --integration-grow-pixels 6

# Bias integration contour toward an ellipse (smoother, less jagged boundary)
uv run python -m hfv2_analysis.analyze HfV2_PIL10_006_00001.cbf \
    --xmin 350 --xmax 450 --ymin 1800 --ymax 1900 \
    --integrate-roi \
    --integration-threshold-sigma 1.6 \
    --integration-grow-pixels 8 \
    --integration-ellipse-bias 0.55 \
    --integration-ellipse-scale 1.15

# Automatically tune ROI integration parameters (quick search)
uv run python -m hfv2_analysis.analyze HfV2_PIL10_006_00001.cbf \
    --xmin 350 --xmax 450 --ymin 1800 --ymax 1900 \
    --auto-integrate --auto-integrate-max-evals 220

# Auto-integrate with live progress and parallel workers
uv run python -m hfv2_analysis.analyze HfV2_PIL10_006_00001.cbf \
    --xmin 350 --xmax 450 --ymin 1800 --ymax 1900 \
    --auto-integrate \
    --auto-integrate-max-evals 300 \
    --auto-integrate-jobs 8 \
    --auto-integrate-progress-every 5

# Run without displaying plots (just save them)
uv run python -m hfv2_analysis.analyze HfV2_PIL10_006_00001.cbf --no-show
```

### Python API

```python
from hfv2_analysis.loader import load_cbf_file, print_image_info
from hfv2_analysis.viewer import view_diffraction_image, view_with_spots
from hfv2_analysis.spot_finder import find_spots, print_spot_statistics

# Load data
image = load_cbf_file("HfV2_PIL10_006_00001.cbf")
print_image_info(image)

# View the diffraction image
fig, ax = view_diffraction_image(image, log_scale=True)

# Find spots (peaks) - threshold_sigma controls sensitivity
spots = find_spots(
    image,
    threshold_sigma=5.0,
    min_distance=4,
    min_prominence_sigma=2.0,
    roi=(150, 900, 100, 1200),  # optional
)
print_spot_statistics(spots)

# View image with spots overlaid
fig, ax = view_with_spots(image, spots.positions)
```

### Interactive Exploration

```python
# Start an interactive session
uv run ipython

# Then in IPython:
from hfv2_analysis.analyze import run_analysis

# Run full analysis
results = run_analysis("HfV2_PIL10_006_00001.cbf", show_plots=True)

# Access results
image = results["image"]
spots = results["spots"]
figures = results["figures"]

# Explore spot data
print(f"Found {len(spots)} spots")
print(f"Intensities: {spots.intensities[:10]}")
print(f"Positions: {spots.positions[:10]}")
```

## Project Structure

```
qm2_data_analysis/
├── pyproject.toml              # Project configuration
├── README.md                   # This file
├── HfV2_PIL10_006_00001.cbf   # Raw diffraction data
└── src/
    └── hfv2_analysis/
        ├── __init__.py
        ├── analyze.py          # Main analysis script
        ├── loader.py           # Data loading utilities
        ├── viewer.py           # Visualization functions
        └── spot_finder.py      # Peak finding algorithms
```

## Output Files

After running the analysis, you will have:

- `*_spots.npy` - Numpy file with spot positions and properties
- `*_image.png` - Diffraction image visualization
- `*_histogram.png` - Pixel intensity histogram
- `*_radial.png` - Radial intensity profile
- `*_spots.png` - Diffraction image with spots marked

## Spot Finding Algorithm

The spot finder uses a robust approach:
1. **Local background estimation** using median filtering
2. **Noise estimation** using median absolute deviation (MAD)
3. **Thresholding** at N sigma above background
4. **Connected component labeling** to group pixels into spots
5. **Filtering** by spot size
6. **Centroid calculation** using intensity-weighted averaging

Parameters:
- `threshold_sigma`: Detection threshold (default: 5.0)
- `min_spot_size`: Minimum pixels per spot (default: 3)
- `max_spot_size`: Maximum pixels per spot (default: 500)
- `min_distance`: Minimum distance between neighboring local maxima
- `min_prominence_sigma`: Minimum local peak prominence in sigma
- `roi`: Optional search window as `(row_min, row_max, col_min, col_max)`

## Dependencies

- **fabio** - For reading CBF files
- **scipy** - For image processing and peak finding
- **matplotlib** - Visualization
- **numpy** - Numerical computing

## References

- [DIALS Documentation](https://dials.github.io/)
- [fabio - Fast access to CBF/image files](https://github.com/silx-kit/fabio)
- [CBF Format](https://onlinelibrary.wiley.com/iucr/itc/Ga/ch2o3v0001/sec2o3o2.pdf)
- [CHESS QM2 Beamline](https://www.chess.cornell.edu/users/qm2-beamline)
