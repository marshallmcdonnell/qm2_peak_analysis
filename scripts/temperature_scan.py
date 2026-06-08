#!/usr/bin/env python
"""
Batch peak integration over a directory of CBF files organized by temperature.

Each filename is expected to start with the temperature value (in Kelvin) followed
by an underscore, e.g.:
    37_HfV2_006_HfV2_PIL10_00000.cbf
    300_HfV2_042_HfV2_PIL10_00000.cbf

The script runs ROI peak integration for every CBF file, collects
(temperature, integrated_signal) pairs, saves them to a CSV, and plots the
temperature vs. integrated signal curve.

Usage
-----
Minimal (ROI bounds only, all integration parameters use defaults):

    uv run python scripts/temperature_scan.py datasets/ \\
        --xmin 350 --xmax 450 --ymin 1800 --ymax 1900

Full (explicit integration parameters):

    uv run python scripts/temperature_scan.py datasets/ \\
        --xmin 350 --xmax 450 --ymin 1800 --ymax 1900 \\
        --integration-threshold-sigma 2.200 \\
        --integration-bg-size 11 \\
        --integration-closing-size 5 \\
        --integration-smooth-sigma 0.600 \\
        --integration-grow-pixels 20 \\
        --integration-ellipse-bias 1.0 \\
        --integration-ellipse-scale 1.200
"""

import argparse
import csv
import math
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from hfv2_analysis.analyze import run_analysis


def _parse_temperature(filename: str) -> float | None:
    """Extract the leading numeric temperature value from a filename.

    Accepts filenames like ``37_HfV2_...cbf`` or ``100_HfV2_...cbf``.
    Returns ``None`` if no leading number is found.
    """
    match = re.match(r"^(\d+(?:\.\d+)?)", filename)
    if match:
        return float(match.group(1))
    return None


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Batch temperature-scan peak integration for HfV2 CBF datasets."
    )
    p.add_argument(
        "directory",
        type=Path,
        help="Directory containing CBF files named <temperature>_*.cbf",
    )

    # ROI bounds (required for integration)
    p.add_argument("--xmin", type=int, required=True, help="ROI column minimum (fast axis)")
    p.add_argument("--xmax", type=int, required=True, help="ROI column maximum (fast axis)")
    p.add_argument("--ymin", type=int, required=True, help="ROI row minimum (slow axis)")
    p.add_argument("--ymax", type=int, required=True, help="ROI row maximum (slow axis)")

    # Integration parameters (matching hfv2_analysis.analyze CLI defaults)
    p.add_argument("--integration-threshold-sigma", type=float, default=2.5,
                   metavar="SIGMA",
                   help="Sigma threshold for peak boundary detection (default: 2.5)")
    p.add_argument("--integration-bg-size", type=int, default=25,
                   metavar="N",
                   help="Local background window size in pixels (default: 25)")
    p.add_argument("--integration-closing-size", type=int, default=3,
                   metavar="N",
                   help="Binary closing kernel size for mask cleanup (default: 3)")
    p.add_argument("--integration-smooth-sigma", type=float, default=1.0,
                   metavar="SIGMA",
                   help="Gaussian smoothing sigma before boundary extraction (default: 1.0)")
    p.add_argument("--integration-grow-pixels", type=int, default=0,
                   metavar="N",
                   help="Outward dilation iterations for integration boundary (default: 0)")
    p.add_argument("--integration-ellipse-bias", type=float, default=0.0,
                   metavar="BIAS",
                   help="Blend factor from raw mask to fitted ellipse [0, 1] (default: 0.0)")
    p.add_argument("--integration-ellipse-scale", type=float, default=1.0,
                   metavar="SCALE",
                   help="Relative area scale applied to fitted ellipse (default: 1.0)")

    # Output
    p.add_argument("--output-dir", type=Path, default=None,
                   help="Directory for per-file analysis outputs. "
                        "Defaults to <directory>/results/")
    p.add_argument("--csv", type=Path, default=None,
                   help="Path for the output CSV file. "
                        "Defaults to <output-dir>/temperature_scan.csv")
    p.add_argument("--plot", type=Path, default=None,
                   help="Path for the output plot image. "
                        "Defaults to <output-dir>/temperature_scan.png")
    p.add_argument("--no-save-plots", action="store_true",
                   help="Do not save per-file diagnostic plots")
    p.add_argument("--roi-grid", type=Path, default=None,
                   help="Path for the ROI grid image. "
                        "Defaults to <output-dir>/temperature_scan_roi_grid.png")

    return p


def main() -> None:
    args = _build_parser().parse_args()

    directory: Path = args.directory.resolve()
    if not directory.is_dir():
        print(f"ERROR: '{directory}' is not a directory.", file=sys.stderr)
        sys.exit(1)

    cbf_files = sorted(directory.glob("*.cbf"))
    if not cbf_files:
        print(f"ERROR: No .cbf files found in '{directory}'.", file=sys.stderr)
        sys.exit(1)

    output_dir: Path = args.output_dir if args.output_dir is not None else directory / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path: Path = args.csv if args.csv is not None else output_dir / "temperature_scan.csv"
    plot_path: Path = args.plot if args.plot is not None else output_dir / "temperature_scan.png"
    roi_grid_path: Path = args.roi_grid if args.roi_grid is not None else output_dir / "temperature_scan_roi_grid.png"

    roi = (args.ymin, args.ymax, args.xmin, args.xmax)  # (row_min, row_max, col_min, col_max)
    row_min, row_max, col_min, col_max = roi

    results: list[tuple[float, float]] = []
    roi_snapshots: list[tuple[float, np.ndarray, np.ndarray]] = []  # (temp, roi_data, mask_roi)
    skipped: list[str] = []

    for cbf_file in cbf_files:
        temperature = _parse_temperature(cbf_file.name)
        if temperature is None:
            print(f"  [SKIP] Cannot parse temperature from '{cbf_file.name}'")
            skipped.append(cbf_file.name)
            continue

        print(f"\n{'=' * 60}")
        print(f"Processing: {cbf_file.name}  (T = {temperature} K)")
        print(f"{'=' * 60}")

        analysis = run_analysis(
            cbf_path=cbf_file,
            output_dir=output_dir,
            show_plots=False,
            save_plots=not args.no_save_plots,
            roi=roi,
            integrate_roi=True,
            integration_threshold_sigma=args.integration_threshold_sigma,
            integration_local_bg_size=args.integration_bg_size,
            integration_closing_size=args.integration_closing_size,
            integration_smooth_sigma=args.integration_smooth_sigma,
            integration_grow_pixels=args.integration_grow_pixels,
            integration_ellipse_bias=args.integration_ellipse_bias,
            integration_ellipse_scale=args.integration_ellipse_scale,
        )

        integ = analysis.get("integration")
        if integ is None:
            print(f"  [WARN] Integration result missing for '{cbf_file.name}', skipping.")
            skipped.append(cbf_file.name)
            continue

        integrated_signal = float(integ.integrated_signal)
        results.append((temperature, integrated_signal))
        print(f"  -> T = {temperature} K,  integrated_signal = {integrated_signal:.4f}")

        # Capture ROI snapshot for the grid figure before closing figures
        image = analysis["image"]
        roi_data = image.data[row_min:row_max, col_min:col_max].copy()
        roi_snapshots.append((temperature, roi_data, integ.mask_roi.copy(), integrated_signal))

        # Close all figures produced by run_analysis to avoid memory leaks
        plt.close("all")

    if not results:
        print("\nNo valid results collected. Exiting.", file=sys.stderr)
        sys.exit(1)

    # Sort by temperature for a well-ordered curve
    results.sort(key=lambda x: x[0])
    temperatures, signals = zip(*results)

    # -------------------------------------------------------------------------
    # Save CSV
    # -------------------------------------------------------------------------
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["temperature_K", "integrated_signal"])
        writer.writerows(results)
    print(f"\nSaved results to: {csv_path}")

    if skipped:
        print(f"Skipped files: {skipped}")

    # -------------------------------------------------------------------------
    # Plot: temperature vs. integrated signal
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(temperatures, signals, marker="o", linewidth=1.5, markersize=6, color="steelblue")
    ax.set_xlabel("Temperature (K)", fontsize=12)
    ax.set_ylabel("Integrated Signal (counts)", fontsize=12)
    ax.set_title("HfV2 Peak Intensity vs. Temperature", fontsize=13)
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    print(f"Saved plot to:    {plot_path}")

    # -------------------------------------------------------------------------
    # Plot: ROI integration grid (one panel per temperature)
    # -------------------------------------------------------------------------
    # Sort snapshots by temperature to match the signal curve ordering
    roi_snapshots.sort(key=lambda x: x[0])

    n = len(roi_snapshots)
    ncols = min(4, n)
    nrows = math.ceil(n / ncols)

    # Compute a shared log-norm across all ROI panels for visual consistency
    all_roi_data = np.concatenate([d.ravel() for _, d, _, _ in roi_snapshots])
    vmin = max(1, float(np.percentile(all_roi_data[all_roi_data > 0], 1)))
    vmax = float(np.percentile(all_roi_data, 99.9))
    shared_norm = LogNorm(vmin=vmin, vmax=vmax)

    fig_grid, axes_grid = plt.subplots(
        nrows, ncols,
        figsize=(4.5 * ncols, 4.0 * nrows),
        squeeze=False,
        constrained_layout=True,
    )
    fig_grid.suptitle("ROI Integration by Temperature", fontsize=14, y=1.01)

    for idx, (temp, roi_data, mask_roi, sig) in enumerate(roi_snapshots):
        ax = axes_grid[idx // ncols][idx % ncols]
        im = ax.imshow(
            roi_data,
            cmap="viridis",
            norm=shared_norm,
            origin="lower",
            extent=(col_min, col_max, row_min, row_max),
            aspect="auto",
        )
        ax.contour(
            mask_roi.astype(float),
            levels=[0.5],
            colors=["red"],
            linewidths=1.5,
            origin="lower",
            extent=(col_min, col_max, row_min, row_max),
        )
        ax.set_title(f"{int(temp)} K  |  {sig:.0f} cts", fontsize=9)
        ax.set_xlabel("col (px)", fontsize=7)
        ax.set_ylabel("row (px)", fontsize=7)
        ax.tick_params(labelsize=7)
        fig_grid.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Hide any unused axes
    for idx in range(n, nrows * ncols):
        axes_grid[idx // ncols][idx % ncols].set_visible(False)

    fig_grid.savefig(roi_grid_path, dpi=150, bbox_inches="tight")
    print(f"Saved ROI grid to: {roi_grid_path}")

    plt.show()


if __name__ == "__main__":
    main()
