#!/usr/bin/env python
"""
Main analysis script for HfV2 single crystal diffraction data.

This script demonstrates the basic workflow for analyzing CBF diffraction
data:
1. Load the CBF file
2. View the diffraction image
3. Find and analyze spots (peaks)

Usage:
    python -m hfv2_analysis.analyze /path/to/data.cbf
    
Or in Python:
    from hfv2_analysis import analyze
    analyze.run_analysis("/path/to/data.cbf")
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from hfv2_analysis.loader import load_cbf_file, print_image_info
from hfv2_analysis.viewer import (
    view_diffraction_image,
    view_with_spots,
    plot_intensity_histogram,
    plot_radial_profile,
)
from hfv2_analysis.spot_finder import (
    auto_tune_roi_integration,
    find_spots,
    find_spots_simple,
    integrate_roi_peak,
    print_auto_integration_result,
    print_integration_statistics,
    print_spot_statistics,
)


def _resolve_roi_from_args(args: argparse.Namespace) -> tuple[int, int, int, int] | None:
    """Resolve ROI from explicit x/y args.

    Internal ROI format is always (row_min, row_max, col_min, col_max).
    """
    xy_values = (args.xmin, args.xmax, args.ymin, args.ymax)
    any_xy = any(v is not None for v in xy_values)
    all_xy = all(v is not None for v in xy_values)

    if any_xy and not all_xy:
        raise argparse.ArgumentTypeError(
            "When using explicit ROI bounds, provide all of: --xmin --xmax --ymin --ymax"
        )

    if all_xy:
        if args.xmax <= args.xmin or args.ymax <= args.ymin:
            raise argparse.ArgumentTypeError(
                "Explicit ROI max bounds must be greater than min bounds"
            )
        return (args.ymin, args.ymax, args.xmin, args.xmax)

    return None


def run_analysis(
    cbf_path: str | Path,
    output_dir: str | Path | None = None,
    show_plots: bool = True,
    save_plots: bool = True,
    threshold_sigma: float = 5.0,
    min_distance: int = 4,
    min_prominence_sigma: float = 2.0,
    roi: tuple[int, int, int, int] | None = None,
    max_spots: int | None = None,
    integrate_roi: bool = False,
    integration_threshold_sigma: float = 2.5,
    integration_local_bg_size: int = 25,
    integration_closing_size: int = 3,
    integration_smooth_sigma: float = 1.0,
    integration_grow_pixels: int = 0,
    integration_ellipse_bias: float = 0.0,
    integration_ellipse_scale: float = 1.0,
    auto_integrate: bool = False,
    auto_integrate_max_evals: int = 200,
    auto_integrate_jobs: int = 1,
    auto_integrate_progress_every: int = 10,
    auto_integrate_quiet: bool = False,
) -> dict:
    """
    Run complete analysis workflow on a CBF file.
    
    Parameters
    ----------
    cbf_path : str | Path
        Path to the CBF file.
    output_dir : str | Path, optional
        Directory for output files. Defaults to same directory as input.
    show_plots : bool
        Whether to display plots interactively.
    save_plots : bool
        Whether to save plots to files.
    threshold_sigma : float
        Threshold for spot finding (number of sigma above background).
    min_distance : int
        Minimum pixel spacing between neighboring peak maxima.
    min_prominence_sigma : float
        Minimum local prominence (in sigma) for a valid peak.
    roi : tuple[int, int, int, int] | None
        Optional ROI in format (row_min, row_max, col_min, col_max).
    max_spots : int | None
        Optional cap on total returned spots.
    integrate_roi : bool
        If True, detect ROI peak boundary and integrate its intensity.
    integration_threshold_sigma : float
        Sigma threshold for ROI integration boundary detection.
    integration_local_bg_size : int
        Local background window size for ROI integration.
    integration_closing_size : int
        Binary closing kernel size for ROI mask cleanup.
    integration_smooth_sigma : float
        Gaussian smoothing sigma applied before boundary extraction.
    integration_grow_pixels : int
        Outward binary dilation iterations to expand the integration boundary.
    integration_ellipse_bias : float
        Blend factor from raw mask to fitted ellipse in [0, 1].
    integration_ellipse_scale : float
        Relative area scale applied to fitted ellipse.
    auto_integrate : bool
        If True, automatically tune ROI integration parameters.
    auto_integrate_max_evals : int
        Maximum number of parameter sets to evaluate in auto integration.
    auto_integrate_jobs : int
        Number of worker threads for auto integration search (<=0 uses CPU count).
    auto_integrate_progress_every : int
        Print progress every N evaluations during auto integration.
    auto_integrate_quiet : bool
        Suppress progress updates during auto integration.
        
    Returns
    -------
    dict
        Dictionary containing:
        - 'image': loaded DiffractionImage
        - 'spots': found spots (SpotList)
        - 'figures': dict of matplotlib figures
    """
    cbf_path = Path(cbf_path)
    if output_dir is None:
        output_dir = cbf_path.parent
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # When ROI is requested, default to ROI-only visualization to avoid
    # opening the full set of diagnostic plots.
    roi_only_plots = roi is not None
    
    base_name = cbf_path.stem
    results = {"figures": {}}
    
    # ========================================================================
    # Step 1: Load the CBF file
    # ========================================================================
    print("\n" + "=" * 60)
    print("STEP 1: Loading CBF file")
    print("=" * 60)
    print(f"File: {cbf_path}")
    
    image = load_cbf_file(cbf_path)
    results["image"] = image
    
    print_image_info(image)
    
    # ========================================================================
    # Step 2: View the diffraction image
    # ========================================================================
    if not roi_only_plots:
        print("\n" + "=" * 60)
        print("STEP 2: Viewing diffraction image")
        print("=" * 60)
        
        # Main diffraction image
        fig_image, ax_image = view_diffraction_image(
            image,
            log_scale=True,
            title=f"HfV2 Diffraction: {cbf_path.name}",
            save_path=str(output_dir / f"{base_name}_image.png") if save_plots else None,
        )
        results["figures"]["diffraction_image"] = fig_image
        
        # Intensity histogram
        fig_hist, ax_hist = plot_intensity_histogram(
            image,
            log_y=True,
        )
        if save_plots:
            fig_hist.savefig(output_dir / f"{base_name}_histogram.png", dpi=150)
            print(f"Saved histogram to: {output_dir / base_name}_histogram.png")
        results["figures"]["histogram"] = fig_hist
        
        # Radial profile
        fig_radial, ax_radial, radii, profile = plot_radial_profile(image)
        if save_plots:
            fig_radial.savefig(output_dir / f"{base_name}_radial.png", dpi=150)
            print(f"Saved radial profile to: {output_dir / base_name}_radial.png")
        results["figures"]["radial_profile"] = fig_radial
    else:
        print("\n" + "=" * 60)
        print("STEP 2: ROI mode enabled")
        print("=" * 60)
        print("Skipping full-image diagnostics and producing ROI plot only.")
    
    # ========================================================================
    # Step 3: Find spots (peaks)
    # ========================================================================
    print("\n" + "=" * 60)
    print("STEP 3: Finding spots (peaks)")
    print("=" * 60)
    
    spots = find_spots(
        image,
        threshold_sigma=threshold_sigma,
        min_distance=min_distance,
        min_prominence_sigma=min_prominence_sigma,
        roi=roi,
        max_spots=max_spots,
    )
    results["spots"] = spots
    
    print_spot_statistics(spots)

    integration_result = None
    if integrate_roi or auto_integrate:
        if roi is None:
            raise ValueError("--integrate-roi requires ROI bounds (--xmin/--xmax/--ymin/--ymax)")
        if auto_integrate:
            auto_result = auto_tune_roi_integration(
                image=image,
                roi=roi,
                max_evaluations=auto_integrate_max_evals,
                n_jobs=auto_integrate_jobs,
                show_progress=not auto_integrate_quiet,
                progress_every=auto_integrate_progress_every,
            )
            print_auto_integration_result(auto_result)
            row_min, row_max, col_min, col_max = roi
            best = auto_result.best_params
            print("Suggested manual command:")
            print(
                "  uv run python -m hfv2_analysis.analyze "
                f"{cbf_path} "
                f"--xmin {col_min} --xmax {col_max} --ymin {row_min} --ymax {row_max} "
                "--integrate-roi "
                f"--integration-threshold-sigma {best['integration_threshold_sigma']:.3f} "
                f"--integration-bg-size {best['integration_local_bg_size']} "
                f"--integration-closing-size {best['integration_closing_size']} "
                f"--integration-smooth-sigma {best['integration_smooth_sigma']:.3f} "
                f"--integration-grow-pixels {best['integration_grow_pixels']} "
                f"--integration-ellipse-bias {best['integration_ellipse_bias']:.3f} "
                f"--integration-ellipse-scale {best['integration_ellipse_scale']:.3f}"
            )
            integration_result = auto_result.integration
            results["auto_integration"] = auto_result
        else:
            integration_result = integrate_roi_peak(
                image,
                roi=roi,
                threshold_sigma=integration_threshold_sigma,
                local_bg_size=integration_local_bg_size,
                closing_size=integration_closing_size,
                smooth_sigma=integration_smooth_sigma,
                grow_pixels=integration_grow_pixels,
                ellipse_bias=integration_ellipse_bias,
                ellipse_scale=integration_ellipse_scale,
            )
        results["integration"] = integration_result
        print_integration_statistics(integration_result)
    
    # Save spots
    spots_path = output_dir / f"{base_name}_spots.npy"
    spots.save(str(spots_path))
    
    # ========================================================================
    # Step 4: View image with spots overlaid
    # ========================================================================
    print("\n" + "=" * 60)
    print("STEP 4: Visualizing spots on image")
    print("=" * 60)
    
    if roi is not None:
        row_min, row_max, col_min, col_max = roi
        roi_data = image.data[row_min:row_max, col_min:col_max]

        fig_spots, axes = plt.subplots(1, 2, figsize=(16, 7), constrained_layout=True)
        ax_full, ax_roi = axes

        # Shared log scaling for consistent visual comparison.
        full_data_for_norm = np.maximum(image.data, 1)
        vmax = np.percentile(full_data_for_norm, 99.9)
        norm = LogNorm(vmin=1, vmax=vmax)

        im_full = ax_full.imshow(image.data, cmap="viridis", norm=norm, origin="lower")
        if len(spots.positions) > 0:
            ax_full.scatter(
                spots.positions[:, 1],
                spots.positions[:, 0],
                s=50,
                facecolors="none",
                edgecolors="red",
                alpha=0.6,
                linewidths=1.5,
            )
        ax_full.add_patch(
            plt.Rectangle(
                (col_min, row_min),
                col_max - col_min,
                row_max - row_min,
                fill=False,
                edgecolor="white",
                linewidth=1.5,
                linestyle="--",
            )
        )
        ax_full.set_title(f"Full Image + Spots (n={len(spots)})")
        ax_full.set_xlabel("Fast axis (pixels)")
        ax_full.set_ylabel("Slow axis (pixels)")

        im_roi = ax_roi.imshow(
            roi_data,
            cmap="viridis",
            norm=norm,
            origin="lower",
            extent=(col_min, col_max, row_min, row_max),
        )
        if len(spots.positions) > 0:
            ax_roi.scatter(
                spots.positions[:, 1],
                spots.positions[:, 0],
                s=70,
                facecolors="none",
                edgecolors="red",
                alpha=0.75,
                linewidths=1.6,
            )
        ax_roi.set_title(
            f"ROI View (rows {row_min}:{row_max}, cols {col_min}:{col_max})"
        )
        ax_roi.set_xlabel("Fast axis (pixels)")
        ax_roi.set_ylabel("Slow axis (pixels)")

        if integration_result is not None:
            ax_roi.contour(
                integration_result.mask_roi.astype(float),
                levels=[0.5],
                colors=["red"],
                linewidths=1.8,
                origin="lower",
                extent=(col_min, col_max, row_min, row_max),
            )

        fig_spots.colorbar(im_roi, ax=axes.ravel().tolist(), label="Intensity (counts)")

        if save_plots:
            roi_plot_path = output_dir / f"{base_name}_roi_spots.png"
            fig_spots.savefig(roi_plot_path, dpi=150, bbox_inches="tight")
            print(f"Saved figure to: {roi_plot_path}")
    else:
        fig_spots, ax_spots = view_with_spots(
            image,
            spots.positions,
            log_scale=True,
            save_path=str(output_dir / f"{base_name}_spots.png") if save_plots else None,
        )
    results["figures"]["spots_overlay"] = fig_spots
    
    # ========================================================================
    # Summary
    # ========================================================================
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)
    print(f"Total spots found: {len(spots)}")
    print(f"\nOutput files:")
    print(f"  Spots: {spots_path}")
    if save_plots:
        if roi_only_plots:
            print(f"  Image: {output_dir / f'{base_name}_roi_spots.png'}")
        else:
            print(f"  Images: {output_dir / base_name}_*.png")
    
    if show_plots:
        plt.show()
    
    return results


def main():
    """Command-line interface."""
    parser = argparse.ArgumentParser(
        description="Analyze HfV2 single crystal diffraction data"
    )
    parser.add_argument(
        "cbf_file",
        type=str,
        help="Path to CBF file to analyze",
    )
    parser.add_argument(
        "-o", "--output-dir",
        type=str,
        default=None,
        help="Output directory (default: same as input file)",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Don't display plots interactively",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save plots to files",
    )
    parser.add_argument(
        "-t", "--threshold",
        type=float,
        default=5.0,
        help="Spot finding threshold in sigma (default: 5.0)",
    )
    parser.add_argument(
        "--min-distance",
        type=int,
        default=4,
        help="Minimum spacing between neighboring peaks in pixels (default: 4)",
    )
    parser.add_argument(
        "--min-prominence",
        type=float,
        default=2.0,
        help="Minimum local peak prominence in sigma (default: 2.0)",
    )
    parser.add_argument(
        "--xmin",
        type=int,
        default=None,
        help="Explicit ROI x-min (column start, inclusive)",
    )
    parser.add_argument(
        "--xmax",
        type=int,
        default=None,
        help="Explicit ROI x-max (column end, exclusive)",
    )
    parser.add_argument(
        "--ymin",
        type=int,
        default=None,
        help="Explicit ROI y-min (row start, inclusive)",
    )
    parser.add_argument(
        "--ymax",
        type=int,
        default=None,
        help="Explicit ROI y-max (row end, exclusive)",
    )
    parser.add_argument(
        "--max-spots",
        type=int,
        default=None,
        help="Optional maximum number of spots to keep (highest SNR first)",
    )
    parser.add_argument(
        "--integrate-roi",
        action="store_true",
        help=(
            "Detect ROI peak boundary and print integrated intensity "
            "(requires --xmin/--xmax/--ymin/--ymax)"
        ),
    )
    parser.add_argument(
        "--auto-integrate",
        action="store_true",
        help=(
            "Automatically tune ROI integration parameters using a quick search "
            "(requires ROI bounds)"
        ),
    )
    parser.add_argument(
        "--auto-integrate-max-evals",
        type=int,
        default=200,
        help="Maximum evaluations for auto integration search (default: 200)",
    )
    parser.add_argument(
        "--auto-integrate-jobs",
        type=int,
        default=1,
        help="Worker threads for auto integration (default: 1, <=0 uses CPU count)",
    )
    parser.add_argument(
        "--auto-integrate-progress-every",
        type=int,
        default=10,
        help="Print auto integration progress every N evaluations (default: 10)",
    )
    parser.add_argument(
        "--auto-integrate-quiet",
        action="store_true",
        help="Suppress auto integration progress logging",
    )
    parser.add_argument(
        "--integration-threshold-sigma",
        type=float,
        default=2.5,
        help="Sigma threshold for ROI boundary detection (default: 2.5)",
    )
    parser.add_argument(
        "--integration-bg-size",
        type=int,
        default=25,
        help="Local background window size for ROI integration (default: 25)",
    )
    parser.add_argument(
        "--integration-closing-size",
        type=int,
        default=3,
        help="Binary closing kernel size for ROI mask cleanup (default: 3)",
    )
    parser.add_argument(
        "--integration-smooth-sigma",
        type=float,
        default=1.0,
        help="Gaussian smoothing sigma before ROI boundary extraction (default: 1.0)",
    )
    parser.add_argument(
        "--integration-grow-pixels",
        type=int,
        default=0,
        help="Expand ROI boundary outward by N pixels using dilation (default: 0)",
    )
    parser.add_argument(
        "--integration-ellipse-bias",
        type=float,
        default=0.0,
        help="Bias boundary toward fitted ellipse in [0,1] (default: 0.0)",
    )
    parser.add_argument(
        "--integration-ellipse-scale",
        type=float,
        default=1.0,
        help="Scale fitted ellipse area (default: 1.0)",
    )
    
    args = parser.parse_args()
    
    try:
        roi = _resolve_roi_from_args(args)
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))

    if args.integration_threshold_sigma <= 0:
        parser.error("--integration-threshold-sigma must be > 0")
    if args.integration_bg_size < 3:
        parser.error("--integration-bg-size must be >= 3")
    if args.integration_closing_size < 1:
        parser.error("--integration-closing-size must be >= 1")
    if args.integration_smooth_sigma < 0:
        parser.error("--integration-smooth-sigma must be >= 0")
    if args.integration_grow_pixels < 0:
        parser.error("--integration-grow-pixels must be >= 0")
    if args.integration_ellipse_bias < 0 or args.integration_ellipse_bias > 1:
        parser.error("--integration-ellipse-bias must be in [0, 1]")
    if args.integration_ellipse_scale <= 0:
        parser.error("--integration-ellipse-scale must be > 0")
    if args.auto_integrate_max_evals < 20:
        parser.error("--auto-integrate-max-evals must be >= 20")
    if args.auto_integrate_progress_every < 1:
        parser.error("--auto-integrate-progress-every must be >= 1")

    try:
        run_analysis(
            args.cbf_file,
            output_dir=args.output_dir,
            show_plots=not args.no_show,
            save_plots=not args.no_save,
            threshold_sigma=args.threshold,
            min_distance=args.min_distance,
            min_prominence_sigma=args.min_prominence,
            roi=roi,
            max_spots=args.max_spots,
            integrate_roi=args.integrate_roi,
            integration_threshold_sigma=args.integration_threshold_sigma,
            integration_local_bg_size=args.integration_bg_size,
            integration_closing_size=args.integration_closing_size,
            integration_smooth_sigma=args.integration_smooth_sigma,
            integration_grow_pixels=args.integration_grow_pixels,
            integration_ellipse_bias=args.integration_ellipse_bias,
            integration_ellipse_scale=args.integration_ellipse_scale,
            auto_integrate=args.auto_integrate,
            auto_integrate_max_evals=args.auto_integrate_max_evals,
            auto_integrate_jobs=args.auto_integrate_jobs,
            auto_integrate_progress_every=args.auto_integrate_progress_every,
            auto_integrate_quiet=args.auto_integrate_quiet,
        )
    except KeyboardInterrupt:
        print("\nAnalysis cancelled by user.")
        raise SystemExit(130)


if __name__ == "__main__":
    main()
