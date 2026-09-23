"""Module for spot finding / peak identification.

This module provides utilities for finding diffraction spots (Bragg peaks)
in diffraction images. It uses scipy for peak detection and can optionally
use DIALS for more sophisticated spot finding if available.
"""

from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import os
from typing import Iterable

import numpy as np
from scipy import ndimage
from scipy.ndimage import maximum_filter, minimum_filter, label

from peak_analysis.loader import DiffractionImage


# Try to import DIALS for full functionality
try:
    from dials.algorithms.spot_finding.factory import SpotFinderFactory
    from dials.command_line.find_spots import phil_scope as dials_phil_scope
    HAS_DIALS = True
except ImportError:
    HAS_DIALS = False


@dataclass
class SpotList:
    """Container for found spots with their properties."""
    
    positions: np.ndarray
    """Array of spot positions (n, 2) with (row, col) format"""
    
    intensities: np.ndarray
    """Array of spot intensities"""
    
    sizes: np.ndarray | None = None
    """Array of spot sizes (number of pixels)"""
    
    snr: np.ndarray | None = None
    """Array of signal-to-noise ratios"""
    
    bboxes: np.ndarray | None = None
    """Array of bounding boxes (n, 4) with (row_min, row_max, col_min, col_max)"""
    
    def __len__(self):
        return len(self.positions)
    
    def to_structured_array(self) -> np.ndarray:
        """Convert to numpy structured array."""
        dtype = [
            ('row', float),
            ('col', float),
            ('intensity', float),
        ]
        if self.sizes is not None:
            dtype.append(('size', float))
        if self.snr is not None:
            dtype.append(('snr', float))
        
        arr = np.zeros(len(self), dtype=dtype)
        arr['row'] = self.positions[:, 0]
        arr['col'] = self.positions[:, 1]
        arr['intensity'] = self.intensities
        if self.sizes is not None:
            arr['size'] = self.sizes
        if self.snr is not None:
            arr['snr'] = self.snr
        
        return arr
    
    def save(self, filepath: str | Path) -> None:
        """Save spots to file."""
        np.save(filepath, self.to_structured_array())
        print(f"Saved spots to: {filepath}")
    
    @classmethod
    def load(cls, filepath: str | Path) -> "SpotList":
        """Load spots from file."""
        arr = np.load(filepath)
        positions = np.column_stack([arr['row'], arr['col']])
        intensities = arr['intensity']
        sizes = arr['size'] if 'size' in arr.dtype.names else None
        snr = arr['snr'] if 'snr' in arr.dtype.names else None
        return cls(positions=positions, intensities=intensities, sizes=sizes, snr=snr)


@dataclass
class PeakIntegrationResult:
    """Container for ROI peak integration outputs."""

    roi: tuple[int, int, int, int]
    """ROI used for integration as (row_min, row_max, col_min, col_max)."""

    peak_position: tuple[float, float]
    """Peak position in global image coordinates as (row, col)."""

    threshold: float
    """Signal threshold used for boundary extraction."""

    noise_estimate: float
    """Noise estimate used to compute threshold."""

    area_pixels: int
    """Integrated peak area in pixels."""

    integrated_raw: float
    """Integrated raw intensity (sum of original counts in mask)."""

    integrated_signal: float
    """Integrated background-subtracted signal (sum of max(signal, 0))."""

    mask_global: np.ndarray
    """Boolean integration mask in full-image coordinates."""

    mask_roi: np.ndarray
    """Boolean integration mask in ROI-local coordinates."""


@dataclass
class AutoIntegrationResult:
    """Result of automatic ROI integration parameter tuning."""

    best_params: dict[str, float | int]
    """Best integration parameter set found by the search."""

    best_score: float
    """Objective score for the chosen parameter set."""

    evaluations: int
    """Total number of parameter combinations evaluated."""

    integration: PeakIntegrationResult
    """Integration result for the best parameter set."""


def _normalize_roi(
    roi: tuple[int, int, int, int] | Iterable[int],
    shape: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Validate and clip ROI to image shape.

    ROI format is (row_min, row_max, col_min, col_max) with max bounds exclusive.
    """
    if not isinstance(roi, tuple):
        roi = tuple(roi)

    if len(roi) != 4:
        raise ValueError("ROI must have 4 integers: (row_min, row_max, col_min, col_max)")

    row_min, row_max, col_min, col_max = (int(v) for v in roi)
    nrows, ncols = shape

    row_min = max(0, min(row_min, nrows))
    row_max = max(0, min(row_max, nrows))
    col_min = max(0, min(col_min, ncols))
    col_max = max(0, min(col_max, ncols))

    if row_max <= row_min or col_max <= col_min:
        raise ValueError(
            "ROI is empty after clipping. Check bounds: "
            f"(row_min={row_min}, row_max={row_max}, col_min={col_min}, col_max={col_max})"
        )

    return row_min, row_max, col_min, col_max


def find_spots(
    image: DiffractionImage | np.ndarray,
    threshold_sigma: float = 5.0,
    min_spot_size: int = 3,
    max_spot_size: int = 500,
    local_bg_size: int = 25,
    min_distance: int = 4,
    min_prominence_sigma: float = 2.0,
    exclude_border: int = 10,
    roi: tuple[int, int, int, int] | None = None,
    max_spots: int | None = None,
    max_aspect_ratio: float | None = 8.0,
) -> SpotList:
    """
    Find diffraction spots using local background subtraction and thresholding.
    
    This method:
    1. Estimates local background using a uniform (box) filter
    2. Subtracts background to get signal
    3. Estimates noise from the background-subtracted image
    4. Finds pixels above threshold_sigma * noise
    5. Groups connected pixels into spots
    6. Filters spots by size
    
    Parameters
    ----------
    image : DiffractionImage | np.ndarray
        Diffraction image data.
    threshold_sigma : float
        Number of standard deviations above background for detection.
    min_spot_size : int
        Minimum number of pixels for a valid spot.
    max_spot_size : int
        Maximum number of pixels for a valid spot.
    local_bg_size : int
        Size of local background estimation window (should be odd).
    min_distance : int
        Minimum pixel spacing between neighboring spot maxima.
    min_prominence_sigma : float
        Minimum local prominence for a peak candidate in units of sigma.
    exclude_border : int
        Exclude spots within this many pixels of the border.
    roi : tuple[int, int, int, int] | None
        Optional search window as (row_min, row_max, col_min, col_max).
        Coordinates use global image indexing and max bounds are exclusive.
    max_spots : int | None
        Optional cap on number of returned spots (highest SNR first).
    max_aspect_ratio : float | None
        Filter out highly elongated connected components when not None.
        
    Returns
    -------
    SpotList
        Container with found spot positions and properties.
    """
    if isinstance(image, DiffractionImage):
        data = image.data.astype(np.float64)
    else:
        data = image.astype(np.float64)

    roi_bounds = _normalize_roi(roi, data.shape) if roi is not None else None
    
    # Use uniform filter (much faster than median) for background estimation
    # This is essentially a local mean
    bg = ndimage.uniform_filter(data, size=local_bg_size)
    
    # Background-subtracted signal
    signal = data - bg
    
    # Estimate noise from robust MAD (median absolute deviation)
    # Sample a subset for speed on large images
    sample_size = min(500000, signal.size)
    if signal.size > sample_size:
        flat_signal = signal.ravel()
        indices = np.random.choice(signal.size, sample_size, replace=False)
        sample = flat_signal[indices]
    else:
        sample = signal.ravel()
    
    # MAD * 1.4826 approximates standard deviation for Gaussian
    mad = np.median(np.abs(sample - np.median(sample)))
    noise_estimate = mad * 1.4826
    
    if noise_estimate <= 0:
        noise_estimate = 1.0
    
    # Create threshold mask
    threshold = threshold_sigma * noise_estimate
    mask = signal > threshold

    # Optional ROI restriction
    if roi_bounds is not None:
        row_min, row_max, col_min, col_max = roi_bounds
        roi_mask = np.zeros_like(mask, dtype=bool)
        roi_mask[row_min:row_max, col_min:col_max] = True
        mask &= roi_mask

    # Pick local maxima to avoid broad diffuse regions producing many detections.
    # Prominence is computed against local minima in a neighborhood.
    neighborhood = max(1, int(2 * min_distance + 1))
    local_max = maximum_filter(signal, size=neighborhood, mode="nearest")
    local_min = minimum_filter(signal, size=neighborhood, mode="nearest")
    prominence = signal - local_min
    prominence_threshold = min_prominence_sigma * noise_estimate
    peak_mask = (signal == local_max) & mask & (prominence > prominence_threshold)
    
    # Exclude border
    if exclude_border > 0:
        mask[:exclude_border, :] = False
        mask[-exclude_border:, :] = False
        mask[:, :exclude_border] = False
        mask[:, -exclude_border:] = False
        peak_mask[:exclude_border, :] = False
        peak_mask[-exclude_border:, :] = False
        peak_mask[:, :exclude_border] = False
        peak_mask[:, -exclude_border:] = False
    
    # Label connected components from thresholded mask for per-spot properties.
    labeled, num_features = label(mask)

    # Rank candidate peaks by signal strength.
    peak_rows, peak_cols = np.where(peak_mask)
    if peak_rows.size == 0 or num_features == 0:
        return SpotList(
            positions=np.array([]).reshape(0, 2),
            intensities=np.array([]),
            sizes=np.array([]),
            snr=np.array([]),
        )

    peak_signal = signal[peak_rows, peak_cols]
    peak_order = np.argsort(peak_signal)[::-1]
    
    # Extract properties for each spot
    positions = []
    intensities = []
    sizes = []
    snr_values = []
    bboxes = []

    used_labels: set[int] = set()

    for idx in peak_order:
        row = int(peak_rows[idx])
        col = int(peak_cols[idx])
        component_id = int(labeled[row, col])
        if component_id == 0 or component_id in used_labels:
            continue

        spot_mask = labeled == component_id
        spot_size = np.sum(spot_mask)

        # Filter by size
        if spot_size < min_spot_size or spot_size > max_spot_size:
            continue

        # Get coordinates
        rows, cols = np.where(spot_mask)

        # Reject highly elongated streak-like regions (beamstop/shadow artifacts).
        bbox_row_min, bbox_row_max = rows.min(), rows.max() + 1
        bbox_col_min, bbox_col_max = cols.min(), cols.max() + 1
        height = bbox_row_max - bbox_row_min
        width = bbox_col_max - bbox_col_min
        if max_aspect_ratio is not None and min(height, width) > 0:
            aspect_ratio = max(height, width) / min(height, width)
            if aspect_ratio > max_aspect_ratio:
                continue

        # Calculate intensity-weighted centroid
        spot_values = data[spot_mask]
        total_intensity = np.sum(spot_values)
        if total_intensity <= 0:
            continue
        centroid_row = np.sum(rows * spot_values) / total_intensity
        centroid_col = np.sum(cols * spot_values) / total_intensity

        # Calculate SNR
        spot_signal = signal[row, col]
        spot_snr = spot_signal / noise_estimate

        # Bounding box
        bbox = (bbox_row_min, bbox_row_max, bbox_col_min, bbox_col_max)

        used_labels.add(component_id)
        positions.append([centroid_row, centroid_col])
        intensities.append(total_intensity)
        sizes.append(spot_size)
        snr_values.append(spot_snr)
        bboxes.append(bbox)

        if max_spots is not None and len(positions) >= max_spots:
            break
    
    return SpotList(
        positions=np.array(positions).reshape(-1, 2),
        intensities=np.array(intensities),
        sizes=np.array(sizes),
        snr=np.array(snr_values),
        bboxes=np.array(bboxes) if bboxes else None,
    )


def find_spots_in_roi(
    image: DiffractionImage | np.ndarray,
    roi: tuple[int, int, int, int],
    **kwargs,
) -> SpotList:
    """Convenience wrapper to find spots in a specific ROI."""
    return find_spots(image=image, roi=roi, **kwargs)


def integrate_roi_peak(
    image: DiffractionImage | np.ndarray,
    roi: tuple[int, int, int, int],
    threshold_sigma: float = 2.5,
    local_bg_size: int = 25,
    closing_size: int = 3,
    smooth_sigma: float = 1.0,
    grow_pixels: int = 0,
    ellipse_bias: float = 0.0,
    ellipse_scale: float = 1.0,
) -> PeakIntegrationResult:
    """Integrate peak intensity inside an auto-detected ROI boundary.

    Boundary extraction strategy:
    1. Estimate local background in ROI with a uniform filter.
    2. Compute background-subtracted signal and robust noise from MAD.
    3. Threshold signal at threshold_sigma * noise.
    4. Keep the connected component containing the ROI signal maximum.
    5. Fill holes and mildly close gaps to get a contiguous boundary.
    6. Optionally blend with a fitted ellipse to regularize jagged contours.
    """
    if isinstance(image, DiffractionImage):
        data = image.data.astype(np.float64)
    else:
        data = image.astype(np.float64)

    row_min, row_max, col_min, col_max = _normalize_roi(roi, data.shape)
    roi_data = data[row_min:row_max, col_min:col_max]

    bg = ndimage.uniform_filter(roi_data, size=local_bg_size)
    signal = roi_data - bg
    signal_for_mask = (
        ndimage.gaussian_filter(signal, sigma=smooth_sigma)
        if smooth_sigma > 0
        else signal
    )

    sample = signal_for_mask.ravel()
    mad = np.median(np.abs(sample - np.median(sample)))
    noise_estimate = mad * 1.4826
    if noise_estimate <= 0:
        noise_estimate = 1.0

    threshold = threshold_sigma * noise_estimate
    mask = signal_for_mask > threshold

    peak_r, peak_c = np.unravel_index(np.argmax(signal_for_mask), signal_for_mask.shape)

    labeled, _ = label(mask)
    component_id = int(labeled[peak_r, peak_c])
    if component_id == 0:
        component_mask = np.zeros_like(mask, dtype=bool)
        component_mask[peak_r, peak_c] = True
    else:
        component_mask = labeled == component_id

    # Clean small gaps/holes in the boundary mask for more stable integration.
    if closing_size > 1:
        structure = np.ones((closing_size, closing_size), dtype=bool)
        component_mask = ndimage.binary_closing(component_mask, structure=structure)
    component_mask = ndimage.binary_fill_holes(component_mask)

    # Grow boundary outward to capture broader peak shoulders when desired.
    if grow_pixels > 0:
        component_mask = ndimage.binary_dilation(component_mask, iterations=grow_pixels)
        component_mask = ndimage.binary_fill_holes(component_mask)

    if ellipse_bias > 0:
        ellipse_mask = _fit_component_ellipse_mask(component_mask, scale=ellipse_scale)
        phi_component = _signed_distance(component_mask)
        phi_ellipse = _signed_distance(ellipse_mask)
        phi_blend = (1.0 - ellipse_bias) * phi_component + ellipse_bias * phi_ellipse
        component_mask = phi_blend <= 0
        component_mask = ndimage.binary_fill_holes(component_mask)

    integrated_raw = float(np.sum(roi_data[component_mask]))
    integrated_signal = float(np.sum(np.clip(signal[component_mask], a_min=0.0, a_max=None)))
    area_pixels = int(np.sum(component_mask))

    peak_position = (float(peak_r + row_min), float(peak_c + col_min))

    mask_global = np.zeros_like(data, dtype=bool)
    mask_global[row_min:row_max, col_min:col_max] = component_mask

    return PeakIntegrationResult(
        roi=(row_min, row_max, col_min, col_max),
        peak_position=peak_position,
        threshold=float(threshold),
        noise_estimate=float(noise_estimate),
        area_pixels=area_pixels,
        integrated_raw=integrated_raw,
        integrated_signal=integrated_signal,
        mask_global=mask_global,
        mask_roi=component_mask,
    )


def _signed_distance(mask: np.ndarray) -> np.ndarray:
    """Compute signed distance field (negative inside mask, positive outside)."""
    inside = ndimage.distance_transform_edt(mask)
    outside = ndimage.distance_transform_edt(~mask)
    return outside - inside


def _fit_component_ellipse_mask(mask: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Fit an ellipse to a binary mask and return ellipse mask at requested scale."""
    rows, cols = np.where(mask)
    if len(rows) < 5:
        return mask.copy()

    coords = np.column_stack([rows, cols]).astype(np.float64)
    center = coords.mean(axis=0)

    cov = np.cov(coords, rowvar=False)
    cov = np.atleast_2d(cov)
    cov += 1e-6 * np.eye(2)

    det_cov = float(np.linalg.det(cov))
    if det_cov <= 0:
        return mask.copy()

    inv_cov = np.linalg.inv(cov)
    target_area = float(np.sum(mask)) * max(scale, 1e-6)
    r2 = max(target_area / (np.pi * np.sqrt(det_cov)), 1e-6)

    rr, cc = np.indices(mask.shape)
    d_row = rr - center[0]
    d_col = cc - center[1]
    mahal = (
        inv_cov[0, 0] * d_row * d_row
        + 2.0 * inv_cov[0, 1] * d_row * d_col
        + inv_cov[1, 1] * d_col * d_col
    )
    return mahal <= r2


def _mask_shape_metrics(mask: np.ndarray, peak_row: float, peak_col: float) -> tuple[float, float, float]:
    """Return shape quality metrics: (ellipse_iou, axis_ratio, center_offset_norm)."""
    area = int(np.sum(mask))
    if area <= 0:
        return 0.0, np.inf, np.inf

    rows, cols = np.where(mask)
    coords = np.column_stack([rows, cols]).astype(np.float64)
    center = coords.mean(axis=0)
    cov = np.cov(coords, rowvar=False)
    cov = np.atleast_2d(cov)
    eigvals = np.linalg.eigvalsh(cov + 1e-9 * np.eye(2))
    eigvals = np.clip(eigvals, 1e-12, None)
    axis_ratio = float(np.sqrt(eigvals.max() / eigvals.min()))

    ellipse_mask = _fit_component_ellipse_mask(mask, scale=1.0)
    intersection = float(np.sum(mask & ellipse_mask))
    union = float(np.sum(mask | ellipse_mask))
    ellipse_iou = intersection / union if union > 0 else 0.0

    dist = float(np.hypot(center[0] - peak_row, center[1] - peak_col))
    eq_radius = float(np.sqrt(area / np.pi))
    center_offset_norm = dist / max(eq_radius, 1e-6)

    return ellipse_iou, axis_ratio, center_offset_norm


def _integration_objective(result: PeakIntegrationResult) -> float:
    """Score integration quality with diminishing returns and shape penalties."""
    area = max(result.area_pixels, 1)
    roi_area = max(result.mask_roi.size, 1)
    area_frac = area / roi_area

    # Diminishing returns: log utility in integrated signal.
    signal_term = np.log1p(max(result.integrated_signal, 0.0))

    row_min, _, col_min, _ = result.roi
    peak_row_local = result.peak_position[0] - row_min
    peak_col_local = result.peak_position[1] - col_min
    ellipse_iou, axis_ratio, center_offset_norm = _mask_shape_metrics(
        result.mask_roi,
        peak_row_local,
        peak_col_local,
    )

    # Penalize very tiny masks and excessively large masks.
    small_penalty = 120.0 * max(0.0, 0.06 - area_frac)
    large_penalty = 20.0 * max(0.0, area_frac - 0.45)

    shape_term = (
        1.6 * ellipse_iou
        - 0.35 * max(axis_ratio - 1.0, 0.0)
        - 0.9 * center_offset_norm
    )

    return float(signal_term + shape_term - small_penalty - large_penalty)


def auto_tune_roi_integration(
    image: DiffractionImage | np.ndarray,
    roi: tuple[int, int, int, int],
    max_evaluations: int = 200,
    n_jobs: int = 1,
    show_progress: bool = True,
    progress_every: int = 10,
) -> AutoIntegrationResult:
    """Quick automatic tuning for ROI peak integration parameters.

    The search favors high integrated signal with diminishing returns on area,
    while penalizing non-elliptical and off-center boundaries.
    """
    threshold_grid = [2.2, 1.9, 1.6, 1.35, 1.15]
    bg_grid = [11, 15, 21]
    smooth_grid = [0.6, 1.0, 1.4]
    grow_grid = [0, 4, 8, 12]
    closing_grid = [3, 5]
    ellipse_bias_grid = [0.0, 0.35, 0.55, 0.75]
    ellipse_scale_grid = [1.0, 1.1, 1.2, 1.3]

    all_params = [
        {
            "threshold_sigma": threshold_sigma,
            "local_bg_size": local_bg_size,
            "smooth_sigma": smooth_sigma,
            "grow_pixels": grow_pixels,
            "closing_size": closing_size,
            "ellipse_bias": ellipse_bias,
            "ellipse_scale": ellipse_scale,
        }
        for threshold_sigma in threshold_grid
        for local_bg_size in bg_grid
        for smooth_sigma in smooth_grid
        for grow_pixels in grow_grid
        for closing_size in closing_grid
        for ellipse_bias in ellipse_bias_grid
        for ellipse_scale in ellipse_scale_grid
    ]
    total_evaluations = min(max_evaluations, len(all_params))
    param_candidates = all_params[:total_evaluations]

    if n_jobs <= 0:
        n_jobs = os.cpu_count() or 1
    n_jobs = max(1, n_jobs)
    progress_every = max(1, progress_every)

    best_score = -np.inf
    best_result = None
    best_params = None
    evaluations = 0

    if show_progress:
        print(
            f"[auto-integrate] Evaluating {total_evaluations} candidates with {n_jobs} worker(s)..."
        )

    def _evaluate_candidate(param_set: dict[str, float | int]):
        result = integrate_roi_peak(
            image=image,
            roi=roi,
            threshold_sigma=float(param_set["threshold_sigma"]),
            local_bg_size=int(param_set["local_bg_size"]),
            closing_size=int(param_set["closing_size"]),
            smooth_sigma=float(param_set["smooth_sigma"]),
            grow_pixels=int(param_set["grow_pixels"]),
            ellipse_bias=float(param_set["ellipse_bias"]),
            ellipse_scale=float(param_set["ellipse_scale"]),
        )
        score = _integration_objective(result)
        return score, result, param_set

    try:
        if n_jobs == 1:
            for param_set in param_candidates:
                score, result, selected = _evaluate_candidate(param_set)
                evaluations += 1

                if score > best_score:
                    best_score = score
                    best_result = result
                    best_params = {
                        "integration_threshold_sigma": float(selected["threshold_sigma"]),
                        "integration_local_bg_size": int(selected["local_bg_size"]),
                        "integration_closing_size": int(selected["closing_size"]),
                        "integration_smooth_sigma": float(selected["smooth_sigma"]),
                        "integration_grow_pixels": int(selected["grow_pixels"]),
                        "integration_ellipse_bias": float(selected["ellipse_bias"]),
                        "integration_ellipse_scale": float(selected["ellipse_scale"]),
                    }

                if show_progress and (
                    evaluations % progress_every == 0 or evaluations == total_evaluations
                ):
                    print(
                        f"[auto-integrate] {evaluations}/{total_evaluations} "
                        f"best_score={best_score:.3f}",
                        flush=True,
                    )
        else:
            with ThreadPoolExecutor(max_workers=n_jobs) as executor:
                futures = [executor.submit(_evaluate_candidate, params) for params in param_candidates]
                for future in as_completed(futures):
                    score, result, selected = future.result()
                    evaluations += 1

                    if score > best_score:
                        best_score = score
                        best_result = result
                        best_params = {
                            "integration_threshold_sigma": float(selected["threshold_sigma"]),
                            "integration_local_bg_size": int(selected["local_bg_size"]),
                            "integration_closing_size": int(selected["closing_size"]),
                            "integration_smooth_sigma": float(selected["smooth_sigma"]),
                            "integration_grow_pixels": int(selected["grow_pixels"]),
                            "integration_ellipse_bias": float(selected["ellipse_bias"]),
                            "integration_ellipse_scale": float(selected["ellipse_scale"]),
                        }

                    if show_progress and (
                        evaluations % progress_every == 0 or evaluations == total_evaluations
                    ):
                        print(
                            f"[auto-integrate] {evaluations}/{total_evaluations} "
                            f"best_score={best_score:.3f}",
                            flush=True,
                        )
    except KeyboardInterrupt as exc:
        print("\n[auto-integrate] Cancelled by user.", flush=True)
        raise exc

    return AutoIntegrationResult(
        best_params=best_params,
        best_score=float(best_score),
        evaluations=evaluations,
        integration=best_result,
    )


def print_auto_integration_result(result: AutoIntegrationResult) -> None:
    """Print selected parameters from automatic ROI integration tuning."""
    print(f"\n{'='*50}")
    print("AUTO ROI INTEGRATION")
    print(f"{'='*50}")
    print(f"Evaluations: {result.evaluations}")
    print(f"Best score: {result.best_score:.3f}")
    print("Best parameters:")
    print(f"  integration-threshold-sigma: {result.best_params['integration_threshold_sigma']:.3f}")
    print(f"  integration-bg-size: {result.best_params['integration_local_bg_size']}")
    print(f"  integration-closing-size: {result.best_params['integration_closing_size']}")
    print(f"  integration-smooth-sigma: {result.best_params['integration_smooth_sigma']:.3f}")
    print(f"  integration-grow-pixels: {result.best_params['integration_grow_pixels']}")
    print(f"  integration-ellipse-bias: {result.best_params['integration_ellipse_bias']:.3f}")
    print(f"  integration-ellipse-scale: {result.best_params['integration_ellipse_scale']:.3f}")
    print(f"{'='*50}")


def print_integration_statistics(result: PeakIntegrationResult) -> None:
    """Print summary statistics for ROI peak integration."""
    row_min, row_max, col_min, col_max = result.roi
    print(f"\n{'='*50}")
    print("ROI PEAK INTEGRATION")
    print(f"{'='*50}")
    print(f"ROI: rows {row_min}:{row_max}, cols {col_min}:{col_max}")
    print(f"Peak position (row, col): ({result.peak_position[0]:.2f}, {result.peak_position[1]:.2f})")
    print(f"Noise estimate: {result.noise_estimate:.3f}")
    print(f"Boundary threshold: {result.threshold:.3f}")
    print(f"Integration area: {result.area_pixels} pixels")
    print(f"Integrated raw counts: {result.integrated_raw:.2f}")
    print(f"Integrated background-subtracted signal: {result.integrated_signal:.2f}")
    print(f"{'='*50}")


def find_spots_simple(
    image: DiffractionImage | np.ndarray,
    percentile: float = 99.5,
    min_distance: int = 5,
) -> SpotList:
    """
    Simple spot finding using local maxima detection.
    
    This is a fast method suitable for initial exploration.
    
    Parameters
    ----------
    image : DiffractionImage | np.ndarray
        Diffraction image data.
    percentile : float
        Only consider pixels above this percentile as potential peaks.
    min_distance : int
        Minimum distance between peaks (pixels).
        
    Returns
    -------
    SpotList
        Container with found spot positions and properties.
    """
    if isinstance(image, DiffractionImage):
        data = image.data.astype(np.float64)
    else:
        data = image.astype(np.float64)
    
    # Find local maxima
    size = 2 * min_distance + 1
    data_max = maximum_filter(data, size=size)
    
    # Threshold
    threshold = np.percentile(data, percentile)
    
    # Local maxima above threshold
    maxima = (data == data_max) & (data > threshold)
    
    # Get coordinates
    rows, cols = np.where(maxima)
    intensities = data[rows, cols]
    
    # Sort by intensity (descending)
    order = np.argsort(intensities)[::-1]
    
    return SpotList(
        positions=np.column_stack([rows[order], cols[order]]),
        intensities=intensities[order],
    )


def find_spots_dials(experiments):
    """
    Find spots using DIALS (requires DIALS installation).
    
    Parameters
    ----------
    experiments : ExperimentList
        DIALS ExperimentList containing the data.
        
    Returns
    -------
    reflection_table
        DIALS reflection table containing found spots.
        
    Raises
    ------
    ImportError
        If DIALS is not installed.
    """
    if not HAS_DIALS:
        raise ImportError(
            "DIALS is not installed. Install DIALS from https://dials.github.io/installation.html "
            "or use find_spots() for basic functionality."
        )
    
    params = dials_phil_scope.fetch().extract()
    spot_finder = SpotFinderFactory.from_parameters(
        params=params,
        experiments=experiments,
    )
    reflections = spot_finder.find_spots(experiments)
    
    return reflections


def print_spot_statistics(spots: SpotList) -> None:
    """
    Print statistics about found spots.
    
    Parameters
    ----------
    spots : SpotList
        Found spots from spot finding.
    """
    print(f"\n{'='*50}")
    print("SPOT FINDING RESULTS")
    print(f"{'='*50}")
    print(f"Total spots found: {len(spots)}")
    
    if len(spots) == 0:
        print("No spots found!")
        return
    
    # Intensity statistics
    intensities = spots.intensities
    print(f"\nIntensity (summed):")
    print(f"  Min:    {intensities.min():.1f}")
    print(f"  Max:    {intensities.max():.1f}")
    print(f"  Mean:   {intensities.mean():.1f}")
    print(f"  Median: {np.median(intensities):.1f}")
    print(f"  Std:    {intensities.std():.1f}")
    
    # Spot size statistics
    if spots.sizes is not None:
        sizes = spots.sizes
        print(f"\nSpot size (pixels):")
        print(f"  Min:    {sizes.min():.0f}")
        print(f"  Max:    {sizes.max():.0f}")
        print(f"  Mean:   {sizes.mean():.1f}")
        print(f"  Median: {np.median(sizes):.1f}")
    
    # SNR statistics
    if spots.snr is not None:
        snr = spots.snr
        print(f"\nSignal-to-Noise Ratio:")
        print(f"  Min:    {snr.min():.1f}")
        print(f"  Max:    {snr.max():.1f}")
        print(f"  Mean:   {snr.mean():.1f}")
        print(f"  Median: {np.median(snr):.1f}")
    
    # Position range
    positions = spots.positions
    print(f"\nSpot positions (pixels):")
    print(f"  Row range: {positions[:, 0].min():.1f} to {positions[:, 0].max():.1f}")
    print(f"  Col range: {positions[:, 1].min():.1f} to {positions[:, 1].max():.1f}")
    
    print(f"\n{'='*50}")
