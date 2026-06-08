"""Module for loading and reading CBF diffraction data files.

This module provides utilities for loading CBF (Crystallographic Binary File)
format diffraction images. It uses fabio for basic reading and can optionally
use DIALS/dxtbx for full functionality if available.
"""

from pathlib import Path
from dataclasses import dataclass
from typing import Any

import numpy as np

# Try to import DIALS/dxtbx for full functionality
try:
    from dxtbx.model import ExperimentList
    from dxtbx.model.experiment_list import ExperimentListFactory
    HAS_DIALS = True
except ImportError:
    HAS_DIALS = False

# Use fabio as fallback for CBF reading
import fabio


@dataclass
class DiffractionImage:
    """Container for diffraction image data and metadata."""
    
    data: np.ndarray
    """2D array of pixel intensities"""
    
    header: dict[str, Any]
    """Image header/metadata"""
    
    filepath: Path
    """Path to source file"""
    
    pixel_size: tuple[float, float] | None = None
    """Pixel size in mm (x, y)"""
    
    wavelength: float | None = None
    """X-ray wavelength in Angstroms"""
    
    detector_distance: float | None = None
    """Sample-detector distance in mm"""
    
    beam_center: tuple[float, float] | None = None
    """Beam center position in pixels (x, y)"""


def load_cbf_file(filepath: str | Path) -> DiffractionImage:
    """
    Load a CBF (Crystallographic Binary File) into a DiffractionImage.
    
    Parameters
    ----------
    filepath : str | Path
        Path to the CBF file.
        
    Returns
    -------
    DiffractionImage
        Container with image data and metadata.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"CBF file not found: {filepath}")
    
    # Load using fabio
    img = fabio.open(str(filepath))
    
    # Extract metadata from header
    header = dict(img.header)
    
    # Parse common CBF header fields
    pixel_size = _parse_pixel_size(header)
    wavelength = _parse_wavelength(header)
    detector_distance = _parse_detector_distance(header)
    beam_center = _parse_beam_center(header)
    
    return DiffractionImage(
        data=img.data.astype(np.float64),
        header=header,
        filepath=filepath,
        pixel_size=pixel_size,
        wavelength=wavelength,
        detector_distance=detector_distance,
        beam_center=beam_center,
    )


def load_cbf_file_dials(filepath: str | Path):
    """
    Load a CBF file using DIALS/dxtbx (requires DIALS installation).
    
    Parameters
    ----------
    filepath : str | Path
        Path to the CBF file.
        
    Returns
    -------
    ExperimentList
        DIALS ExperimentList containing the loaded data.
        
    Raises
    ------
    ImportError
        If DIALS is not installed.
    """
    if not HAS_DIALS:
        raise ImportError(
            "DIALS is not installed. Install DIALS from https://dials.github.io/installation.html "
            "or use load_cbf_file() for basic functionality."
        )
    
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"CBF file not found: {filepath}")
    
    return ExperimentListFactory.from_filenames([str(filepath)])


def _parse_pixel_size(header: dict) -> tuple[float, float] | None:
    """Extract pixel size from CBF header."""
    # Common header keys for pixel size
    for key in ["Pixel_size", "pixel_size"]:
        if key in header:
            # Format: "0.000172 m x 0.000172 m" or similar
            try:
                val = header[key]
                parts = val.replace("m", "").replace("x", " ").split()
                if len(parts) >= 2:
                    x = float(parts[0]) * 1000  # Convert to mm
                    y = float(parts[1]) * 1000
                    return (x, y)
            except (ValueError, AttributeError):
                pass
    return None


def _parse_wavelength(header: dict) -> float | None:
    """Extract wavelength from CBF header."""
    for key in ["Wavelength", "wavelength", "X-ray_wavelength"]:
        if key in header:
            try:
                val = header[key]
                # Remove units like "A" or "Angstrom"
                if isinstance(val, str):
                    val = val.replace("A", "").replace("angstrom", "").strip()
                return float(val)
            except (ValueError, AttributeError):
                pass
    return None


def _parse_detector_distance(header: dict) -> float | None:
    """Extract detector distance from CBF header."""
    for key in ["Detector_distance", "detector_distance", "Distance"]:
        if key in header:
            try:
                val = header[key]
                if isinstance(val, str):
                    # Format might be "0.15 m" or similar
                    val = val.replace("m", "").strip()
                    dist = float(val)
                    # Convert to mm if seems to be in meters
                    if dist < 10:
                        dist *= 1000
                    return dist
                return float(val)
            except (ValueError, AttributeError):
                pass
    return None


def _parse_beam_center(header: dict) -> tuple[float, float] | None:
    """Extract beam center from CBF header."""
    for key in ["Beam_xy", "beam_center", "Beam_center"]:
        if key in header:
            try:
                val = header[key]
                if isinstance(val, str):
                    # Format: "(1024.5, 1024.5) pixels" or similar
                    val = val.replace("(", "").replace(")", "")
                    val = val.replace("pixels", "").replace("pixel", "")
                    parts = val.split(",")
                    if len(parts) >= 2:
                        return (float(parts[0].strip()), float(parts[1].strip()))
            except (ValueError, AttributeError):
                pass
    return None


def print_image_info(image: DiffractionImage) -> None:
    """
    Print summary information about a diffraction image.
    
    Parameters
    ----------
    image : DiffractionImage
        Loaded diffraction image.
    """
    print(f"\n{'='*50}")
    print("DIFFRACTION IMAGE INFO")
    print(f"{'='*50}")
    print(f"File: {image.filepath.name}")
    print(f"Image shape: {image.data.shape}")
    print(f"Data type: {image.data.dtype}")
    print(f"Intensity range: {image.data.min():.1f} to {image.data.max():.1f}")
    print(f"Mean intensity: {image.data.mean():.1f}")
    
    if image.pixel_size:
        print(f"Pixel size: {image.pixel_size[0]:.6f} x {image.pixel_size[1]:.6f} mm")
    if image.wavelength:
        print(f"Wavelength: {image.wavelength:.5f} Å")
    if image.detector_distance:
        print(f"Detector distance: {image.detector_distance:.1f} mm")
    if image.beam_center:
        print(f"Beam center: ({image.beam_center[0]:.1f}, {image.beam_center[1]:.1f}) pixels")
    
    print(f"\nHeader keys: {list(image.header.keys())[:10]}...")
    print(f"{'='*50}")


def print_experiment_info(experiments) -> None:
    """
    Print summary information about a DIALS ExperimentList.
    
    Parameters
    ----------
    experiments : ExperimentList
        DIALS ExperimentList to summarize.
    """
    if not HAS_DIALS:
        print("DIALS not available. Use print_image_info() instead.")
        return
        
    print(f"Number of experiments: {len(experiments)}")
    
    for i, exp in enumerate(experiments):
        print(f"\n--- Experiment {i} ---")
        
        if exp.detector is not None:
            detector = exp.detector
            print(f"Detector: {len(detector)} panel(s)")
            for j, panel in enumerate(detector):
                size = panel.get_image_size()
                pixel_size = panel.get_pixel_size()
                print(f"  Panel {j}: {size[0]}x{size[1]} pixels, "
                      f"pixel size: {pixel_size[0]:.4f}x{pixel_size[1]:.4f} mm")
        
        if exp.beam is not None:
            wavelength = exp.beam.get_wavelength()
            print(f"Beam wavelength: {wavelength:.4f} Å")
        
        if exp.goniometer is not None:
            axis = exp.goniometer.get_rotation_axis()
            print(f"Rotation axis: ({axis[0]:.4f}, {axis[1]:.4f}, {axis[2]:.4f})")
        
        if exp.scan is not None:
            osc_range = exp.scan.get_oscillation_range()
            print(f"Oscillation range: {osc_range[0]:.2f}° to {osc_range[1]:.2f}°")
            print(f"Number of images: {exp.scan.get_num_images()}")
        
        if exp.imageset is not None:
            print(f"Images in set: {len(exp.imageset)}")
