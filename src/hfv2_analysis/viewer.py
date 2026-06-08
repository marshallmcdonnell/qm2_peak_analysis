"""Module for visualizing diffraction data using matplotlib."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize

from hfv2_analysis.loader import DiffractionImage


def view_diffraction_image(
    image: DiffractionImage | np.ndarray,
    log_scale: bool = True,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: str = "viridis",
    figsize: tuple[int, int] = (10, 10),
    title: str | None = None,
    save_path: str | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """
    Display a diffraction image using matplotlib.
    
    Parameters
    ----------
    image : DiffractionImage | np.ndarray
        Diffraction image data (DiffractionImage object or 2D numpy array).
    log_scale : bool
        Whether to use logarithmic color scaling.
    vmin, vmax : float, optional
        Color scale limits.
    cmap : str
        Matplotlib colormap name.
    figsize : tuple
        Figure size in inches.
    title : str, optional
        Custom title for the plot.
    save_path : str, optional
        If provided, save the figure to this path.
        
    Returns
    -------
    tuple
        (fig, ax) matplotlib Figure and Axes objects.
    """
    # Handle input types
    if isinstance(image, DiffractionImage):
        data = image.data
        if title is None:
            title = f"Diffraction Image: {image.filepath.name}"
    else:
        data = image
        if title is None:
            title = "Diffraction Image"
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Determine color normalization
    if log_scale:
        # Avoid log(0) by setting minimum to 1
        plot_data = np.maximum(data, 1)
        if vmin is None:
            vmin = 1
        if vmax is None:
            vmax = np.percentile(plot_data, 99.9)
        norm = LogNorm(vmin=vmin, vmax=vmax)
    else:
        if vmin is None:
            vmin = np.percentile(data, 1)
        if vmax is None:
            vmax = np.percentile(data, 99.9)
        norm = Normalize(vmin=vmin, vmax=vmax)
    
    # Display image
    im = ax.imshow(data, cmap=cmap, norm=norm, origin="lower")
    
    # Add colorbar
    fig.colorbar(im, ax=ax, label="Intensity (counts)")
    
    # Set title and labels
    ax.set_title(title)
    ax.set_xlabel("Fast axis (pixels)")
    ax.set_ylabel("Slow axis (pixels)")
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved figure to: {save_path}")
    
    return fig, ax


def view_with_spots(
    image: DiffractionImage | np.ndarray,
    spots: np.ndarray,
    log_scale: bool = True,
    spot_size: float = 50,
    spot_color: str = "red",
    spot_alpha: float = 0.6,
    figsize: tuple[int, int] = (12, 12),
    title: str | None = None,
    save_path: str | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """
    Display diffraction image with found spots overlaid.
    
    Parameters
    ----------
    image : DiffractionImage | np.ndarray
        Diffraction image data.
    spots : np.ndarray
        Array of spot positions with shape (n, 2) or structured array with
        'row' and 'col' fields.
    log_scale : bool
        Whether to use logarithmic color scaling.
    spot_size : float
        Marker size for spots.
    spot_color : str
        Color for spot markers.
    spot_alpha : float
        Transparency for spot markers.
    figsize : tuple
        Figure size in inches.
    title : str, optional
        Custom title for the plot.
    save_path : str, optional
        If provided, save the figure to this path.
        
    Returns
    -------
    tuple
        (fig, ax) matplotlib Figure and Axes objects.
    """
    # First display the image
    fig, ax = view_diffraction_image(
        image,
        log_scale=log_scale,
        figsize=figsize,
        title=title,
    )
    
    # Extract coordinates
    if hasattr(spots, 'dtype') and spots.dtype.names is not None:
        # Structured array with named fields
        if 'col' in spots.dtype.names:
            x_coords = spots['col']
            y_coords = spots['row']
        else:
            x_coords = spots[:, 1]
            y_coords = spots[:, 0]
    elif spots.ndim == 2 and spots.shape[1] >= 2:
        # Assume (row, col) format from scipy
        y_coords = spots[:, 0]
        x_coords = spots[:, 1]
    else:
        x_coords = spots[:, 0]
        y_coords = spots[:, 1]
    
    # Plot spots
    ax.scatter(
        x_coords, y_coords,
        s=spot_size,
        facecolors="none",
        edgecolors=spot_color,
        alpha=spot_alpha,
        linewidths=1.5,
        label=f"Found spots (n={len(spots)})"
    )
    ax.legend(loc="upper right")
    
    if title is None:
        ax.set_title(f"Diffraction Image with Spots (n={len(spots)})")
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved figure to: {save_path}")
    
    return fig, ax


def plot_intensity_histogram(
    image: DiffractionImage | np.ndarray,
    bins: int = 100,
    log_y: bool = True,
    log_x: bool = False,
    figsize: tuple[int, int] = (10, 6),
) -> tuple[plt.Figure, plt.Axes]:
    """
    Plot histogram of pixel intensities.
    
    Parameters
    ----------
    image : DiffractionImage | np.ndarray
        Diffraction image data.
    bins : int
        Number of histogram bins.
    log_y : bool
        Whether to use log scale on y-axis.
    log_x : bool
        Whether to use log scale on x-axis.
    figsize : tuple
        Figure size in inches.
        
    Returns
    -------
    tuple
        (fig, ax) matplotlib Figure and Axes objects.
    """
    if isinstance(image, DiffractionImage):
        data = image.data.flatten()
    else:
        data = image.flatten()
    
    fig, ax = plt.subplots(figsize=figsize)
    
    if log_x:
        # For log x-scale, use log-spaced bins
        positive_data = data[data > 0]
        bins = np.logspace(np.log10(positive_data.min()), 
                          np.log10(positive_data.max()), bins)
        ax.set_xscale("log")
    
    ax.hist(data, bins=bins, edgecolor="black", alpha=0.7)
    ax.set_xlabel("Intensity (counts)")
    ax.set_ylabel("Frequency")
    ax.set_title("Pixel Intensity Distribution")
    
    if log_y:
        ax.set_yscale("log")
    
    # Add statistics
    stats_text = (f"Min: {data.min():.0f}\n"
                  f"Max: {data.max():.0f}\n"
                  f"Mean: {data.mean():.1f}\n"
                  f"Median: {np.median(data):.1f}\n"
                  f"Std: {data.std():.1f}")
    ax.text(0.95, 0.95, stats_text, transform=ax.transAxes,
            verticalalignment="top", horizontalalignment="right",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
    
    plt.tight_layout()
    
    return fig, ax


def plot_radial_profile(
    image: DiffractionImage | np.ndarray,
    center: tuple[float, float] | None = None,
    num_bins: int = 500,
    figsize: tuple[int, int] = (10, 6),
) -> tuple[plt.Figure, plt.Axes, np.ndarray, np.ndarray]:
    """
    Plot radial intensity profile (azimuthal average).
    
    Parameters
    ----------
    image : DiffractionImage | np.ndarray
        Diffraction image data.
    center : tuple, optional
        Center point (x, y). If None, uses image center or beam center.
    num_bins : int
        Number of radial bins.
    figsize : tuple
        Figure size in inches.
        
    Returns
    -------
    tuple
        (fig, ax, radii, profile) - Figure, Axes, radii array, and profile values.
    """
    if isinstance(image, DiffractionImage):
        data = image.data
        if center is None and image.beam_center is not None:
            center = image.beam_center
    else:
        data = image
    
    if center is None:
        center = (data.shape[1] / 2, data.shape[0] / 2)
    
    # Create coordinate arrays
    y, x = np.ogrid[:data.shape[0], :data.shape[1]]
    r = np.sqrt((x - center[0])**2 + (y - center[1])**2)
    
    # Calculate radial profile
    r_int = r.astype(int)
    max_r = min(r_int.max(), num_bins)
    
    radii = np.arange(max_r)
    profile = np.array([data[r_int == i].mean() for i in radii])
    
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(radii, profile)
    ax.set_xlabel("Radius (pixels)")
    ax.set_ylabel("Mean intensity")
    ax.set_title(f"Radial Profile (center: {center[0]:.1f}, {center[1]:.1f})")
    ax.set_xlim(0, max_r)
    
    plt.tight_layout()
    
    return fig, ax, radii, profile
