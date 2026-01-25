# deconv3d.py
# 3D Richardson–Lucy deconvolution helper for (Z,Y,X) volumes

from __future__ import annotations
import numpy as np
from skimage.restoration import richardson_lucy


def make_gaussian_psf_3d(
    shape: tuple[int, int, int] = (17, 17, 17),
    sigma_z: float = 2.0,
    sigma_xy: float = 1.2,
) -> np.ndarray:
    """
    Create an anisotropic 3D Gaussian PSF with given shape and sigmas.

    shape:    (Z, Y, X)
    sigma_z:  std-dev along Z (pixels)
    sigma_xy: std-dev along X and Y (pixels)
    """
    z_size, y_size, x_size = shape
    z = np.arange(z_size) - z_size // 2
    y = np.arange(y_size) - y_size // 2
    x = np.arange(x_size) - x_size // 2
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")

    psf = np.exp(
        -(Z**2 / (2 * sigma_z**2) + (Y**2 + X**2) / (2 * sigma_xy**2))
    )
    psf /= psf.sum()
    return psf.astype("float32")


def deconvolve_3d_volume(
    volume_zyx: np.ndarray,
    n_iter: int = 8,
    psf_shape: tuple[int, int, int] = (17, 17, 17),
    sigma_z: float = 2.0,
    sigma_xy: float = 1.2,
) -> np.ndarray:
    """
    Run 3D Richardson-Lucy deconvolution on a single (Z,Y,X) volume.

    - Normalizes to [0,1] for stability
    - Uses skimage.richardson_lucy with clip=True
    - Rescales back to the original intensity range and dtype

    volume_zyx: (Z,Y,X), uint16/float/whatever
    """
    if volume_zyx.ndim != 3:
        raise ValueError(f"Expected 3D volume (Z,Y,X), got {volume_zyx.shape}")

    orig_dtype = volume_zyx.dtype
    vol_f = volume_zyx.astype("float32", copy=False)

    # Normalize to [0,1] to keep RL stable
    vmin = float(vol_f.min())
    vol_f -= vmin
    vmax = float(vol_f.max())
    if vmax <= 0:
        # flat / empty image, nothing to do
        return volume_zyx.copy()

    vol_norm = vol_f / vmax

    # PSF
    psf_zyx = make_gaussian_psf_3d(psf_shape, sigma_z, sigma_xy)

    # RL
    deconv_norm = richardson_lucy(vol_norm, psf_zyx, num_iter=n_iter, clip=True)

    # Rescale back
    deconv_f = deconv_norm * vmax + vmin

    if np.issubdtype(orig_dtype, np.integer):
        info = np.iinfo(orig_dtype)
        deconv_f = np.clip(deconv_f, info.min, info.max)
        deconv_out = deconv_f.astype(orig_dtype)
    else:
        deconv_out = deconv_f.astype(orig_dtype)

    return deconv_out
