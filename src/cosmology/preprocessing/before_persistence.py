from dataclasses import dataclass

import healpy as hp
import numpy as np

from config import PreprocessConfig

@dataclass(frozen=True, eq=False)
class ProcessedMap:
    values: np.ndarray     
    mask: np.ndarray        
    nside: int
    mu: float             
    sigma: float

def process(raw_map: np.ndarray, cfg: PreprocessConfig, mask: np.ndarray | None = None) -> ProcessedMap:
    raw_map = np.asarray(raw_map, dtype=np.float64)
    nside_in = hp.npix2nside(raw_map.size)
    if cfg.nside > nside_in:
        raise ValueError(f"output nside {cfg.nside} > input nside {nside_in}")

    valid_in = _valid_pixels(raw_map, mask)
    filled = np.where(valid_in, raw_map, raw_map[valid_in].mean())

    smoothed_map = _smooth_and_resample(filled, cfg)
    full_sky = bool(valid_in.all())
    if full_sky:
        keep = np.ones(smoothed_map.size, dtype=bool)
    else:
        m_mask = _smooth_and_resample(valid_in.astype(np.float64), cfg)
        keep = m_mask >= cfg.mask_level
        if not keep.any():
            raise ValueError("mask removes every pixel at this scale")

    mu = float(smoothed_map[keep].mean())
    sigma = float(smoothed_map[keep].std(ddof=1))
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"degenerate field: sigma = {sigma}")
    values = (smoothed_map - mu) / sigma if cfg.standardize else smoothed_map

    return ProcessedMap(values, keep, cfg.nside, mu, sigma)


def _valid_pixels(raw: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    valid = np.isfinite(raw) & (raw != hp.UNSEEN)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != raw.shape:
            raise ValueError(f"mask shape {mask.shape} != map shape {raw.shape}")
        valid &= mask
    if not valid.any():
        raise ValueError("no valid pixels")
    return valid

def _fwhm_rad(fwhm_arcmin: float) -> float:
    return np.radians(fwhm_arcmin / 60.0)

def _smooth_and_resample(map_in: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    nside = cfg.nside
    fwhm = cfg.fwhm
    lmax = cfg.lmax
    if cfg.order == "degrade_then_smooth":
        if hp.npix2nside(map_in.size) != nside:
            map_in = hp.ud_grade(map_in, nside, pess=cfg.pessimistic)

    avg = map_in.mean()
    alm = hp.map2alm(map_in - avg, lmax=lmax, iter=cfg.iter, pol=False)
    alm = hp.smoothalm(alm, fwhm=_fwhm_rad(fwhm), pol=False, inplace=False)
    return hp.alm2map(alm, nside, lmax=lmax, pol=False) + avg

