from dataclasses import dataclass

import numpy as np

@dataclass(frozen=True, eq=False) 
class FisherResult: # Maybe will change
    F: np.ndarray            
    param_cov: np.ndarray    # F^{-1}
    sigma: np.ndarray        
    fom: float
    n_sims: int
    p: int
    hartlap: float

def hartlap_factor(n: int, p: int) -> float:
    if n - p - 2 <= 0:
        raise ValueError()
    return (n - p - 2) / (n - 1)

def covariance(cv: np.ndarray) -> np.ndarray:
    cv = np.asarray(cv, dtype=np.float64)
    if cv.ndim != 2:
        raise ValueError("cv must be (N, p)")
    return np.atleast_2d(np.cov(cv, rowvar=False, ddof=1))

def precision(cv: np.ndarray) -> tuple[np.ndarray, float]:
    n, p = cv.shape
    a = hartlap_factor(n, p)
    C = covariance(cv)
    cond = np.linalg.cond(C)
    if not np.isfinite(cond) or cond > 1e12:
        raise ValueError(f"covariance is (nearly) singular: cond = {cond:.2e}")
    return a * np.linalg.inv(C), a

# Could add code to help compute D later

def fisher(D: np.ndarray, cv: np.ndarray, params: tuple[str, ...] = ("Omega_m", "sigma_8")) -> FisherResult:
    D = np.atleast_2d(np.asarray(D, dtype=np.float64))
    n, p = cv.shape
    if D.shape != (len(params), p):
        raise ValueError(f"D shape {D.shape} != ({len(params)}, {p})")
    Psi, a = precision(cv)
    F = D @ Psi @ D.T
    F = 0.5 * (F + F.T) 
    param_cov = np.linalg.inv(F)
    return FisherResult(F, param_cov, np.sqrt(np.diag(param_cov)),
                        figure_of_merit(F), n, p, a)

def figure_of_merit(F: np.ndarray) -> float:
    sign, logdet = np.linalg.slogdet(F)
    if sign <= 0:
        raise ValueError()
    return float(np.exp(0.5 * logdet))


