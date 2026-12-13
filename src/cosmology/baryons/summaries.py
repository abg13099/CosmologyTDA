import numpy as np

def response(summary_nbody: np.ndarray, summary_hydro: np.ndarray, param_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    param_values = np.asarray(param_values)
    if len(np.unique(param_values)) != len(param_values):
        raise ValueError(f"param_values must be distinct, got {param_values}")
    order = np.argsort(param_values)
    param_values, summary_hydro = param_values[order], summary_hydro[order]
    delta_s = summary_hydro - summary_nbody
    slope = np.gradient(delta_s, np.log(param_values), axis=0)
    return delta_s, slope
