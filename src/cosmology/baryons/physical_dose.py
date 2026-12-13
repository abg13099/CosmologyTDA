from dataclasses import replace

from config import CamelsConfig, PhysicalDoseConfig
from cosmology.datasets import load_parameter_table


def one_p_runs(cfg: PhysicalDoseConfig) -> list[tuple[CamelsConfig, float]]:
    base = CamelsConfig(suite=cfg.suite, volume=cfg.volume, dataset_type="1P",
                        realization="1P_p1_0", snapshot_name=cfg.snapshot_name)
    table = load_parameter_table(base.parameter_table_path)

    groups: dict[str, dict[str, dict[str, float]]] = {}
    for name, row in table.items():
        group, variation = name.rsplit("_", 1)
        groups.setdefault(group, {})[variation] = row

    varied = {}
    for group, rows in groups.items():
        columns = [c for c in next(iter(rows.values())) if c != "seed"]
        changing = [c for c in columns if len({r[c] for r in rows.values()}) > 1]
        if len(changing) == 1:
            varied[changing[0]] = group

    if cfg.parameter not in varied:
        raise ValueError(f"no 1P group varies {cfg.parameter!r}; available: {sorted(varied)}")
    rows = groups[varied[cfg.parameter]]

    if len({r["seed"] for r in rows.values()}) > 1:
        raise ValueError(f"{cfg.parameter} group does not share one seed; not a single-seed sweep")

    variations = cfg.variations or tuple(rows)
    missing = set(variations) - set(rows)
    if missing:
        raise ValueError(f"unknown variations {sorted(missing)}; available: {sorted(rows)}")

    runs = [
        (replace(base, realization=f"{varied[cfg.parameter]}_{v}",
                 omega_m=rows[v]["Omega0"], sigma_8=rows[v]["sigma8"]),
         rows[v][cfg.parameter])
        for v in variations
    ]
    return sorted(runs, key=lambda run: run[1])
