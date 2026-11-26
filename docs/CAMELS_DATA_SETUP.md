# Getting CAMELS Data

1. Go to the [CAMELS Data Access](https://camels.readthedocs.io/en/latest/data_access.html) page and open the public **URL** portal.
2. Grab one test snapshot from `Sims` -> `IllustrisTNG` -> `CV` -> `CV_0` -> `snapshot_090.hdf5`. (z = 0 for this snapshot, and IllustrisTNG gives us both dark matter + baryonic simulations and dark matter only simulations)
3. Drop it here:
   `data/raw/IllustrisTNG/CV/CV_0/snapshot_090.hdf5`
4. Install dependencies from the repo root:
   ```bash
   pip install -e .
   ```
