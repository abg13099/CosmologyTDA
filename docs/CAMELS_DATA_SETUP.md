# Getting CAMELS Data

1. Go to the [CAMELS Data Access](https://camels.readthedocs.io/en/latest/data_access.html) page and open the public **URL** portal.
2. Grab one test pair (z = 0 is `snapshot_090.hdf5`). Each hydro run has an N-body (dark matter only) twin in the sibling folder named `<suite>_DM`:
   - hydro: `Sims` -> `IllustrisTNG` -> `L25n256` -> `CV` -> `CV_0` -> `snapshot_090.hdf5`
   - N-body: `Sims` -> `IllustrisTNG_DM` -> `L25n256` -> `CV` -> `CV_0` -> `snapshot_090.hdf5`
3. Drop them here, mirroring the portal layout (this is what `CamelsConfig` expects):
   - `data/raw/IllustrisTNG/L25n256/CV/CV_0/snapshot_090.hdf5`
   - `data/raw/IllustrisTNG_DM/L25n256/CV/CV_0/snapshot_090.hdf5`
4. Install dependencies from the repo root:
   ```bash
   pip install -e .
   ```
