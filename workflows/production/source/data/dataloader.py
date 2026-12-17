# data/dataloader.py
import numpy as np
import rasterio as rio
from rasterio.windows import Window
import torch
from torch.utils.data import Dataset
from utils.dist_matrix import load_band_mapping

def compute_tiles(width, height, tile=512, overlap=64):
    xs = list(range(0, width, tile - overlap))
    ys = list(range(0, height, tile - overlap))
    if xs and xs[-1] + tile > width:  xs[-1] = max(0, width - tile)
    if ys and ys[-1] + tile > height: ys[-1] = max(0, height - tile)
    for y in ys:
        for x in xs:
            yield Window(x, y, min(tile, width - x), min(tile, height - y))

class PaleoTiles(Dataset):
    def __init__(self, label_tif, sea_mask_tif, band_map_csv,
                 input_tif, modern_lc_tif=None,           # <<< multiband inputs here
                 c_in=12, alpha0=0.2, cap_obs=10., tile=512, overlap=64,
                 dirichlet_prior=1.0, dirichlet_beta=0.6,
                 dirichlet_alpha_min=1.0, dirichlet_alpha_max=6.0,
                 climate_mean=None, climate_std=None,
                 augment=False):
        self.augment = augment
        self.label_tif = label_tif
        self.sea_tif = sea_mask_tif
        self.input_tif = input_tif
        self.band_map = load_band_mapping(band_map_csv)
        self.C = len(self.band_map)
        self.alpha0 = alpha0
        self.cap_obs = cap_obs
        self.modern_lc_tif = modern_lc_tif
        self.c_in = c_in
        self.dirichlet_prior = dirichlet_prior
        self.dirichlet_beta = dirichlet_beta
        self.dirichlet_alpha_min = dirichlet_alpha_min
        self.dirichlet_alpha_max = dirichlet_alpha_max
        self.climate_mean = None
        self.climate_std = None

        if climate_mean is not None and climate_std is not None:
            self.climate_mean = np.asarray(climate_mean, dtype=np.float32).reshape(-1, 1, 1)
            self.climate_std = np.asarray(climate_std, dtype=np.float32).reshape(-1, 1, 1)
            assert self.climate_mean.shape[0] == self.c_in
            assert self.climate_std.shape[0] == self.c_in

        assert self.dirichlet_alpha_min > 0, "Dirichlet alpha min must be positive"
        assert self.dirichlet_alpha_max >= self.dirichlet_alpha_min, "Dirichlet alpha max must be >= min"

        # shape/alignment
        from affine import Affine

        def _affine_allclose(a: Affine, b: Affine, atol=1e-9):
            A = np.array(a.to_gdal(), dtype=float)  # (6,) [a,b,c,d,e,f]
            B = np.array(b.to_gdal(), dtype=float)
            return np.allclose(A, B, atol=atol)

        with rio.open(self.label_tif) as L, rio.open(self.input_tif) as X, rio.open(self.sea_tif) as S:
            assert (L.width, L.height) == (X.width, X.height) == (S.width, S.height), "Raster sizes differ"
            assert str(L.crs) == str(X.crs) == str(S.crs), "CRS differ"
            assert _affine_allclose(L.transform, X.transform, 1e-9), f"Label vs Input transform differ:\n{L.transform}\n{X.transform}"
            assert _affine_allclose(L.transform, S.transform, 1e-9), f"Label vs Sea transform differ:\n{L.transform}\n{S.transform}"
            self.width, self.height = L.width, L.height
        
        if self.modern_lc_tif is not None:
            with rio.open(self.modern_lc_tif) as M:
                assert (M.width, M.height) == (self.width, self.height)
                assert str(M.crs) == str(L.crs)


        all_windows = list(compute_tiles(self.width, self.height, tile, overlap))
        
        # Pre-filter: remove tiles that are mostly ocean/empty
        self.windows = []
        min_land_frac = 0.05  # at least 5% land pixels
        with rio.open(self.sea_tif) as S, rio.open(self.label_tif) as L:
            for win in all_windows:
                sea = S.read(1, window=win)
                land = (sea == 0).sum()
                total = sea.size
                if land / total >= min_land_frac:
                    # also check if there are any observer votes
                    obs = L.read(self.C + 1, window=win)
                    if obs.sum() > 0:
                        self.windows.append(win)
        
        print(f"  Tiles: {len(all_windows)} total → {len(self.windows)} with data "
              f"({100*len(self.windows)/len(all_windows):.0f}%)")

    def __len__(self): return len(self.windows)

    def __getitem__(self, i):
        win = self.windows[i]

        # ---- inputs: continuous bands from multiband input_tif ----
        with rio.open(self.input_tif) as X:
            x = X.read(indexes=list(range(1, self.c_in + 1)),
                    window=win).astype(np.float32)   # [C_in,H,W]

        # handle nodata on input
        NODATA = 214748368
        nodata_mask = (x == NODATA)
        x[nodata_mask] = np.nan

        eps = 1e-6
        # If global climate stats are provided, use them consistently for all tiles.
        if self.climate_mean is not None and self.climate_std is not None:
            std = np.where(self.climate_std < eps, 1.0, self.climate_std)
            x = (x - self.climate_mean) / (std + eps)
        else:
            # Fallback for backwards compatibility.
            mean = np.nanmean(x, axis=(1, 2), keepdims=True)
            std = np.nanstd(x, axis=(1, 2), keepdims=True)
            mean = np.where(np.isnan(mean), 0.0, mean)
            std = np.where(std < eps, 1.0, std)
            x = (x - mean) / (std + eps)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        # ---- optional modern landcover (categorical) ----
        modern_lc = None
        if getattr(self, "modern_lc_tif", None) is not None:
            with rio.open(self.modern_lc_tif) as M:
                lc = M.read(1, window=win).astype(np.float32)   # [H,W]
                lc_nodata = M.nodata
                if lc_nodata is not None:
                    lc[lc == lc_nodata] = -1.0
            modern_lc = lc[None, ...]   # [1,H,W]
            x = np.concatenate([x, modern_lc], axis=0)  # now [C_in+1,H,W]

        # ---- labels: votes and obs mask ----
        with rio.open(self.label_tif) as L:
            votes = L.read(range(1, self.C + 1), window=win).astype(np.float32)  # [C,H,W]
            obs_mask = L.read(self.C + 1, window=win).astype(np.uint8)          # [H,W]

        # ---- sea mask: 1 = water, 0 = land (as you confirmed) ----
        with rio.open(self.sea_tif) as S:
            sea = S.read(1, window=win).astype(np.uint8)         # 1 = water, 0 = land
        land = (sea == 0).astype(np.uint8)                       # 1 = land, 0 = water

        # ---- votes → soft targets ----
        alpha_params = votes + self.alpha0
        denom = np.clip(alpha_params.sum(axis=0, keepdims=True), 1e-6, None)
        y_soft = alpha_params / denom

        # dirichlet pseudo-counts encode observer confidence
        dirichlet_alpha = 1.0 + (self.dirichlet_beta * votes)
        dirichlet_alpha = np.clip(dirichlet_alpha,
                                  self.dirichlet_alpha_min,
                                  self.dirichlet_alpha_max)

        # observer weights
        w_obs = np.clip(votes.sum(axis=0), 0, self.cap_obs).astype(np.float32)

        # ---- robust obs_mask polarity (still auto-detect via overlap with votes) ----
        has_votes = (w_obs > 0)

        obs_a = (obs_mask > 0)
        obs_b = (obs_mask == 0)

        overlap_a = int((obs_a & has_votes).sum())
        overlap_b = int((obs_b & has_votes).sum())

        obs_ok = obs_a if overlap_a >= overlap_b else obs_b

        # training mask: observed *and* land
        train_mask = ((obs_ok) & (land > 0)).astype(np.uint8)

        # NOTE: np.copy() on all arrays prevents read-only tensor errors
        # when rasterio returns memory-mapped (non-writable) buffers.
        sample = {
            "x": torch.from_numpy(np.ascontiguousarray(x)),
            "y_soft": torch.from_numpy(np.ascontiguousarray(y_soft)),
            "alpha": torch.from_numpy(np.ascontiguousarray(dirichlet_alpha.astype(np.float32))),
            "mask": torch.from_numpy(np.ascontiguousarray(train_mask)).float(),
            "w_obs": torch.from_numpy(np.ascontiguousarray(w_obs)).float(),
            "land": torch.from_numpy(np.ascontiguousarray(land)).float(),
        }
        if modern_lc is not None:
            sample["modern_lc"] = torch.from_numpy(np.ascontiguousarray(modern_lc))

        # ---- data augmentation (random flips + 90° rotations) ----
        if self.augment:
            import random
            # random horizontal flip
            if random.random() > 0.5:
                sample = {k: v.flip(-1) if isinstance(v, torch.Tensor) else v
                          for k, v in sample.items()}
            # random vertical flip
            if random.random() > 0.5:
                sample = {k: v.flip(-2) if isinstance(v, torch.Tensor) else v
                          for k, v in sample.items()}
            # random 90° rotation (0, 1, 2, or 3 times)
            k_rot = random.randint(0, 3)
            if k_rot > 0:
                sample = {k: torch.rot90(v, k_rot, [-2, -1]) if isinstance(v, torch.Tensor) else v
                          for k, v in sample.items()}

        # Ensure all tensors are contiguous (flip/rot90 return views)
        sample = {k: v.contiguous() if isinstance(v, torch.Tensor) else v
                  for k, v in sample.items()}

        return sample
