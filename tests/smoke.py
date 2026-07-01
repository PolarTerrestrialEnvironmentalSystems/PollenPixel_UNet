import torch
from torch.utils.data import DataLoader
from models.unet import UNet
from losses.paleo import PaleoCompositeLoss
from utils.dist_matrix import load_band_mapping, load_distance_csv, build_aligned_distance
from data.dataloader import PaleoTiles
from config.paths import (
    LABEL_TIF,
    SEA_MASK_TIF,
    BAND_CSV,
    DIST_CSV,
    INPUT_TIF,
    DIRICHLET_PRIOR,
    DIRICHLET_BETA,
    DIRICHLET_ALPHA_MIN,
    DIRICHLET_ALPHA_MAX,
)

def smoke(label_tif, sea_mask_tif, band_map_csv, dist_csv, input_tif):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = load_band_mapping(band_map_csv)
    D_df = build_aligned_distance(load_distance_csv(dist_csv), classes, normalize=True)
    D = torch.tensor(D_df.values, dtype=torch.float32, device=device)

    ds = PaleoTiles(
        label_tif,
        sea_mask_tif,
        band_map_csv,
        input_tif=input_tif,
        tile=256,
        overlap=0,
        dirichlet_prior=DIRICHLET_PRIOR,
        dirichlet_beta=DIRICHLET_BETA,
        dirichlet_alpha_min=DIRICHLET_ALPHA_MIN,
        dirichlet_alpha_max=DIRICHLET_ALPHA_MAX,
    )

    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    model = UNet(in_ch=12, classes=len(classes), base=32).to(device)
    loss_fn = PaleoCompositeLoss(D, lambdas=(1.0,0.5,0.5,0.5))

    batch = next(iter(loader))
    m = batch["mask"][0]             # [H,W]
    yo = batch["y_soft"][0]          # [C,H,W]
    wo = batch["w_obs"][0]           # [H,W]
    print("mask>0:", int(m.sum().item()),
        "obs>0:", int((wo>0).sum().item()),
        "mean observers:", float(wo[m>0].mean().item()) if m.sum()>0 else 0.0)

    x = batch["x"].to(device)
    y = batch["y_soft"].to(device)
    mask = batch["mask"].to(device)
    w_obs = batch["w_obs"].to(device)
    alpha = batch.get("alpha")
    alpha = alpha.to(device) if alpha is not None else None

    logits = model(x)
    loss = loss_fn(logits, y, mask, w_obs, alpha=alpha)
    print("OK:", logits.shape, "loss", float(loss.item()))

if __name__ == "__main__":
    smoke(
        label_tif=str(LABEL_TIF),
        sea_mask_tif=str(SEA_MASK_TIF),
        band_map_csv=str(BAND_CSV),
        dist_csv=str(DIST_CSV),
        input_tif=str(INPUT_TIF),
    )
