import argparse

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from models.unet import UNet
from losses.paleo import PaleoCompositeLoss
from losses.paleo import expected_distance_loss, masked_weighted_mean
from utils.dist_matrix import load_band_mapping, load_distance_csv, build_aligned_distance
from data.dataloader import PaleoTiles
from config.paths import (
    LABEL_TIF,
    SEA_MASK_TIF,
    BAND_CSV,
    DIST_CSV,
    INPUT_TIF,
    N_INPUT_BANDS,
    MODERN_LC_TIF,
    DIRICHLET_PRIOR,
    DIRICHLET_BETA,
    DIRICHLET_ALPHA_MIN,
    DIRICHLET_ALPHA_MAX,
)


def _batch_from_dataset(ds, idx):
    sample = ds[idx]
    if sample["mask"].sum() <= 0:
        raise RuntimeError(f"Requested tile {idx} has no supervised pixels.")
    batch = {}
    for k, v in sample.items():
        if torch.is_tensor(v):
            batch[k] = v.unsqueeze(0)
        else:
            batch[k] = v
    return batch


def overfit(label_tif, 
            sea_mask_tif, 
            band_map_csv, 
            dist_csv, 
            input_tif,
            lr=3e-4, 
            steps=400, 
            tile=256, 
            lambdas=(1.0, 0.0, 0.0, 0.0), 
            shuffle=True,
            dirichlet_prior=DIRICHLET_PRIOR, 
            dirichlet_beta=DIRICHLET_BETA,
            dirichlet_alpha_min=DIRICHLET_ALPHA_MIN, 
            dirichlet_alpha_max=DIRICHLET_ALPHA_MAX,
            tile_index=None, 
            crop_size=None, 
            harden_labels=False, 
            label_temperature=1.0,
            sharpen_steps=0,
            center=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = load_band_mapping(band_map_csv)
    D = build_aligned_distance(load_distance_csv(dist_csv), classes, normalize=True)
    D = torch.tensor(D.values, dtype=torch.float32, device=device)

    ds = PaleoTiles(
        label_tif,
        sea_mask_tif,
        band_map_csv,
        input_tif=input_tif,
        modern_lc_tif=MODERN_LC_TIF,
        tile=tile,
        overlap=0,
        dirichlet_prior=dirichlet_prior,
        dirichlet_beta=dirichlet_beta,
        dirichlet_alpha_min=dirichlet_alpha_min,
        dirichlet_alpha_max=dirichlet_alpha_max,
    )

    if tile_index is not None:
        batch = _batch_from_dataset(ds, tile_index)
        n = int(batch["mask"].sum())
        print(f"using specified tile {tile_index} with supervised pixels:", n)
    else:
        loader = DataLoader(ds, batch_size=1, shuffle=shuffle, num_workers=0)
        batch = None
        for sample in loader:
            n = int(sample["mask"].sum())
            if n > 0:
                batch = sample
                print("using tile with supervised pixels:", n)
                break
        if batch is None:
            raise RuntimeError("No supervised tile found.")


    model = UNet(in_ch=N_INPUT_BANDS, classes=len(classes), base=32).to(device).train()
    loss_fn = PaleoCompositeLoss(D, lambdas=lambdas)  # lambda vector controls CE/dist/focal/dice[/dir]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)  # a bit higher LR, no WD

    x = batch["x"].to(device)
    y = batch["y_soft"].to(device)
    m = batch["mask"].to(device)
    w = batch["w_obs"].to(device)
    alpha = batch.get("alpha")
    alpha = alpha.to(device) if alpha is not None else None

    crop_cache = None

    def maybe_crop(batch_tensor):
        nonlocal crop_cache
        if crop_size is None or crop_size >= batch_tensor.shape[-1]:
            return batch_tensor
        if crop_cache is None:
            _, c, h, w = batch_tensor.shape
            size = crop_size
            mask_ref = batch["mask"][0]
            ys, xs = (mask_ref > 0).nonzero(as_tuple=True)
            if len(xs) == 0:
                if center is not None:
                    center_y, center_x = center
                else:
                    center_y = h // 2
                    center_x = w // 2
            else:
                if center is not None:
                    center_y, center_x = center
                else:
                    idx = torch.randint(0, len(xs), (1,)).item()
                    center_y = ys[idx].item()
                    center_x = xs[idx].item()
            if center is not None:
                center_y = int(min(max(0, center_y), h - 1))
                center_x = int(min(max(0, center_x), w - 1))
            top = max(0, min(center_y - size // 2, h - size))
            left = max(0, min(center_x - size // 2, w - size))
            crop_cache = (slice(top, top+size), slice(left, left+size))
        sy, sx = crop_cache
        if batch_tensor.ndim == 4:
            return batch_tensor[:, :, sy, sx]
        elif batch_tensor.ndim == 3:
            return batch_tensor[:, sy, sx]
        else:
            raise ValueError(f"Unexpected tensor ndim {batch_tensor.ndim} for cropping")

    final_loss = None
    for t in range(1, steps+1):
        opt.zero_grad()
        cropped_x = maybe_crop(x)
        logits = model(cropped_x)
        cropped_y = maybe_crop(y)
        cropped_m = maybe_crop(m)
        cropped_w = maybe_crop(w)
        cropped_alpha = maybe_crop(alpha) if alpha is not None else None
        if harden_labels:
            with torch.no_grad():
                hard_targets = torch.zeros_like(cropped_y)
                idx = cropped_y.argmax(dim=1, keepdim=True)
                hard_targets.scatter_(1, idx, 1.0)
            y_target = hard_targets
        elif sharpen_steps > 0 and t <= sharpen_steps:
            with torch.no_grad():
                label_logits = torch.log(cropped_y.clamp_min(1e-8))
                label_logits = label_logits / label_temperature
                sharpened = torch.softmax(label_logits, dim=1)
                y_target = sharpened
        elif abs(label_temperature - 1.0) > 1e-6:
            with torch.no_grad():
                label_logits = torch.log(cropped_y.clamp_min(1e-8))
                label_logits = label_logits / label_temperature
                y_target = torch.softmax(label_logits, dim=1)
        else:
            y_target = cropped_y

        loss = loss_fn(logits, y_target, cropped_m, cropped_w, alpha=cropped_alpha)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        final_loss = float(loss.item())
        if t % 50 == 0 or t == 1:
            P = F.softmax(logits.detach(), dim=1)
            pred_labels = logits.argmax(dim=1)
            target_labels = y_target.argmax(dim=1)
            accuracy = masked_weighted_mean((pred_labels == target_labels).float(), cropped_m)
            dist_pen = masked_weighted_mean(expected_distance_loss(P, y_target, D), cropped_m, cropped_w)
            confidence = masked_weighted_mean(P.max(dim=1).values, cropped_m)
            entropy = masked_weighted_mean(-(P * torch.log(P + 1e-8)).sum(dim=1), cropped_m)
            print(
                f"step {t:04d}  loss {loss.item():.4f}  acc {accuracy:.3f}  dist {dist_pen:.4f}  "
                f"conf {confidence:.3f}  ent {entropy:.3f}"
            )
    return final_loss, accuracy, dist_pen, confidence, entropy

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Overfit UNet on a single tile.")
    parser.add_argument("--tile-index", type=int, default=None,
                        help="Dataset index to overfit. Random supervised tile if omitted.")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--crop-size", type=int, default=None,
                        help="Optional crop size (< tile size) to focus training on a smaller patch.")
    parser.add_argument("--harden-labels", action="store_true",
                        help="Convert soft labels to one-hot during training (diagnostics only).")
    parser.add_argument("--label-temperature", type=float, default=1.0,
                        help="Temperature used while sharpening the soft labels.")
    parser.add_argument("--sharpen-steps", type=int, default=0,
                        help="Number of initial steps to apply label sharpening before returning to the original soft labels.")
    parser.add_argument("--center-row", type=int, default=None,
                        help="Optional fixed center row for cropping.")
    parser.add_argument("--center-col", type=int, default=None,
                        help="Optional fixed center col for cropping.")
    args = parser.parse_args()

    center = None
    if args.center_row is not None or args.center_col is not None:
        if args.center_row is None or args.center_col is None:
            parser.error("Both --center-row and --center-col must be provided together.")
        center = (args.center_row, args.center_col)

    overfit(
        label_tif=str(LABEL_TIF),
        sea_mask_tif=str(SEA_MASK_TIF),
        band_map_csv=str(BAND_CSV),
        dist_csv=str(DIST_CSV),
        input_tif=str(INPUT_TIF),
        steps=args.steps,
        lr=args.lr,
        tile=args.tile_size,
        lambdas=(1.0, 0.0, 0.0, 0.0),
        tile_index=args.tile_index,
        crop_size=args.crop_size,
        harden_labels=args.harden_labels,
        label_temperature=args.label_temperature,
        sharpen_steps=args.sharpen_steps,
        center=center,
    )
