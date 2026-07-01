from tests.overfit_one_tile import overfit
from config.paths import LABEL_TIF, SEA_MASK_TIF, BAND_CSV, DIST_CSV, INPUT_TIF

# (λ_ce, λ_dist, λ_focal, λ_dice[, λ_dirichlet])
DEFAULT_SWEEP = [
    (1.0, 0.0, 0.0, 0.0),           # CE only
    (1.0, 0.1, 0.0, 0.0),           # introduce mild distance penalty
    (1.0, 0.25, 0.0, 0.0),          # stronger distance penalty
    (1.0, 0.25, 0.0, 0.1),          # add dice regularization
    (1.0, 0.25, 0.0, 0.0, 0.2),     # distance + dirichlet NLL
]


def sweep_lambdas(lambdas_list=DEFAULT_SWEEP, steps=200, tile=256):
    """
    Runs several short overfit experiments over the same tile to compare lambda vectors.
    """
    results = []
    for lambdas in lambdas_list:
        print("\n============================")
        print(f"Running overfit sweep with lambdas={lambdas}")
        final_loss = overfit(
            label_tif=str(LABEL_TIF),
            sea_mask_tif=str(SEA_MASK_TIF),
            band_map_csv=str(BAND_CSV),
            dist_csv=str(DIST_CSV),
            input_tif=str(INPUT_TIF),
            steps=steps,
            tile=tile,
            lambdas=lambdas,
            shuffle=False,  # keep tile fixed for comparability
        )
        results.append((lambdas, final_loss))
        print(f"Final loss for {lambdas}: {final_loss:.4f}")

    print("\n===== Sweep summary =====")
    for lambdas, loss in results:
        print(f"lambdas={lambdas} -> final loss {loss:.4f}")


if __name__ == "__main__":
    sweep_lambdas()
