"""
Quick experiment utility to sweep Dirichlet prior/beta settings for the per-pixel pseudo-counts.
"""
from itertools import product

from tests.overfit_one_tile import overfit
from config.paths import (
    LABEL_TIF,
    SEA_MASK_TIF,
    BAND_CSV,
    DIST_CSV,
    INPUT_TIF,
    DIRICHLET_ALPHA_MIN,
    DIRICHLET_ALPHA_MAX,
)

ALPHA_PRIOR_VALUES = [0.8, 1.0, 1.2]
BETA_VALUES = [0.4, 0.6, 0.8]


def sweep_dirichlet(alpha_priors=ALPHA_PRIOR_VALUES, betas=BETA_VALUES,
                    lambdas=(1.0, 0.1, 0.0, 0.0, 0.2),
                    steps=200, tile=256,
                    dirichlet_alpha_min=DIRICHLET_ALPHA_MIN, dirichlet_alpha_max=DIRICHLET_ALPHA_MAX):
    """
    Runs short overfit loops for each (alpha_prior, beta) combination to see how smoothing impacts training.
    """
    results = []
    for alpha_prior, beta in product(alpha_priors, betas):
        print("\n============================")
        print(f"Dirichlet sweep run with alpha_prior={alpha_prior}, beta={beta}")
        final_loss = overfit(
            label_tif=str(LABEL_TIF),
            sea_mask_tif=str(SEA_MASK_TIF),
            band_map_csv=str(BAND_CSV),
            dist_csv=str(DIST_CSV),
            input_tif=str(INPUT_TIF),
            steps=steps,
            tile=tile,
            lambdas=lambdas,
            shuffle=False,
            dirichlet_prior=alpha_prior,
            dirichlet_beta=beta,
            dirichlet_alpha_min=dirichlet_alpha_min,
            dirichlet_alpha_max=dirichlet_alpha_max,
        )
        results.append(((alpha_prior, beta), final_loss))
        print(f"Final loss: {final_loss:.4f}")

    print("\n===== Dirichlet sweep summary =====")
    for (alpha_prior, beta), loss in results:
        print(f"alpha_prior={alpha_prior}, beta={beta} -> final loss {loss:.4f}")


if __name__ == "__main__":
    sweep_dirichlet()
