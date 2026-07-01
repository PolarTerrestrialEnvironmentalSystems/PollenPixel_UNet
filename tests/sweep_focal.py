"""
Quick experiment utility to sweep lambda values for the distance based loss
"""

#load some product function
from itertools import product

#load the overfit function
from tests.overfit_one_tile import overfit
#import the paths that we have set in the config script
from config.paths import (
    LABEL_TIF,
    SEA_MASK_TIF,
    BAND_CSV,
    DIST_CSV,
    INPUT_TIF,
    DIRICHLET_BETA,
    DIRICHLET_PRIOR,
    DIRICHLET_ALPHA_MAX,
    DIRICHLET_ALPHA_MIN
)


# ALPHA_PRIOR_VALUES = [0.8, 1.0, 1.2]
# BETA_VALUES = [0.4, 0.6, 0.8]

focal_lambdas = sorted([0.05 * i for i in range(1, 5)]*2)


def sweep_lambda_focal(focal_lambdas = focal_lambdas):
    """
    Runs short overfit loops for distance lambda values.
    """
    results = []
    for lambda_value in focal_lambdas:
        print("\n============================")
        print(f"Distance lambda sweep run with lambda_dist={lambda_value}:")
        final_loss, accuracy, dist_pen, confidence, entropy = overfit(
           label_tif = str(LABEL_TIF), 
            sea_mask_tif = str(SEA_MASK_TIF), 
            band_map_csv = str(BAND_CSV), 
            dist_csv = str(DIST_CSV), 
            input_tif = str(INPUT_TIF),
            lr=3e-4, 
            steps=400, 
            #best tile
            tile=256, 
            #we're just testing CE so these stay like this
            lambdas=(1.0, 0.25, lambda_value, 0.0,0.15), 
            shuffle=True,
            #the dirichlets are set for now
            dirichlet_prior=DIRICHLET_PRIOR, 
            dirichlet_beta=DIRICHLET_BETA,
            dirichlet_alpha_min=DIRICHLET_ALPHA_MIN, 
            dirichlet_alpha_max=DIRICHLET_ALPHA_MAX,
            tile_index=None, 
            crop_size=None, 
            harden_labels=False, 
            #we keep the label temp at its preferred value
            label_temperature=0.3,
            #this is where we test the sharpening steps
            sharpen_steps=100,
            center = (128,128)
        )
        results.append((lambda_value, final_loss, accuracy, dist_pen, confidence, entropy))
        print(f"Final loss: {final_loss:.4f}")

    print("\n===== Step sweep summary =====")
    for lambda_value, final_loss, accuracy, dist_pen, confidence, entropy in results:
        print(f"lambda={lambda_value} -> final loss {final_loss:.4f} | acc {accuracy:.4f} | dist_pen {dist_pen:.4f} | conf {confidence:.4f} | entropy {entropy:.4f}")

if __name__ == "__main__":
    sweep_lambda_focal()
