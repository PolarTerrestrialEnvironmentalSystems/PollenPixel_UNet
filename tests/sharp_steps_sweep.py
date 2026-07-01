"""
Quick experiment utility to sweep steps needed for good sharpening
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

sharp_steps = [80, 100, 120]


def sweep_sharp_steps(test_steps = sharp_steps):
    """
    Runs short overfit loops for each sharpening steps.
    """
    results = []
    for step_value in test_steps:
        print("\n============================")
        print(f"Sharpening sweep run with steps={step_value}:")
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
            lambdas=(1.0, 0.0, 0.0, 0.0), 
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
            sharpen_steps=step_value,
            center = (128,128)
        )
        results.append((step_value, final_loss, accuracy, dist_pen, confidence, entropy))
        print(f"Final loss: {final_loss:.4f}")

    print("\n===== Step sweep summary =====")
    for step_value, final_loss, accuracy, dist_pen, confidence, entropy in results:
        print(f"steps={step_value} -> final loss {final_loss:.4f} | acc {accuracy:.4f} | dist_pen {dist_pen:.4f} | conf {confidence:.4f} | entropy {entropy:.4f}")


if __name__ == "__main__":
    sweep_sharp_steps()
