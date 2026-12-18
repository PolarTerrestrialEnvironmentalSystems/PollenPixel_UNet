"""Frozen independent snapshot design; standard library only."""
AGES = [2000, 5000, 10000, 15000, 20000]
SERIES = ['normal', 'large_basins']
MODEL = 'D_swept_onehot'
STEPS = 1500
PROJECT = '/albedo/work/projects/p_landcoverUNET/unet'
NORMAL = PROJECT + '/data/observer_labels_corrected_20261210'
REDUCED = PROJECT + '/data/observer_labels_large_basins_20261216'


def modern_influence(age):
    if age <= 14000:
        return 1.
    if age >= 60000:
        return .1
    return max(.1, min(1., 1. - (age - 14000) / 46000 * .9))
