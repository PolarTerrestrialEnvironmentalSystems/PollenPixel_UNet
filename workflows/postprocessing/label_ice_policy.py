"""Age-specific prescribed label ice. Code only; no work occurs on import."""
import csv
from pathlib import Path

RULE = 'class 220 has positive raw votes strictly greater than every other class; no ties'


def label_schema(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: int(row['band_index']))
    if [int(row['band_index']) for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError('Label CSV must have contiguous 1-based band indexes')
    if not rows or rows[-1]['class_code'].strip().lower() != 'mask':
        raise ValueError('Label CSV must end with the observation-mask band')
    codes = []
    for row in rows[:-1]:
        value = float(row['class_code'])
        if not value.is_integer() or not 0 <= value < 255:
            raise ValueError('Invalid label class code')
        codes.append(str(int(value)))
    if len(codes) != len(set(codes)) or '220' not in codes or len(codes) < 2:
        raise ValueError('Label schema must include unique class codes, including 220 and nonice')
    return codes, len(rows)


def ice_from_votes(votes, codes):
    """Use raw majority/argmax labels, with explicit ambiguity rejection.

    The historical majority convention means unique dominant class, not an
    assumed band position or an arbitrary tie-break. Observer-mask polarity is
    deliberately not used to discard prescribed label ice.
    """
    import numpy as np
    if votes.ndim != 3 or votes.shape[0] != len(codes):
        raise ValueError('Label vote bands do not match class codes')
    if not np.isfinite(votes).all() or (votes < 0).any():
        raise ValueError('Invalid raw label votes')
    ice_index = codes.index('220')
    ice = votes[ice_index]
    nonice = votes[[i for i in range(len(codes)) if i != ice_index]]
    positive = ice > 0
    dominant = positive & (ice > nonice.max(axis=0))
    ambiguous = positive & ~dominant
    if ambiguous.any():
        raise ValueError(f'{int(ambiguous.sum())} pixels contain ice votes without a unique ice majority; label-prescription assumption must be resolved')
    nonice_sum = nonice.sum(axis=0, dtype=np.float64)
    return dominant, {
        'label_ice_pixels': int(dominant.sum()),
        'label_ice_unanimous_pixels': int((dominant & (nonice_sum == 0)).sum()),
        'label_ice_mixed_but_dominant_pixels': int((dominant & (nonice_sum > 0)).sum()),
        'label_ice_not_over_half_of_all_votes_pixels': int((dominant & (ice <= nonice_sum)).sum()),
    }


def build_label_ice(labels_path, csv_path, reference, output):
    """Write a NEW binary derived mask; never stage/copy the raw label raster."""
    import numpy as np
    import rasterio as rio
    codes, observation_band = label_schema(csv_path)
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    counts = {}
    # Sequentially read the compressed source into RAM only. Random tile reads
    # over SMB are much slower; no raw label file is staged on local disk.
    with rio.io.MemoryFile(Path(labels_path).read_bytes()) as memory, memory.open() as labels:
        if ((labels.width, labels.height, labels.crs) != (reference.width, reference.height, reference.crs)
                or not np.allclose(tuple(labels.transform), tuple(reference.transform), atol=1e-9, rtol=0)):
            raise ValueError('Corrected labels do not match prediction grid')
        if labels.count != observation_band:
            raise ValueError('Corrected label band count differs from CSV')
        profile = reference.profile.copy()
        profile.update(driver='GTiff', count=1, dtype='uint8', nodata=None,
                       compress='deflate', tiled=True, blockxsize=256, blockysize=256)
        with rio.open(output, 'w', **profile) as dst:
            # Read each source tile once, including its observation band. The
            # corrected rasters use 512px pixel-interleaved tiles; iterating
            # smaller output tiles repeatedly decodes the same network blocks.
            for _, window in labels.block_windows(1):
                raw = labels.read(window=window)
                votes = raw[:observation_band - 1]
                try:
                    ice, row = ice_from_votes(votes, codes)
                except ValueError as error:
                    raise ValueError(f'{labels_path}, window {window}: {error}') from error
                observed = raw[observation_band - 1] > 0
                row['label_ice_without_positive_observer_mask_pixels'] = int((ice & ~observed).sum())
                for key, value in row.items():
                    counts[key] = counts.get(key, 0) + value
                dst.write(ice.astype('uint8'), 1, window=window)
            dst.update_tags(ice_rule=RULE, purpose='post-training label-assisted prescribed ice only',
                            observer_mask_policy='all prescribed label ice included, regardless of observation-mask value')
    return {'rule': RULE, 'raw_label_class_order': codes, 'counts': counts,
            'observation_mask_policy': 'not used to suppress prescribed label ice'}
