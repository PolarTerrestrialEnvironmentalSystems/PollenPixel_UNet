"""Manifest-ordered categorical inputs shared by training and inference."""
import numpy as np
def validate_class_codes(codes):
    result = [str(int(c)) for c in codes]
    if len(set(result)) != len(result): raise ValueError("Duplicate class codes")
    return result

INPUT_ENCODING = 'one_hot_v1'


def input_class_order(classes, extra_input_class_codes=None):
    """Keep output order, appending explicitly configured input-only categories."""
    classes = validate_class_codes(classes)
    extra = validate_class_codes(extra_input_class_codes) if extra_input_class_codes else []
    return classes + [code for code in extra if code not in classes]


def input_schema(classes, *, specialist=False, extra_input_class_codes=None):
    """Input categories may include modern-map classes absent from output labels."""
    classes = validate_class_codes(classes)
    input_classes = input_class_order(classes, extra_input_class_codes)
    layout = ['climate:12', 'modern:' + str(len(input_classes))]
    if not specialist:
        layout.append('previous:' + str(len(input_classes)))
    return {'input_encoding': INPUT_ENCODING, 'classes': classes,
            'input_classes': input_classes,
            'input_only_classes': [c for c in input_classes if c not in classes],
            'n_input_bands': 12 + (1 if specialist else 2) * len(input_classes),
            'input_layout': layout}


def input_policy(*, previous_mode, conf_gate, tf_end, modern_influence,
                 modern_band_scale, prev_band_scale):
    """Persist the effective inference preprocessing, not just tensor shapes."""
    return dict(previous_mode=previous_mode, conf_gate=float(conf_gate),
                tf_end=float(tf_end), modern_influence=float(modern_influence),
                modern_band_scale=float(modern_band_scale), prev_band_scale=float(prev_band_scale))


def encode_landcover(codes, classes, *, valid_mask=None):
    """Encode H,W codes as K,H,W float32. Missing/water pixels are zeros.

    -1, 255 and nonfinite values denote missing data. Other unknown land codes
    fail explicitly. Class zero, when in the vocabulary, is a valid category.
    """
    classes = validate_class_codes(classes)
    codes = np.asarray(codes)
    if codes.ndim != 2:
        raise ValueError('Land-cover codes must be a two-dimensional raster tile')
    valid = np.ones(codes.shape, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    if valid.shape != codes.shape:
        raise ValueError('Land-cover validity mask has a different shape')
    valid = valid & np.isfinite(codes) & (codes != -1) & (codes != 255)
    known = np.isin(codes, [int(code) for code in classes])
    unknown = np.unique(codes[valid & ~known])
    if unknown.size:
        raise ValueError(f'Unknown land-cover input codes on land: {unknown.tolist()}')
    return np.stack([(codes == int(code)) & valid for code in classes]).astype(np.float32)


def inspect_landcover_raster(path, sea_path, classes):
    """Scan the whole raster and report every unconfigured class on land."""
    import rasterio as rio
    from utils.raster_grid import assert_aligned
    classes = validate_class_codes(classes)
    known = [int(code) for code in classes]
    unknown = set()
    observed = set()
    counts = {}
    with rio.open(path) as src, rio.open(sea_path) as sea:
        assert_aligned(src, sea)
        for _, window in src.block_windows(1):
            values = src.read(1, window=window).astype(np.float32)
            valid = (sea.read(1, window=window) == 0) & np.isfinite(values)
            valid &= (values != -1) & (values != 255)
            if src.nodata is not None:
                valid &= values != src.nodata
            codes, frequencies = np.unique(values[valid], return_counts=True)
            for code, count in zip(codes, frequencies):
                key = str(int(code)) if float(code).is_integer() else str(float(code))
                counts[key] = counts.get(key, 0) + int(count)
            observed.update(codes.tolist())
            unknown.update(codes[~np.isin(codes, known)].tolist())
    return {'classes_on_land': sorted(observed), 'input_classes': classes,
            'class_pixel_counts': counts, 'unknown_classes': sorted(unknown),
            'status': 'failed' if unknown else 'passed'}


def validate_landcover_raster(path, sea_path, classes):
    report = inspect_landcover_raster(path, sea_path, classes)
    if report['unknown_classes']:
        raise ValueError(f"Unknown land-cover input codes on land: {report['unknown_classes']}. "
                         'Full raster scanned; input codes must belong to the configured input vocabulary. Review the class mapping or explicit input-only categories.')
    return report


def prepare_previous(previous, confidence, modern, *, classes, mode='chain', conf_gate=0.5,
                     teacher_forcing_ratio=0.0, modern_influence=1.0, valid_mask=None,
                     extra_input_class_codes=None):
    """Blend category vectors, preserving raw codes outside this helper.

    Missing confidence skips gating. One valid map supplies its full vector;
    two missing maps yield zeros. Neutral mode always yields a zero block.
    """
    classes = input_class_order(classes, extra_input_class_codes)
    modern_categories = encode_landcover(modern, classes, valid_mask=valid_mask)
    if mode == 'neutral':
        return np.zeros_like(modern_categories)
    if mode != 'chain':
        raise ValueError('previous mode must be chain or neutral')
    previous_categories = encode_landcover(previous, classes, valid_mask=valid_mask)
    modern_valid = modern_categories.sum(axis=0) > 0
    previous_valid = previous_categories.sum(axis=0) > 0
    both = modern_valid & previous_valid
    result = previous_categories.copy()
    influence = float(np.clip(modern_influence, 0, 1))
    if confidence is not None:
        confidence = np.asarray(confidence)
        if confidence.shape != modern_valid.shape:
            raise ValueError('Previous confidence has a different shape')
        low = (~np.isfinite(confidence)) | (confidence < conf_gate)
        gate = np.where(low & both, influence, 0.0).astype(np.float32)
        result = (1-gate[None])*result + gate[None]*modern_categories
    forcing = float(np.clip(teacher_forcing_ratio, 0, 1))*influence
    blend = np.where(both, forcing, 0.0).astype(np.float32)
    result = (1-blend[None])*result + blend[None]*modern_categories
    return np.where((modern_valid & ~previous_valid)[None], modern_categories, result).astype(np.float32)


def landcover_channels(modern, previous, confidence, *, classes, modern_band_scale=1.0,
                       prev_band_scale=1.0, extra_input_class_codes=None, **policy):
    """Encode/blend first, then scale; modern K channels precede previous K."""
    scales = np.asarray([modern_band_scale, prev_band_scale], dtype=float)
    if not np.isfinite(scales).all() or np.any((scales < 0) | (scales > 2)):
        raise ValueError('Categorical input scales must be finite and in 0..2')
    classes = input_class_order(classes, extra_input_class_codes)
    modern_categories = encode_landcover(modern, classes, valid_mask=policy.get('valid_mask'))
    previous_categories = prepare_previous(previous, confidence, modern, classes=classes, **policy)
    return np.concatenate([modern_categories*modern_band_scale,
                           previous_categories*prev_band_scale], axis=0)
