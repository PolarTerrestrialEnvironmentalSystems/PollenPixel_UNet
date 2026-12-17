"""Explicit, auditable adapters around the unchanged UNNUMBERED historical fit."""
import ast
import csv
import hashlib
import json
import random
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import rasterio as rio
import torch
import torch.nn.functional as F
from rasterio.windows import Window
from torch.utils.data import Dataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'source'))
from data.dataloader import compute_tiles
from categorical_inputs import landcover_channels
from temporal import temporal_consistency_loss


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + '\n', encoding='utf-8')
    tmp.replace(path)


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def mapping(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r['band_index']))
    indices = [int(r['band_index']) for r in rows]
    if indices != list(range(1, len(rows) + 1)):
        raise ValueError('Class CSV must have contiguous 1-based band_index, with mask last')
    codes = [str(int(float(r['class_code']))) for r in rows[:-1]]
    if len(set(codes)) != len(codes) or any(not 0 <= int(c) < 255 for c in codes):
        raise ValueError('Duplicate or invalid class codes')
    return codes, len(rows)


def aligned(reference, other):
    if ((reference.width, reference.height, reference.crs) != (other.width, other.height, other.crs)
            or not np.allclose(tuple(reference.transform), tuple(other.transform), atol=1e-9, rtol=0)):
        raise ValueError(f'Grid mismatch: {reference.name} / {other.name}')


def read_map(src, window):
    a = src.read(1, window=window).astype(np.float32)
    if src.nodata is not None:
        a[a == src.nodata] = -1
    return a


def normalize(x, mean, std):
    x = x.astype(np.float32)
    x[x == 214748368] = np.nan
    std = np.asarray(std, dtype=np.float32)[:, None, None]
    return np.nan_to_num((x - np.asarray(mean, dtype=np.float32)[:, None, None]) /
                         (np.where(std < 1e-6, 1, std) + 1e-6), nan=0, posinf=0, neginf=0)


def blended_scalar(modern, previous, confidence, settings, forcing):
    """Historical arithmetic, including its treatment of missing map codes."""
    result = previous.copy()
    influence = settings['modern_influence']
    if confidence is not None:
        result = np.where(confidence < settings['conf_gate'],
                          (1-influence)*result + influence*modern, result)
    ratio = float(np.clip(forcing, 0, 1))*influence
    if ratio > 0:
        result = (1-ratio)*result + ratio*modern
    return result.astype(np.float32)


def categories(modern, previous, confidence, land, settings, input_classes, forcing):
    if settings['encoding'] == 'scalar':
        prev = blended_scalar(modern, previous, confidence, settings, forcing)
        return np.stack([modern*settings['modern_band_scale'], prev*settings['prev_band_scale']])
    return landcover_channels(modern, previous, confidence, classes=input_classes,
        modern_band_scale=settings['modern_band_scale'], prev_band_scale=settings['prev_band_scale'],
        mode='chain', conf_gate=settings['conf_gate'], teacher_forcing_ratio=forcing,
        modern_influence=settings['modern_influence'], valid_mask=land)


def redistribute(votes, distance, temperature):
    # Identical orientation to the modern helper: source j -> destination i.
    weights = torch.softmax(-torch.as_tensor(distance, dtype=votes.dtype)/temperature, dim=0)
    return torch.einsum('ij,jhw->ihw', weights, votes)


class Tiles(Dataset):
    def __init__(self, plan, spec, windows=None, augment=True, **options):
        self.plan, self.settings = plan, spec['settings']
        self.classes = plan['classes']
        self.windows = [Window(*w) for w in (windows if windows is not None else plan['windows'])]
        self.augment = augment
        self.teacher_forcing_ratio = options.get('teacher_forcing_ratio', self.settings['tf_start'])
        self.raw_codes, self.obs_band = mapping(plan['inputs']['mapping'])
        self.vote_bands = [self.raw_codes.index(c)+1 for c in self.classes]

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        p, settings, win = self.plan['inputs'], self.settings, self.windows[i]
        with rio.open(p['environment']) as src:
            climate = normalize(src.read(list(range(1, 13)), window=win), self.plan['mean'], self.plan['std'])
        maps = {}
        for key in ['modern', 'previous', 'confidence']:
            with rio.open(p[key]) as src:
                maps[key] = read_map(src, win)
        with rio.open(p['water']) as src:
            land = src.read(1, window=win) == 0
        with rio.open(p['ice']) as src:
            ice = src.read(1, window=win)
        if np.any(land & ~np.isin(ice, [0, 1])):
            raise ValueError('Unknown ice on land')
        with rio.open(p['labels']) as src:
            votes = src.read(self.vote_bands, window=win).astype(np.float32)
            observed = src.read(self.obs_band, window=win)
        if not np.isfinite(votes).all() or (votes < 0).any():
            raise ValueError('Invalid observer votes')
        obs_ok = observed > 0 if self.plan['observation_positive'] else observed == 0
        mask = obs_ok & land & (ice == 0) & (votes.sum(0) > 0)
        raw = torch.from_numpy(votes.copy())
        target_votes = redistribute(raw, self.plan['distance'], settings['temperature']) if settings['smoothing'] else raw
        targets = target_votes + .05
        targets /= targets.sum(0, keepdim=True).clamp_min(1e-6)
        cats = categories(maps['modern'], maps['previous'], maps['confidence'], land,
                          settings, self.plan['input_classes'], self.teacher_forcing_ratio)
        # Preserve the original nondifferentiable comparison against the BLENDED scalar.
        previous_legacy = blended_scalar(maps['modern'], maps['previous'], maps['confidence'],
                                        settings, self.teacher_forcing_ratio)
        result = {'x': torch.from_numpy(np.concatenate([climate, cats])), 'y_soft': targets,
                  'alpha': torch.from_numpy(np.clip(1+.4*votes, .8, 6)),
                  'votes': raw, 'mask': torch.from_numpy(mask.astype(np.float32)),
                  'w_obs': torch.from_numpy(np.clip(votes.sum(0), 0, 10)),
                  'ice_free': torch.from_numpy((ice != 1).astype(np.float32)),
                  'prev_lc': torch.from_numpy(previous_legacy[None]),
                  'raw_prev_lc': torch.from_numpy(maps['previous'][None]),
                  'prev_conf': torch.from_numpy(maps['confidence'][None])}
        h, w = mask.shape
        pad = (0, self.plan['tile']-w, 0, self.plan['tile']-h)
        if any(pad):
            result = {k: F.pad(v, pad, value=-1 if k in ('prev_lc','raw_prev_lc','prev_conf') else 0)
                      for k,v in result.items()}
        if self.augment:
            if random.random() > .5:
                result = {k:v.flip(-1) for k,v in result.items()}
            if random.random() > .5:
                result = {k:v.flip(-2) for k,v in result.items()}
            rotation = random.randint(0, 3)
            if rotation:
                result = {k:torch.rot90(v, rotation, [-2,-1]) for k,v in result.items()}
        return {k:v.contiguous() for k,v in result.items()}


def adapted_source(path, differentiable):
    """Guarded AST changes, with unchanged source retained and hashed separately."""
    tree = ast.parse(Path(path).read_text(encoding='utf-8-sig'))
    fit = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'train_one_slice')
    main_loop = [n for n in fit.body if isinstance(n, ast.While)]
    if len(main_loop) != 1:
        raise ValueError('Unexpected historical loop')
    loop = main_loop[0]
    temporal = [n for n in ast.walk(loop) if isinstance(n, ast.If)
                and ast.unparse(n.test) == "lambda_temporal > 0 and 'prev_lc' in batch"]
    if len(temporal) != 1:
        raise ValueError('Unexpected historical temporal block')
    counters = {'optimizer':0, 'criterion':0, 'temporal':0}
    class Adapt(ast.NodeTransformer):
        def visit_Call(self, n):
            self.generic_visit(n)
            if ast.unparse(n.func) == 'torch.optim.AdamW':
                kw = next(k for k in n.keywords if k.arg == 'weight_decay')
                kw.value = ast.Name(id='EXPERIMENT_WEIGHT_DECAY', ctx=ast.Load())
                counters['optimizer'] += 1
            if ast.unparse(n.func) == 'criterion':
                n.keywords.append(ast.keyword(arg='ice_free', value=ast.parse("batch['ice_free'].to(device)", mode='eval').body))
                counters['criterion'] += 1
            return n
        def visit_If(self, n):
            if n is temporal[0] and differentiable:
                counters['temporal'] += 1
                return ast.parse('if lambda_temporal > 0:\n    loss = loss + lambda_temporal * experiment_temporal(logits, batch, mask, classes, temporal_conf_thresh)').body[0]
            return self.generic_visit(n)
    # Only mutate the main fit, not dormant specialist/ensemble branches.
    # AdamW may also occur in those branches; we require the exact historical count.
    before = len([n for n in ast.walk(fit) if isinstance(n, ast.Call) and ast.unparse(n.func)=='torch.optim.AdamW'])
    Adapt().visit(fit)
    if counters != {'optimizer':before, 'criterion':1, 'temporal':int(differentiable)} or before < 1:
        raise ValueError(f'Unexpected AST adapter counts: {counters}')
    loop.body.insert(0, ast.parse('_experiment_step_before = step').body[0])
    loop.body.append(ast.parse("if step == _experiment_step_before:\n    raise RuntimeError('No optimizer progress in an entire epoch')").body[0])
    ast.fix_missing_locations(tree)
    generated = ast.unparse(tree) + '\n'
    return compile(tree, str(path), 'exec'), generated, counters


def load_legacy(plan, spec, output):
    """Inject explicit paths; never import the broken historical paths module."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    paths = ModuleType('config.paths2')
    inp = plan['inputs']
    values = dict(BAND_CSV=Path(inp['mapping']), DIST_CSV=Path(inp['distance']),
        INPUT_TIF=Path(inp['environment']), MODERN_LC_TIF=Path(inp['modern']),
        OUT_DIR=output, OVERLAP=0, PALEO_ROOT=Path(inp['labels']).parent,
        SEA_MASK_TIF=Path(inp['water']), TILE_SIZE=plan['tile'],
        DIRICHLET_ALPHA_MAX=6., DIRICHLET_ALPHA_MIN=.8, DIRICHLET_BETA=.4)
    for k,v in values.items(): setattr(paths,k,v)
    paths.paleo_label_tif = lambda age: Path(inp['labels'])
    paths.paleo_band_csv = lambda age: Path(inp['mapping'])
    sys.modules['config.paths2'] = paths
    source = HERE/'source/train_timeslices.py'
    code, generated, counters = adapted_source(source, spec['settings']['differentiable'])
    old = ModuleType('experiment_legacy')
    old.__file__ = str(source)
    exec(code, old.__dict__)
    save(output/'adapter.json', {'source_sha256':sha(source), 'changes':counters,
         'generated_sha256':hashlib.sha256(generated.encode()).hexdigest()})
    (output/'adapted_train_timeslices.py').write_text(generated, encoding='utf-8')
    old.load_band_mapping = lambda path: plan['classes']
    old.get_previous_prediction_tif = lambda *a, **k: Path(inp['previous'])
    old.get_previous_confidence_tif = lambda *a, **k: Path(inp['confidence'])
    old.compute_or_load_climate_stats = lambda: (np.array(plan['mean'],dtype=np.float32), np.array(plan['std'],dtype=np.float32))
    old.N_INPUT_BANDS_CHAIN = 14 if spec['settings']['encoding']=='scalar' else 12+2*len(plan['input_classes'])
    old.EXPERIMENT_WEIGHT_DECAY = spec['settings']['weight_decay']
    class BoundTiles(Tiles):
        def __init__(self, **options): super().__init__(plan, spec, **options)
    old.PaleoTilesChain = BoundTiles
    original_split = old.random_split
    def split(dataset, lengths):
        from torch.utils.data import Subset
        return Subset(dataset, plan['train_indices']), Subset(dataset, plan['validation_indices'])
    old.random_split = split
    old.experiment_temporal = lambda logits,batch,mask,classes,threshold: temporal_consistency_loss(
        logits, batch['raw_prev_lc'].to(logits.device), batch['prev_conf'].to(logits.device),
        batch['votes'].to(logits.device), mask, classes, threshold)
    # Frequencies remain legacy unsmoothed soft-target frequencies in every arm.
    original_weights = old.compute_class_weights
    def weights(dataset, classes):
        scope = plan['statistics_indices']
        class Statistics:
            def __len__(self): return len(scope)
            def __getitem__(self,i):
                sample = dataset[scope[i]]
                target = sample['votes'] + .05
                sample['y_soft'] = target/target.sum(0,keepdim=True).clamp_min(1e-6)
                return sample
        augment = dataset.augment
        dataset.augment = False
        try:
            result=original_weights(Statistics(),classes)
            cw,freq,mass,total=result
            save(output/'class-statistics.json',dict(classes=classes,weights=cw.tolist(),frequencies=freq.tolist(),
                class_mass=mass.tolist(),total_weighted_mass=float(total),indices=list(scope),
                scope='fold training windows only',rare_class_ids=[i for i,f in enumerate(freq) if f<.03]))
            return result
        finally: dataset.augment = augment
    old.compute_class_weights = weights
    original_loss = old.PaleoCompositeLoss
    class IceLoss(original_loss):
        def forward(self, logits, targets, mask, weight=None, alpha=None, ice_free=None):
            # Keep full-tile legacy Dice except prescribed ice and technical padding.
            from unittest.mock import patch
            module = sys.modules[original_loss.__module__]
            dice = module.dice_loss_soft
            if ice_free is None: raise ValueError('Ice exclusion required for Dice')
            def without_ice(p,t,eps=1e-6):
                valid=ice_free[:,None].to(p.dtype)
                return dice(p*valid,t*valid,eps)
            with patch.object(module, 'dice_loss_soft', without_ice):
                result = super().forward(logits,targets,mask,weight=weight,alpha=alpha)
            if not torch.isfinite(result): raise ValueError('Nonfinite loss')
            return result
    old.PaleoCompositeLoss = IceLoss
    old.run_inference_ensemble = lambda models,year,*a,**k: output/f'DEFERRED_LCov{year}_inference'
    return old
