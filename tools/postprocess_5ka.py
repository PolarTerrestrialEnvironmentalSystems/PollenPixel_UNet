"""Reproduce the 5 ka final export using the archived masks and policy kernel."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'workflows/map_postprocessing/engine'))
from single_age import sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    import rasterio as rio
    from rasterio.windows import Window
    from water_postprocess import aligned, correct_block
    folder = ROOT / 'examples/sequential_5ka_replay/data'
    manifest = json.loads((ROOT / 'provenance/sources.json').read_text(encoding='utf-8'))
    paths = [folder / 'landcover_LCov5000_raw.tif', folder / 'masks/water_mask.tif',
             folder / 'masks/land_domain.tif', folder / 'masks/label_ice_5000.tif']
    for path in paths:
        if sha(path) != manifest['files'][path.relative_to(ROOT).as_posix()]['sha256']:
            raise ValueError(f'Input changed: {path.name}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    audit = {}
    with ExitStack() as stack:
        sources = [stack.enter_context(rio.open(path)) for path in paths]
        for src in sources[1:]:
            aligned(sources[0], src)
        profile = sources[0].profile.copy()
        profile.update(compress='deflate', dtype='uint8', nodata=255)
        with rio.open(args.output, 'w', **profile) as dst:
            for row in range(0, sources[0].height, 512):
                window = Window(0, row, sources[0].width, min(512, sources[0].height - row))
                result, counts = correct_block(*(src.read(1, window=window) for src in sources))
                dst.write(result, 1, window=window)
                for key, value in counts.items():
                    audit[key] = audit.get(key, 0) + value
            try:
                dst.write_colormap(1, sources[0].colormap(1))
            except ValueError:
                pass
            dst.update_tags(policy='prescribed label ice; Natural Earth freshwater; export only')
    from single_age import compare
    compare(args.output, folder / 'landcover_LCov5000_final.tif')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
