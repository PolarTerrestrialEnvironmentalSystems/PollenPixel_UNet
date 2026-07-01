# Seed-basierte Label-Propagation (Baseline)

Dieses Tool ergänzt das U-Net um einen klassischen räumlichen Ansatz:

- startet bei **verlässlichen Seed-Pixeln** aus `vote_counts.tif`
- breitet Labels iterativ auf Nachbarpixel aus
- kombiniert dabei
  - Nachbarschaftssupport
  - Klima-Ähnlichkeit
  - globalen Klassenprior

Datei: `tools/propagate_labels.py`

## Idee in einem Satz

Für jedes ungelabelte Landpixel wird die wahrscheinlichste Klasse aus lokaler Umgebung + Klima-Merkmalen geschätzt und dann iterativ weiter propagiert, bis alles gefüllt ist.

## Inputs

- `--label-tif`: `vote_counts.tif` (Klassenvotes + obs-band)
- `--input-tif`: Klima-Raster (multiband)
- `--sea-mask-tif`: 1=water, 0=land
- `--band-csv`: Mapping band_index -> class_code

## Outputs

- `--out-tif`: propagierte Klassenkarte (`uint8`, nodata=255)
- optional `--out-conf-tif`: Konfidenzkarte (`float32`, 0..1)

## Wichtigste Parameter

- `--seed-confidence` (default `0.65`): Mindest-Sicherheit für Start-Seeds
- `--assign-threshold` (default `0.45`): Mindest-Konfidenz bei jeder Iteration
- `--max-iter` (default `40`): Max. Ausbreitungsrunden
- `--w-neighbor` / `--w-climate` / `--w-prior`: Gewichtung der Score-Komponenten

## Beispiel

```bash
python tools/propagate_labels.py \
  --out-tif /bioing/user/lschild/FOUNA/tgs_test/data/outputs/landcover_LCov1000_propagated.tif \
  --out-conf-tif /bioing/user/lschild/FOUNA/tgs_test/data/outputs/landcover_LCov1000_propagated_conf.tif \
  --seed-confidence 0.65 \
  --assign-threshold 0.45 \
  --max-iter 40 \
  --w-neighbor 0.60 \
  --w-climate 0.35 \
  --w-prior 0.05
```

## Praxistipps

- Mehr räumliche Glättung: `--w-neighbor` erhöhen
- Mehr datengetrieben: `--w-climate` erhöhen
- Weniger Fehlerfortpflanzung: `--seed-confidence` oder `--assign-threshold` erhöhen
- Falls zu viele Pixel ungelabelt bleiben: `--assign-threshold` senken

## Grenzen der Baseline

- vollständiges Raster kann groß sein (RAM)
- Nachbarschaft wird aktuell global berechnet (kein Out-of-core)
- als erster robuster Vergleich/Hybrid-Baustein gedacht, nicht als final optimiertes Produktionsverfahren
