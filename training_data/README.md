# training_data

Labelled pictures used to **train the text recogniser**.

## Layout

```
training_data/
├── labels.csv      # filename,text  (ground-truth for each picture)
└── images/         # the pictures themselves (PNG)
```

`labels.csv` has two columns:

| column     | meaning                                  |
|------------|------------------------------------------|
| `filename` | image file name inside `images/`         |
| `text`     | the exact text shown in that picture     |

## Where these pictures come from

Hand-labelling thousands of real photos is the usual bottleneck for OCR, so the
samples here are **synthesised to look like real-life captures**: each word or
short phrase is rendered onto a noisy photographic background with random
lighting, blur, rotation and sensor noise (see `ittranslator/synth.py`). This is
the same data-augmentation strategy used to bootstrap production scene-text
models.

Regenerate or grow the set at any time:

```bash
python generate_training_data.py --count 400
```

## Bring your own real photos

To train on genuine photographs instead (or in addition):

1. Drop the image files into `images/`.
2. Add a row `your_photo.png,"the text in it"` to `labels.csv`.
3. Re-run `python train.py`.

Labels containing characters outside the configured charset
(`ittranslator/config.py`) are skipped automatically.
