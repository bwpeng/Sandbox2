# Image Text Translator

Read the text in a picture and translate it into another language.

The text is recognised with a **CRNN** (CNN + BiLSTM + CTC) — the standard
deep-learning architecture for reading a line of text from an image — that is
**trained on real-life-style picture data** kept in [`training_data/`](training_data).
The recognised text is then translated into the language of your choice
(default: **Spanish**).

```
  picture ──► CRNN text recogniser ──► recognised text ──► translator ──► translation
             (trained on training_data/)                  (deep-translator / offline)
```

## How it works

1. **Pattern recognition (OCR).** A convolutional network learns the visual
   patterns of glyphs from thousands of labelled pictures; a bidirectional LSTM
   models how characters follow one another; a CTC head aligns the prediction to
   the label without needing per-character boxes. See `ittranslator/model.py`.
2. **Training data.** Hand-labelling real photos is the usual bottleneck, so the
   shipped data is *synthesised to imitate real-life captures* — words rendered
   onto noisy photographic backgrounds with random lighting, blur, rotation and
   sensor noise (`ittranslator/synth.py`). You can also drop your own labelled
   photos into `training_data/` (see its README).
3. **Translation.** Recognised text is translated via `deep-translator` (free
   Google backend, no API key), with optional offline backends as fallbacks
   (`ittranslator/translator.py`).

## Install

```bash
pip install -r requirements.txt
# torch CPU build:
#   pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Quick start

```bash
# 1. Generate the training pictures (already included, regenerate/grow anytime)
python generate_training_data.py --count 300

# 2. Train the recogniser (writes models/crnn.pt)
python train.py --epochs 80

# 3. Translate the text in a picture
python translate_image.py examples/station.png --target es
```

Example output:

```
Image:              examples/station.png
Recognised text:    'Station'  (via crnn)
Translated (es):    'Estación'  (via deep)
```

Translate into other languages with `--target` (ISO-639-1 codes):

```bash
python translate_image.py examples/library.png --target fr   # French
python translate_image.py examples/hotel.png   --target de   # German
python translate_image.py examples/hospital.png --target ja  # Japanese
```

## Command-line options

`translate_image.py`:

| flag             | default | meaning                                            |
|------------------|---------|----------------------------------------------------|
| `image`          | —       | path to the input picture                          |
| `--target`, `-t` | `es`    | target language (ISO-639-1)                         |
| `--source`, `-s` | `auto`  | source language                                    |
| `--ocr`          | `auto`  | `crnn`, `tesseract`, `easyocr`, or `auto`          |
| `--translator`   | `auto`  | `deep`, `argos`, `offline`, or `auto`              |
| `--model-path`   | `models/crnn.pt` | trained checkpoint to load                |

The `auto` OCR mode uses the trained CRNN when a checkpoint exists and otherwise
falls back to a general-purpose engine (Tesseract / EasyOCR) if installed — handy
for full-page, multi-line photos.

## Project layout

```
.
├── translate_image.py          # main CLI: picture -> recognise -> translate
├── train.py                    # train the CRNN on training_data/
├── generate_training_data.py   # synthesise real-life-style training pictures
├── ittranslator/               # the package
│   ├── config.py               # charset, image size, hyper-parameters
│   ├── synth.py                # training-image generator
│   ├── dataset.py              # load labelled pictures for training
│   ├── model.py                # CRNN (CNN + BiLSTM + CTC)
│   ├── trainer.py              # training loop
│   ├── decode.py               # CTC greedy decoding
│   ├── ocr.py                  # inference + fallback OCR backends
│   └── translator.py           # translation backends
├── training_data/              # labelled pictures the model trains on
│   ├── labels.csv
│   └── images/
├── examples/                   # sample pictures to try
└── tests/
```

## Tests

```bash
python tests/test_pipeline.py        # or: python -m pytest tests/
```

## Notes & limitations

- The CRNN is intended for clear, **single-line** text similar to the training
  data. The included sample model trains in a few minutes on CPU and reaches
  ~60% exact-match on deliberately noisy synthetic data; train longer or on more
  data (including your own photos) for better accuracy. For dense, multi-line
  scene photos, install `easyocr` or `pytesseract` and pass `--ocr easyocr`.
- `deep-translator` needs network access. With no network and no `argostranslate`
  installed, the translator falls back to a small built-in dictionary that covers
  the sample vocabulary so the demo still runs.

---

## Also in this repository

**[`health-tracker/`](health-tracker)** — Pulse, a front-end-only React demo of
a cross-platform health tracker interface (activity rings, charts, food and
sleep logging). Independent of the translator above; see its own README to run
it.
