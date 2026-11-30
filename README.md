# Tumor–wall interface learning for muscle-invasive bladder cancer on non-contrast MRI

Code of the model that estimates the probability of muscle-invasive bladder cancer (MIBC) from non-contrast MRI
(T2WI, DWI, ADC, unenhanced T1WI; T2WI is required).

The model has two branches. An image branch encodes axial slices and tumor-centered T2WI views with a shared
ImageNet-pretrained ConvNeXt-Tiny, pools the features over the tumor and the surrounding tissue, and aggregates the
slices of each sequence. A radiomics branch uses handcrafted features of the tumor and of the tumor–wall interface.
The two logits are added to give the patient probability.

![Framework of the model: the logits of an image branch (shared encoder, zone pooling, attention MIL, T2WI-anchored fusion) and a radiomics branch are added and give the probability of MIBC](docs/framework.png)

*Framework of the model. Zones relative to the tumor boundary: core, more than 2.7 mm inside; margin, within 2.7 mm;
peritumoral, 2.7 to 10.7 mm outside. Shells: 1, 2–4, and 4–8 voxels outside the tumor. MIL, multiple-instance learning;
PCA, principal component analysis; MLP, multilayer perceptron. All images in this figure are schematic drawings, not
patient images.*

## Repository

| Path | Content |
|---|---|
| `configs/default.json` | settings of the model and of the pipeline |
| `mibc/` | preprocessing, localizer, views and zones, radiomics, network, training, evaluation |
| `scripts/` | pipeline steps: prepare, localize, features, train, evaluate |
| `docs/DATA.md` | input format, with `docs/manifest_example.csv` |
| `tests/test_smoke.py` | end-to-end run on synthetic data |

## Installation

Python 3.12; a CUDA GPU with at least 8 GB of memory for training.

```
pip install -r requirements.txt
python tests/test_smoke.py
```

## Pipeline

Write `work/manifest.csv` as described in [docs/DATA.md](docs/DATA.md), then run the steps in order. `prepare.py`
writes the folds and the prepared images, `features.py` the radiomics features and components. `localize.py` and
`train.py` are repeated for folds 0 to 4.

```
python scripts/prepare.py  --work work
python scripts/localize.py --work work --fold 0
python scripts/features.py --work work
python scripts/train.py    --work work --fold 0 --seed 1
python scripts/evaluate.py --work work --seeds 1
```

Every script takes `--config` (default: `configs/default.json`) and documents its options with `--help`. All inputs
and outputs of the steps are read from and written to the folder given by `--work`.
