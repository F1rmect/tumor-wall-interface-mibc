# Input data

## Manifest

The pipeline reads `work/manifest.csv`, one row per patient (see `manifest_example.csv`):

| Column | Content |
|---|---|
| `index` | 0 to n - 1, in this order |
| `cohort` | data source code; folds and bootstrap samples are stratified by cohort and label |
| `public` | 1 for patients with expert T2WI contours, 0 otherwise |
| `center` | optional; enables the per-center results |
| `y` | 1 muscle-invasive (T2 or higher), 0 non-muscle-invasive (Ta, Tis, T1) |
| `age`, `sex` | years; 1 male, 0 female; leave empty if missing |
| `T2`, `DWI`, `ADC`, `T1` | one NIfTI file per sequence; leave empty if missing. T2WI is required |
| `masks` | tumor mask(s) in the physical space of T2WI, separated by `;` if several |

Convert DICOM series to NIfTI first and keep the image geometry (origin, spacing, direction), because the sequences
are related to each other in physical space. For DWI keep the highest b value; ADC maps are used as exported by the
scanner. At least 3 slices per sequence are expected.

## Masks

* Image branch: the zones come from the localizer that `scripts/localize.py` trains on the expert contours.
* Radiomics branch and tumor size: the masks of the manifest.
