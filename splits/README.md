# Dataset and splits

## Source data

Figshare brain tumor dataset (Cheng et al.), article 1512427, **version 8**: 3,064 contrast-enhanced T1 MRI slices from 233 patients, each with a tumor mask.
https://figshare.com/articles/dataset/brain_tumor_dataset/1512427

The four archives match Figshare's published MD5 checksums:

| Archive | MD5 |
|---|---|
| `brainTumorDataPublic_1-766.zip` | `74b949ad33f042e6e103523091cd1428` |
| `brainTumorDataPublic_767-1532.zip` | `7e8a875500d2c8a346f270538e29890e` |
| `brainTumorDataPublic_1533-2298.zip` | `8227bf6080cb71f15a88be8d25c79ae7` |
| `brainTumorDataPublic_2299-3064.zip` | `b378a80d6174e5317d59eb28430c6652` |

Extract each archive into a folder with the archive's name, and point `DATA_ROOT` at the parent folder. Then check the copy:

```bash
python scripts/check_data.py <DATA_ROOT>
```

This confirms that every file exists and that the label and patient ID stored in each `.mat` file match `manifest_with_splits.csv`. Fifteen images are 256×256; the rest are 512×512.

## Splits (`splits_v1_provisional`, seed 42)

| Split | Slices | Groups | Meningioma / Glioma / Pituitary |
|---|---:|---:|---|
| Train | 2,193 | 147 | 537 / 1,010 / 646 |
| Validation | 363 | 31 | 66 / 153 / 144 |
| Test | 508 | 31 | 105 / 263 / 140 |

Slices are split by group, not by image, so adjacent slices from one patient never land in different splits. Patients that share an MR number prefix are grouped together, which gives 209 groups. Within each class, groups are ordered by SHA-256(seed:group) and about 15% of them go to validation and 15% to test.

Labels in the CSVs are 1 = meningioma, 2 = glioma, 3 = pituitary; subtract 1 for zero-based model labels. Tumor masks stay inside the original `.mat` files.

`val_orientations.csv` gives a visually reviewed imaging plane (axial, coronal, sagittal) for each validation slice. See `val_orientations_provenance.md`.

## Checks

- Every slice is assigned exactly once, and every class appears in every split.
- No group, patient ID or file path is shared across splits.
- A perceptual-hash audit found 4 near-duplicate pairs that cross splits. They are still in the data and should be resolved before final reporting.

To regenerate the splits (not needed for normal use):

```bash
python scripts/create_splits.py splits/input_manifest.csv --out reproduced_splits --seed 42
```

`split_metadata.json` records the input fingerprints. The root `CHECKSUMS.sha256` is an archival checksum list for the original split handoff, not a current manifest of the whole repository or the MRI contents.
