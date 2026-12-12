# Validation slice orientation labels

`val_orientations.csv` labels all 363 validation slices as axial, coronal, or sagittal.
The labels were assigned by visual review of the cached MRI images on 2026-11-28.
Images were reviewed individually in numbered contact sheets; patient groups were not
assumed to have a single orientation because several groups contain all three planes.

These are visual labels prepared for the project analysis, not scanner metadata.
Review them against the source images before treating orientation as a reference label.
The CSV uses the fixed validation split and can be corrected with
`scripts/label_orientation.py --cache cache/cache_256.npz`.
