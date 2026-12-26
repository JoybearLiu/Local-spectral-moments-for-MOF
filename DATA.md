# Data access and provenance

## Obtain the inputs directly from the providers

Use the original providers' access conditions and licenses. This package supplies no CIFs, property workbooks, sample lists, per-structure descriptors, split assignments, or test predictions. The public example is identified by its CSD refcode WIRMOB in the article and Table S1. Its coordinates must be read from a locally supplied CIF.

1. **Crystal structures.** Obtain [CoRE MOF 2019 on Zenodo](https://doi.org/10.5281/zenodo.3370144). Choose the all-solvent-removed release `2019-04-11-ASR-public.zip`. Pass the intact archive or its extracted CIF directory to `--cifs`. Keep the original filenames and file contents. The database is described by [Chung et al., J. Chem. Eng. Data 64, 5985–5998 (2019)](https://doi.org/10.1021/acs.jced.9b00835).
2. **Simulated properties.** Obtain the eight Excel workbooks in [mofScripts/2STD in the MOF-O2N2 repository](https://github.com/ibarisorhan/MOF-O2N2/tree/db0569ff86ca50f610e3aa0a202f45cf0b6f5187/mofScripts/2STD). The link pins the revision used for the input checks. Pass the directory containing those files to `--targets`. The simulations were reported by Orhan, Daglar, Keskin, Le, and Babarao, “Prediction of O₂/N₂ selectivity in metal–organic frameworks via high-throughput computational screening and machine learning,” *ACS Applied Materials & Interfaces* **14**, 736–749 (2022).

| Task | Property | Workbook | Rows |
| --- | --- | --- | ---: |
| HN | N₂ Henry constant | `HenrysconstantN2.xlsx` | 4,745 |
| HO | O₂ Henry constant | `HenrysconstantO2.xlsx` | 5,031 |
| UN | N₂ uptake | `N2uptakemolkg.xlsx` | 5,126 |
| UO | O₂ uptake | `O2uptakemolkg.xlsx` | 5,253 |
| DN | N₂ self-diffusivity at 1 bar | `SelfdiffusionofN2cm2s.xlsx` | 5,061 |
| DO | O₂ self-diffusivity at 1 bar | `SelfdiffusionofO2cm2s.xlsx` | 5,221 |
| IN | N₂ self-diffusivity at infinite dilution | `SelfdiffusionofN2cm2sinfDilute.xlsx` | 5,187 |
| IO | O₂ self-diffusivity at infinite dilution | `SelfdiffusionofO2cm2sinfDilute.xlsx` | 5,092 |

Henry constants are in mol kg⁻¹ Pa⁻¹, uptake in mol kg⁻¹, and diffusivities in cm² s⁻¹. Preserve the original rows and units. The reader uses `MOFRefcodes` and the column named after the workbook stem on the active sheet. Existing local text exports are also accepted when the workbook is absent. The two files must share the workbook stem and have suffixes `.id` and `.label`, one entry per line in the original order.

## Check the input collections

~~~bash
python -B prepare.py --targets /path/to/2STD --cifs /path/to/2019-04-11-ASR-public.zip --check-only
~~~

The reader verifies the count, uniqueness of refcodes, finite target values, and a single checksum for each complete ordered task. It then checks the full collection of 5,595 required CIFs against one joint digest. A mismatch stops preparation. Check the release, file contents, ordering, and units before continuing. The package contains no file of individual structure hashes.

The sorted union of identifiers determines the structure order in the local design. Each task keeps its own workbook order for splitting. A task's row map links those rows to the shared design. All arrays with sample information are created in the user's private working directory.

## Computation and numerical precision

ERPH has 6,750 columns in group, degree, and radius order. The nine groups are the eight element groups in Table S1 followed by all atoms. The three degrees use 250 radii from 0 to 24.9 Å at 0.1 Å intervals.

The local block has 720 columns in channel, quartile, degree, and radius order. The carbon, potential-donor, and heavy-atom channels use a 10 Å cutoff. In each channel every distinct metal environment contributes once. For each cloud with V vertices, the code evaluates tr(Lₖ²)/V for k = 0, 1, 2 at 40 radii from 0 to 7.8 Å. The two quartiles use linear interpolation at zero-based position (m−1)p over m representatives. The design concatenates ERPH and the local block in single precision.

The primary calculation preserves the coordinate conventions of the original extraction batches. The initial batches covered the Henry tasks and oxygen uptake. They use explicit non-fused sums and batched lattice translations. The final batch uses the parser's Cartesian coordinates and individual translations. In `lsm/structure.py`, fixed intermediate precision for the cell angles approximates the rounding of the original geometry software. These choices were checked against the original geometries independently of the property values. The code prints a joint digest for each complete feature block. Small numerical differences can change nearly degenerate alpha triangulations and some tree splits across platforms.

For the cutoff study, `cut8`, `cut10`, and `cut12` all use the same independent direct CIF calculation. Use `cut10` as their matched reference. In the study that calculation changed at least one local feature for 1,285 of 5,121 Henry structures relative to the primary procedure. The separate 10 Å result is reported in Table S11. The primary 10 Å model uses `lsm`.

## Method and benchmark sources

- Framework features follow [Chen, Chen, and Wei, J. Mater. Chem. A 13, 9292–9303 (2025)](https://doi.org/10.1039/D4TA08877H). Published ERPH values use the 10% test column of their Table 2.
- Periodic neighborhoods and equivalence follow [Khaemba, Chen, and Wei, arXiv:2610.17056v1](https://arxiv.org/abs/2610.17056v1). The local descriptors in this study use ordinary combinatorial Laplacians.
- Source scores follow Table 1 and Scratch and ITT scores follow Table S6 in [Chen et al., Science Advances 12, eaee8016 (2026)](https://doi.org/10.1126/sciadv.aee8016). These are literature comparisons. The package trains the matched ERPH and LSM models and their stated controls.

Please cite the article and the original sources relevant to your analysis. The original providers govern access to and reuse of their datasets. Do not add downloaded inputs or generated working files to the public archive.
