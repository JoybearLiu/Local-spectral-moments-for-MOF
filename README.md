# Local spectral moments for gas adsorption and diffusion in metal–organic frameworks

Hongsong Feng, Xiugui Liu, and Jian Liu

This package implements local spectral moments (LSM) and element-resolved persistent homology (ERPH) for eight nitrogen and oxygen prediction tasks. It provides two ways to check the results.

- **Check the reported tables** using the performance metrics for 1,760 fits. This requires no MOF or gas-property files.
- **Recompute descriptors, train models, and evaluate predictions** using structures and properties obtained separately from the original providers. See [DATA.md](DATA.md) for links, versions, and input names.

The archive contains code, settings, documentation, checksums, and summary statistics. Keep your inputs and the generated `work/` directory private. They may contain original structures, property values, identifiers, feature arrays, indices, and predictions. To keep all working files outside the extracted package, set `LSM_WORK` to a private directory before running any commands. Use the same location throughout an experiment.

## Check the reported results

From this directory, use a fresh Python 3.13 environment. The first command needs only the standard library.

~~~bash
python -B reproduce.py --verify-only
python -m pip install -r requirements.txt
python -B reproduce.py
~~~

The last command verifies the distributed files and writes the summaries to `work/results/published/`. The reference mode reads the stored metrics and performs no fitting. In Table 3 the mean test R² is **0.808 for ERPH and 0.825 for LSM**. The difference between the unrounded means rounds to **0.017**. LSM scores higher in 69 of 80 task–split comparisons. Each task has equal weight.

| Results | Calculation in reference mode |
| --- | --- |
| Tables 1–3, S7, S8, S11 and `splits.csv` | Compute from `reference/fits.csv` and the published comparisons |
| Tables S2 and S4 | Reconstruct split sizes from the task counts and summarize cited benchmarks |
| Tables S1, S5, S9 and S10 | Copy the article's tabulated summaries |
| Tables S6 and S12 | Summarize the study's numerical checks and timings |
| Table S3 | Requires the eight local property tables |

Each row in `reference/fits.csv` describes a complete model fit. Its fields are task, method, split seed, model seed, test R², MAE, and RMSE. Errors in that file are in physical units. The article scales MAE and RMSE by 10⁷ for Henry constants, 10² for uptake and 10⁵ for diffusivities. The published baselines in Table 2 used their own test sets. Table 3 compares models trained on identical splits.

## Check the inputs and the worked example

In the commands below, replace `ASR.zip` with the path to the original CoRE MOF zip and `2STD` with the directory containing the eight spreadsheets. Both paths may be absolute. The programs read local files and never fetch third-party inputs.

~~~bash
python -B prepare.py --targets 2STD --cifs ASR.zip --check-only
python -B evaluate.py --targets 2STD
python -B prepare.py --example --cifs ASR.zip
python -B check_local.py
python -B numerics.py
~~~

The first command checks the order and values of 40,716 property observations and the contents of the 5,595 corresponding CIFs. The second writes Table S3 to `work/results/local/`. The example uses the zinc framework in the article. It checks 480 squared traces and both quartiles. For machine-specific timings, use `python -B numerics.py --benchmark`. Avoid Python's optimization flag `-O` because some checks use assertions.

## Rebuild the primary models

~~~bash
python -B prepare.py --targets 2STD --cifs ASR.zip --jobs 4
python -B evaluate.py --geometry
python -B refit.py --primary --dry-run
python -B refit.py HN lsm 23 13
~~~

The first step computes all ERPH and local features. The geometry command recalculates Tables S1 and S5. The dry run validates the inputs and partitions for 1,600 primary fits. The final command fits one 10,000-tree model and compares its test metrics with the corresponding record. Arguments are task, method, split seed, and model seed.

For the complete primary comparison, run

~~~bash
python -B refit.py --primary
python -B evaluate.py --refits
~~~

These commands can take substantial time. Feature construction caches each completed structure. Training runs sequentially and resumes from completed fits in `work/refits/`. Use a fresh working directory after changing the code, software versions, or parameters. The evaluation checks the model input fingerprints and test indices before scoring. It writes to `work/results/local/`. Missing fits cause an error. The local results use your predictions for all matched comparisons.

To compute only the 720 local columns and the cloud statistics, add `--local-only` to the first preparation command. A later full run reuses this work. To calculate the descriptor of one new ordered metal-containing structure with the direct CIF workflow, use `python -B from_cif.py example.cif`.

## Rebuild the sensitivity analyses

~~~bash
python -B prepare.py --targets 2STD --cifs ASR.zip --jobs 4 --all-variants
python -B refit.py --all --dry-run
python -B refit.py --all
python -B evaluate.py --refits --all-variants
~~~

This workflow includes the primary models and 160 additional fits for the two Henry constants. The spectral gap calculation can be expensive. Run the preparation step with `--all-variants` before using any gap or cutoff control. An ordinary preparation run writes only the primary design and the inexpensive variants. See [DATA.md](DATA.md) for the distinction between the primary and independent 10 Å calculations.

| Method | Columns | Model inputs |
| --- | ---: | --- |
| `erph` | 6,750 | ERPH alone |
| `lsm` | 7,470 | ERPH plus quartiles of three normalized second moments |
| `first`, `gap` | 7,470 | ERPH plus quartiles of first moments or smallest positive eigenvalues |
| `meanmax`, `mediqr` | 7,470 | ERPH plus second moments pooled by mean and maximum or by median and interquartile range |
| `coarse` | 7,110 | ERPH plus second moments sampled every 0.4 Å |
| `cut8`, `cut10`, `cut12` | 7,470 | ERPH plus second moments rebuilt at each cutoff |

All tasks use split seeds 23–32. The primary models use ten model seeds, 13–22. Each sensitivity model uses seed 13. The two-stage split reserves 20% of the rows and divides them equally between validation and testing. Scaling and fitting use training rows alone.

## Implementation

| File | Role |
| --- | --- |
| [lsm/inputs.py](lsm/inputs.py) | Read the original workbooks and verify the input collections |
| [lsm/erph.py](lsm/erph.py) | Build finite supercells and calculate framework Betti curves |
| [lsm/structure.py](lsm/structure.py) and [lsm/neighborhoods.py](lsm/neighborhoods.py) | Parse CIFs and identify distinct periodic metal environments |
| [lsm/moments.py](lsm/moments.py) and [lsm/spectrum.py](lsm/spectrum.py) | Calculate moment curves by incidence updates and implement the optional gap comparison |
| [lsm/model.py](lsm/model.py) | Define the split, scaling, gradient boosting, and scoring protocol |
| [evaluate.py](evaluate.py) | Aggregate reported scores or evaluate locally refitted models |
