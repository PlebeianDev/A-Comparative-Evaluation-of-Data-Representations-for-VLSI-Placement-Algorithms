# Reproducibility supplement

This supplement reproduces the performance results in *A Comparative Evaluation
of Data Representations for VLSI Placement Algorithms* from the 1,344 accepted
measurements. It contains 144 global placement runs and 400 runs each for
Tetris, Abacus, and FBM.

The `data/` directory contains the original measurement CSVs and environment
JSON files. The JSON files record the experimental schedule, seed, CPU settings,
thread settings, software versions, and benchmark command for each source run.
`manifest.json` lists the inputs and their SHA-256 checksums. The analysis
checks those checksums, the expected run counts, and the placement validity
fields before generating results.

## Reproduce the results

From the repository root, run the following commands with Python 3.14.
The scripts use the archived measurements and the bundled source code.
Reproducing the results requires neither benchmark downloads nor new runs.
To collect fresh measurements for any experiment below, first follow the
[benchmark download and preparation instructions](../benchmarks/README.md).
The benchmark files are not included in this repository.

```bash
cd reproducibility
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python build_final_results.py
python prepare_section5_data.py
python analyze_global_placement_pairs.py
python reproduce_controlled_legalizer_tables.py
python reproduce_compiled_tetris_table.py
python reproduce_threading_table.py
python render_section5_figures.py
```

The scripts write the following files to `reproducibility/generated/`.
Before repeating the full sequence, move any existing `generated/` directory
aside. The table reproduction scripts protect existing CSV files from being
overwritten.

- `*_final_raw.csv`, `*_final_summary.csv`, and `*_final_comparisons.csv`
  contain the consolidated measurements, descriptive statistics, per-design
  ratios, and workload geometric means.
- `table5_validity.csv`, `table6_shared_kernel.csv`, and
  `table7_workload_ratios.csv` provide the values for the original Results
  tables. Table 5 expresses CV as a percentage. Table 7 uses the runtime
  columns. The memory columns provide the values for the runtime--memory
  trade-off figure.
- `absolute_results.csv` provides the values for the revised
  per-design runtime and RSS tables. The comparison configuration is the one
  with the highest workload-level geometric mean runtime speedup.
- `global_placement_paired_analysis.csv` reports paired effects, approximate
  95% confidence intervals, and the geometric mean of per-design ratios of
  medians, with and without `newblue4`. It also reports the direct hybrid
  comparison using only complete blocks. The script checks the original
  randomized schedules and averages within designs before weighting the
  designs equally. Positive paired percentages favor the comparison
  configuration. The intervals describe uncertainty on the tested designs.
- `legalization_paired_analysis.csv` reproduces Table 16. It compares the two fastest configurations
  in Table 7 for each legalizer using the same paired method. Each comparison
  uses 50 complete blocks across ten designs. Positive percentages favor the
  comparison configuration. Run `build_final_results.py` before
  `analyze_global_placement_pairs.py` to generate both paired analyses.
- `legalizer_input_ablation.csv` and `abacus_preparation_crossover.csv`
  reproduce Tables 9 and 10 from the archived records in
  `data/controlled_legalizers/`. The script checks the schedules, placement
  digests, candidate counts, derived measurements, and archived summaries.
  Table 9 uses the run that recorded runtime and RSS together. Table 10
  uses the 36-run Abacus crossover.
- `compiled_tetris_table.csv` reproduces Table 11 from the 12 Cython pilot
  runs, with incremental peak RSS in decimal MB.
- `threading_pilot_table.csv` reproduces the one- and four-thread pilot
  results in Table 17. The script recomputes phase-summed runtime and incremental
  algorithm-phase RSS from the 66 raw runs, checks the paired blocks and
  archived summaries, and exports values at manuscript precision.
- `kernel_speedups.csv` covers all eight configurations and supplies the
  kernel speedups discussed in the Results. `placement_quality.json` reports
  the final HPWL and overflow comparisons and the displacement and candidate
  count checks used in the Results.
- `section5_data.json` supplies the plot inputs. The PNG files in `figures/`
  reproduce the non-kernel phase breakdown, runtime speedup heatmap,
  runtime versus algorithmic work plots, and runtime--memory trade-off
  plots. Font and rendering versions may affect the exact raster output.

Tables 1–4 and Figure 1 describe the methods, configurations, benchmark inputs,
and environment. The scripts reproduce the data for Tables 5–17 and
regenerate the performance plots in Figures 4–7.

Runtime is the per-run sum of construction, preprocessing, conversion,
kernel, and write-back. Algorithm-phase incremental peak RSS is the cumulative
peak at the end of the algorithm boundary minus the pre-parsing RSS baseline,
floored at zero. Equation 4 divides this increment by the movable-cell count.
The full-process column uses the later peak, which includes validation and
placement serialization when it was enabled. The absolute-results tables use
decimal MB. The ratios use per-design medians followed by a geometric mean
across designs.

## Controlled legalizer comparisons

To collect new measurements, prepare the legalization inputs, install the
dependencies from `../requirements.txt` and run
`python representation_ablation.py` from this directory. Add `--crossover`
for the six preparation/input combinations on the two Abacus designs.
See `--help` for the available controls. Reproducing the tables from the
archived records requires no benchmark executions.

## Threading pilot

The original records for the two pilot runs are in `data/threading/`. Each
run directory contains the raw JSON Lines records, environment JSON, per-design
summary, and completion count. These runs are separate from the 1,344
observations in the main comparison.

For the full pilot, prepare `adaptec2` and `adaptec4` for global placement
and `ibm06_mpl6_placed` and `adaptec3_replace_global` for legalization.
Use the benchmark environment from
`../requirements.txt` and run `python threading_pilot.py` from this directory.
The runner requires the downloaded benchmark inputs and access to four
distinct physical cores on Linux. See `python threading_pilot.py --help` for
design selection, repetition count, and CPU affinity options. New runs go
under `generated/threading_pilot/`. Reproducing the table from the archived
records requires no benchmark executions.

## Cython Tetris pilot

Run `python reproduce_compiled_tetris_table.py` from this directory to
regenerate Table 11 as `generated/compiled_tetris_table.csv` from the 12
archived measurements. The script checks the paired schedule and placement
outputs and recomputes the summary. It requires only the Python standard
library. The archived `by_design.csv` also provides paired speedups and
module import times. The recorded build time is in `environment.json`.

For new measurements, prepare `ibm06_mpl6_placed` and `adaptec1_replace_global`.
Use Linux with Python 3.14, a C compiler and
development headers matching that Python installation. From
`reproducibility/`, run:

```bash
python3.14 -m venv .venv-cython
source .venv-cython/bin/activate
python -m pip install -r requirements-cython.txt
python compiled_tetris.py
```

The runner builds the extension from the bundled Tetris source and writes
the 12 measurements under `generated/compiled_tetris/`. Add `--smoke` for
a single matched pair on `ibm06` only, `--cpu` to select an available CPU if
CPU 14 is unavailable, or `--include-dir` to specify the directory
containing `Python.h` if the headers are installed outside the standard path.
