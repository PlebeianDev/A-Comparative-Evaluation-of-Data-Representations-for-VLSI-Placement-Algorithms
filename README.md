# A Comparative Evaluation of Data Representations for VLSI Placement Algorithms

This repository contains the implementations and measurements used to
compare NumPy, Pandas and Polars in one global placement workload and three
legalization algorithms: Tetris, Abacus and FBM.

The experiment code generates raw CSV measurements, environment
metadata, terminal logs and placement outputs. The [reproducibility
supplement](reproducibility/README.md) contains the 1,344 accepted runs,
their environment records, and the scripts that regenerate the paper's
performance tables and figures.

## Setup

To reproduce the published tables and performance plots from the archived
measurements, follow the [reproduction instructions](reproducibility/README.md#reproduce-the-results).
To collect new benchmark measurements, run the commands below from the
repository root on Linux with Python 3.14. Download and prepare the
[benchmark inputs](benchmarks/README.md) before running the benchmarks.
The repository includes the archived measurements, so reproducing the
tables and plots requires no benchmark downloads.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

Global placement:

```bash
python src/replace/benchmark.py --benchmarks benchmarks/replace
```

Tetris, Abacus and FBM legalization:

```bash
python src/tetris/benchmark.py --benchmarks benchmarks/legalization
python src/abacus/benchmark.py --benchmarks benchmarks/legalization
python src/fbm/benchmark.py --benchmarks benchmarks/legalization
```

Use `--designs`, `--implementations`, `--repetitions`, `--no-warmup` and
`--no-write-placements` to run a smaller selection. For example:

```bash
python src/tetris/benchmark.py \
  --benchmarks benchmarks/legalization \
  --designs ibm01_mpl6_placed \
  --implementations shared_numpy \
  --repetitions 1 \
  --no-warmup
```

Results are written under `results/<algorithm>` and placements under
`outputs/<algorithm>`. Every filename includes a timestamp, so earlier runs are
not overwritten.

## Tests

```bash
(cd src/replace && python -m unittest -v test_replace.py)
(cd src/tetris && python -m unittest -v test_tetris.py)
(cd src/abacus && python -m unittest -v test_abacus.py)
(cd src/fbm && python -m unittest -v test_fbm.py)
```

## Benchmarks

Download the ISPD 2005 and 2006 designs for global placement and the
ICCAD 2004 IBM designs for legalization. See the [benchmark guide](benchmarks/README.md)
for the source links, directory names and initial placements required by
each workload.

## Citation

If you use this code or its experimental design, please cite:

Kranas, G. K., Kariotis, K., Loukopoulos, T., and Dadaliaris, A. N. (2027).
[A Comparative Evaluation of Data Representations for VLSI Placement Algorithms](https://www.mdpi.com/2079-9292/16/1/223).
*Electronics*, 16(1), 223. https://doi.org/10.3390/electronics0004783006

## License

The source code in `src/` and the Python scripts in `reproducibility/` are
licensed under the [GNU General Public License, version 3](LICENSE)
(GPL-3.0-only). Anyone distributing the software or a modified version must comply with GPLv3, including its requirements for providing the corresponding source code.

The experimental data and separately downloaded benchmarks are outside the scope of this
software license. Third-party benchmarks remain subject to their original
terms. See [Benchmark sources](benchmarks/README.md) for attribution and
download links.
