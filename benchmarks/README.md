# Benchmark sources and setup

Download the benchmark inputs separately to run the experiments. The
[reproduction scripts](../reproducibility/README.md#reproduce-the-results)
use the archived measurements and do not require these downloads.

Use the Bookshelf format and keep the original filenames. Run the commands
below from the repository root after installing the [benchmark dependencies](../README.md#setup).

## Global placement

Download and extract the following designs into `benchmarks/replace/`,
with one directory per design.

- [ISPD 2005 Placement Contest](https://www.ispd.cc/contests/05/contest.htm)
  provides `adaptec1`, `adaptec2`, `adaptec3` and `adaptec4`.
- [ISPD 2006 Placement Contest](https://www.ispd.cc/contests/06/contest.html)
  provides `newblue4`.

For example, `benchmarks/replace/adaptec1/` should contain
`adaptec1.aux`, `adaptec1.nodes`, `adaptec1.nets`, `adaptec1.pl`,
`adaptec1.scl` and `adaptec1.wts`. The files should be directly inside
the design directory.

## Legalization

The legalizers require a global placement for each design. The `.pl` file
in each legalization directory must contain the initial coordinates for
that experiment.

### ISPD designs

Run Shared NumPy once on each of the five downloaded designs. The following
commands copy the design files and replace the copy of each `.pl` file with
the generated placement. Use a fresh output directory for this step.

```bash
python src/replace/benchmark.py --benchmarks benchmarks/replace \
  --implementations shared_numpy --repetitions 1

for design in adaptec1 adaptec2 adaptec3 adaptec4 newblue4; do
  target="benchmarks/legalization/${design}_replace_global"
  mkdir -p "$target"
  cp "benchmarks/replace/$design/$design".{aux,nodes,nets,scl,wts} "$target/"
  cp "outputs/replace/"*/"$design/${design}_replace_shared_numpy_global.pl" "$target/$design.pl"
done
```

### IBM designs

Download the IBM-MSwPins Bookshelf designs from the
[ICCAD 2004 mixed-size placement benchmarks](https://vlsicad.eecs.umich.edu/BK/ICCAD04bench/).
Use the following directories under `benchmarks/legalization/`.

- `ibm01_mpl6_placed/`
- `ibm06_mpl6_placed/`
- `ibm10_mpl6_placed/`
- `ibm14_mpl6_placed/`
- `ibm18_mpl6_placed/`

Keep the original design name in each filename. For example, the files
in `ibm06_mpl6_placed/` use the prefix `ibm06`. Obtain or generate the
initial global placement with [mPL6](https://doi.org/10.1145/1055137.1055185)
and save it as `ibm06.pl` in that directory. The benchmark download provides
the design inputs. The exact mPL6 placements used in the study are separate
inputs. Using other initial coordinates can change the legalization results.

Please cite the original benchmark suites and the placement source when
using these inputs. The files follow the
[GSRC Bookshelf placement format](https://vlsicad.eecs.umich.edu/BK/Slots/cache/vlsicad.ucsd.edu/GSRC/bookshelf/Slots/Placement/).
