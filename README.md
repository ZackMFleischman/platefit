# platefit

Bioanalytical plate analysis from the command line: fit a standard curve,
back-calculate sample concentrations, and summarise precision and accuracy —
the [SoftMax Pro](https://www.moleculardevices.com/products/microplate-readers/acquisition-and-analysis-software/softmax-pro-software)
+ [JMP](https://www.jmp.com/) workflow, scripted.

Internal research tool, not GxP: there is no validation package here. What there
is instead is numerical transparency — every reported number ships with the
quantities it was derived from (fit parameters, mean squares, effective n), so
outputs can be reconciled against the existing tools rather than taken on faith.

```
raw CSV ─┐
         ├─→ plate (well → role, nominal, group, value) ─→ standard curve ─→ back-calculation ─→ %CV / % recovery ─→ CSV + JSON
template ┘                                                                                            │
                                                                       several plates ────────────────┴─→ variance components
```

**Contents** — [Setup](#setup) · [Quickstart](#quickstart-60-seconds) ·
[Example output](#example-output) · [CLI reference](#cli-reference) ·
[Output files](#output-files) · [Input formats](#raw-data-formats) ·
[Plate template](#plate-template) · [The numbers](#the-numbers) ·
[Tests](#tests) · [Layout](#layout)

---

## Setup

Requires [Python 3.11+](https://www.python.org/downloads/). No database, no
services — it reads CSV and YAML and writes CSV and JSON.

```bash
git clone https://github.com/ZackMFleischman/platefit.git
cd platefit

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -e .                   # editable install, puts `platefit` on PATH
```

Then check it:

```console
$ platefit --version
platefit 0.1.0
```

<details>
<summary>Other ways to install</summary>

```bash
pip install -e ".[dev]"            # + pytest, for running the suite
pip install -r requirements.txt    # libraries only, no `platefit` command;
                                   # invoke as: python -m platefit ...
pipx install .                     # isolated, if you only want the CLI
```

`pip install -e .` is the one to use if you plan to touch the code — the
checkout stays live, so edits take effect without reinstalling.
[pipx](https://pipx.pypa.io/) is the tidier choice if you just want the command
on your PATH.

</details>

Dependencies, all installed for you by the commands above:
[numpy](https://numpy.org/) ≥1.26 ·
[scipy](https://scipy.org/) ≥1.11 (curve fitting, root finding) ·
[pandas](https://pandas.pydata.org/) ≥2.1 ·
[statsmodels](https://www.statsmodels.org/) ≥0.14 (the ANOVA table behind the
variance components) ·
[PyYAML](https://pyyaml.org/) ≥6.0 (plate templates).

---

## Quickstart (60 seconds)

Three synthetic plates ship in [`examples/`](examples/), generated from a known
4PL truth with a deliberate run-to-run handling bias, so both subcommands have
something real to find. From the repo root, with the venv active:

```bash
# 1. Analyse each plate on its own: curve fit → back-calculation → %CV / recovery
platefit run --data examples/plate_a.csv --template examples/template_96.yaml \
             --output results --plate-id PLATE-A
platefit run --data examples/plate_b.csv --template examples/template_96.yaml \
             --output results --plate-id PLATE-B
platefit run --data examples/plate_c.csv --template examples/template_96.yaml \
             --output results --plate-id PLATE-C

# 2. Pool them: within-run vs between-run variance, accuracy vs a reference set
platefit compare results --reference examples/reference_qc.csv --output compare
```

That is the whole workflow. On your own data, swap in your reader's CSV export
and a template describing your plate layout ([below](#plate-template)).

[`examples/make_synthetic.py`](examples/make_synthetic.py) regenerates the
plates (fixed seed — the committed files are reproducible) and documents the
truth the pipeline is expected to recover: QC levels come back at 99–101%
recovery, the deliberately out-of-range QCs flag as `above_range` /
`below_range`, and `compare` recovers the ~4% between-run bias the generator
injected.

---

## Example output

### `platefit run` — one plate

```console
$ platefit run --data examples/plate_a.csv --template examples/template_96.yaml \
               --output results --plate-id PLATE-A
plate PLATE-A  (38 assigned wells, 58 ignored)
  blank handling : subtract_mean (blank mean 0.0855)
  curve          : 4pl, weighting 1/y2, R2 0.999729, n=16, converged=True
  params         : a=0.00372655, d=3.0637, c=25.3925, b=1.20294
  calibrated range: 1.5625 - 200

Standards (back-calculated)
well group  nominal  signal  concentration  recovery_percent   status
  A1  STD1      200  2.8338        204.657           102.329 in_range
  B1  STD2      100  2.5924        104.635           104.635 in_range
  C1  STD3       50   2.129        50.2647           100.529 in_range
  D1  STD4       25  1.5337        25.3921           101.568 in_range
  E1  STD5     12.5  0.9093        12.3539           98.8311 in_range
  F1  STD6     6.25  0.4816        6.24668           99.9468 in_range
  G1  STD7    3.125  0.2287         3.0898           98.8737 in_range
  H1  STD8   1.5625  0.1039        1.52152           97.3775 in_range
  A2  STD1      200  2.8193        193.683           96.8416 in_range
  B2  STD2      100  2.5778        101.537           101.537 in_range
  C2  STD3       50  2.0715        46.7528           93.5056 in_range
  D2  STD4       25  1.5413        25.6027           102.411 in_range
  E2  STD5     12.5  0.9148        12.4426           99.5412 in_range
  F2  STD6     6.25  0.4858         6.3008           100.813 in_range
  G2  STD7    3.125  0.2337         3.1514           100.845 in_range
  H2  STD8   1.5625  0.1107        1.60998           103.039 in_range

Levels
   group  nominal  n  n_wells    mean        sd  cv_percent  recovery_percent
QC-ABOVE      800  0        2     n/a       n/a         n/a               n/a
 QC-HIGH      150  3        3 152.094   2.64815     1.74112           101.396
  QC-MID       30  3        3 30.3969  0.918293       3.021           101.323
  QC-LOW        3  2        2 3.02693 0.0662632     2.18912           100.898
QC-BELOW      0.3  0        2     n/a       n/a         n/a               n/a
 UNK-001      n/a  2        2 121.478   6.83186     5.62393               n/a
 UNK-002      n/a  2        2 22.1549   0.25536     1.15261               n/a
 UNK-003      n/a  2        2 4.49457 0.0534734     1.18973               n/a
 UNK-004      n/a  2        2 60.9058   1.64663     2.70356               n/a

Sample well status: in_range=16, above_range=2, below_range=2

Wrote:
  results/PLATE-A_wells.csv
  results/PLATE-A_levels.csv
  results/PLATE-A_standards.csv
  results/PLATE-A_results.json
```

Reading it: the 4PL converged with R² 0.9997 over 16 standard wells spanning
1.5625–200 ng/mL. QC levels inside that range recover at 100.9–101.4% with
%CV ≤ 3.1. `QC-ABOVE` (nominal 800) and `QC-BELOW` (nominal 0.3) sit outside the
calibrated range by construction: both wells of each are flagged, dropped from
the statistics (`n=0`), and still counted in `n_wells=2` so the loss is visible
rather than silent.

### `platefit compare` — across plates

```console
$ platefit compare results --reference examples/reference_qc.csv --output compare
compared 3 plate(s): PLATE-A, PLATE-B, PLATE-C
  sample wells   : 60 (12 excluded as out-of-range or missing)

Intermediate precision (%CV of the grand mean)
  group  nominal  n_plates  n_total  n_effective  grand_mean  recovery_percent  repeatability_cv_percent  between_run_cv_percent  intermediate_precision_cv_percent
QC-HIGH      150         3        9            3      149.18           99.4532                   5.99238                 2.09592                            6.34835
 QC-MID       30         3        9            3     30.3049           101.016                   2.37794                 3.67254                            4.37518
 QC-LOW        3         3        6            2     3.03184           101.061                   2.56034                 1.53258                            2.98399
UNK-001      n/a         3        6            2     120.238               n/a                   6.75115                  4.8081                            8.28829
UNK-002      n/a         3        6            2     22.1704               n/a                  0.743147                  3.1062                            3.19386
UNK-003      n/a         3        6            2     4.50824               n/a                   1.04699                 3.70722                            3.85223
UNK-004      n/a         3        6            2     60.5506               n/a                   2.43221                 3.87743                            4.57713

Accuracy vs reference
  group  reference_value reference_source  n_total  grand_mean  cv_percent  recovery_percent  bias_percent
QC-HIGH              150          nominal        9      149.18     6.26125           99.4532     -0.546784
 QC-MID               30          nominal        9     30.3049     3.97118           101.016       1.01629
 QC-LOW                3          nominal        6     3.03184      2.9042           101.061        1.0614
UNK-001              n/a          nominal        6     120.238     8.00451               n/a           n/a
UNK-002              n/a          nominal        6     22.1704     2.87594               n/a           n/a
UNK-003              n/a          nominal        6     4.50824     3.47721               n/a           n/a
UNK-004              n/a          nominal        6     60.5506     4.23595               n/a           n/a

Wrote:
  compare/compare_intermediate_precision.csv
  compare/compare_accuracy.csv
  compare/compare_per_plate_levels.csv
  compare/compare_results.json
```

The 12 excluded wells are `QC-ABOVE` and `QC-BELOW` — 2 wells each, on 3 plates.
Between-run %CV lands around 3–4% on the unknowns, which is the handling bias
the generator injected (×1.042 on plate B, ×0.963 on plate C); repeatability is
the residual well-to-well noise. `intermediate_precision_cv_percent` is the two
combined in quadrature.

---

## CLI reference

### `platefit --help`

```console
$ platefit --help
usage: platefit [-h] [--version] {run,compare} ...

Bioanalytical plate analysis: fit a standard curve, back-calculate sample
concentrations, and summarise precision and accuracy.

positional arguments:
  {run,compare}
    run          full single-plate pipeline (curve fit -> back-calculation ->
                 precision/recovery)
    compare      cross-plate intermediate precision and accuracy vs a
                 reference set

options:
  -h, --help     show this help message and exit
  --version      show program's version number and exit
```

### `platefit run --help`

```console
$ platefit run --help
usage: platefit run [-h] --data DATA --template TEMPLATE [--output OUTPUT]
                    [--curve-model {4pl,5pl,semilog}]
                    [--weighting {none,1/y,1/y2}] [--plate-id PLATE_ID]
                    [--blank-handling {subtract_mean,none}] [--quiet]

Run the full single-plate pipeline and write per-well, per-level and fit
results.

options:
  -h, --help            show this help message and exit
  --data DATA           raw signal CSV (plate grid or well/value table)
  --template TEMPLATE   plate template YAML defining well roles
  --output OUTPUT       output directory (default: .)
  --curve-model {4pl,5pl,semilog}
                        standard curve model (default: 4pl)
  --weighting {none,1/y,1/y2}
                        least-squares weighting on the response (default:
                        1/y2, as SoftMax Pro commonly defaults)
  --plate-id PLATE_ID   plate label carried into the results and used by
                        'compare' (default: template id, else the data
                        filename)
  --blank-handling {subtract_mean,none}
                        override the template: subtract the blank mean from
                        every well, or use raw signal
  --quiet               write files without printing a summary
```

### `platefit compare --help`

```console
$ platefit compare --help
usage: platefit compare [-h] [--reference REFERENCE] [--output OUTPUT]
                        [--include-out-of-range] [--quiet]
                        RESULTS [RESULTS ...]

Combine per-well results from several 'run' invocations, decompose within- and
between-run variance, and score accuracy against nominal or reference values.

positional arguments:
  RESULTS               plate result files (*_results.json or *_wells.csv)
                        and/or directories containing them

options:
  -h, --help            show this help message and exit
  --reference REFERENCE
                        CSV of reference values per group (columns: group +
                        nominal, or group + concentration)
  --output OUTPUT       output directory (default: .)
  --include-out-of-range
                        include wells flagged below/above the curve range
                        (excluded by default)
  --quiet               write files without printing a summary
```

`compare` takes any mix of result files and directories, so both of these work:

```bash
platefit compare results/ --reference nominals.csv --output compare
platefit compare results/PLATE-A_results.json results/PLATE-B_results.json --output compare
```

The reference CSV needs a `group` (or `level`) column plus either `nominal`
(declared truth) or `concentration` (measured values, averaged per group).
Levels missing from it fall back to the template nominal, and say so in `notes`.

Errors are reported on stderr with exit status 1 and no traceback:

```console
$ platefit run --data examples/plate_a.csv --template missing.yaml --output results
platefit: error: template not found: missing.yaml
```

---

## Output files

`platefit run` writes four files per plate, prefixed with the plate id:

| file | one row per | key columns |
| --- | --- | --- |
| `<id>_wells.csv` | analysed well | `well`, `role`, `group`, `nominal`, `raw_value`, `blank_offset`, `signal`, `concentration`, `status`, `inversion`, `recovery_percent` |
| `<id>_levels.csv` | replicate group | `n`, `n_wells`, `mean`, `sd`, `cv_percent`, `recovery_percent`, `bias_percent`, `min`, `max`, `notes` |
| `<id>_standards.csv` | standard well | as `wells`, restricted to standards with their back-calculated recovery |
| `<id>_results.json` | — | everything above plus the fit object and plate metadata |

```console
$ head -4 results/PLATE-A_wells.csv
plate_id,well,row,col,role,group,nominal,raw_value,blank_offset,signal,concentration,status,inversion,recovery_percent
PLATE-A,H11,H,11,blank,BLANK,,0.0858,0.08549999999999999,0.0003000000000000086,,,,
PLATE-A,H12,H,12,blank,BLANK,,0.0852,0.08549999999999999,-0.0002999999999999947,,,,
PLATE-A,A3,A,3,sample,QC-HIGH,150.0,2.8283,0.08549999999999999,2.7428,150.9497029982874,in_range,closed_form,100.6331353321916
```

CSVs carry full float precision — the console rounds for reading, the files do
not, so a spreadsheet reconciliation against SoftMax/JMP is exact.

`<id>_results.json` is the machine-readable form of the whole run:

```jsonc
{
  "platefit_version": "0.1.0",
  "generated_utc": "2026-08-13T20:12:55+00:00",
  "plate": {
    "plate_id": "PLATE-A", "assay": "Synthetic ELISA (demo)", "units": "ng/mL",
    "format": 96, "data_file": "examples/plate_a.csv",
    "template_file": "examples/template_96.yaml",
    "blank_handling": "subtract_mean",
    "blanks": { "n": 2, "mean": 0.0855, "sd": 0.000424 },
    "wells_assigned": 38, "wells_unassigned": 58
  },
  "fit": {
    "model": "4pl", "weighting": "1/y2",
    "params": { "a": 0.00372, "d": 3.0637, "c": 25.3925, "b": 1.20294 },
    "r_squared": 0.99972, "r_squared_weighted": 0.99964, "converged": true,
    "n_standards": 16, "conc_range": [1.5625, 200.0],
    "signal_range": [0.1039, 2.8338], "fitted_signal_range": [0.107, 2.8278],
    "rmse": 0.01649, "weighted_sse": 0.00347, "weight_floor": 0.1039,
    "excluded_standards": [], "notes": [],
    "residuals": [ /* per standard well */ ],
    "standards": [ /* the standards table */ ]
  },
  "levels": [ /* one object per replicate group */ ],
  "wells":  [ /* one object per analysed well */ ]
}
```

`platefit compare` writes `compare_intermediate_precision.csv`,
`compare_accuracy.csv`, `compare_per_plate_levels.csv` and
`compare_results.json`. The intermediate-precision CSV carries the full ANOVA
working, not just the summary the console prints — `df_between`, `df_within`,
`ms_between`, `ms_within`, `var_within`, `var_between`, `var_total`, the three
SDs and %CVs, `percent_variance_between`, `n_effective` and `anova_source` —
which is enough to re-derive every figure by hand.

---

## Raw data formats

Both are auto-detected, so a SoftMax-style grid export and a long table both
just work:

```csv
,1,2,3          | well,value
A,0.10,0.20,... | A1,0.10
B,0.40,0.50,... | A2,0.20
```

The grid form honours the column numbers in its header, so a partial export
starting at column 5 is read as columns 5+. The long form accepts
`well` / `wells` / `position` / `well_id` / `well_position` for the well column
and `value` / `signal` / `raw` / `raw_value` / `od` / `rfu` / `response` /
`result` / `reading` for the value column. Wells the template does not mention
are ignored and counted in the summary (the 58 above: the demo template uses
38 of 96 wells).

---

## Plate template

A 96-well layout can't live on the command line, so well roles are declared in
YAML and joined to the raw file by position. `wells` accepts single wells,
inclusive rectangular ranges (`A5-D6` or `A5:D6`), or a list mixing both.

```yaml
plate:
  id: PLATE-A
  format: 96                      # 6 / 24 / 96 / 384
  assay: Synthetic ELISA (demo)
  units: ng/mL
  blank_handling: subtract_mean   # subtract_mean | none

standards:
  - level: STD1
    nominal: 200.0
    wells: [A1, A2]
  - level: STD2
    nominal: 100.0
    wells: [B1, B2]

samples:
  - group: QC-HIGH                # a nominal makes it a QC: it gets % recovery
    nominal: 150.0
    wells: [A3, B3, C3]
  - group: UNK-001                # no nominal: %CV only
    wells: [A5, A6]

blanks:
  wells: [H11, H12]
```

[`examples/template_96.yaml`](examples/template_96.yaml) is the full annotated
version. Blanks are subtracted as a mean by default when declared, and the blank
mean, SD and n are recorded in the results either way.

---

## The numbers

### Standard curve ([`curve.py`](src/platefit/curve.py))

| model | signal from concentration | concentration from signal |
| --- | --- | --- |
| `4pl` | `d + (a - d) / (1 + (x/c)^b)` | `c * ((a - d)/(y - d) - 1)^(1/b)` |
| `5pl` | `d + (a - d) / (1 + (x/c)^b)^g` | `c * (((a - d)/(y - d))^(1/g) - 1)^(1/b)` |
| `semilog` | `intercept + slope * log10(x)` | `10^((y - intercept) / slope)` |

`a` is the response as concentration → 0 and `d` the response as it → ∞, so
rising and falling (inhibition) curves share one parameterisation with `b > 0`.
Back-calculation uses the closed-form inverse; a bracketed numeric solve is the
fallback, and which one was used is reported per well in `inversion`.

Weighting applies to the **observed** response, as SoftMax Pro does — the
objective is `Σ w·(y − f(x))²` with `w` = 1, `1/y` or `1/y²`, default `1/y2`.
Near-zero responses are floored at the smallest strictly positive standard
signal, so a blank-level standard cannot take an unbounded weight. 4PL/5PL are
fitted with [`scipy.optimize.curve_fit`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.curve_fit.html)
from data-derived starting values (low and high signal, midpoint concentration
interpolated in log space) with an EC50 sweep as retry starts; semilog is solved
exactly as weighted linear least squares.

**Out-of-range flagging** compares each well's signal to the span the standards
actually produced. So the extreme standards can never be flagged against the
range they themselves define, and a sample past a model asymptote — where no
concentration exists — is flagged with a NaN concentration rather than a
fabricated one.

### Precision and accuracy ([`stats.py`](src/platefit/stats.py))

Within a run, per replicate group: mean, SD, `%CV = 100·SD/mean`,
`% recovery = 100·mean/nominal`, n. Out-of-range wells drop out of the
statistics but stay in `n_wells`, so a level that lost replicates is visible.

Across runs, per concentration level, a one-way random-effects model with
`plate_id` as the grouping factor. statsmodels builds the ANOVA table; the
variance components are computed here from the mean squares, explicitly, because
the goal is to reconcile against JMP's Variance Components report rather than to
trust a canned partitioning:

```
repeatability (within-run) variance = MS_within
between-run variance                = max((MS_between - MS_within) / n_eff, 0)
intermediate precision              = sqrt(within + between)
n_eff                               = (N - Σn_i²/N) / (k - 1)
```

`n_eff` handles unbalanced designs and collapses to the replicate count when the
design is balanced. Each component is reported as an SD and as a %CV of the
grand mean, alongside `ms_between`, `ms_within`, `df_*`, `n_effective` and
`anova_source`.

Edge cases report `NaN` and a `notes` entry rather than a number that looks
meaningful: one plate (between-run not estimable), one replicate per plate
(repeatability not estimable), and a negative between-run estimate, which is
truncated to zero and flagged.

---

## Tests

```bash
pip install -e ".[dev]"
pytest
```

```console
$ pytest -q
........................................................................ [ 65%]
......................................                                   [100%]
110 passed in 4.14s
```

The statistics are checked against values worked out by hand in the test
comments ([`tests/test_stats.py`](tests/test_stats.py)), the curve models
against round-trips through a known truth, and both subcommands end-to-end over
the committed synthetic plates. CI runs the same suite, re-generates the
synthetic data from its seed and fails if the committed files move, then runs
the full three-plate pipeline — see
[`.github/workflows/ci.yml`](.github/workflows/ci.yml).

---

## Layout

```
src/platefit/
  model.py   plate data model: well → role, nominal, group, value; blank handling
  io.py      load_plate_csv(), load_template(), write_results(), load_reference()
  curve.py   fit_standard_curve(), back_calculate()
  stats.py   precision_recovery(), intermediate_precision(), accuracy_vs_reference()
  cli.py     argparse wiring + orchestration
examples/    three synthetic plates, their template and generator
tests/       110 tests; the hand-derived statistics live in test_stats.py
```

Every function is pure — frames in, frames out, no file access outside `io.py` —
so each stage can be reconciled against SoftMax/JMP on its own. Working on the
code: see [CLAUDE.md](CLAUDE.md).
