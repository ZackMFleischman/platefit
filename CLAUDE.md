# CLAUDE.md — platefit

Guidance for [Claude Code](https://claude.ai/code) working in this repository.

Python CLI that automates a bioanalytical plate-analysis workflow (standard
curve → back-calculation → precision/accuracy) currently done by hand in
SoftMax Pro + JMP. Single package, no services, no frontend: CSV and YAML in,
CSV and JSON out.

Read [`README.md`](README.md) first — it documents the formats, the models and
the variance decomposition, and its console transcripts are the behavioural
contract. This file covers only what you need to work *on* the code.

## Ground rules

- **Internal research, not GxP.** No validation package is expected. But numbers
  get reconciled against SoftMax/JMP, so correctness and traceability are the
  point: every reported statistic ships with the quantities it was derived from
  (fit params, mean squares, `n_effective`, `anova_source`).
- **Keep functions pure.** Frames in, frames out. File access lives in `io.py`
  and nowhere else; `cli.py` orchestrates and prints. That is what makes each
  stage independently checkable against the incumbent tools.
- **Don't swap a definition silently.** %CV, recovery, `n_eff` and the variance
  components are written the way the reference workflow computes them. If a
  formula must change, change it deliberately, update the hand-derived tests,
  and note it here.
- **Edge cases report NaN plus a `notes` entry**, never a number that merely
  looks meaningful. A truncated negative variance component says so.
- **Never weaken a test to make a gate pass.** The suite pins numbers; a red
  test here means a number moved.

## Working here

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest                              # 110 tests, ~4s
python examples/make_synthetic.py   # regenerate the demo plates (fixed seed)
```

The demo plates are committed and must stay byte-identical to what the generator
produces — CI regenerates them and fails on any diff, because every end-to-end
test and every README example reads them.

`tests/test_stats.py` carries the ANOVA worked out on paper in comments — those
constants are the specification. If a change moves them, the change is wrong
until proven otherwise.

Smoke-testing the whole pipeline the way CI does:

```bash
for p in a b c; do
  platefit run --data "examples/plate_${p}.csv" --template examples/template_96.yaml \
               --output /tmp/pf --plate-id "PLATE-${p^^}" --quiet
done
platefit compare /tmp/pf --reference examples/reference_qc.csv --output /tmp/pf-compare
```

## Shape of the code

| module | holds |
| --- | --- |
| `model.py` | `Well`/`Plate`, well-reference parsing and range expansion, blank subtraction, template→values join |
| `io.py` | raw CSV (grid + long), template YAML, result writers, reference loader |
| `curve.py` | model table (`MODEL_SPECS`), weighting, fitting, closed-form inversion, range flagging |
| `stats.py` | `precision_recovery`, `intermediate_precision`, `accuracy_vs_reference` |
| `cli.py` | argparse subcommands, orchestration, console tables |

Data flows one way: `io.load_*` → `model.build_plate`/`corrected_frame` →
`curve.fit_standard_curve`/`back_calculate` → `stats.*` → `io.write_results`.
Nothing later in the chain reaches backwards.

Adding a curve model means adding one `ModelSpec` (forward, inverse, whether it
needs positive concentrations) plus initial guesses in `_initial_guess` — the
rest of the pipeline is model-agnostic. Adding a subcommand means one
`add_parser` block and a `cmd_*` function.

## When you change something

- **A CLI flag or its help text** → update the `--help` transcript in the README.
  Regenerate it, don't hand-edit: `COLUMNS=80 platefit run --help`.
- **A printed summary or an output column** → update the README's example-output
  and output-files sections from a real run, not from memory.
- **A number anywhere** → the hand-derived constants in `tests/test_stats.py`
  and the recovery claims in the README quickstart both have to be re-checked.
- **A dependency** → `pyproject.toml` and `requirements.txt` both list them;
  keep the floors in sync.
- **The version** → `src/platefit/__init__.py` and `pyproject.toml`.

## Things that look like bugs but aren't

- **The top standard back-calculates poorly at high noise.** Near the asymptote
  the curve is flat, so small signal noise becomes large concentration error.
  Real behaviour; it is why the per-standard recovery table exists.
- **`semilog` fits the synthetic data badly.** The data is sigmoidal; a straight
  line through log10(conc) only suits the linear portion. The model is offered,
  not recommended.
- **Between-run variance truncating to 0.** When a plate effect shifts standards
  and samples alike, that plate's own curve calibrates it away — which is the
  point of a per-plate calibrator. Genuine between-run variance comes from
  handling the standards never see (the synthetic generator models this as
  `sample_bias`).
- **`n=0` with `n_wells=2` on a level.** Both replicates were flagged
  out-of-range. Deliberate: the level stays in the table so the loss is visible.

## History

Extracted from the `platefit/` directory of
[ZackMFleischman/ai-experiments](https://github.com/ZackMFleischman/ai-experiments)
with `git subtree split`, so the three original commits are preserved. It never
depended on that repo's pnpm/parlor tooling and nothing there depends on it now.
