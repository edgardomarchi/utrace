# U-TraCE — Contributing

How to set up an environment, run the tests, and work with this codebase.

## Environment setup

Pick exactly one command, matching your hardware. The `dev`, `dev-cuda13` and `dev-rocm7`
dependency groups are mutually conflicting (each routes to a different `torch` build), so only
one can be installed at a time.

```bash
uv sync --extra=viz                                                             # CPU (default group, no flags needed)
uv sync --extra=viz --extra=cuda13      --no-default-groups --group dev-cuda13  # NVIDIA GPU (jax GPU + torch GPU)
uv sync --extra=viz --extra=rocm7-local --no-default-groups --group dev-rocm7   # AMD GPU (jax GPU + torch GPU)
```

`--extra=viz` is required in all three cases — it installs `matplotlib`/`pandas`, needed for one
test in `tests/core/` and for the plotting helpers.

**Repeat the full flag set on every subsequent `uv run`, not only on `uv sync`.** This is easy to
get wrong in a way that fails silently on the GPU paths: a bare `uv run <anything>` (missing
`--no-default-groups --group dev-cuda13 --extra=cuda13`, or the ROCm equivalent) re-syncs down to
the default `dev` group and silently replaces an already-installed GPU `torch` with the CPU
build — same version number, only the `+cu130`/`+cpu` local segment changes, and `jax` reverts to
CPU the same way. There is no error, just a routine-looking "Uninstalled 2 packages / Installed 2
packages" line. Forgetting `--no-default-groups` itself, by contrast, fails loudly — `uv` refuses
outright:
```
error: Groups `dev` (enabled by default) and `dev-cuda13` are incompatible with the conflicts:
{`utrace:dev`, `utrace:dev-cuda13`, `utrace:dev-rocm7`}
```
Always pass the full flag set — `--no-default-groups --group dev-cuda13 --extra=viz
--extra=cuda13` (or the ROCm equivalent) — on every `uv run`.

## Running the tests

```bash
uv run --extra=viz pytest tests/ -q --no-cov
```

Expect `911 passed, 7 skipped` on a machine with no GPU-backed JAX device; on a GPU-capable machine those seven tests run instead (918 tests in all). The seven skips are the GPU-only device-reconciliation tests for calibrate, get_uncertainty and the evaluation-set arguments of `uncertainty_at` — inert without GPU hardware, not a failure.

`--extra=viz` must be on the `uv run` invocation itself, not only on a preceding `uv sync` — a
bare `uv run pytest` re-syncs the environment down to whatever the active group provides and can
silently drop `matplotlib`/`pandas` if they're not part of it.

- `tests/core/` does not import torch (or any framework) — inputs are synthetic numpy/jnp.
  Run it alone with `uv run --extra=viz pytest tests/core/ -q --no-cov`.
- `tests/integration/torch/` imports torch and needs one of the three environments above (any of
  them; the `dev` default is enough). Run it alone with `uv run pytest tests/integration/torch/ -q
  --no-cov`.
- Regenerate the integration baselines with `uv run python
  tests/integration/torch/regenerate_baselines.py --api new` if you deliberately change behavior
  they cover — `--api` currently accepts only `new`.

`scripts/` has no test coverage. If you change a script, verify it by actually running it
(before/after, comparing output) — a passing test suite says nothing about whether a script
still works.

### Verification method for unvalidated scripts

`scripts/` is covered by no test, so verifying a change to it means reproducing this procedure:

- Check out HEAD into a git worktree for the "before" side.
- Assert environment parity between the two trees before running anything — interpreter path,
  Python version, jax and torch versions — because a worktree is a fresh checkout and does not
  carry untracked files, including any tool-version-manager config that decides which
  interpreter is active.
- Seed from an external driver, since none of the scripts seeds itself and several have multiple
  randomness sources, including per-image noise transforms.
- Where a full run is too slow, apply an IDENTICAL scope reduction to both copies and diff them,
  asserting the diff contains exactly the intended edit and nothing else.
- Compare exactly rather than approximately, and capture accumulators out of the running frame
  where they do not reach disk.
- Run sequentially and, for timing, interleave the variants.

## Notebooks

`notebooks/*.py` are jupytext percent-format sources; the executed `.ipynb`, the cached arrays, the
figures and the results file go to `notebooks/_build/` (git-ignored). They need the `notebooks`
dependency group (`jupytext`, `ipykernel`, `nbclient`), which is ADDED to the group you already use
(`dev` by default; with a GPU environment, repeat its flags too: `--no-default-groups --group
dev-cuda13 --group notebooks --extra=viz --extra=cuda13`), never a replacement for it.

`notebooks/mnist_method_evaluation.py` evaluates how the method behaves on a trained MNIST model (the
evidence behind decisions about the method; not a user tutorial). On CPU, from the repository root:

```bash
UTRACE_NB_QUICK=1 uv run --extra=viz --group notebooks python -c "import os, jupytext, nbclient; nb = jupytext.read('notebooks/mnist_method_evaluation.py'); nbclient.NotebookClient(nb, timeout=-1, resources={'metadata': {'path': '.'}}).execute(); jupytext.write(nb, 'notebooks/_build/mnist_method_evaluation_' + ('full' if os.environ.get('UTRACE_NB_QUICK', '1') == '0' else 'quick') + '.ipynb')"
```

`UTRACE_NB_QUICK=1` (the default when the variable is unset) runs the reduced version; `UTRACE_NB_QUICK=0`
runs the full one. Every output carries the mode so the two never overwrite each other: the executed
notebook is `notebooks/_build/mnist_method_evaluation_<quick|full>.ipynb`, the results `results_<mode>.json`
and the figures go to `figures/<mode>/`. It expects MNIST already present under `data/` (it never downloads), trains a CNN on
the 10 000 `t10k` images the first time (a few minutes on CPU; cached in `notebooks/_build/model/`) and
caches the pool's softmax per noise level. It is NOT run in CI: it needs data and trains a model. (`jupytext
--execute` is not used because it also requires `nbconvert`, which the group does not carry.)

`notebooks/periodic_verification_demo.py` is a user-facing demonstration: commission once on clean data,
then verify periodically with the frozen quantifier while the input degrades (contrast loss, with AWGN as
a reference), including label-free early-warning rules. On CPU, from the repository root:

```bash
UTRACE_NB_QUICK=1 uv run --extra=viz --group notebooks python -c "import os, jupytext, nbclient; nb = jupytext.read('notebooks/periodic_verification_demo.py'); nbclient.NotebookClient(nb, timeout=-1, resources={'metadata': {'path': '.'}}).execute(); jupytext.write(nb, 'notebooks/_build/periodic_verification_demo_' + ('full' if os.environ.get('UTRACE_NB_QUICK', '1') == '0' else 'quick') + '.ipynb')"
```

The same `UTRACE_NB_QUICK` switch applies (quick: 3 repetitions; full: 20). Outputs carry the mode: the
executed notebook `notebooks/_build/periodic_verification_demo_<quick|full>.ipynb`, the results
`periodic_verification_results_<mode>.json` and the slide figures (PNG at 200 dpi and PDF) in
`figures/periodic_verification_<mode>/`. It shares the model checkpoint with the notebook above
(training it the first time if absent) and caches the pool's softmax per degradation level in
`notebooks/_build/cache/`, including the levels of the degradation screening in its appendix (about
8 minutes on CPU the first time; both modes then reuse it, and a cached run takes under a minute).
Besides the per-level results, its results file holds a 1000-draw false-alarm check of every
alarm rule on clean data (`summary.null_check`) and the single-seed screening of five degradations
(`summary.screening`). Run it with
`JAX_PLATFORMS=cpu` for bitwise-reproducible results.

`notebooks/acdc_periodic_verification.py` is the same verification on a real black box: the KM
cardiac segmentation model on the 150 unique ACDC patients, one frozen quantifier per class (LV, MYO,
RV), with the bound stated at patient level (a betting confidence interval computed in the notebook)
next to the package's pixel-level `U_delta`. It needs the `acdc` extra (`monai`, `nibabel`) and the
third-party data and model at the paths `scripts/ACDC_example.py` uses (`../../data/ACDC/` and
`../../models/ventricular_short_axis/`, relative to `scripts/`; see that script's docstring; the
`UTRACE_ACDC_DATA` and `UTRACE_ACDC_MODEL` environment variables override them). It reads only
`training/` and `testing/`, never `validation/`. CPU only, from the repository root:

```bash
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= UTRACE_NB_QUICK=1 uv run --locked --extra=viz --extra=acdc --group notebooks python -c "import os, jupytext, nbclient; nb = jupytext.read('notebooks/acdc_periodic_verification.py'); nbclient.NotebookClient(nb, timeout=-1, resources={'metadata': {'path': '.'}}).execute(); jupytext.write(nb, 'notebooks/_build/acdc_periodic_verification_' + ('full' if os.environ.get('UTRACE_NB_QUICK', '1') == '0' else 'quick') + '.ipynb')"
```

The same `UTRACE_NB_QUICK` switch applies (quick: 2 repetitions and thinned level grids; full: 20
repetitions). Outputs carry the mode: `notebooks/_build/acdc_periodic_verification_<quick|full>.ipynb`,
`acdc_periodic_verification_results_<mode>.json` and the slide figures in
`figures/acdc_periodic_verification_<mode>/`. The float32 softmax of the foreground pixels is cached
per degradation level in `notebooks/_build/cache/acdc_km_fg_*.npz` (about 123 MB per level, 18 levels
in the full grid; the quick levels are a subset, so both modes share it). A second file per level,
`acdc_km_fp_*.npz` (10 to 60 MB), keeps the background-labelled pixels the model labels as foreground,
which the label-free alarms need; if only the first file is present, the level is re-inferred and checked
bitwise against it.

### A second model per notebook

`UTRACE_NB_MODEL` selects the model a notebook verifies: `cnn` (default) or `fc` for
`periodic_verification_demo.py` (`fc` is `ImageClassifierLinear`, the paper's fully connected model, trained
exactly like the CNN: `t10k` only, seed 42, CPU), and `km` (default) or `bm` for
`acdc_periodic_verification.py`. The seeds, splits, sizes, repetitions and level grids are the same for both
models. The default model's outputs and cache names are unchanged (its results file has no `MODEL` key);
every output of the other model carries its name: `..._fc_<mode>.ipynb`, `..._results_fc_<mode>.json`,
`figures/..._fc_<mode>/`, `periodic_verification_pool_fc_*.npz`, `acdc_bm_*.npz`. The hand-written Inferences
of each model are cells tagged `only-<model>`, written from that model's own run and hash.

`notebooks/run_notebook.py` executes a notebook for the selected model (it drops the cells tagged for the
other model) and names the executed notebook after it:

```bash
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= UTRACE_NB_MODEL=fc UTRACE_NB_QUICK=0 uv run --locked --extra=viz --group notebooks python notebooks/run_notebook.py periodic_verification_demo
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= UTRACE_NB_MODEL=bm UTRACE_NB_QUICK=0 uv run --locked --extra=viz --extra=acdc --group notebooks python notebooks/run_notebook.py acdc_periodic_verification
```

BM is Bai et al.'s fully convolutional network from `ukbb_cardiac`, a TensorFlow 1 checkpoint
(`FCN_sa.{meta,index,data-00000-of-00001}`, by default in `../../models/kaggle/` relative to `scripts/`, or
`UTRACE_ACDC_BM`). TensorFlow has no wheel for the project's Python, so its softmax cache is built by a separate
script in an isolated environment; the notebook only reads the cache (and stops with that instruction if it
is missing). From the repository root, after the KM cache exists (the script asserts that its labels, patients
and slices equal KM's):

```bash
uv run --no-project --python 3.13 --with tensorflow-cpu==2.21.0 --with numpy==2.4.4 --with nibabel==5.4.2 --with torch==2.13.0 --with monai==1.3.2 --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match python notebooks/acdc_bm_cache.py
```

It follows `ukbb_cardiac`'s preprocessing (1st-99th percentile rescaling of each volume, no resampling, zero
padding to a multiple of 16; see the script's docstring), applies the notebook's degradations with its
seeds to that input, and writes `acdc_bm_fg_*.npz`, `acdc_bm_fp_*.npz`, the whole-patient softmax of the
overlay patient `acdc_bm_ov_*.npz` and `acdc_bm_cache_meta.json` (versions, checkpoint SHA-256, the clean
confusion matrix that asserts BM's class order). The files are written with fixed timestamps, so two builds are
byte-identical. About 35 minutes on 16 CPU threads.

`notebooks/model_comparison.py` reads the four full-mode results files (`cnn`, `fc`, `km`, `bm`) and shows the
two pairs side by side; it recomputes nothing. Run it with
`uv run --locked --extra=viz --group notebooks python notebooks/run_notebook.py model_comparison` after the
four full runs; it writes `notebooks/_build/model_comparison.ipynb` and `figures/model_comparison/`.

## Linting

```bash
uvx ruff@0.16.3 check src/ tests/ scripts/
```

This is the exact command and pinned version CI runs; a plain `ruff check src/ tests/ scripts/`
with whatever `ruff` you have installed will usually agree with it. CI enforces this on every
push and pull request — a PR that doesn't pass it won't pass CI.

## What CI checks

`.github/workflows/tests.yml` runs five jobs on every push and pull request against `main`:

- **lock-check** — `uv lock --check`; fails if `uv.lock` has drifted from `pyproject.toml`.
- **lint** — `ruff check src/ tests/ scripts/` (default ruleset), as above.
- **base-import** — installs only the base package (no extras, no dependency group) across Python
  3.11–3.14, and asserts `import utrace` succeeds with torch absent from `sys.modules`.
- **core** — runs `tests/core/` across the same four Python versions, plus a `compileall` pass
  over `scripts/` (catches syntax errors on the oldest supported Python even though nothing in
  `tests/` imports `scripts/`).
- **integration** — runs `tests/integration/torch/` across the same four Python versions.

## Test conventions

- `tests/core/`: does NOT import torch (or any framework). Inputs are synthetic numpy/jnp.
- `tests/integration/torch/`: may import torch.
- Baselines live in `tests/integration/torch/baselines/`. Regenerate with
  `regenerate_baselines.py --api new` (paths in that script are relative to the file itself).
- `tests/core/test_import_properties.py` asserts properties of the package as an importable
  artifact — global JAX x64 config, torch/matplotlib/pandas absent from `sys.modules` after
  `import utrace` (scipy likewise, in `test_scipy_import_is_lazy.py`) — rather than API behavior.
  The torch-absence check runs in a subprocess, because the rest of the integration suite imports
  torch into the main test process and would otherwise contaminate the check.

## Working with `UncertaintyQuantifier`

The canonical alpha-search method is the **binary** one, `get_uncertainty`, which accepts
`max_iters` to adjust precision. Recipe:

1. **Construction**: `UncertaintyQuantifier(N=..., classes=[C], max_batch_size=...)`. There is no
   `model` parameter — `UncertaintyQuantifier(model=...)` raises `TypeError`. For the per-class
   case, construct one `UncertaintyQuantifier` per class. The recipe below is classification
   (`score='lac'`, the default); regression is under "Scores and regression" below.

   **Buffer sizing for high-volume cases (segmentation).** The default `N=1000` is correct for
   moderate sample counts (classification, MNIST). In segmentation each image contributes ~65k
   pixel-samples, so the fixed-size padded buffer (`_max_N`) overflows if you leave `N` at its
   default. Size `N` per class from the data instead: one pass over the full dataset counts
   per-class samples (this is invariant to noise, since the ground truth is not transformed),
   then `N_class_C = ceil(count_C * cal_fraction * margin)` (e.g. `cal_fraction=0.2`,
   `margin~1.5`). Background gets a large buffer, the foreground structures small ones.

2. **Calibration (can stream)**: iterate the calibration loader ONCE, batch outside / class
   inside, accumulating with `batched=True`:
   ```python
   for X_cal, y_cal in calDataLoader:
       smx_cal = model.predict_proba(X_cal)      # tensor; to_jax handles DLPack conversion
       y_cal_arr = flatten_batch(y_cal).ravel()  # flatten batch/spatial dims (labels)
       for C in classes:
           uqs[C].calibrate(smx_cal, y_cal_arr, batched=True)
   ```
   This keeps only one batch of logits in memory at a time — important when "samples" are pixels,
   as in segmentation.

3. **Tuning (NOT batched-and-averaged)**: materialize the tune set (it is small by CP design) and
   make ONE call per class over the full set:
   ```python
   tune_smx, tune_y = precompute_softmax(tuneDataLoader, model)
   U, alpha = uqs[C].get_uncertainty(tune_smx, tune_y, max_iters=30)
   ```
   **That form measures `U` on the same samples that selected `alpha`**, so the two estimates are
   correlated and their errors compound; it emits a `TuningDataReuseWarning` on every call.
   To measure `U` on independent data, materialize a separate evaluation set (disjoint from the
   calibration and tuning sets; the library cannot check this) and pass it:
   ```python
   eval_smx, eval_y = precompute_softmax(evalDataLoader, model)
   U, alpha = uqs[C].get_uncertainty(tune_smx, tune_y, max_iters=30,
                                     eval_softmax=eval_smx, eval_y=eval_y)
   ```
   This is exactly `alpha = uqs[C].tune_alpha(tune_smx, tune_y)` followed by
   `uqs[C].uncertainty_at(eval_smx, eval_y, alpha)`. Call those two directly when you also want
   `EC` and the counts (`n_covered`, `n_valid`, `n_succ`) that `uncertainty_at` returns in an
   `UncertaintyEvaluation`. The evaluation set may be any size (it is padded to a multiple of 256,
   independently of `max_batch_size`); `U` is `nan` if it holds no sample of the class group.

   **Reporting a bound.** `U` is a point estimate with no confidence level. For a statement with a
   level, pass `delta` to `uncertainty_at`: `r = uqs[C].uncertainty_at(eval_smx, eval_y, alpha,
   delta=0.05)` and report `r.U_delta` as "with probability at least 95%, the error probability is
   at most `U_delta`", together with the two assumptions it needs: independent evaluation samples
   representative of use, and the paper's uniform-selection assumption (neither is checkable by the
   code; pixels of one image are not independent). `r.coverage` and `r.U_empirical`
   (`1 - EC * coverage`) are always returned and need no `delta`.

   **FORBIDDEN: `alpha = np.nanmean([alpha_per_batch...])`.** This is statistically incorrect —
   alpha is a non-linear function of the data, so averaging per-batch alphas does not converge to
   the correct value. Averaging over `L` distinct splits (a full experimental repetition, each
   split producing its own complete alpha) IS valid; that is a different thing.

4. **Apply alpha (explicit, non-mutating)**: `get_uncertainty` does not mutate `self.alpha` or
   `self.q_hat`; the caller sets it:
   ```python
   uqs[C].alpha = alpha
   ```

5. **Test**: predict and compute coverage as a GLOBAL proportion over the full set, not an average
   of per-batch proportions:
   ```python
   y_p, y_s = uqs[C].predict(test_smx)
   # coverage over the full set for class C
   ```

Precompute the model's softmax output once per (noise/split) wherever possible, to eliminate
redundant forward passes — this is where most of the speedup in the analysis scripts comes from.
`scripts/_common.py`'s `precompute_softmax(loader, classifier)` does this and returns raw torch
tensors (no numpy conversion), so the result can take the zero-copy DLPack path into `to_jax`.

### Scores and regression

Everything task-specific lives in a score object, `src/utrace/scores/objects.py`, held as
`uq.score_`; `UncertaintyQuantifier` itself never branches on the task. `score='lac'` (or
`LAC()`) is classification from a softmax output; `score='abs_error'` (or `AbsResidual()`) is
regression from point predictions with the absolute residual `|y - y_hat|`. Both are exported as
`utrace.LAC`/`utrace.AbsResidual` (base class `utrace.Score`).

For regression the error is defined by a fixed tolerance window chosen by the user,
`B = y_hat ± tol` (`tol` in the units of the target; τ in the paper). The interval is
`C = y_hat ± q_hat`, the per-sample efficiency is the overlap ratio `pi = |C ∩ B| / |C|` (1 when
`q_hat == 0`), and the search finds the smallest alpha whose mean `pi` over covered tuning samples
is `>= target_ratio` (default 1.0, i.e. `C ⊆ B`):

```python
uq = UncertaintyQuantifier(N=len(y_cal), score='abs_error')    # no classes=: ValueError
uq.calibrate(y_hat_cal, y_cal)
for tol in tols:                                                # no recalibration needed
    alpha = uq.tune_alpha(y_hat_tune, y_tune, tol=tol, target_ratio=0.9)
    r = uq.uncertainty_at(y_hat_eval, y_eval, alpha, tol=tol, delta=0.05)
uq.alpha = alpha
lower, upper = uq.predict(y_hat_test)                           # (lower, upper) for 'abs_error'
```

- `tol` is required for `'abs_error'` (finite, `> 0`) on `get_uncertainty`, `tune_alpha` and
  `uncertainty_at`; `target_ratio` (in `(0, 1]`) only on the first two. Both are keyword-only and
  belong to the call, not to the instance: sweeping them on one calibrated instance recompiles
  nothing. `U` is a scalar for a given `tol`; a curve `U(tol)` is built by calling repeatedly.
- `LAC` takes neither: passing `tol` or `target_ratio` with `'lac'` raises `ValueError` (they used
  to be silently ignored).
- `eps=` is a deprecated alias of `tol=` (`DeprecationWarning`; `TypeError` if both are given),
  removed in 0.5.0.
- `classes=` is classification only (`Score.uses_classes`); with `'abs_error'` it raises
  `ValueError` at construction.
- The synthetic and UCI data generators of the regression examples live in `scripts/regression_data/`,
  not in the installed package: they need `scikit-learn`, which only the `dev*` groups carry.
  `scripts/regression_example.py`, `scripts/regression_montecarlo.py` and
  `notebooks/periodic_verification_x_measurement.py` import them from there.

A new score is a `Score` subclass, a `@dataclass(frozen=True)` with no fields (its description in
`ClassVar`s), so all instances are equal and it can be a static argument of the jitted functions.
Per-call parameters go through `resolve_params`, which must return `float64` jax leaves (Python
floats would compile a second trace). `evaluate` and `per_sample` take `q_hat`, not alpha. `LAC`'s
`evaluate`/`per_sample` reproduce the classification code they replaced expression for expression,
which is what keeps classification bit-for-bit unchanged
(`tests/core/test_score_objects.py`); do not "simplify" them.

### Bounds and the uncertainty budget

**Bound objects** (`src/utrace/bounds.py`, numpy only). A `Bound` turns `SampleStats(n, mean,
sum_sq_dev, values)` and a failure probability into a one-sided lower confidence bound on the mean
of i.i.d. values in `[0, 1]`, using the whole level it is given. `Hoeffding` and
`EmpiricalBernstein` read the sufficient statistics; `Tightest(members)` takes the largest of its
members' lower bounds, splitting the level evenly. `uncertainty_at(..., delta=..., bound=...)`
applies the bound to the `EC` term of `U_delta` at `delta/2` (`bound=` without `delta` raises
`ValueError`); the coverage term is always Clopper-Pearson. The default, `DEFAULT_BOUND =
Tightest((Hoeffding(), EmpiricalBernstein()))`, is the formula of "`U_delta` uses the measured
coverage" below, bit for bit (`tests/core/test_bound_objects.py`), so the default numbers are
unchanged.

**`Betting`** (Waudby-Smith and Ramdas, 2024; `bound='betting'`) reads the values themselves
(`needs_values`), so `uncertainty_at` transfers the per-sample `pi` of the covered samples only for
such a bound. Its result depends on the order of the values: `order="permute"` (default) applies
`np.random.default_rng(seed).permutation` with `seed=0` first, `order="given"` keeps the evaluation
order. Like every bound here it assumes independent values; it does not fix dependence between
samples (use `units=`, below).

**`uncertainty_budget(softmax, y, alpha, *, delta, tol=None, bound=None, units=None)`** returns
an `UncertaintyBudget` whose `evaluation` is exactly `uncertainty_at(...)` and whose `components`
split its `U_delta` exactly (to rounding), with `B` the score's acceptance region (`{argmax}` for
`'lac'`, `y_hat ± tol` for `'abs_error'`; `Score.accepted`):

| component | kind | value |
|---|---|---|
| `error` | model | `mean 1{y not in B}`: the model's error on the evaluation set |
| `accepted_not_covered` | structural | `mean 1{y in B, y not in C}` (`'lac'`: empty set, correct answer) |
| `selection` | structural | `mean 1{y in C} (1{y in B} - pi)` (`'lac'`: the multi-label term) |
| `coverage` | statistical | `EC (coverage - coverage_lower)` |
| `efficiency` | statistical | `coverage_lower (EC - EC_lower)` |

`error_upper` is the Clopper-Pearson upper bound on the error probability at level `1 - delta`,
from the same labels: the comparator that needs no assumption about the sets, not a component.
`budget.V` and `budget.W` are single-estimand bounds, each one lower confidence bound at the full
`delta` (no split) on a mean of per-sample values in `[0, 1]`:

- `V = pi 1{y in C}`: `1 - E[V] = 1 - e p` is the first paper's `U*`, the quantity `U_delta` bounds
  as a product of two bounds; `U_delta_V` bounds it directly. Components: `error`,
  `accepted_not_covered`, `selection`, `margin` (statistical, `mean - lower`).
- `W = V + 1{y in B, y not in C}`: keeps the term the paper drops, so `1 - E[W] = U* - P(y in B,
  y not in C)`. Components: `error`, `selection`, `margin`.

**`units=` versus `classes=`.** `classes=` is group-conditional calibration and evaluation: it
restricts both to the samples whose label is in the group. `units=` gives the id of the independent
unit each evaluation sample belongs to (the patient of each pixel); it selects nothing. With it,
`V`, `W` and their components are averaged within each unit over its valid samples and the bound is
taken over the unit means (in sorted-id order), so the estimand becomes unit-averaged. The two
combine (`classes=[k]` with `units=patient_ids`). `units=` applies only to `V` and `W`; the product
bound stays sample-level.

**`selection` is not clipped.** It is the sample mean of `1{y in C} (1{y in B} - pi)` and can be
slightly negative on a finite sample. Under the paper's uniform-selection assumption, stated as an
inequality (given the set, the answer is acceptable at least as often as `pi` credits), its
expectation is `>= 0`, so a clearly negative value is evidence against the assumption. As bounds on
the model's error probability, `V` and `W`, like `U` and `U_delta`, are valid only under that
assumption; as bounds on their own estimands they need only independent samples (or units).

A new score that should support the budget implements `Score.accepted(y, output, params)` (traced,
boolean `(n,)`); the base-class default raises `NotImplementedError` naming `uncertainty_budget`,
and every other method works without it.

### Passing tensors to the core

Pass backend tensors directly to `calibrate`/`predict`/`get_uncertainty`/`tune_alpha`/`uncertainty_at`. `to_jax()` (in
`utils/tensors.py`) handles conversion via DLPack: a CPU PyTorch tensor is consumed zero-copy. Do
NOT call `.cpu().numpy()` by hand on values that feed `calibrate`/`predict`/`get_uncertainty`/`tune_alpha`/`uncertainty_at` —
that conversion is the library's job, and writing it yourself defeats the zero-copy path and
clutters the example.

`.cpu().numpy()` is still legitimate for values that do NOT go into the core — e.g. computing
accuracy, building arrays for matplotlib. Only avoid it on the path into
`calibrate`/`predict`/`get_uncertainty`/`tune_alpha`/`uncertainty_at`.

### Input contract for labels and shapes

The rules are the score's (`Score.check_label_dtype`, `check_output`, `prepare_labels`,
`check_label_range`).

**`'abs_error'`.** Predictions and targets are 1-D arrays of the same shape `(n,)`: `calibrate`,
the tuning and evaluation paths and `predict` raise `ValueError` naming the shapes otherwise (an
`(n, 1)` column is rejected, not reshaped); targets have an
integer or floating dtype and only finite values (boolean, complex, object and string dtypes, and
`nan`/`inf`, raise `ValueError`). There is no range check.

**`'lac'`.** Labels must be integers in `[0, K)`, `K` being the number of softmax columns. `calibrate`,
`get_uncertainty`/`tune_alpha` and `uncertainty_at` raise `ValueError` naming the offending min/max
and `K` otherwise; `calibrate` also rejects `classes` outside `[0, K)`. There is no `ignore_index`:
drop ignored samples before the call. (Before this check a label `-1` wrapped to the last class and
any label `>= K` clamped to it, silently giving a wrong coverage and `EC`.) A softmax whose trailing
shape differs from the one `calibrate` recorded raises too, on the tuning and evaluation paths and on
a batched `calibrate`; column checks run before the range check.

Before the integer cast, the same entry points (including the evaluation labels of
`get_uncertainty(..., eval_*)`) check the label dtype. Integer dtypes pass; boolean dtypes pass
and map to 0/1; floating dtypes pass only if every value is finite and integral (`2.0` is class 2,
with results identical to `2`); anything else (complex, object, string) raises `ValueError`. A
float label that is non-integral or non-finite (`0.9`, `-0.5`, `nan`, `inf`) raises `ValueError`
naming the first offending value, how often it occurs, and the total of invalid labels. (Before,
`astype(int)` truncated toward zero: `0.9` became class 0, and `-0.5` became 0 and passed the
range check.) Numpy arrays and lists are checked before conversion to jax; torch and jax inputs
after it. The dtype check runs where the labels are converted: after the batched shape check in
`calibrate`, but before the column check on the tuning path and in `uncertainty_at`. An integral
float outside `[0, K)` passes the dtype check and is reported by the range check.

## Decisions to respect (do NOT "fix" without confirming)

- In the coverage test scripts, `uq.alpha = U` (setting alpha to the U value, not the tuned alpha)
  is INTENTIONAL: it is part of the alignment tests between U and `(1-Cov)`. It may be changed to
  the tuned `alpha` in the future, but it is not a bug.

- `classes=[labels]` calibrates on the subpopulation whose label is in `labels`
  (group-conditional coverage); `classes=None` calibrates marginally. Multiple classes are fully
  supported under these semantics.

## Departures from the published paper (do NOT "fix" without confirming)

None of the items below were documented anywhere in this repository before the
2026-09-22 alpha-search fix added this
section -- `git grep` for "departure" and "paper" across the prior state of every tracked `.md`
file and `src/` returns nothing. They are recorded here now specifically so the next person does
not have to rediscover them, or "fix" them into matching the paper without realizing the mismatch
is deliberate.

- **Search criterion.** The paper (§3.2) locates alpha as the smallest value for which the
  *conditioned* average output set size equals 1, that is `E[1/|C(X)| | y in C(X)] = 1`. This code
  searches instead on the *unconditional* mean set size crossing 1
  (`LAC.evaluate` in `scores/objects.py`, called by `_search_uncertainty`/`_evaluate_alpha` in
  `uncertaintyQuantifier.py`: `setsize = sum(set_sizes over valid samples) / n_valid`, no
  conditioning on coverage). The reason is numerical, not a
  change of definition: conditioning on coverage forces `|C| >= 1`, so the conditioned quantity is
  bounded above by 1 and becomes flat once every covering set is a singleton. An equality criterion
  on a plateau cannot be attacked by bisection. The unconditional mean crosses 1 monotonically and
  can. The point estimate U itself is unchanged: it is eq. (6) of the paper, computed with the conditioned
  expectation over covered samples -- of the tuning set when `get_uncertainty` is called without
  an evaluation set, of the evaluation set (`eval_softmax`/`eval_y`, or `uncertainty_at`) when one
  is passed -- verified directly against
  `LAC.evaluate`'s `EC` (`scores/objects.py`, `is_covered`/`mask_succ` gating `inv_succ`
  on samples where the true label is actually in the prediction set) and the `U_out = 1.0 - EC_out
  * (1.0 - alpha_out)` line in `_search_uncertainty`. Since eq. (5) holds for any alpha, the proxy
  affects how tight the bound is, never whether it is valid. Do not "restore" the conditioned
  criterion in the search without first deriving a criterion that actually crosses.

- **Regression search criterion (`AbsResidual`, `score='abs_error'`).** For regression the search
  steers by the *conditioned* mean -- the mean of `pi = |C ∩ B| / |C|` over covered tuning samples,
  `B = y_hat ± tol` -- with an inequality, `>= target_ratio` (`AbsResidual.evaluate`/`feasible` in
  `scores/objects.py`). This is the conditioned form the entry above rules out for classification,
  and it works here for the reason given there: the obstacle in classification is an *equality*
  (`= 1`) on a quantity that plateaus at its maximum, which bisection cannot locate. An
  inequality has no such problem: the feasible alphas still form an upper interval of
  `[1/(N+1), 1]` (as alpha grows, `q_hat` shrinks and the overlap ratio grows), and the plateau at
  `pi = 1` is simply feasible, so bisection finds its left end. The comparison is exact, the same
  rule for the floor check, the step and every iterate (`feasible`/`step_up`). With
  `target_ratio = 1` the plateau is exactly `pi = 1`, which `min(1, ·)` reaches without rounding.

  **For the fixed window, the search does not use the tuning data beyond "at least one covered
  sample".** The interval `C = y_hat ± q_hat` and the window `B = y_hat ± tol` share their centre,
  so `pi = min(1, tol/q_hat)` for every covered sample (and 1 when `q_hat == 0`). The search metric
  is therefore a function of `q_hat` alone, i.e. of the calibration set, `tol` and alpha: the
  alpha `tune_alpha` returns is the smallest one with `q_hat(alpha) <= tol/target_ratio`, provided
  some tuning sample is covered (otherwise the metric is 0). The same holds for `EC` wherever it is
  measured, so `U = 1 - min(1, tol/q_hat) * (1 - alpha)` on any set with a covered sample;
  `coverage`, `U_empirical` and `U_delta` are what the evaluation set adds. A closed form for this case is in
  `BACKLOG.md` ("Closed form for constant `pi`"); scores whose `pi` varies per sample (normalized
  CP, CQR) do need the search.

- **`U_delta` uses the measured coverage, not the nominal `1 - alpha`.** `U = 1 - EC * (1 - alpha)`
  (the paper's eq. (6)) is a point estimate with no confidence level. `uncertainty_at(...,
  delta=...)` instead bounds the population value `U* = 1 - e * p`, `p` the coverage and
  `e = E[pi | covered]` at the given alpha (`pi = 1/|C|` for `'lac'`, `|C ∩ B| / |C|` for
  `'abs_error'`): `U_delta = 1 - EC_lower * coverage_lower`, with a
  Clopper-Pearson lower bound on `p` and a lower bound on `e` (clipped at 0), each at level
  `delta/2` (a fixed split, union bound, valid on the same evaluation set). By default the bound on `e` is
  `EC - min(m_H, m_EB)`: `m_H = sqrt(ln(4/delta) / (2 n))` (Hoeffding) and
  `m_EB = sqrt(2 V ln(8/delta) / n) + 7 ln(8/delta) / (3 (n - 1))` (empirical Bernstein, Maurer
  and Pontil (2009), COLT, arXiv:0907.3740, Theorem 4), with `n = n_succ` and `V` the unbiased
  sample variance of `pi` over the covered samples; each is one-sided at `delta/4`, so taking
  the smaller is a union bound, not a data-dependent level. `n_succ == 1` uses `m_H` alone and
  `n_succ == 0` gives 0. For `'lac'`, the range `[1/K, 1]` of `1/|C|` is not used (a rescaled variant is in
  `BACKLOG.md`). `uncertainty_at(..., bound=...)` replaces the bound on `e` with any
  `utrace.bounds.Bound`, applied at `delta/2` (`Hoeffding`, `EmpiricalBernstein`, `Tightest`, and
  `Betting`, the hedged-capital betting bound of Waudby-Smith and Ramdas (2024), Theorem 3 and
  Remark 3, which reads the per-sample values in a seeded permutation by default); the default, `DEFAULT_BOUND =
  Tightest((Hoeffding(), EmpiricalBernstein()))`, is exactly the formula above (each member at
  `delta/4`, the larger lower bound taken), and is pinned bit for bit by
  `tests/core/test_bound_objects.py`. The coverage bound is always Clopper-Pearson. It therefore
  uses the empirical coverage that the evaluation set supports, which can be above or below
  `1 - alpha`, so `U_delta` is not guaranteed to be `>= U`; it is always `>= U_empirical =
  1 - EC * coverage`. It holds at level `1 - delta` under independent, representative evaluation
  samples and the paper's uniform-selection assumption. Both are assumptions, not checks.

- **Quantile index: one order statistic above the canonical split-conformal quantile.**
  `_masked_quantile_higher` (`utils/utils_jax.py`) computes `idx = ceil(q * (n_valid - 1))` with
  `q = k/n_valid`, `k = ceil((n_valid+1)(1-alpha))` (the level `_q_hat_from_alpha` passes in).
  Algebraically, for every integer `k` with `0 < k < n_valid` (excludes the boundary `k=n_valid`,
  where it does coincide with the canonical index): `k/n_valid` is never an integer, so
  `pos = k(n_valid-1)/n_valid = k - k/n_valid` lies strictly between `k-1` and `k`, and
  `ceil(pos) = k` exactly, deterministically -- no rounding-dependent edge case. Since arrays are
  0-indexed, `idx = k` selects the `(k+1)`-th smallest score in 1-based counting, one above the
  canonical split-conformal `k`-th smallest score (0-indexed `k-1`). Verified directly from the
  formula above, not merely asserted. This makes `q_hat` -- and therefore prediction sets, and the
  reported `U` -- consistently one grid step more conservative than the canonical rule: the
  coverage guarantee still holds (more conservatively), and the effect is negligible at large `N`
  but can matter at the small `N` this task's alpha-search fix is specifically about. Recorded as
  a documented departure, not a defect to fix now: changing it would move every golden value and
  every previously published number derived from this codebase.

- **Search domain and outcomes (2026-09-22 fix).** The alpha search (`_search_uncertainty`)
  operates on `[1/(N+1), 1]`, not `[0, 1]`; see `SearchStatus`
  for the three possible outcomes. In the `FLOOR_LIMITED` case, the returned alpha is exactly the
  floor `1/(N+1)` -- **not** whatever smaller alpha the paper's own definition of the search target
  would imply, if that value lies below what this calibration set's size can resolve. Below the
  floor, no quantile level in an `N`-score calibration set can express a smaller alpha (the level
  formula would need to exceed 1); returning the floor, with `U` evaluated at that same alpha (on the tuning set, or on the evaluation
  set if one is passed), is
  the tightest claim this calibration set can back. This replaces the coverage-guarantee argument
  the pre-fix code relied on (it silently clipped the quantile
  level instead, without adjusting the returned alpha to match, voiding the guarantee below the
  floor).

## Architecture: agnostic core, backend-specific integrations

"Backend-agnostic" applies to the CORE, not to the whole package. The package legitimately
contains backend-specific code; what matters is where it lives and the direction of dependencies.

### Dependency rule

- **Core** (`uncertaintyQuantifier`, alpha-search functions, masked quantile): imports ONLY numpy,
  jax and scipy. scipy (a declared dependency, `scipy>=1.13`; jax requires it too) is imported
  lazily, inside the confidence-bound computation of `uncertainty_at`, so `import utrace` and every
  call without `delta` never load it (`tests/core/test_scipy_import_is_lazy.py`). NEVER imports
  torch, onnx, or any backend, and NEVER imports from the backend subpackages below. Data flow is always: user code → backend wrapper → softmax output → core
  (`calibrate`/`predict`/`get_uncertainty`/`tune_alpha`/`uncertainty_at`).
- **`utrace.utils.pytorch.*`**: everything that touches torch — `Pytorch_wrapper`, example
  models, dataset loaders, transforms, and any helper that needs torch (e.g. `flatten_batch` /
  `unflatten_batch` when operating on torch tensors).
- **`utrace.utils.onnx.*`**: reserved namespace for an ONNX backend, following the same rule when
  one is built. No implementation exists yet — `utrace/utils/onnx/` is not part of the tracked
  source tree.
- **`utrace.utils`** (root): only truly backend-agnostic helpers (pure numpy).
- The JAX backend's GPU acceleration is available via the optional extras `cuda13` and
  `rocm7-local` (neither declares torch). The PyTorch backend (`utrace.utils.pytorch.*`) is
  reached differently: `utrace` never installs torch for a library user, it only requires torch to
  already be present (the `examples` extra is the one exception, for running `scripts/`;
  contributors get torch from the `dev`/`dev-cuda13`/`dev-rocm7` groups — see "Environment
  setup" above). Either way, the core must be installable and importable WITHOUT torch.

### Placement test for each symbol

Does the function import or assume a backend?
- Yes → it belongs in that backend's subpackage (`utils/pytorch/`, `utils/onnx/`).
- No (pure numpy/JAX) → it may stay in `utils/` root.

For example: `flatten_batch`, `unflatten_batch`, `unflatten_pixels`, `unflatten_set_sizes`,
`view_classify` all touch torch tensors, so they live in `utils/pytorch/`. `get_coverage`,
`relabel`, `check_row_sums` are pure numpy, so they stay in `utils/` root, which is itself
torch-free — guarded directly by
`tests/core/test_import_properties.py::test_core_does_not_import_torch`.

## Documentation ownership

A change owns the documentation its own change falsifies, and corrects it in the same commit.
Claims that were already false before the change are reported, not fixed, and go to a dedicated
documentation pass. Deferring the first kind is what produced the drift the 2026-08-21 docs
audit found.

Finding what a change falsified is a mechanical step, not a matter of recall. Take every symbol,
file path and directory name added or removed in the diff, and `git grep` each one across all
tracked `.md` files. Unconditionally: if the change adds or removes tests, search the
documentation for test counts; if it deletes files, search for those paths and regenerate any
tree listing; if it changes a public signature, search for that symbol.
