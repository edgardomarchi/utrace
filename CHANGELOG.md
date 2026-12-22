# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.4.0] - 2026-12-22

Upgrading from 0.3.x: existing classification code keeps working. Nothing public is removed or
renamed, no new dependency is required, and the results of `calibrate`, `tune_alpha`,
`get_uncertainty`, `predict` and `uncertainty_at` (the default `U_delta` included) are bit-for-bit
those of 0.3.0. One thing can break code that reaches into the object: `uq.score_` is now a score
object (`LAC()`, with `name`, `evaluate`, ...), not the `lac` function, and it is not callable, so
code that calls it, or compares it with that function, must change. Everything else is new and
optional: `score='abs_error'`, the `tol`/`target_ratio`/`bound` arguments, `uncertainty_budget`,
`Betting`. (The `eps=` alias listed under Deprecated first appears in this release; no 0.3.x code
uses it.)

### Added
- Regression: `UncertaintyQuantifier(score='abs_error')` quantifies the uncertainty of a regression
  model's point predictions with the absolute residual `|y - y_hat|`. An error is a prediction
  outside a tolerance window chosen by the user, `B = y_hat ± tol`; the search finds the smallest
  alpha whose mean overlap ratio `|C ∩ B| / |C|` over covered samples is at least `target_ratio`,
  and `predict` returns the interval `(lower, upper)`. Predictions must be a 1-D array of point
  predictions with the targets' shape; anything else (an `(n, 1)` column included) raises
  `ValueError`.
- Score objects (`src/utrace/scores/objects.py`): `Score`, the base class, and the two scores
  `LAC` (`score='lac'`) and `AbsResidual` (`score='abs_error'`), exported as `utrace.Score`,
  `utrace.LAC`, `utrace.AbsResidual` and from `utrace.scores` (with `TolParams`, the per-call
  parameters of `AbsResidual`). `UncertaintyQuantifier(score=...)` accepts the string or a `Score`
  instance, and `uq.score_` is now the score object. Classification results are bit-for-bit
  unchanged.
- `tol` and `target_ratio`, keyword-only, on `get_uncertainty` and `tune_alpha`; `tol` on
  `uncertainty_at`. `tol` is required for `'abs_error'`; `target_ratio` defaults to 1.0 and must
  lie in `(0, 1]`. Both belong to the call, so one calibrated quantifier can be swept over them
  without recalibrating or recompiling.
- Concentration bounds as objects (`src/utrace/bounds.py`): `Bound`, `SampleStats`, `Hoeffding`,
  `EmpiricalBernstein` and `Tightest` (the largest of its members' lower bounds, the level split
  evenly), exported from `utrace`. `uncertainty_at(..., delta=..., bound=...)` selects the lower
  bound on the efficiency term `EC` (a `Bound`, or `'hoeffding'` / `'empirical_bernstein'`), at
  level `delta/2`; the coverage bound stays Clopper-Pearson. The default, `Tightest((Hoeffding(),
  EmpiricalBernstein()))`, reproduces the previous `U_delta` bit for bit. `bound=` without `delta`
  raises `ValueError`.
- `utrace.Betting` (`bound='betting'`): the betting lower confidence bound of Waudby-Smith and
  Ramdas (J. R. Stat. Soc. B, 2024; Theorem 3 and Remark 3, hedged capital, lower side), ported
  from the ACDC notebook. It reads the per-sample values, so `uncertainty_at` computes them only
  for such a bound. Its result depends on the order of the values: by default they are permuted
  with a fixed seed (`order="permute"`, `seed=0`); `order="given"` keeps the evaluation order.
- `UncertaintyQuantifier.uncertainty_budget(softmax, y, alpha, *, delta, tol=None, bound=None)`
  returns an `UncertaintyBudget`: the unchanged `UncertaintyEvaluation` of `uncertainty_at`, and
  `U_delta` split exactly into `error` (the model's error on the evaluation set),
  `accepted_not_covered` and `selection` (structural) and `coverage` and `efficiency`
  (statistical), each a `BudgetComponent` with a `ComponentKind` and the method that produced it;
  plus `error_upper`, the Clopper-Pearson upper bound on the error. For `'lac'` the terms are the
  usual decomposition of `U_delta - err` (empty set on a correct answer, multi-label, coverage,
  `EC`). New `Score.accepted` (the acceptance indicator `1{y in B}`), implemented for both scores;
  its default raises `NotImplementedError`, so only `uncertainty_budget` needs it.
- Single-estimand bounds in the budget: `budget.V` and `budget.W` (`SingleEstimandBound`), one lower
  confidence bound at the full `delta` on the mean of `V = pi 1{y in C}` (`U_delta_V`, a direct bound
  on the paper's `U* = 1 - e p`) and of `W = V + 1{y in B, y not in C}` (`U_delta_W`, which keeps the
  term the paper drops), each with components summing to it (`error`, the structural terms, and the
  statistical `margin`). `bound=` selects the bound; the default sums are formed in the jitted
  evaluation, and the per-sample values are transferred only for a bound that needs them.
- `uncertainty_budget(..., units=...)`: the independent unit of each evaluation sample (e.g. the
  patient of each pixel). `V`, `W` and their components are averaged within each unit and the bound
  is taken over the unit means, so the estimand becomes unit-averaged. `units` does not select
  samples (that is `classes=`, with which it combines); the product bound stays sample-level.

### Changed
- `scripts/btorch_MNIST_test.py` gains `--json PATH` (writes the plotted numbers), `--iterations N`
  (repetitions of the noise sweep) and `--seed N` (a reproducible run). Without them its behaviour
  is unchanged.
- `tune_alpha`'s parameters after `max_iters` (`tol`, `target_ratio`) are keyword-only.
- `tol` or `target_ratio` given with `score='lac'` raises `ValueError` instead of being ignored.
- `classes=` with a score that does not support it (`'abs_error'`) raises `ValueError` at
  construction.
- `tol` must be finite and `> 0`.
- Documentation: CONTRIBUTING gains a section on the bound objects and the uncertainty budget, and
  the README a budget example for classification and for regression. Tracked documentation and
  comments no longer refer to internal reports that are not part of the repository; the facts they
  pointed to (dates, machines, commits, figures) are stated in place. `project_tree.md` is
  regenerated.

### Deprecated
- `eps=` on `get_uncertainty`, `tune_alpha` and `uncertainty_at`: an alias of `tol=` that emits a
  `DeprecationWarning` (`TypeError` if both are given). It will be removed in 0.5.0.

### Fixed
- In the regression support above (never released): the overlap ratio is 1, not 0, when the
  interval collapses to the point prediction (`q_hat == 0`, so the interval lies inside the
  window); there is no longer a `1e-8` floor on the interval length.
- In the regression support above: the search used one target rule for its iterates
  (`>= target_ratio - 1e-6`) and an exact one for the floor check and the step. It could report
  `CONVERGED` at an alpha whose overlap ratio was below the target, and, with a metric that
  depends on alpha directly, return an alpha below the floor `1/(N+1)`. One exact rule is now used
  everywhere.
- `scripts/btorch_MNIST_test.py` now moves the Bayesian model and the test batch to the selected
  device. Before, on a GPU machine only the training used the GPU and the Monte Carlo loop silently
  ran on the CPU.

### Documentation
- `notebooks/periodic_verification_demo.py` (jupytext) commissions one frozen `utrace` instrument on
  an MNIST classifier and verifies it periodically under contrast loss and AWGN: what `U`,
  `U_empirical` and `U_delta` say against the measured error, the drift tests and the label-free
  alarms, and what recalibrating hides.
- `notebooks/acdc_periodic_verification.py` (jupytext) does the same for a pre-trained cardiac MRI
  segmentation model on the ACDC data, with one frozen quantifier per class, under AWGN, blur and a
  bias field, and states the bound at patient level, the unit of independence.
- Both notebooks take a model parameter, `UTRACE_NB_MODEL`: on MNIST the CNN (`cnn`, the default) or
  a fully connected classifier (`fc`); on ACDC the Kerfoot network (`km`, the default) or the Bai et
  al. network (`bm`). The default model's outputs and cache names are unchanged; the other model's
  carry its name.
- `notebooks/run_notebook.py` executes one of the notebooks for a chosen model and saves it under
  `notebooks/_build/`, dropping the cells tagged for the other model.
- `notebooks/acdc_bm_cache.py` builds the softmax cache of the Bai et al. network (`bm`) that
  `notebooks/acdc_periodic_verification.py` reads. It needs TensorFlow, which has no wheel for the
  project's Python, so it runs in an isolated environment (`CONTRIBUTING.md`, "Notebooks").
- `notebooks/model_comparison.py` (jupytext) puts the full-mode results of the two models of each
  dataset side by side. It recomputes nothing: it reads the four results files from
  `notebooks/_build/`.
- `notebooks/periodic_verification_x_measurement.py` (jupytext) is the regression counterpart of the
  periodic-verification notebooks: it commissions one frozen `UncertaintyQuantifier(score='abs_error')`
  on a synthetic regression problem, `Y = f(X) + noise`, and verifies it periodically while the
  covariate is degraded by sensor noise (`x_noise`) or quantization (`x_quantization`). It follows
  coverage, `U`, `U_empirical` and `U_delta` and the split of `U_delta` into its structural,
  coverage and `EC` terms, frozen against recalibrated, and checks the false-alarm rate of the
  label-free alarms on clean data. `UTRACE_REG_QUICK=0` runs the full version (30 repetitions; 3 by
  default). It needs the `notebooks` group, `matplotlib`/`pandas` (`viz`), `scipy` and `scikit-learn`
  (in the `dev*` groups); results and figures go to `notebooks/_build/`.
- `scripts/regression_montecarlo.py` repeats, for each tolerance of a grid, a split of independent
  calibration, tuning, verification and large reference sets of synthetic regression data
  (heteroskedastic noise by default; the settings are constants at the top of the file). Each
  repetition tunes alpha with `get_uncertainty`, evaluates it with `uncertainty_at(..., delta=...)`
  and compares `U*`, `U`, `U_empirical` and `U_delta` with the uncertainty measured on the reference
  set; it prints a mean and 5th/95th percentile summary and plots it. `scripts/regression_example.py`
  runs the same kind of experiment on the dataset generators and a scikit-learn model.
- The synthetic and UCI data generators of the regression examples live in
  `scripts/regression_data/`, not in the installed package: they need `scikit-learn`, which only the
  `dev*` groups carry. `scripts/regression_example.py` and the regression notebook now call the
  package with `tol=` (not the deprecated `eps=`), so they run without a `DeprecationWarning`; their
  output labels are unchanged.
- The notebooks are not part of the installed package.

## [0.3.0] - 2026-10-17

Upgrading from 0.2.x: three changes can affect existing code. Labels outside `[0, K)`, and
floating-point labels that are not finite and integral, now raise `ValueError` instead of being
silently aliased or truncated; string and object labels raise `ValueError` instead of `TypeError`.
`get_uncertainty` without an evaluation set now emits a `TuningDataReuseWarning`, which fails under
`-W error`; pass `eval_softmax`/`eval_y` or filter the warning. `scipy>=1.13` is a new declared
dependency.

### Added
- `UncertaintyQuantifier.tune_alpha(softmax, y, max_iters=30)`: selects alpha on a tuning set and
  returns it, without measuring `U` there. Same search, status and `SearchStatusWarning` as
  `get_uncertainty`.
- `UncertaintyQuantifier.uncertainty_at(softmax, y, alpha)`: measures `U = 1 - EC * (1 - alpha)` at a
  given alpha on an evaluation set, and returns an `UncertaintyEvaluation` with `U`, `EC` and the
  counts `n_covered`, `n_valid`, `n_succ` (the inputs of the confidence bound below). The
  evaluation set can be any size; it is not limited by `max_batch_size`. `U` is `nan`, not `1.0`, if
  it holds no sample of the calibrated class group. Raises `ValueError` for an uncalibrated
  instance, a row-count or column-count mismatch, or an alpha outside `[1/(N+1), 1]`.
- `get_uncertainty(..., *, eval_softmax=None, eval_y=None)`: when both are given, alpha is selected on
  the tuning set and `U` is measured on the evaluation set, so the two estimates no longer share
  data. Giving only one raises `ValueError`. The return value is still `(U, alpha)`.
- `utrace.UncertaintyEvaluation` and `utrace.TuningDataReuseWarning`.
- `uncertainty_at(softmax, y, alpha, *, delta=None)`: with `delta` in `(0, 1)` it returns `U_delta`, a
  one-sided upper confidence bound at level `1 - delta` on `U* = 1 - e * p` (`p` the coverage,
  `e = E[1/|C| | covered]` at that alpha), which bounds the model's error probability; any other
  `delta` raises `ValueError`. It is
  `1 - EC_lower * coverage_lower` with a Clopper-Pearson bound on `p` and a lower bound on `e`,
  each at level `delta/2` (union bound). The bound on `e` is `EC` minus the smaller of a Hoeffding
  margin and an empirical Bernstein margin (Maurer and Pontil (2009), "Empirical Bernstein Bounds
  and Sample Variance Penalization", COLT, arXiv:0907.3740, Theorem 4), each one-sided at `delta/4`;
  the empirical Bernstein margin is much smaller when the sets are mostly singletons, and over the
  grid examined the minimum is at most about 9 % wider than a Hoeffding margin at `delta/2`. It needs independent, representative evaluation samples and
  the paper's uniform-selection assumption; the code checks neither. `U` stays the point estimate
  `1 - EC * (1 - alpha)`.
- `UncertaintyEvaluation` gains the fields `coverage`, `U_empirical` (`1 - EC * coverage`), `delta`,
  `coverage_lower`, `EC_lower`, `U_delta`, appended after the original five with defaults. `coverage`
  and `U_empirical` are always computed; the bound fields are `None` without `delta`.
- `scipy>=1.13` is now a declared dependency (jax already required it). It is imported only when
  `delta` is given; `import utrace` does not load it.

### Changed
- Labels outside `[0, K)` (`K` the number of softmax columns) now raise `ValueError` in `calibrate`,
  `get_uncertainty`/`tune_alpha` and `uncertainty_at`. They used to alias silently to the last class
  (`-1` wraps, anything `>= K` clamps), giving a wrong coverage and `EC`. `calibrate` also rejects
  `classes` outside `[0, K)`. There is no `ignore_index`.
- Labels with a floating dtype must now be finite and integral in `calibrate`,
  `get_uncertainty`/`tune_alpha` (tuning and evaluation labels) and `uncertainty_at`; `0.9`,
  `-0.5`, `nan` or `inf` raise `ValueError` naming the first offending value and its count. They
  used to be truncated toward zero by the integer cast (`0.9` became class 0, `-0.5` became 0 and
  passed the range check). Integral floats such as `2.0` give exactly the same results as `2`.
  Boolean labels are accepted as 0/1; complex, object and string labels raise `ValueError` (string
  and object arrays used to raise `TypeError` from the jax conversion).
- The tuning path now checks the softmax trailing shape against the one `calibrate` recorded, and a
  batched `calibrate` with a different trailing shape raises `ValueError`.
- `get_uncertainty` called without an evaluation set now emits a `TuningDataReuseWarning` on every
  call: `U` is then estimated on the same samples that selected alpha, which correlates the errors in
  alpha and in `U`. Returned values are unchanged. The warning is a `UserWarning`, independent of
  `SearchStatusWarning`; silence it with
  `warnings.filterwarnings("ignore", category=TuningDataReuseWarning)`, or avoid it by passing an
  evaluation set.

### Documentation
- `README.md` no longer calls `U` a guaranteed upper bound: `U` is a point estimate with no
  confidence level, and `U_delta` holds only under the stated independence and uniform-selection
  assumptions.
- `notebooks/mnist_method_evaluation.py` (jupytext) evaluates `tune_alpha`, `uncertainty_at` and
  `U_delta` on a trained MNIST model; a `notebooks` dependency group runs it. The notebook is not
  part of the installed package.

## [0.2.0] - 2026-09-24

Upgrading from 0.1.x: two changes can break existing code. `predict()` no longer accepts
`force_non_empty_sets` — remove the argument if you pass it; it already had no effect. Assigning
`alpha` below `1/(N+1)` now raises `ValueError` instead of silently clipping — assign `1/(N+1)`
explicitly instead.

### Fixed
- `get_uncertainty` no longer crashes when passed a device-resident (e.g. GPU) label array while
  the softmax argument is also device-resident. The label array is now routed through the same
  device-reconciliation path already used for the softmax argument.
- The alpha search in `get_uncertainty` no longer returns an invalid result when the base model's
  error rate is below what the calibration set can resolve, roughly `1/(N+1)` for `N` calibration
  scores. Previously the search could walk to `alpha = 2**-max_iters` (about 9.3e-10 at the default
  `max_iters=30`) and return a `U` that was not a bound. The search now operates on `[1/(N+1), 1]`
  and reports its outcome in the new `search_status_` attribute:
  - `CONVERGED`: the ordinary case.
  - `FLOOR_LIMITED`: the target is already met at the floor `1/(N+1)`. `U` is determined by the
    size of the calibration set, not by the model.
  - `INFEASIBLE`: no alpha in the domain meets the target. The trivial bound `U = 1.0` is
    returned, with `alpha = 1.0`. That alpha is the boundary of the search domain, not an
    operating point: passed to `predict()` it produces the smallest possible prediction sets, the
    opposite reading of `U = 1.0`.

  A `SearchStatusWarning` is emitted whenever the status is not `CONVERGED`.
- The alpha search now returns the smallest feasible alpha it visited, with `U` evaluated at that
  same point. It previously returned its last iterate, feasible or not. Because the search
  criterion changes in steps at the grid points `k/(N+1)`, the result depended on the parity of
  `max_iters`. The shift is one order statistic of the calibration scores: a difference of 0.097
  in `U` was observed with `N = 18`; at larger `N` it is correspondingly smaller.
- Assigning `alpha` below `1/(N+1)` now raises `ValueError`. Previously it clipped the quantile
  level and stored the out-of-range value, so `alpha` did not match the quantile in use. Code that
  relied on the clip should assign `1/(N+1)` explicitly; assigning exactly that value does not
  raise.

### Changed
- `utrace.utils.get_coverage` no longer prints to stdout when coverage exceeds 0.99; the message
  is emitted through the module logger at INFO level.

### Removed
- `predict()`'s `force_non_empty_sets` parameter. It was accepted and documented as functional but
  had no effect: the underlying jit-migrated prediction path never implemented it, so the value
  was discarded for every caller regardless of what was passed.
- Test scaffolding (`src/utrace/tests/`) that was being shipped inside the built wheel. It tested a
  function that no longer exists in `src/` and could not run under the project's current test
  configuration.

### Added
- `utrace.SearchStatus` and `utrace.SearchStatusWarning`.
- `UncertaintyQuantifier.search_status_`: the outcome of the most recent `get_uncertainty` call.
  It is `None` before any search has run, after `reset()`, and after a call whose tuning set
  contains no sample of the calibrated class group.

### Documentation
- `CONTRIBUTING.md` documents three departures from the published paper: the search criterion (an
  unconditional proxy for the paper's conditioned criterion, needed for bisection; `U` itself is
  unchanged), a quantile index that is conservative by one order statistic, and the search domain
  and outcomes above.
- A documentation correction pass brought several project documents back in line with the current
  state of the repository.

## [0.1.0] - 2026-08-21

Initial release.

[Unreleased]: https://github.com/edgardomarchi/utrace/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/edgardomarchi/utrace/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/edgardomarchi/utrace/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/edgardomarchi/utrace/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/edgardomarchi/utrace/releases/tag/v0.1.0
