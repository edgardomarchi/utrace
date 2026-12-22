# U-TraCE — Backlog

Open work only. Split out of MIGRATION.md on 2026-08-19. Entries resolved or superseded before the split were filtered out; where the resolution carried a finding worth keeping, it moved to FINDINGS.md instead.

## Backlog (does not block the phases)

- **Golden test with a trained model — priority raised, 2026-09-22 correction pass.** Was a
  one-line note ("current ones use an untrained model: reproducible but in a degenerate regime,
  unstable alphas"); raised here with the evidence the alpha-search fix produced. Of the golden
  suite's 20 `get_uncertainty` calls (10 classes x 2 noise levels), **16 never reach a feasible
  alpha at all** — the untrained CNN's near-uniform output keeps the mean prediction-set size `>
  1` across the entire searched domain, so `SearchStatus.INFEASIBLE` is the common case, not the
  exception, for this golden. The current golden therefore mostly measures the `INFEASIBLE`/
  upward-saturation regime, not ordinary convergence — and that is precisely why a `0.136`
  absolute change in `mean_coverages.npy` (see FINDINGS.md, "Alpha search..." entry) could be
  accepted as an expected, mechanically-explained consequence of this fix without the golden
  itself teaching anyone whether the FIX's actual target regime (interior, `CONVERGED` alphas at
  ordinary `N`) works correctly across a range of models/data: only 4 of the 20 calls exercise
  that regime at all. A trained-model golden would shift the suite's own coverage toward the
  regime the package is meant to be used in.
- `get_uncertainty_grid` (a proposed name, not an existing method; the `_from_proba` suffix was dropped from the public API by the rename batch): alpha search by grid, as a method separate from the binary search (kept to investigate differences). Pending.
- `tuning_stability(probs, y, n_splits)`: diagnostic for tuning-set size adequacy (runs the search on disjoint subsets and reports spread). This is the formalization of the "L random splits" scheme from the paper.
- **A torch-free version of the max_iters-stability regression test (2026-09-22).** The only guard
  for "the search's returned `q_hat`/conditioned mean are independent of `max_iters`" currently
  lives in `tests/integration/torch/test_search_max_iters_stability.py`, behind the `examples`/
  torch extra. A synthetic, `tests/core/`-compatible equivalent was attempted first (4,320
  `(N,B,K,seed)` Dirichlet-based combinations tried) and none reproduced the exact grid alignment
  that makes the property non-trivial to check (any case that merely "converges" already satisfies
  it under the fixed code, by construction — the point of a regression test is one where the OLD
  code would have failed, which requires the feasibility crossing to fall very close to a quantile
  grid point `k/(N+1)`, a specific alignment, not a generic property of random data). The right
  construction is analytic, not searched-for: choose `N` and a target grid index `k` (`0 < k <
  N`), then craft calibration scores and a handful of tuning-sample scores so that the mean
  set-size-vs-alpha curve is engineered to cross 1 within the same narrow window bisection resolves
  around `alpha = k/(N+1)` — by placing at least one tuning sample's own conformity score strictly
  between the two calibration scores at order-statistic indices `k-1` and `k`, so that whichever of
  the two gets selected as `q_hat` changes that sample's set membership. Not designed further here.
- **sklearn as a test dependency, reported not acted on.** `scikit-learn` is declared in all
  three dependency groups (`dev`, `dev-cuda13`, `dev-rocm7`), and its only reachable use anywhere
  in `src/`, `tests/` or `scripts/` is
  `src/utrace/utils/pytorch/model_wrapper.py:4`'s `from sklearn.base import BaseEstimator` —
  which carries its own `# TODO: not needed anymore` comment from the author. That import is
  exercised by the test suite only because `tests/integration/torch/test_golden_mnist.py` imports
  `Pytorch_wrapper` from `model_wrapper.py`. If the import is removed, `scikit-learn` stops being
  a test dependency (and could drop out of the three groups entirely, pending confirmation
  nothing else picks it up). Flagged per instruction, not acted on — the comment's author should
  confirm the "not needed anymore" claim before the import is actually removed.
  [ESTABLISHED] Not removable, and the comment is wrong. `BaseEstimator` is used as a base class
— `class Pytorch_wrapper(nn.Module, BaseEstimator)` — so removing the import raises NameError
at class-definition time. It is paired with `__sklearn_is_fitted__`, the special method
sklearn's check_is_fitted looks for, so the inheritance is deliberate scikit-learn
compatibility. scikit-learn therefore stays a test dependency. The `# TODO: not needed
anymore` comment on that import is stale and actively misleading — it produced one wrong
backlog item already. Removing the comment, not the import, is the correct follow-up.
  [RESOLVED] The comment on that import now reads `# base class; see __sklearn_is_fitted__ below`.
- Performance benchmark per phase.
- Buffer/padding design for high-volume regimes (segmentation): the fixed-size `_max_N` buffer must currently be sized per class by hand. Consider a design that scales without manual sizing (without reintroducing variable shapes / JAX recompilation).

### TODO: make device handling in to_jax() explicit (deferred)

`to_jax()` (utils/tensors.py) currently handles a device mismatch silently.
For a CUDA tensor with a CPU JAX backend, the DLPack path raises, the exception is caught and logged at `debug` level, and execution falls through to a `.cpu().numpy()` copy to host. The result is correct, but the host transfer is invisible: a user who believes they are running zero-copy on GPU is silently paying a copy on every call, with no visible signal.

This contradicts the intended design goal (use the user's backend device by default, with an option to specify the device explicitly).

When addressing device handling (separate task, own branch / design discussion):
- Make a device mismatch explicit rather than silent — a visible warning, an error, or a `device=` parameter controlling the behavior.
- Narrow the `except` around the DLPack call: it currently catches all exceptions and routes them to `logger.debug`, which also hides non-device failures (unsupported dtype, version mismatch, malformed array). Catch only the expected device/DLPack exceptions and let the rest propagate.

Out of scope for the current script-migration work. Recorded here so the context is not lost.

- [Phase 6] Zero-copy in tuning: `get_uncertainty`'s (renamed from `get_uncertainty_from_proba`) body does `np.asarray(to_jax(...))` on both its `softmax` and `y` arguments — anchor by the adjacent bare `# TODO: _get_uncertainty_jit_impl espera numpy (lo convierte a jnp adentro)` comment and by the `np.asarray(to_jax(...))` calls themselves, not by line number: this entry already tracked three prior line-number drifts (`417-418` → `355-356` → `435-436`) before Batch 1 caused a fourth, to `507-508` — each drift came from unrelated line-count changes elsewhere in the file, never from this call site being touched, so recording a fifth number would just repeat the pattern that made the first three stale. Forces a host copy and negates DLPack zero-copy on the tuning path; `calibrate` / `predict` (renamed from `calibrate_from_proba` / `predict_from_proba`) keep zero-copy. Make tuning consume the jnp array directly. Perf impact is UNMEASURED (the RTX 3070 GPU benchmark in FINDINGS.md measured the calibration path, not the tuning/uncertainty path).

  **Device-reconciliation coupling — read before implementing.** Found by the 2026-08-21 docs
  audit (H4) and confirmed by Batch 1's own fix. `_get_uncertainty_jit_impl` currently rebuilds
  fresh host numpy arrays internally regardless of the caller's device, which is exactly what
  makes the two outer `np.asarray` calls removable today without reopening a device-mismatch
  crash on their own. Implementing "make tuning consume the jnp array directly" as literally
  described means rewriting that internal host padding to preserve device residency too — and
  once it does, `get_uncertainty` needs the same device-reconciliation logic `calibrate()` gained
  in commit `7f140ea` (see "Step C: device-commitment risk" in FINDINGS.md) and `get_uncertainty`
  itself gained in Batch 1 (2026-08-21), or this item will
  reopen the exact `ValueError: Received incompatible devices for jitted computation` crash those
  two fixes closed — this time inside `_search_uncertainty`. Not implemented by this entry as
  currently scoped; recorded so the next person to pick it up does not have to rediscover it.

  **Also covers the evaluation-set arguments.** `uncertainty_at` (and so `get_uncertainty` with
  `eval_softmax`/`eval_y`) repeats the same `np.asarray(to_jax(...))` host copy on both of its
  arguments and rebuilds its padded arrays with `jnp.asarray`. Those arrays are uncommitted, which
  is what keeps it free of committed-device mismatches today: the jitted computation then runs on
  the device of the committed calibration buffer (see MIGRATION.md, E1), not on the default
  device. Making the tuning path zero-copy means making
  that path zero-copy too, under the same `calibrate`-style `devices()` reconciliation. Its GPU-only
  test is `tests/core/test_eval_set_device_reconciliation.py`.

- Disconnected `transform` parameter in MNIST_example.py: main() receives a `transform`  argument but the noise injection (~:176) uses a hardcoded `AddGaussianNoise`, ignoring it — so the __main__ transform_str dispatch (AWGN/RandomPerspective/ElasticTransform) currently has no effect on the experiment; AWGN is always applied. Likely a remnant of the lambda->class migration done to support num_workers>0 (a lambda transform is not picklable   and breaks multi-worker DataLoaders). To resolve: decide whether to reconnect the transform  sweep (as other scripts do) or whether fixed-AWGN is intentional for this script. If  reconnecting, note the three transforms have different signatures (AddGaussianNoise(0., n), RandomPerspective(n, 1), ElasticTransform(n)), so the swept parameter must be mapped per signature — this is a behavior change, warranting its own commit and revalidation. Separate from the I/O refactor.

- to_jax DLPack unaligned-copy: even for genuine tensors the DLPack path can emit "buffer is not aligned ... Creating a copy", so zero-copy is not guaranteed. Decide whether to make such copies VISIBLE (warn/error) rather than silent. Connects to the existing to_jax device-handling backlog item. Perf/observability task.

- User-configurable target device for to_jax (like torch's device=): host arrays currently go to JAX's default compute device; a future API should let the user choose. The current fix is written so the default-device path is the single point a future device= would generalize.

- Noise-sweep scripts rebuild the dataset (and DataLoader) inside the iteration loop, partly to reshuffle the split per iteration and partly to change the noise level. Reconstructing the full dataset per iteration is wasteful — only the noise (and the split) need to change, not the 60000-sample base. Optimization: instantiate the base dataset (and loader) ONCE outside the loop, and inside the loop either mutate the transform's sigma (transform.std sigma — valid because AddGaussianNoise reads self.std in __call__, not __init__) or reassign it (dataset.transform = AddGaussianNoise(0., sigma)). IMPORTANT: the random_split must STAY inside the loop (with a varying generator) to preserve per-iteration reshuffling — only the dataset/loader construction moves out. Caveat: mutating transform.std from the main process only propagates with num_workers=0; with spawn/fork workers, each worker holds its own copy and the loader would need rebuilding (ties into the num_workers decision). Applies to several sweep scripts (MNIST_class_conditional, and others with a noise sweep). Behavior-adjacent — revalidate numbers after the change. Its own diagnostic + commit.

- **Classifier/Regressor split: decided — one class, driven by score objects.** There is no
  split into `UncertaintyQuantifierClassifier`/`UncertaintyQuantifierRegressor`. A single
  `UncertaintyQuantifier` holds a score object (`self.score_`), and everything task-specific lives
  in it: `src/utrace/scores/objects.py` defines the frozen-dataclass base `Score` and the two
  shipped scores, `LAC` (`score='lac'`) and `AbsResidual` (`score='abs_error'`). The core never
  branches on the task. Per-call parameters (`tol`, `target_ratio`) are resolved by the score into
  a traced pytree (`TolParams`), so sweeping them on one calibrated instance compiles once. The
  fixed search (`_search_uncertainty`: floor at `1/(N+1)`, smallest-feasible-alpha return,
  `SearchStatus`/`SearchStatusWarning`; see FINDINGS.md, "Alpha search: floor, feasible-alpha
  return, status propagation") is the one shared search; it takes its metric (`score.evaluate`)
  and its rule (`score.feasible`/`score.step_up`) from the score. Classification is bit-for-bit
  unchanged. New scores are `Score` subclasses; see the entries below.

- **Order-statistic search (candidate for the shared search).** The search criterion depends on
  alpha only through `q_hat`, which itself takes only `N` distinct values (one per
  calibration-buffer order statistic) — the search could run directly on the integer
  order-statistic index instead of on continuous alpha via `fori_loop` bisection: integer
  bisection over `{0, ..., N-1}` in `ceil(log2 N)` steps, with no oscillation and no
  `max_iters`-parity dependence, because there is no continuous step function to straddle. It
  plugs into the shared search without changing the score protocol: `score.evaluate` already takes
  `q_hat` (not alpha), so the loop would set `q_hat = cs_sorted[k]` and call the same
  `score.evaluate`/`score.feasible`. Changes every classification alpha and golden value, so it
  would be opt-in (a static argument or a score attribute). Not designed, not started.

- **Closed form for constant `pi` (optional fast path).** With `AbsResidual` and the fixed window
  `B = y_hat ± tol`, the interval and the window share their centre, so every covered sample has
  `pi = min(1, tol/q_hat)`: the search is feasible exactly when `q_hat <= tol/target_ratio` (and
  some tuning sample is covered), and the smallest such alpha is a `searchsorted` on the sorted
  calibration buffer. An optional score member (e.g. `closed_form_alpha(cs_sorted, n_cs, params)`
  returning `None` when not applicable) with the bisection as fallback; it must be tested against
  the bisection. It changes regression alphas (exact step boundaries instead of dyadic bisection
  points) and the last ulp of `EC` (`min(1, tol/q_hat)` vs. the intersection ratio). Recorded in
  CONTRIBUTING.md, "Departures from the published paper"; not implemented.

- **CQR and normalized CP as `IntervalScore` subclasses.** An intermediate `IntervalScore(Score)`
  would own what `AbsResidual` and these two share: the overlap efficiency over `B = center ± tol`
  (with the `q_hat == 0` guard), coverage, `predict -> (lower, upper)`, `TolParams` and the
  `>= target_ratio` rule. A subclass supplies `cal_score`, `region` and `center(output)`.
  Normalized CP: output `(n, 2) = (y_hat, sigma_hat)`, `s = |y - y_hat| / sigma_hat`,
  `region = y_hat ± q_hat * sigma_hat`, `center = y_hat`; `pi` varies per sample, so the search is
  needed (no closed form). CQR: output `(n, 2) = (lo_hat, hi_hat)`,
  `s = max(lo_hat - y, y - hi_hat)`, `region = [lo_hat - q_hat, hi_hat + q_hat]`; it has no native
  point prediction, so `center` must be defined (midpoint, or a third output column), and `q_hat`
  can be negative, so the region can be empty and needs its own branch. Both have rows of shape
  `(2,)`: `UncertaintyQuantifier._label_range` then reports `K = 2`, which these scores' (no-op)
  `check_label_range` must ignore, as `AbsResidual`'s does.

- **`AbsResidual` search: the `alpha = 1` end is never evaluated.** `_search_uncertainty`
  (`uncertaintyQuantifier.py`) starts at `alpha = 1.0` without evaluating it and bisects downwards,
  so the iterates lie in `(0, 1)`; only the floor `1/(N+1)` is evaluated apart from them. With
  `score='abs_error'`, when `alpha = 1` is the only feasible alpha (all calibration residuals but
  the smallest exceed `tol / target_ratio`, and the smallest covers a tuning sample), the search
  reports `SearchStatus.INFEASIBLE`, although the values it returns for that status (`alpha = 1`,
  `U = 1`) are the right ones; `CONVERGED` would be the correct status. Checked on `N = 21`
  residuals `[0.1, 1.0 ... 2.0]`, `tol = 0.5`, `target_ratio = 1`: `q_hat(alpha = 1) = 0.1 <= tol`,
  yet the status is `INFEASIBLE`. It matters because `INFEASIBLE` is documented as "no alpha meets
  the target", and a caller that stops on it discards a valid, if extreme, answer. Fixing it means
  evaluating `alpha = 1` once (as the floor already is) and letting it count as a feasible iterate;
  the shared search also serves `LAC`, whose boundary behaviour at `alpha = 1` was not examined, so the
  change needs its own golden check.
  The closed form of "Closed form for constant `pi`" would remove this and the next entry.

- **`AbsResidual` search: the feasible set can be a bounded interval.** The search metric is `0`
  when no tuning sample is covered (`AbsResidual.evaluate`), so at large alpha, where `q_hat` is
  small, the metric can fall below `target_ratio` again: the feasible set is `[alpha*, alpha_end)`
  and not `[alpha*, 1]`. The bisection (`_search_uncertainty`, docstring: "the feasible alphas form
  an upper interval") assumes an upper interval, steps up from an uncovered iterate, and can miss
  the feasible set altogether. Constructed case: `N = 100` calibration residuals `|N(0, 1)|`, 60
  tuning residuals all `> 1`, `tol = 1.5`, `target_ratio = 1`: the feasible alphas are about
  `[0.13, 0.34]`, the first iterate `alpha = 0.5` has no covered tuning sample, and the search
  returns `INFEASIBLE`. It also happens on exchangeable data when the tuning set is tiny: in a
  sweep of 563 random cases with `N = 20` and 3 to 5 tuning samples that had a non-empty feasible
  set, 37 were reported `INFEASIBLE` although feasible alphas below 1 existed. Larger tuning sets were not
  measured. Fixing it means either the closed form of
  "Closed form for constant `pi`" (the feasible set is then known exactly) or a search that treats
  "no covered sample" as unknown rather than as a metric of 0.

- **`AbsResidual` search: exact ties `tol / q_hat = target_ratio`.** Feasibility is decided by
  `metric >= target` on the floating-point mean of `pi` over covered tuning samples
  (`AbsResidual.evaluate`/`feasible`). When `tol / q_hat` equals `target_ratio` exactly, every
  covered `pi` equals `target_ratio`, but the mean of `m` equal floats is often not that float:
  for `target_ratio = 0.3`, `q_hat = 1.2647...` and `m = 46` the mean is `0.2999999999999999`,
  which is below the target, so the order statistic is declared infeasible. Measured: of 17 578
  random exact ties with `m` up to 60, 10 712 had a mean below the target; end to end with
  `get_uncertainty` (`N = 40`, 30 tuning samples), 255 of 364 exact ties made the search settle on
  a strictly smaller `q_hat` than the tied order statistic, i.e. a larger alpha than the exact
  comparison gives. The effect is one grid step of alpha, but it makes the result depend on the
  number of covered samples. Fixing it means a small relative tolerance on the comparison, or
  comparing `q_hat` with `tol / target_ratio` directly, which is exact on the order statistics
  (for the fixed window the metric depends on `q_hat` only).
  The closed form of "Closed form for constant `pi`" (with `AbsResidual` and the fixed window) is
  `alpha* = (g + 2) / (n + 1)` with the current, shifted quantile index (see "Quantile index" in
  CONTRIBUTING.md), where `g = #{r_i > tol / target_ratio}` over the `n` calibration residuals. It
  was checked against the bisection (`max_iters = 40`, `n = 20`, `target_ratio` in `{1, 0.8, 0.5}`,
  every `g` from 0 to `n`): equal in every `CONVERGED` case. The edges: `g = 0` is
  `FLOOR_LIMITED` and the search returns `1/(n+1)` (not `2/(n+1)`); `g = n - 1` gives `1.0`, which
  the search reports as `INFEASIBLE` (the first entry above); `g = n` is genuinely infeasible. It
  needs at least one covered tuning sample. It removes the first two entries here and, with an
  exact comparison on `g`, the third.

- **The search criterion is not monotone in `alpha` when `pi` varies per sample.** For `AbsResidual`
  with the fixed window `pi = min(1, tol / q_hat)` is the same for every covered sample, so the
  metric grows with alpha wherever a sample is covered. For scores whose `pi` differs between
  samples (normalized CP with `q_hat * sigma_hat`, CQR; neither is in the package yet), the mean of
  `pi` over the covered tuning samples is no longer monotone: as alpha grows `q_hat` shrinks, every
  `pi` grows, but the set of covered samples also shrinks, and it loses the samples with the
  highest `pi` first when they are the ones with the narrowest intervals. Checked on a numpy model of
  normalized CP (calibration 500, tuning 2000, `sigma` uniform in `[0.2, 3]`, `tol = 0.8`): the mean
  decreased 4.4 times per alpha curve on average over 20 curves. The bisection's upper-interval
  assumption (`_search_uncertainty`) then fails, and it can return an alpha that is not the
  smallest feasible one, or `INFEASIBLE`. Relevant before those scores are added: the entry
  "Order-statistic search" (a search on the order-statistic index, still assuming an upper
  interval) would not cover it by itself, but it is the natural place to also scan or bracket
  non-monotone metrics; see also "CQR and normalized CP as `IntervalScore` subclasses", whose
  subclasses need this search.

- **`Betting` can give a negative margin in `uncertainty_budget`.** `Betting` is valid at every
  sample size, so its lower bound can sit above the final sample mean. In `_single_estimand`
  (`uncertaintyQuantifier.py`) the `margin` component is `mean - lower` with `lower` clipped only
  from below at 0, so it is then negative. Checked on 3000 random samples of values in `[0, 1]`
  (sizes 30, 100, 300; Beta, Bernoulli and clipped normal values; `delta = 0.05`): `lower` exceeded
  the sample mean in 5, a rate of about 0.2 %, by up to 0.029. It is not a bug of the bound, but the
  documentation of the budget presents the margin as a non-negative statistical cost, and a
  diagnostic that reads `selection + margin < 0` as a violation of the uniform-selection
  assumption can fire when the assumption holds. Open: how to present it (document it, clip it in
  the display only, or use a fixed-`n` variant of the bound).

- **`DEFAULT_BOUND` is exported from `utrace.bounds` but not from `utrace`.** `bounds.__all__`
  lists it, but `src/utrace/__init__.py` (which defines no `__all__`) imports `Betting`, `Bound`,
  `EmpiricalBernstein`, `Hoeffding`, `SampleStats` and `Tightest` from `bounds` and not
  `DEFAULT_BOUND`, so `utrace.DEFAULT_BOUND` raises `AttributeError` and users reach it as
  `utrace.bounds.DEFAULT_BOUND`. It is the object the default of `uncertainty_at` resolves to, and
  anyone composing `Tightest` with another member starts from it. Decide whether to re-export it at
  the top level; the question is whether the top-level namespace should mirror every public name
  of `bounds`. Adding it is one import line plus an entry in the CHANGELOG, and does not change any
  result.

- **No public `q_hat`.** The quantifier keeps the conformal quantile only in private state
  (`self._state.q_hat`, set by the `alpha` setter); there is no `q_hat` attribute
  (`hasattr(uq, 'q_hat')` is `False`). A user who wants it, for instance to store it for periodic
  verification or to compare it with `tol`, has to set `uq.alpha` and read it back through
  `predict` (for `'abs_error'`, half the width of the interval). The docstrings of
  `get_uncertainty`, `tune_alpha` and `uncertainty_at` also say they do not set `self.q_hat`, which
  names an attribute users cannot see. Decide whether to expose it as a read-only property, and
  under which name (`q_hat` matching the docstrings, or a name that says it depends on the current
  `alpha`); until then those docstring sentences should say `alpha` and the internal quantile.

- **Missing `N == 0` guard on the tuning path; `NaN` search metric.** `uncertainty_at` raises when
  the instance is not calibrated, but `get_uncertainty`/`tune_alpha` do not check `N == 0` and run
  the search on an empty buffer. Whether that (or `NaN` model outputs) can produce a `NaN` search
  metric was not checked. The two score members `feasible` and `step_up` are kept separate so a
  `NaN` metric behaves exactly as before the score objects (for `LAC`: `NaN <= 1` and `NaN > 1` are
  both False); merging them into one rule is only safe once a `NaN` metric is known to be
  unreachable or is rejected explicitly.

- **`src/utrace/utils/regression_data/datasets.py` imports `sklearn` at module level inside the
  installed package.** `scikit-learn` is only in the `dev*` dependency groups, so importing
  `utrace.utils.regression_data.datasets` fails in a plain install; ruff also reports its two
  imports unused. It belongs to the regression examples work: move it to `scripts/`, or make the
  import lazy. Not done in the score-objects change, which leaves the examples untouched.
  [RESOLVED] The package moved, unchanged, to `scripts/regression_data/` (the example data
  generation is not part of the method). `scripts/regression_example.py`,
  `scripts/regression_montecarlo.py` and `notebooks/periodic_verification_x_measurement.py` import
  it from there; the wheel no longer contains it.

- **Remove the `eps` alias in 0.5.0.** `get_uncertainty`, `tune_alpha` and `uncertainty_at` accept
  `eps=` as a deprecated alias of `tol=` (`DeprecationWarning`; `TypeError` if both are given),
  through `_resolve_tol_alias` in `uncertaintyQuantifier.py`. Regression is planned to ship in
  0.4.0; in 0.5.0 delete the helper, the `eps=None` parameter of the three methods and the alias
  tests in `tests/core/test_score_objects.py`, and add a `### Removed` CHANGELOG entry.

- **A bound on a single estimand that includes the dropped term.** [IMPLEMENTED in
  `uncertainty_budget`, beside the product bound, which is unchanged.] `U_delta` bounds
  `U* = 1 - e * p` (`p` the coverage, `e = E[pi | covered]`), the product of two separately bounded
  terms. The paper's identity drops the event that the prediction is acceptable although the truth
  is not in the set, `P(y in B, y not in C)` (classification with `LAC`: `P(C empty, y_hat = y)`).
  `uncertainty_budget` now gives one lower confidence bound, at the full `delta`, on the mean of
  `W = 1{y in C} * pi + 1{y in B, y not in C}` (`U_delta_W`, on `U*_W = U* - P(y in B, y not in C)`)
  and on the mean of `V = 1{y in C} * pi` (`U_delta_V`, on the paper's `U*` itself), each in `[0, 1]`
  per sample; Monte Carlo validity checks in `tests/core/test_single_estimand_montecarlo.py`. Open:
  whether either should replace the product `U_delta` as the headline bound of `uncertainty_at`
  (a numbers-changing decision), and the derivation of `U*_W` against the error probability under the
  uniform-selection assumption, written out in the docs.

- **A label-free monitoring function.** The periodic-verification notebook's rule A2 computes, on
  an unlabelled batch, `U_inf = 1 - mean(1{C non-empty} / |C|)`, a lower bound on `U*` as if every
  non-empty set held the true label, and its lower confidence bound `U_inf_lower` (the tighter of a
  Hoeffding and an empirical Bernstein margin); it alarms when `U_inf_lower` exceeds the
  commissioning `U_delta`, a statement at confidence `1 - 2 delta` that `U*` got worse. It does not
  belong in `uncertainty_budget` (which decomposes one labelled evaluation): it compares two data
  sets at two times. A separate function could reuse the bound objects (a lower bound on
  `mean(1 - z)`). **Segmentation caveat:** with per-class quantifiers (`classes=[k]`) the population
  is the pixels whose *true* class is `k`, which only labels define, so even this "label-free" bound
  needs labels; the ACDC notebook states that the rule has no rigorous counterpart there and
  computes none. Open: API, and what a label-free rule can state for class-conditional quantifiers.

- **A bound for the constant-`pi` regression case.** With `AbsResidual`, `pi = min(1, tol/q_hat)`
  is the same for every covered sample once the calibration set is fixed, so `e = E[pi | covered]`
  is known exactly given `q_hat`. The `EC` bound of `U_delta` still subtracts a margin (empirical
  Bernstein with `V = 0`: `7 ln(8/delta) / (3 (n - 1))`, or Hoeffding's), which is valid but wasted.
  A bound that uses the known value would tighten regression `U_delta` at no cost in validity, but
  it changes regression numbers, so it is a decision of its own (see also "Closed form for constant
  `pi`" above).

- **`Betting` as the default bound.** `utrace.bounds.Betting` adapts to the variance and was tighter
  than the default `Tightest((Hoeffding(), EmpiricalBernstein()))` on the cases measured so far
  (MNIST-sized and synthetic evaluations, `EC` term). Making it the default of `uncertainty_at` and
  `uncertainty_budget` changes every `U_delta`, makes the result depend on a documented seeded
  permutation, and costs a per-sample transfer and `iters` passes over the values. Needs a decision
  and a wider comparison (sizes, regimes, regression), not a silent switch.

- **Weighted `Tightest` splits.** `Tightest` splits its level evenly among its members. A split
  fixed in advance with unequal weights (e.g. more of the level to the member expected to win) is
  equally valid and can be tighter; the same question arises for the coverage/`EC` split of
  `U_delta` (item 7 of "Post-migration analysis"). Needs a rule that does not depend on the data,
  and a re-run of the Monte Carlo checks.

- **Quantile-index departure: canonical order statistic or keep the conservative one?**
  `_masked_quantile_higher` returns one order statistic above the canonical split-conformal
  quantile for every `alpha` strictly above the floor — see CONTRIBUTING.md, "Departures from the
  published paper", for the exact derivation (verified algebraically by the 2026-09-22 fix, not
  merely asserted). Decision pending on whether to move to the canonical `k`-th order statistic.
  Consequences of moving: every golden value changes; every previously published number derived
  from this codebase becomes non-reproducible against the version that produced it; the coverage
  guarantee still holds either way (the canonical rule is exact, not merely "less conservative"),
  so the only real question is reproducibility cost vs. tightening `U` by one grid step — negligible
  at large `N`, more visible at the small `N` this task's alpha-search fix is specifically about.

- **Verification of published results against the alpha-search fix.** Investigation
  found no configuration in this repository's own golden test or reproduction scripts (run at
  reduced scope) that triggered the quantile-clipping defect
  (Hypothesis 1), but DID find the last-iterate defect (Hypothesis 2) in a realistic trained-model
  class-conditional configuration at ordinary `N` (164–253), unrelated to the floor. Whether this
  changed any number actually reported in the published paper has not been checked — that requires
  running the paper's reproduction scripts (`scripts/MNIST_class_conditional_example.py` and
  friends) at full scale (full noise sweep, full `IT` iteration count, trained model) with both the
  pre-fix and post-fix search, and comparing against the published figures. Recording the
  procedure; not run by this task (out of scope for this fix).

- **JAX version gap: `pyproject.toml` declares `jax` with no version bound.** The lockfile
  (`uv.lock`) pins `jax==0.9.2`, validated by the test suite; a `pip`/`uv` install from git with no
  lock gets whatever is current on PyPI (0.11.2 at the time of the 2026-09-22 diagnostic; the
  alpha-search defects were found during use of the package under 0.11.1). The diagnostic
  confirmed the alpha-search defects reproduce identically under both versions, so this gap did NOT
  explain those defects — but the gap itself is still real and unaddressed. Options: pin a version
  range in `pyproject.toml`; add a CI matrix covering both the locked version and latest-on-PyPI;
  both. Not changed by this task (dependency changes were out of scope).

- **`SearchStatus` in `get_uncertainty`'s return value — candidate for a future minor release.** The 2026-09-22 fix
  added `search_status_` as a side-effect attribute specifically because changing
  `get_uncertainty`'s return signature (`(U, alpha)` today) is a breaking change, out of scope for
  a patch-level fix. Returning `(U, alpha, status)` directly would be more discoverable than a
  side-effect attribute; recorded as a candidate for the next breaking-change release, not decided.

### GPU / scalability (example scripts)

- Forward-pass batch vs jit padding are SEPARATE knobs; do not tie them. The DataLoader batch size only chunks the model forward (no effect on results — the tune set is re-concatenated and passed whole to get_uncertainty). max_batch_size is the jit padding and must be >= the materialized tune set. On an 8GB GPU the OOMs were ALWAYS in the model forward (predict_proba), never in the utrace core/tuning. Scripts pin max_batch_size to a hardcoded constant (e.g. 12000) tied to the 0.2 tune split of 60k MNIST; prefer deriving it (ceil(tune_split * len(dataset)) + margin) instead of a magic number.
- Whether to deduplicate precompute_softmax, still independently defined in both scripts/_common.py and scripts/setsize_analysis.py (functionally identical since step C). The rename batch's caller-locals commit renamed both definitions independently and deliberately did NOT deduplicate them — that remains a separate, undecided decision.
- [DONE for now] DataLoader num_workers set to 0 in MNIST_class_conditional_example (the only script that used workers; ACDC already used 0, the rest default to 0). Reason: num_workers>0 forks, and forking after JAX has initialized its threads can deadlock (generic fork-with-multithreading hazard, not a JAX bug). Resolved at the root by disabling workers. Deferred alternatives if workers are wanted back (e.g. if data loading becomes the bottleneck rather than the GPU forward pass): (a) spawn start method — robust but pays interpreter startup cost, requires picklable transforms (already satisfied: lambda->AddGaussianNoise) and the __main__ guard (already present); (b) lazy JAX initialization so all worker forks happen before XLA threads start — fragile/non-deterministic, NOT recommended. Decide by measuring workers=4 vs 0 wall-time on GPU first (the per-class script is likely GPU-forward-bound, so workers may add little). A permanent user-facing note belongs in docs/ (future), since this affects anyone using torch DataLoaders alongside the package — MIGRATION.md is process log only.
- 8GB VRAM is a hard constraint, not a bug: the per-class script (10 CPs) runs but only just fits with small forward batches. Not something to "fix"; scripts should scale by config.
## Post-migration analysis (open items)

1. U-vs-alpha for the two Appendix-A scripts (`MNIST_test_coverage.py`, `MNIST_test_convergence.py`): both now use `U` (not the tuned alpha) on BOTH the prediction threshold (`cp.alpha = U`) and the BetaBinom null parameter (`a_p = U_mean`), per the `uq.alpha = U` decision in CONTRIBUTING.md ("Decisions to respect"). Whether the tuned alpha is preferable instead is an open question — revisit once, for both scripts together, not independently.
2. BetaBinom null fragility: in both Appendix-A scripts, `Nr` (= `Nv`) is taken from only the last loop iteration's test-set size, while per-iteration sizes vary by ~1 sample due to `random_split`'s remainder rounding. The null distribution's trial count is therefore a (very close) approximation, not exact, across all recorded iterations.
3. [RESOLVED] GPU validation for per-class calibration: was open when written (only the global
   `classes=None` path had a clean GPU run at the time). Since exercised end-to-end on an RTX
   3070 with real per-class (`classes=[C]`) `UncertaintyQuantifier` instances against real ACDC
   data on 2026-08-21: the real model, real data and the real per-class streaming-calibration
   pipeline (4 classes), and 36-batch streaming loops per class (4 classes, ~3.1M total scores
   written), with wall-clock and peak-memory figures recorded per class.
4. **Dependence between evaluation samples invalidates the independence assumption of `U_delta`.**
   `uncertainty_at(..., delta=...)` assumes independent evaluation samples. In segmentation the
   samples are pixels, and the pixels of one image are strongly dependent; the effective sample size
   is then far below `n_valid`, and the Clopper-Pearson, Hoeffding and empirical Bernstein margins are too narrow (the
   bound's real level is below `1 - delta`). The code cannot detect it. Open: how to account for it
   (e.g. count images, not pixels, or a design-effect correction) and how to document it per use case.
   `uncertainty_budget(..., units=...)` now takes the first route for the single-estimand bounds
   (`V`, `W`): per-unit means, then the bound over units. The product `U_delta` of `uncertainty_at`
   is still sample-level.
5. **The inverse of the confidence bound.** Given a specification `U_spec`, the smallest `delta` at
   which `U_delta <= U_spec` (equivalently, the confidence level at which the model meets the
   specification). `U_delta` is monotone in `delta`, so it is a one-dimensional root-find on the
   existing counts. A candidate conformity-assessment feature; not implemented.
6. **Rescaling the `EC_lower` margins to `[1/K, 1]`, and clipping at `1/K`.** `1/|C|` lies in
   `[1/K, 1]`, not `(0, 1]`. Applying the bound to `Z' = (Z - 1/K) / (1 - 1/K)` and mapping back
   multiplies only the range term of the empirical Bernstein margin by `1 - 1/K`: with `V_n` the
   sample variance of `Z` itself, `m_EB = sqrt(2 V_n ln(8/delta) / n) + (1 - 1/K) 7 ln(8/delta) /
   (3 (n - 1))`; the variance term is unchanged (the factor cancels against `V'_n = V_n / (1 -
   1/K)^2`). Multiplying both terms is invalid. Hoeffding's margin scales by `1 - 1/K` entirely, and
   `EC_lower` can then be clipped at `1/K` instead of 0. Not implemented: the measured gain is about
   0.0005 on `U_delta` in the MNIST notebook's regime, and the formula is easy to get wrong.
7. **Asymmetric split of `delta` between the coverage and `EC` components.** The split is fixed at
   `delta/2` each (the `EC` half as `delta/4 + delta/4`). With the empirical Bernstein margin the
   `EC` component is far narrower than the coverage component in the notebook's regime, so giving
   the coverage bound a larger share of `delta` (the sum of the shares stays `delta`) would tighten
   `U_delta`. It needs a rule that does not depend on the data, and a re-run of the Monte Carlo
   validity check. Not implemented.

## Research questions (candidates for a second publication — NOT implementation tasks)

These are open research questions the refactor surfaced, recorded here because this is where the
work happens, not because any of them is scheduled work. Nobody should pick one of these up as a
chore; each needs measurement or proof that has not been done, and some needs data or hardware
this project does not currently have.

A second publication is anticipated alongside the package's planned regression support (the
current public API — `calibrate`, `predict`, `get_uncertainty` — was already named task-agnostically
for this, per "Naming convention now in force" in FINDINGS.md), and the questions below are
candidates for it.

1. **Numerical quantisation as a contribution to the reported uncertainty.**
   [ESTABLISHED, from source] The conformity-score buffer is `jnp.float64`
   throughout (`_UQState.conformity_scores`, `uncertaintyQuantifier.py`). `lac`/`lac_cal`
   (`scores/jax_impl.py`) return `1 - smx`, so scores lie in `[0,1]`, which float32 would
   represent with room to spare. `_masked_quantile_higher` (`utils/utils_jax.py`) does not
   interpolate: it computes `ceil(q*(n-1))`, clips to `[0, n_valid-1]`, and indexes into the
   sorted buffer — so it returns an element of the array, not a blend of two, and the precision
   of the returned quantile is the precision of the scores themselves.
   The risk in float32 is therefore not rounding of the quantile value but TIES: two adjacent
   scores collapsing to the same float32 value, changing which index the ceil/clip selects.
   Coverage's marginal guarantee depends on the ORDERING of the scores, not their values, so the
   question is concrete and measurable: how many adjacent score pairs tie or invert under
   float32, how that propagates to `q_hat`, to empirical coverage, and to prediction-set size —
   compared against the Monte Carlo error of coverage itself, which scales as `1/sqrt(N)` and is
   tiny at the N this project reaches (see item 3). In a metrological setting this is a
   contribution to the uncertainty budget that has to be declared, not optional polish.
   Caveat on the memory framing: halving the buffer's dtype would halve its footprint, but the
   one full-scale ACDC OOM actually measured (RTX 3070, 2026-08-21,
   `RESOURCE_EXHAUSTED: Out of memory while trying to allocate 2.03GiB`) was in the tuning-set
   padding/masking array inside `_get_uncertainty_jit_impl`, not in the conformity-score buffer
   itself — so "float32 buffer is the difference between the full ACDC dataset fitting and not"
   is plausible but not demonstrated by anything measured so far; the buffer's own memory
   footprint at full scale has not been isolated.

2. **The computational cost of pixel-scale uncertainty quantification.**
   [ESTABLISHED] This refactor measured jitting's effect across two CPU architectures and one
   GPU — not three CPU architectures as sometimes summarized; the documented machines are a
   Ryzen 7 5700G workstation, a Ryzen AI 7 PRO 350 laptop (both CPU backend), and an RTX 3070
   (GPU, one figure). The mechanism established ("Step D, marginal slice" in MIGRATION.md,
   measured on the Ryzen AI 7 PRO 350): jitting the buffer write amortises dispatch overhead, and
   the advantage shrinks as the batch grows and compute comes to dominate — **~13.5x at B=500**,
   **~2.3x at B=12000**, **~1.08x (near parity) at ACDC pixel scale (B=65000)**
   (step D diagnostic prototype, CPU, 2026-08-18). Separately, the defer-sort design
   measured **~357x faster streaming calibration at ~2M-score ACDC scale (7.2s → 20ms)** on the
   RTX 3070 (FINDINGS.md, "defer-sort" entry).
   None of this characterises end-to-end per-pixel UQ overhead in a full segmentation pipeline at
   the scale a clinical user would run — that is the open question: for medical image
   segmentation, where one image is tens of thousands of pixels per class, what is the practical
   cost of adding UQ to a pipeline, and nobody appears to have characterised it yet.

3. **Streaming calibration under a bounded memory budget.**
   [ESTABLISHED] The fixed-size buffer with a masked quantile lets calibration run over tens of
   millions of scores without holding them all — the ACDC majority class alone reached
   **N≈67.5M at full scale** (2026-08-21). On the RTX 3070
   (8GB), the full ~150-patient dataset produced two distinct, separately-reproduced OOMs: the
   model forward pass at `BATCH_SIZE=200` (`torch.OutOfMemoryError`), and — independent of that —
   the tuning-set padding/masking array in `_get_uncertainty_jit_impl` at `BATCH_SIZE=20`
   (`jax.errors.JaxRuntimeError: RESOURCE_EXHAUSTED: Out of memory while trying to allocate
   2.03GiB`). Both tracebacks are captured verbatim in that report.
   The open question is statistical, not engineering: how many scores does the quantile actually
   need for a given alpha and a given coverage tolerance, and at what point does a bounded buffer
   stop being sufficient? [UNVERIFIED] Whether the buffer's own `jnp.sort` (JAX arrays are
   immutable, so a sort necessarily allocates a fresh array rather than sorting in place) adds a
   separately significant amount on top of the measured tuning-padding OOM has not been isolated
   — only the tuning-padding contribution was directly measured.

4. **The trained model as a calibrated instrument.**
   [ESTABLISHED] The project is PTB-funded (Physikalisch-Technische Bundesanstalt, Germany's
   national metrology institute — see README.md), and FINDINGS.md's "Rename batch" section
   records the paper's argument that treating a model's scaled logits as an approximation to a
   probability distribution is a conceptual error — the reason the public API dropped `proba`
   from its method names. The implementation now exists, runs on GPU, and has been exercised on
   real ACDC medical-imaging data end-to-end (RTX 3070, 2026-08-21).
   One specific claim in the source conversation for this entry — that the distinction between
   metrological traceability of outputs and data lineage was contributed to a BIPM working group
   ("BIPM TG-IA") — could not be substantiated: it does not appear anywhere in MIGRATION.md,
   FINDINGS.md, CONTRIBUTING.md, README.md, or the git history searched for this pass. It is
   **not** asserted here and should not be treated as established until someone who can confirm
   it directly does so.
   What is open, grounded only in what's confirmed above: the gap between the traceability
   argument and a demonstration of it running on real data is smaller than it was, but what
   would still be needed to close it into a publishable claim — statistically, and not just as a
   working pipeline — remains unstated.

