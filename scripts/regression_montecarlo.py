from __future__ import annotations

import csv
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from utrace import UncertaintyQuantifier
from utrace.utils.regression_data import(
    generate_regression_dataset,
    regression_function,
    regression_model,
)


# =============================================================================
# Configuration
# =============================================================================

SEED = 42

NOISE_TYPE = "heteroskedastic"
NOISE_KWARGS: dict = {}

N_CAL = 1000
N_TUNE = 1000
N_VER = 2000
N_REF = 50000

N_REPETITIONS = 100

EPSILONS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

TARGET_RATIO = 1.0
DELTA = 0.05
MAX_ITERS = 30

OUTPUT_DIR: Path | None = None
#OUTPUT_DIR = Path("results/regression_montecarlo")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


# =============================================================================
# Monte Carlo experiment
# =============================================================================

def _status_name(uq: UncertaintyQuantifier) -> str:
    """Return a readable name for the alpha-search status."""
    status = uq.search_status_
    return getattr(status, "name", str(status))


def process_single_repetition(
    repetition: int,
    tol: float,
    seed: int,
) -> dict:
    """
    Run one Monte Carlo repetition for a given epsilon.

    Four independent datasets are generated:
        1. Calibration
        2. Alpha tuning
        3. Verification
        4. Large reference sample

    U_star is the tuning-set estimate returned by get_uncertainty.
    U_true is approximated using the independent reference sample.
    """

    # Generate independent random seeds for the four datasets.
    seed_sequence = np.random.SeedSequence(seed)
    child_seeds = seed_sequence.spawn(4)

    seeds = [
        int(s.generate_state(1)[0])
        for s in child_seeds
    ]

    # -------------------------------------------------------------------------
    # Generate datasets
    # -------------------------------------------------------------------------

    _, y_cal, y_hat_cal = generate_regression_dataset(
        n = N_CAL, noise_type = NOISE_TYPE, random_state = seeds[0],
        **NOISE_KWARGS)

    _, y_tune, y_hat_tune = generate_regression_dataset(
        n = N_TUNE, noise_type = NOISE_TYPE, random_state = seeds[1],
        **NOISE_KWARGS)

    _, y_ver, y_hat_ver = generate_regression_dataset(
        n = N_VER, noise_type = NOISE_TYPE, random_state = seeds[2],
        **NOISE_KWARGS)

    _, y_ref, y_hat_ref = generate_regression_dataset(
        n = N_REF, noise_type = NOISE_TYPE, random_state=seeds[3],
        **NOISE_KWARGS)

    absolute_errors = np.abs(y_ver - y_hat_ver)
    true_error_rate = np.mean(absolute_errors > tol)

    # -------------------------------------------------------------------------
    # Calibration
    # -------------------------------------------------------------------------

    uq = UncertaintyQuantifier(
        N=len(y_cal),
        score="abs_error",
    )

    uq.calibrate(y_hat_cal, y_cal)

    # -------------------------------------------------------------------------
    # Alpha optimization
    # -------------------------------------------------------------------------

    # This returns the tuning-set uncertainty estimate and the selected alpha.
    # The method may issue TuningDataReuseWarning because alpha is selected
    # and evaluated on the same tuning dataset. We retain U_star as the
    # in-sample search estimate for comparison with independent estimates.
    U_star, alpha_star = uq.get_uncertainty(
        softmax=y_hat_tune,
        y=y_tune,
        tol=tol,
        target_ratio=TARGET_RATIO,
        max_iters=MAX_ITERS,
    )

    search_status = _status_name(uq)

    # -------------------------------------------------------------------------
    # Independent verification
    # -------------------------------------------------------------------------

    result_ver = uq.uncertainty_at(
        y_hat_ver,
        y_ver,
        alpha_star,
        tol=tol,
        delta=DELTA,
    )

    # -------------------------------------------------------------------------
    # Large independent reference sample
    # -------------------------------------------------------------------------

    result_ref = uq.uncertainty_at(
        y_hat_ref,
        y_ref,
        alpha_star,
        tol=tol,
    )

    # U_true is approximated by the empirical uncertainty on the large
    # independent reference sample.
    U_true = result_ref.U_empirical

    # -------------------------------------------------------------------------
    # Store results
    # -------------------------------------------------------------------------

    return {
        "repetition": repetition,
        "tolerance": tol,
        "alpha_star": float(alpha_star),
        "search_status": search_status,

        "true_error_rate": float(true_error_rate),
        # Uncertainty estimates
        "U_true": float(U_true),
        "U_star": float(U_star),
        "U": float(result_ver.U),
        "U_empirical": float(result_ver.U_empirical),
        "U_delta": float(result_ver.U_delta),

        # Verification quantities
        "EC": float(result_ver.EC),
        "coverage": float(result_ver.coverage),
        "coverage_lower": float(result_ver.coverage_lower),
        "EC_lower": float(result_ver.EC_lower),

        # Counts
        "n_valid": int(result_ver.n_valid),
        "n_covered": int(result_ver.n_covered),
        "n_succ": int(result_ver.n_succ),

        # Reference quantities (useful for diagnostics)
        "EC_ref": float(result_ref.EC),
        "coverage_ref": float(result_ref.coverage),
    }


def run_monte_carlo() -> list[dict]:
    """Run the experiment for every epsilon and Monte Carlo repetition."""

    results = []

    root_sequence = np.random.SeedSequence(SEED)
    repetition_seeds = root_sequence.spawn(
        len(EPSILONS) * N_REPETITIONS
    )

    seed_index = 0

    for tau in EPSILONS:
        logger.info("Starting epsilon = %.3f", tau)

        for repetition in range(N_REPETITIONS):
            seed = int(
                repetition_seeds[seed_index].generate_state(1)[0]
            )
            seed_index += 1

            try:
                result = process_single_repetition(
                    repetition=repetition,
                    tol=tau,
                    seed=seed,
                )

                results.append(result)

            except Exception:
                logger.exception(
                    "Failed: tolerance=%.3f, repetition=%d",
                    tau,
                    repetition,
                )
                continue

            if (repetition + 1) % 10 == 0:
                logger.info(
                    "tolerance=%.3f | repetition %d/%d",
                    tau,
                    repetition + 1,
                    N_REPETITIONS,
                )

    return results


# =============================================================================
# Save results
# =============================================================================

def save_results(results: list[dict], output_dir: Path | None) -> None:
    """Save individual Monte Carlo repetitions to CSV."""

    if not results:
        logger.warning("No results to save.")
        return

    if output_dir is None:
        logger.info("OUTPUT_DIR is None: skipping CSV save.")
        return

    output_dir.mkdir(parents = True, exist_ok = True)
    output_file = output_dir / "regression_montecarlo.csv"

    with output_file.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0].keys()),
        )
        writer.writeheader()
        writer.writerows(results)

    logger.info("Results saved to %s", output_file)


# =============================================================================
# Summary statistics
# =============================================================================

def summarize_results(
    results: list[dict],
) -> dict[float, dict[str, tuple[float, float, float]]]:
    """
    Calculate means and 5th/95th percentiles for each epsilon.

    Returns
    -------
    summary[epsilon][metric] = (mean, lower_percentile, upper_percentile)
    """

    summary = {}

    metrics = [
        "U_true",
        "U_star",
        "U",
        "U_empirical",
        "U_delta",
        "true_error_rate",
        "coverage",
        "coverage_lower",
        "alpha_star",
    ]

    for tau in EPSILONS:
        subset = [
            row for row in results
            if np.isclose(row["tolerance"], tau)
        ]

        summary[tau] = {}

        for metric in metrics:
            values = np.array(
                [row[metric] for row in subset],
                dtype=float,
            )

            values = values[np.isfinite(values)]

            if len(values) == 0:
                summary[tau][metric] = (
                    np.nan,
                    np.nan,
                    np.nan,
                )
                continue

            summary[tau][metric] = (
                float(np.mean(values)),
                float(np.percentile(values, 5)),
                float(np.percentile(values, 95)),
            )

    return summary


def print_summary(
    summary: dict,
) -> None:
    """Print a compact summary table."""

    metrics = [
        "U_true",
        "U_star",
        "U",
        "U_empirical",
        "U_delta",
        "coverage",
        "coverage_lower",
        "alpha_star",
    ]

    print("\nMonte Carlo summary")
    print("=" * 105)

    for tau in EPSILONS:
        print(f"\nepsilon = {tau:.3f}")
        print("-" * 105)
        print(
            f"{'Metric':<20}"
            f"{'Mean':>15}"
            f"{'5th percentile':>20}"
            f"{'95th percentile':>20}"
        )

        for metric in metrics:
            mean, lower, upper = summary[tau][metric]

            print(
                f"{metric:<20}"
                f"{mean:>15.5f}"
                f"{lower:>20.5f}"
                f"{upper:>20.5f}"
            )


# =============================================================================
# Plotting
# =============================================================================

def _plot_metric(
    summary: dict,
    metrics: list[tuple[str, str]],
    title: str,
    ylabel: str,
    filename: str,
    output_dir: Path | None = None,
    include_zero: bool = False,
) -> None:
    """Plot Monte Carlo means and 5th–95th percentile bands."""

    fig, ax = plt.subplots(figsize=(9, 5.5))

    tau_values = np.array(EPSILONS)

    for metric, label in metrics:
        means = np.array([
            summary[tau][metric][0]
            for tau in EPSILONS
        ])

        lower = np.array([
            summary[tau][metric][1]
            for tau in EPSILONS
        ])

        upper = np.array([
            summary[tau][metric][2]
            for tau in EPSILONS
        ])

        ax.plot(
            tau_values,
            means,
            marker="o",
            linewidth=2,
            label=label,
        )

        ax.fill_between(
            tau_values,
            lower,
            upper,
            alpha=0.15,
        )

    if include_zero:
        ax.axhline(0.0, linestyle="--", linewidth=0.8)

    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    if output_dir is not None:
        output_dir.mkdir(parents = True, exist_ok = True)
        output_file = output_dir / filename
        fig.savefig(output_file, dpi = 300)
        logger.info("Plot saved to %s", output_file)

    plt.show()

def plot_results(summary: dict, output_dir: Path | None = None) -> None:
    """Generate the four main Monte Carlo figures."""

    # -------------------------------------------------------------------------
    # 1. Uncertainty estimates
    # -------------------------------------------------------------------------

    _plot_metric(
        summary,
        metrics=[
            ("U_true", r"$U_{\mathrm{true}}$ (reference)"),
            ("U_star", r"$U^\star$ (tuning)"),
            ("U", r"$U$ (nominal)"),
            ("U_empirical", r"$U_{\mathrm{empirical}}$ (verification)"),
            ("true_error_rate", "prob of error")
        ],
        title="Uncertainty estimates versus tau",
        ylabel="Uncertainty",
        filename="uncertainty_vs_tolerance.png",
        output_dir = output_dir,
    )

    # -------------------------------------------------------------------------
    # 2. Confidence bound
    # -------------------------------------------------------------------------

    _plot_metric(
        summary,
        metrics=[
            ("U_true", r"$U_{\mathrm{true}}$ (reference)"),
            ("U_empirical", r"$U_{\mathrm{empirical}}$ (verification)"),
            ("U_delta", r"$U_\delta$ (upper confidence bound)"),
            ("true_error_rate", "prob of error")
        ],
        title=(
            "Uncertainty and upper confidence bound "
            f"(delta={DELTA})"
        ),
        ylabel="Uncertainty",
        filename="confidence_bound_vs_tolerance.png",
        output_dir = output_dir,
    )

    # -------------------------------------------------------------------------
    # 3. Coverage
    # -------------------------------------------------------------------------

    _plot_metric(
        summary,
        metrics=[
            ("coverage", "Empirical coverage"),
            ("coverage_lower", "Clopper-Pearson lower bound"),
        ],
        title="Coverage versus tau",
        ylabel="Coverage",
        filename="coverage_vs_tolerance.png",
        output_dir = output_dir,
    )

    # -------------------------------------------------------------------------
    # 4. Optimal alpha
    # -------------------------------------------------------------------------

    _plot_metric(
        summary,
        metrics=[
            ("alpha_star", r"$\alpha^\star$"),
        ],
        title=r"Optimized $\alpha^\star$ versus tau",
        ylabel=r"$\alpha^\star$",
        filename="alpha_star_vs_tolerance.png",
        output_dir = output_dir,
    )


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    logger.info("Starting regression Monte Carlo experiment")
    logger.info("Noise type: %s", NOISE_TYPE)
    logger.info("Number of repetitions: %d", N_REPETITIONS)
    logger.info("Epsilons: %s", EPSILONS)
    logger.info("Target ratio: %.2f", TARGET_RATIO)
    logger.info("Delta: %.3f", DELTA)

    results = run_monte_carlo()

    if not results:
        logger.error("No successful Monte Carlo repetitions.")
        return

    #save_results(results)

    summary = summarize_results(results)
    print_summary(summary)

    plot_results(summary, OUTPUT_DIR)

    logger.info("Monte Carlo experiment completed.")


if __name__ == "__main__":
    main()