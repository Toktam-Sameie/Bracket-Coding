# -*- coding: utf-8 -*-

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon


# ---------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------

BASE_PATH = "/media/elements/toktam/data_for_fareed"

SESSIONS = [
    "732592105", "737581020", "754312389", "754829445", "757216464",
    "757970808", "761418226", "763673393", "767871931", "799864342"
]

PROBLEMS = [
    "0_0", "0_1", "0_2",
    "1_0", "1_1", "1_2",
    "2_0", "2_1", "2_2"
]

BINS = 250

# Cross-correlation search window
WINDOW_START = 95
WINDOW_END = 155

# Center bin (used to shift lag origin)
ORIGIN = 125

REGION_1 = "All_Visuals"
REGION_2 = "Thalamus"


# ---------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------

def compute_argmax_corr(file1, file2, bins=BINS):
    """
    Compute lag corresponding to the maximum cross-correlation
    between histograms of two datasets.
    """
    data1 = np.load(file1, allow_pickle=True)
    data2 = np.load(file2, allow_pickle=True)

    hist1, _ = np.histogram(data1, bins=bins)
    hist2, _ = np.histogram(data2, bins=bins)

    corr = np.correlate(
        hist1 - hist1.mean(),
        hist2 - hist2.mean(),
        mode="same"
    )

    window = corr[WINDOW_START:WINDOW_END]

    return np.argmax(window) + WINDOW_START


def build_shift_dictionary(base_path, sessions, problems):
    """
    Returns:
        results[problem][session] = lag
    """
    results = {}

    for problem in problems:
        results[problem] = {}

        for session in sessions:

            file1 = os.path.join(
                base_path, session, REGION_1,
                problem, "real_troughs.npy"
            )

            file2 = os.path.join(
                base_path, session, REGION_2,
                problem, "real_troughs.npy"
            )

            if not (os.path.exists(file1) and os.path.exists(file2)):
                print(f"Missing file: session={session}, problem={problem}")
                continue

            results[problem][session] = compute_argmax_corr(file1, file2)

    return results


# ---------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------

results = build_shift_dictionary(
    BASE_PATH,
    SESSIONS,
    PROBLEMS
)

# Shift to lag origin
results_shifted = {
    problem: {
        session: lag - ORIGIN
        for session, lag in session_dict.items()
    }
    for problem, session_dict in results.items()
}

# Flatten all values
values = [
    lag
    for problem in PROBLEMS
    for lag in results_shifted[problem].values()
]

values = np.asarray(values)

# Wilcoxon signed-rank test against zero
stat, p = wilcoxon(values)

median = np.median(values)
sem = np.std(values, ddof=1) / np.sqrt(len(values))

print(f"Wilcoxon test: W = {stat:.3f}, p = {p:.3e}")
print(f"Median shift = {median:.2f}")

# ---------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------

plt.figure(figsize=(4, 5))

plt.bar(
    [0],
    [median],
    yerr=[sem],
    width=0.25,
    capsize=5,
    color="#E07A5F",
    alpha=0.7
)

plt.xticks([0], [f"{REGION_1}-{REGION_2}"])
plt.ylabel("Shift of maximum cross-correlation")
plt.title(f"Wilcoxon p = {p:.4f}")
plt.xlim(-0.5, 0.5)

# plt.savefig(
#     "HV_thalamus_median_sem.png",
#     dpi=300,
#     bbox_inches="tight"
# )

plt.show()