"""
PSI-based prediction score drift monitor.
Flags when live score distribution shifts significantly vs. training baseline.
"""
import numpy as np


def compute_psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """Population Stability Index between expected and actual distributions."""
    breakpoints = np.percentile(expected, np.linspace(0, 100, buckets + 1))
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    exp_counts = np.histogram(expected, bins=breakpoints)[0] / len(expected)
    act_counts = np.histogram(actual, bins=breakpoints)[0] / len(actual)

    # Avoid log(0)
    exp_counts = np.where(exp_counts == 0, 1e-4, exp_counts)
    act_counts = np.where(act_counts == 0, 1e-4, act_counts)

    psi = np.sum((act_counts - exp_counts) * np.log(act_counts / exp_counts))
    return psi


def should_retrain(psi: float, threshold: float = 0.2) -> bool:
    """PSI < 0.1: no shift. 0.1-0.2: moderate. > 0.2: significant — retrain."""
    return psi > threshold
