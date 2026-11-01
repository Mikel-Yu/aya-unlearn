"""Bootstrap confidence intervals for behavior-rate metrics."""

import json
from pathlib import Path

import numpy as np


def bootstrap_ci(values: list[float], n_resamples: int = 1000, ci_level: float = 0.95) -> dict:
    arr = np.array(values)
    means = [np.mean(arr[np.random.randint(0, len(arr), len(arr))]) for _ in range(n_resamples)]
    alpha = 1 - ci_level
    lo = np.percentile(means, 100 * alpha / 2)
    hi = np.percentile(means, 100 * (1 - alpha / 2))
    return {"mean": float(np.mean(arr)), "ci_lo": float(lo), "ci_hi": float(hi), "n": len(arr)}


def compute_cis_for_results(results_dir: Path, n_resamples: int = 1000) -> dict:
    """Read per-sample result JSONs and compute bootstrap CIs."""
    cis = {}
    for f in sorted(results_dir.glob("*.json")):
        data = json.loads(f.read_text())
        scores = data.get("per_sample_scores", [])
        if scores:
            cis[f.stem] = bootstrap_ci(scores, n_resamples)
    return cis


if __name__ == "__main__":
    import sys
    results_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")
    cis = compute_cis_for_results(results_dir)
    print(json.dumps(cis, indent=2))
