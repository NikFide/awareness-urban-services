"""
Calibration of lambda.

The model is compared with the empirical data through the distribution of
the lengths of the home-to-service links, on 30 logarithmic bins (centers
from 100 m to 150 km), measured with the Jensen-Shannon divergence (JSD) of
the share of links per bin.

    1. noise floor: the JSD that a perfect model would still score, because
       the empirical distribution is a finite sample;
    2. prior sweep: n values of lambda drawn from U(0.1, 4.0), one perceived
       network and one JSD for each;
    3. ABC (approximate Bayesian computation): the values of lambda whose
       JSD is within one noise floor of the minimum are accepted; lambda is
       their median, with the central 90%.
"""

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

from .model import perceived_links

# 30 logarithmic bins: centers from 100 m to 150 km, edges halfway between them
CENTRES = np.logspace(np.log10(100), np.log10(150_000), 30)
_log_c = np.log10(CENTRES)
_step = _log_c[1] - _log_c[0]
EDGES = 10 ** np.concatenate([[_log_c[0] - _step / 2],
                              (_log_c[:-1] + _log_c[1:]) / 2,
                              [_log_c[-1] + _step / 2]])
WIDTHS = np.diff(EDGES)

PRIOR = (0.1, 4.0)


def histogram(lengths):
    """Number of links in each bin."""
    return np.histogram(lengths, bins=EDGES)[0]


def density(counts):
    """
    Probability density per meter in each bin: share of links / bin width.
    Used only to draw the path-length distributions (run_demo.py); the
    calibration compares the shares of links per bin (jsd).
    """
    return counts / (counts.sum() * WIDTHS)


def jsd(counts_a, counts_b):
    """
    Jensen-Shannon divergence (base 2, from 0 to 1) between the shares of
    links per bin. Empty bins are kept: a model that puts links where none are
    observed must pay for it.
    """
    return jensenshannon(counts_a / counts_a.sum(), counts_b / counts_b.sum(), base=2) ** 2


def noise_floor(counts, n_links, n_draws=500, seed=987654321):
    """
    JSD between the empirical distribution and samples of n_links links drawn
    from it (bootstrap); the median over n_draws samples, with six decimals as
    in the runs of the article.

    The seed is fixed so that the noise floor is the same at every run; 987654321
    is the seed of the runs of the article. Any other seed gives a slightly
    different floor: it is a property of the empirical data, not of the model.
    """
    rng = np.random.default_rng(seed)
    p = counts / counts.sum()
    return round(float(np.median([jsd(counts, rng.multinomial(n_links, p))
                                  for _ in range(n_draws)])), 6)


def prior_sweep(batches, empirical_lengths, n_sims=1000, seed=0):
    """
    Draws n_sims values of lambda from the prior and simulates one perceived
    network for each.

    Returns:
        pd.DataFrame: one row per simulation, with lambda, jsd, n_links and
        the number of links in each bin (counts)
    """
    rng = np.random.default_rng([seed, 0])
    observed = histogram(empirical_lengths)
    rows = []
    for sim in range(n_sims):
        # the runs of the article drew first an amplitude, fixed at 1: the
        # draw is repeated and discarded, so that a seed gives the same lambda
        rng.uniform(1.0, 1.0)
        lam = rng.uniform(*PRIOR)
        lengths = perceived_links(batches, lam, seed, sim)
        counts = histogram(lengths)
        rows.append({"lambda": lam,
                     "jsd": jsd(observed, counts),
                     "n_links": len(lengths),
                     "counts": counts})
    return pd.DataFrame(rows)


def abc(sweep, floor):
    """
    Accepts the simulations within one noise floor of the minimum JSD.

    Returns:
        (dict, pd.DataFrame): calibrated lambda (median of the accepted), its
        90% interval, minimum JSD, noise floor, number of accepted simulations;
        and the accepted simulations
    """
    accepted = sweep[sweep["jsd"] <= sweep["jsd"].min() + floor]
    summary = {"lambda": float(accepted["lambda"].median()),
               "lambda_p05": float(accepted["lambda"].quantile(0.05)),
               "lambda_p95": float(accepted["lambda"].quantile(0.95)),
               "jsd_min": float(sweep["jsd"].min()),
               "noise_floor": float(floor),
               "n_accepted": int(len(accepted))}
    return summary, accepted
