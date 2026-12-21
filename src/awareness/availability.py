"""
Perceived service availability U_i of every home, and perceived inequality D.

For every home i and service category c, over all the services j of the
category in the potential network:

    S_ic = ln( sum_j d_ij ** (-lambda) )        availability of category c (logsum)
    U_i  = sum over the categories of S_ic      perceived service availability

U_i uses no random draw and no residents: it depends only on the road
distances and on lambda.

U_i is computed for every home (residential building), and used in two ways,
as in the Methods of the article:
    - D, over all the homes of the urban center, with all the services of the
      urban center:
          D = 90th - 10th percentile of U_i      perceived inequality
    - the map, over the administrative sub-units of the city (e.g.
      neighborhoods): only the homes and services inside the sub-units are
      used, and U_i is averaged over the homes of each sub-unit (by_subunit).
"""

import numpy as np
import pandas as pd


def availability(potential, lam, homes=None, services=None):
    """
    Perceived availability of every home.

    Args:
        potential (pd.DataFrame): source, target, category, length_m
        lam (float): calibrated lambda
        homes (iterable or None): homes to score (default: all)
        services (iterable or None): services to count (default: all)

    Returns:
        pd.DataFrame: one row per home, one column S_ic per category and the
        total U. A category with no service in the city is left out; a home
        that reaches no service of a category gets no U (NaN).
    """
    p = potential if services is None else potential[potential["target"].isin(services)]
    score = p["length_m"].to_numpy(dtype=float) ** -lam
    S = np.log(pd.Series(score).groupby([p["source"].to_numpy(),
                                         p["category"].to_numpy()]).sum()).unstack()
    if homes is not None:
        S = S.reindex(homes)
    S["U"] = S.sum(axis=1, skipna=False)
    return S


def inequality(U):
    """D: 90th - 10th percentile of U over the homes that have one."""
    p10, p90 = np.nanpercentile(U, [10, 90])
    return float(p90 - p10)


def by_subunit(U, subunit):
    """
    Mean U of the homes of every sub-unit, minus the median over the
    sub-units: 0 is the typical sub-unit of the city.
    """
    mean = pd.Series(np.asarray(U), index=np.asarray(subunit)).groupby(level=0).mean()
    return mean - mean.median()
