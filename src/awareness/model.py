"""
Awareness model.

For a home i, a service j of category c and the road distance d_ij between
them:

    awareness score          pi_ij = d_ij ** (-lambda)
    perception probability   P_ij  = pi_ij / sum_k pi_ik    (k: the services of category c)

The awareness score decays with the road distance as a power law, and lambda
sets how fast: the larger lambda, the less the far services are known. P_ij is
the probability that a resident of home i, looking for a service of category
c, perceives the service j: the awareness scores of the services of c,
normalized so that they add up to 1 (a multinomial logit with utility
-lambda * ln d_ij).

Every resident draws one service per category (multinomial draw), if the age
group of the resident uses that category (USERS_OF): for example, only the
residents under 15 draw a school. A home links to a service when at least one
of its residents draws it. The result is the perceived network: the set of
distinct home-service links.

The homes are split into N_BATCHES groups, and every group draws from its own
stream of random numbers. With the same seed, the same inputs and the same
order of homes, services and file blocks, the model gives the same network as
the runs of the article.
"""

import numpy as np
import pandas as pd

AGE_GROUPS = ["residents_u15", "residents_15_64", "residents_o65"]

# Residents who can use each category; categories not listed are used by all
USERS_OF = {
    "education": ["residents_u15"],
    "eldercare": ["residents_o65"],
    "public office": ["residents_15_64", "residents_o65"],
}

# Order in which the categories of a home draw their random numbers, as in the
# runs of the article
CATEGORY_ORDER = ["education", "health", "eldercare", "leisure", "public office", "grocery"]

N_BATCHES = 200


def choice_sets(buildings, potential, blocks=None):
    """
    Groups the potential network (every service that each home could
    perceive) by home and service category.

    Args:
        buildings (pd.DataFrame): build_id, type and the three AGE_GROUPS columns
        potential (pd.DataFrame): source, target, category, length_m
        blocks (list or None): number of rows of each block of the file, in the
            order of the file. The runs of the article read the file one block
            (row group) at a time, and the categories of a home take their
            random numbers in the order in which the blocks first show them.
            This order serves only to repeat exactly the simulations of the
            article: it does not change the model, and any other order gives
            a statistically equivalent perceived network.
            None: the whole file is one block.

    Returns:
        list of N_BATCHES lists: the homes, in the order of `buildings`, split
        into N_BATCHES groups. Each group lists one (residents, lengths) entry
        per home and category: the residents who draw a service of that
        category and the road length to each of its services, in the order of
        `potential`.
    """
    homes = buildings[buildings["type"] == "residential"].set_index("build_id")
    users = {c: homes[USERS_OF.get(c, AGE_GROUPS)].sum(axis=1).to_dict()
             for c in CATEGORY_ORDER}

    rank = potential["category"].astype(str).map(
        {c: i for i, c in enumerate(CATEGORY_ORDER)})
    if rank.isna().any():
        unknown = sorted(set(potential["category"].astype(str)[rank.isna()]))
        raise ValueError(f"categories not in CATEGORY_ORDER: {unknown}")

    # order of the categories of each home: first block in which they appear,
    # then CATEGORY_ORDER
    blocks = [len(potential)] if blocks is None else list(blocks)
    if sum(blocks) != len(potential):
        raise ValueError("the blocks do not add up to the rows of the potential network")
    block = np.repeat(np.arange(len(blocks)), blocks)
    first = pd.Series(block).groupby([potential["source"].to_numpy(),
                                      rank.to_numpy()]).transform("min")
    key = first.to_numpy() * len(CATEGORY_ORDER) + rank.to_numpy()

    # sort by home and category; "stable" keeps the order of the services
    potential = potential.assign(key=key).sort_values(["source", "key"], kind="stable")
    lengths = potential["length_m"].to_numpy(dtype=float)

    sets = {}
    groups = potential.groupby(["source", "key"]).indices
    for home, k in sorted(groups):
        residents = int(users[CATEGORY_ORDER[k % len(CATEGORY_ORDER)]][home])
        if residents > 0:
            sets.setdefault(home, []).append((residents, lengths[groups[home, k]]))

    batches = np.array_split(homes.index.to_numpy(), N_BATCHES)
    return [[s for home in batch for s in sets.get(home, [])] for batch in batches]


def perceived_links(batches, lam, seed, sim):
    """
    Draws one perceived network and returns the length of each of its links.

    The age groups are already applied by choice_sets: each entry holds only
    the residents whose age group uses that category (USERS_OF), and a home
    with none of them has no entry. For example, a home with only residents
    over 65 draws no school, and a home with no resident over 65 draws no
    eldercare service.

    Args:
        batches (list): output of choice_sets
        lam (float): exponent lambda of the awareness score
        seed (int): seed of the run
        sim (int): number of the simulation within the run

    Returns:
        np.ndarray: road length of every distinct home-service link
    """
    found = []
    for i, batch in enumerate(batches):
        # one stream of random numbers per run, simulation and group of homes
        rng = np.random.default_rng([seed, sim, i])
        for residents, lengths in batch:
            score = lengths ** -lam
            draws = rng.multinomial(residents, score / score.sum())
            found.append(lengths[draws > 0])
    return np.concatenate(found) if found else np.array([])
