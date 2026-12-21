"""
Step 10 - Split the population of each cell into three age groups.

WorldPop gives the number of people in every 1 km cell of a country; the World
Bank gives the national share of people under 15, aged 15-64 and over 65.
Each cell is split with the national shares, in whole people:
    1. the total of the cell is rounded down;
    2. each age group gets its share of the total, rounded down;
    3. the people still missing (at most a few) go to the groups that lost the
       largest decimals in step 2 (largest remainder method).
The three groups therefore add up exactly to the total of every cell.

The age groups decide which residents can use each service category in the
model (for example, only the residents under 15 go to school).

This step works on the country of the city. The shares are national, so they
are the same in every cell of the country.
"""

import numpy as np
import rasterio

ISO3 = "<iso3>"                                            # three-letter code of the country
INPUT = f"data/{ISO3}_pop_2025_CN_1km_R2025A_UA_v1.tif"    # WorldPop file
OUTPUT = f"data/{ISO3}_pop_2025_segmented.tif"

# National shares in %, from the World Bank indicators SP.POP.0014.TO.ZS,
# SP.POP.1564.TO.ZS and SP.POP.65UP.TO.ZS. Example values: replace them.
SHARES_PCT = [16.0, 64.0, 20.0]

# Published shares are rounded and may not add up to 100: renormalise
pct = np.asarray(SHARES_PCT, dtype="float32")
pct = pct / pct.sum()


def split_ages(total):
    """Splits a 2-D array of whole people into a (3, rows, cols) array of age groups."""
    exact = total[None] * pct[:, None, None]
    groups = np.floor(exact)
    missing = total - groups.sum(axis=0)

    # rank of each group by the decimals it lost (0 = largest); the group of
    # rank r gets one more person if more than r people are missing
    order = np.argsort(-(exact - groups), axis=0, kind="stable")
    rank = np.argsort(order, axis=0)
    return groups + (rank < missing[None])


with rasterio.open(INPUT) as src:
    meta = src.meta | {"count": 4, "dtype": "float32", "compress": "lzw", "tiled": True}
    with rasterio.open(OUTPUT, "w", **meta) as dst:
        # the country is read block by block, so memory use stays small
        for _, window in src.block_windows():
            raw = src.read(1, window=window).astype("float32")
            invalid = np.isnan(raw)
            if src.nodata is not None:
                invalid |= raw == src.nodata

            total = np.floor(np.where(invalid, 0, raw))
            out = np.concatenate([total[None], split_ages(total)]).astype("float32")
            if src.nodata is not None:
                out[:, invalid] = src.nodata          # cells without data stay so
            dst.write(out, window=window)
        dst.descriptions = ("Total", "Under15", "15-64", "Over65")

print(f"𖤝 raster written: {OUTPUT}")
