# Code for: Modeling how spatial awareness bounds access to urban services

> **Status:** this repository accompanies a manuscript under peer review. The code, its comments and this documentation are not final: they may contain errors and may change before publication.

Code for the article:

> Fidelibus N., Arosio M. & Starnini M. *Modeling how spatial awareness bounds access to urban services*. Nature Human Behaviour (under review).

The repository reproduces the modeling method of the article and its results on one city, Milwaukee (United States). It contains:

- example scripts that prepare the data of one city: Foursquare check-ins, OpenStreetMap streets and buildings, population, and the matching of check-ins to buildings;
- the awareness model and its calibration, by approximate Bayesian computation (ABC), on the empirical home-to-service paths;
- the perceived service availability U_i, its map and the perceived inequality D in the urban center;
- a demo that runs the model, the calibration, the map and D on Milwaukee.

---

## Contents

1. [What the code does](#1-what-the-code-does)
2. [Repository structure](#2-repository-structure)
3. [Requirements and installation](#3-requirements-and-installation)
4. [Demo: Milwaukee from data to map](#4-demo-milwaukee-from-data-to-map)
5. [Data preparation](#5-data-preparation)
6. [Data formats](#6-data-formats)
7. [What is not included](#7-what-is-not-included)
8. [Data sources and terms of use](#8-data-sources-and-terms-of-use)
9. [How to cite](#9-how-to-cite)
10. [Use of AI assistance](#10-use-of-ai-assistance)
11. [License and contact](#11-license-and-contact)

---

## 1. What the code does

| Step | Article section | Function |
|---|---|---|
| Awareness score π = d^(−λ), perception probability within each service category, one draw per resident and category, perceived network | Results; Methods | `model.choice_sets`, `model.perceived_links` |
| Path-length distribution on 30 logarithmic bins (centers 100 m – 150 km) and mass-based Jensen–Shannon divergence (base 2) | Methods | `calibration.histogram`, `calibration.jsd` |
| Noise floor (bootstrap, 500 samples) | Methods; Supplementary Note 4 | `calibration.noise_floor` |
| Prior sweep: λ drawn from U(0.1, 4.0) | Methods | `calibration.prior_sweep` |
| ABC: simulations within one noise floor of the minimum JSD; λ = median, with the central 90% | Methods | `calibration.abc` |
| Perceived service availability U_i (logsum) | Results; Methods | `availability.availability` |
| Perceived inequality D (90th − 10th percentile of U_i) | Results; Methods | `availability.inequality` |
| Map: mean U_i per sub-unit relative to the median sub-unit | Results | `availability.by_subunit` |

All functions are in `src/awareness/`. The data preparation is in `preprocessing/` ([Section 5](#5-data-preparation)).

---

## 2. Repository structure

```
.
├── README.md
├── LICENSE
├── CITATION.cff
├── pyproject.toml
├── environment.yml
├── requirements.txt
├── src/awareness/
│   ├── model.py             # awareness model and perceived network
│   ├── calibration.py       # bins, JSD, noise floor, prior sweep, ABC
│   └── availability.py      # U_i, D, mean U_i per sub-unit
├── demo/
│   ├── run_demo.py          # runs the method on Milwaukee
│   ├── data/                # inputs of Milwaukee
│   └── expected_output/     # outputs the demo should reproduce
└── preprocessing/           # example scripts of the data preparation (Section 5)
```

---

## 3. Requirements and installation

**Tested with:** Python 3.11.14 on Linux and on Windows 11.

Packages: `numpy`, `pandas`, `scipy`, `geopandas`, `matplotlib`, `pyarrow`. The scripts in `preprocessing/` also need `osmnx` 2.0.6, `networkx` 3.5, `pyrosm` 0.13.1, `python-igraph` 1.0.0, `rasterio` 1.4.3 (the versions tested) and the command-line program `osmium-tool`.

With conda:

```bash
conda env create -f environment.yml
conda activate awareness
pip install -e .
```

With pip:

```bash
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

**Installation time:** about 4 minutes on a standard computer.

No special hardware is needed.

---

## 4. Demo: Milwaukee from data to map

```bash
cd demo
python run_demo.py                          # the calibration of the article: 1,000 simulations
python run_demo.py --n-samples 20           # quick test
```

The demo:

1. **calibrates λ**: noise floor of the empirical paths, 1,000 values of λ from the prior, one perceived network and one JSD for each, ABC acceptance;
2. computes **U_i** for every home of the urban center with the calibrated λ, then **D**;
3. draws the **map** of the perceived availability over the neighborhoods of the City of Milwaukee, with homes and services inside the neighborhoods only, relative to the median neighborhood, with the method and style of Fig. 4a.

Milwaukee is one of the cities of Fig. 3a; it is used here because it is small enough to run on a laptop. The figures of the demo follow the style of the article, where some show other cities (Milan in Supplementary Fig. 11a, other cities in Fig. 4a).

The demo uses the seed of the calibration of Milwaukee in the article (`ARTICLE_SEED` in `run_demo.py`), so it repeats the same 1,000 simulations and gives the calibrated values of the article. On another computer or numpy version, a few simulations can differ by a handful of links, without changing these values.

### Expected output

Files written to `demo/output/`:

| File | Content |
|---|---|
| `calibration.csv` | the simulated values of λ, their JSD, number of links and whether they are accepted |
| `summary.json` | λ and its 90% interval, minimum JSD, noise floor, number of accepted simulations, D |
| `calibration.png` | JSD against λ: accepted simulations in blue, acceptance threshold, calibrated λ and its 90% interval (style of Supplementary Fig. 11a) |
| `path_lengths.png` | empirical and calibrated path-length distributions (Milwaukee panel of Fig. 3a) |
| `perceived_availability_map.png` | U_i by neighborhood, relative to the median neighborhood (method and style of Fig. 4a) |

Expected values, the same as for Milwaukee in the article:

| Quantity | Value |
|---|---|
| λ | 2.27 (90% interval 1.85–2.66) |
| accepted simulations | 219 of 1,000 |
| minimum JSD | 0.0079 bits |
| noise floor | 0.0067 bits |
| D | 13.46 |

The model draws residents at random: another seed gives slightly different values, within the interval of λ.

**Run time:** about 35 minutes with 1,000 simulations on a laptop (Intel Core i7-1255U, 32 GB of RAM, Windows 11); almost all of it is the calibration. The demo uses about 3 GB of memory.

### Use on another city

1. Prepare the four inputs of `demo/data/` for the city, in the formats of [Section 6](#6-data-formats) ([Section 5](#5-data-preparation) shows how).
2. Put them in a folder and run:

   ```bash
   python run_demo.py --data-dir <folder> --city <name> --seed <integer>
   ```

`ARTICLE_SEED`, the default seed, is the one of Milwaukee in the article; any other integer gives an independent calibration. The scale bar of the map is drawn at the bottom left of the city, a place chosen for Milwaukee.

---

## 5. Data preparation

`preprocessing/` shows, as simplified examples, how the raw data of one city are turned into the inputs of the model:

- **check-ins**: selection of the Foursquare categories, check-ins inside the urban center, home of every user, home-to-service paths without the users;
- **OpenStreetMap**: streets, buildings, link of every building to a street junction, road distances;
- **population**: residents of every building in three age groups, and the potential network;
- **matching**: venues attached to the buildings, and empirical paths with their road distance.

Its README lists the data to download and the order of the scripts. These scripts come with no outputs.

---

## 6. Data formats

### Demo inputs (`demo/data/`)

| File | One row per | Columns |
|---|---|---|
| `buildings.csv` | building (services of several categories in the same building, mapped as separate OpenStreetMap elements, give one row each) | `build_id`, `type` (`residential` or a service category), `lon`, `lat` (EPSG:4326), `residents_u15`, `residents_15_64`, `residents_o65` (zero for services) |
| `potential_paths.parquet` | home–service pair | `source` (home `build_id`), `target` (service `build_id`), `category`, `length_m` (road distance; pairs below 100 m excluded). Rows and row groups in the order of the runs of the article, which the model follows to repeat their simulations |
| `empirical_paths.csv` | unique empirical path | `source`, `target`, `category`, `length_m` |
| `subunits.gpkg` | neighborhood of the City of Milwaukee | `subunit_id`, `name`, `geometry` (EPSG:4326) |

Service categories: `education`, `health`, `eldercare`, `leisure`, `public office`, `grocery`. The age groups decide who draws a service of each category: residents under 15 for education, over 65 for eldercare, 15 or older for public offices, all residents for the other categories.

---

## 7. What is not included

The repository covers one city, so that the results can be reproduced on a standard computer. The calibration results of all 117 cities of the article are in Supplementary Table 4, and their calibration curves in Supplementary Fig. 12; upon acceptance, the tables of the cities (Supplementary Tables 2 and 4) will also be added as CSV files to the Zenodo archive of the code. The code of the comparisons across cities and of the analyses of the Supplementary Information is not included; it is available from the corresponding author upon reasonable request.

---

## 8. Data sources and terms of use

| Data | Source | Terms |
|---|---|---|
| Roads, buildings | OpenStreetMap contributors | ODbL; "© OpenStreetMap contributors" |
| Urban center boundaries | GHSL Urban Centre Database R2024A (European Commission, JRC) | CC BY 4.0 |
| Population | WorldPop, 2025, 1 km, constrained, UN-adjusted | CC BY 4.0 |
| National age structures | World Bank, World Development Indicators | CC BY 4.0 |
| Neighborhoods of Milwaukee | City of Milwaukee Open Data Portal, Department of City Development (https://data.milwaukee.gov/dataset/neighborhoods) | CC BY |
| Check-ins | Foursquare, via Yang, D., Zhang, D., Chen, L. & Qu, B. NationTelescope: monitoring and visualizing large-scale collective behavior in LBSNs. *J. Netw. Comput. Appl.* **55**, 170–180 (2015), https://doi.org/10.1016/j.jnca.2015.05.010 | only derived paths between OpenStreetMap buildings are shared |

The empirical paths connect **buildings, not users**: they contain no user identifiers and no individual trajectories.

---

## 9. How to cite

If you use this code, please cite the article. The article is under review: upon acceptance, the code will be archived on Zenodo with a DOI, and the full references of the article and of the code will be given here. Until then, the button "Cite this repository" of GitHub (from `CITATION.cff`) gives the reference of this repository.

---

## 10. Use of AI assistance

The methods are those of the article, and the original research code was written by Nicolò Fidelibus. Claude (Anthropic), an AI assistant, was used only to prepare this public repository from that code: to clean, standardize and rewrite it, so that it is quicker to read and easier to use. Claude did not design the methods or write the original code. Every file was checked by the first author, and the demo reproduces the calibrated values of Milwaukee in the article.

---

## 11. License and contact

The code is released under the MIT license (see `LICENSE`).

Questions: Nicolò Fidelibus — nicolo.fidelibus@iusspavia.it
