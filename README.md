# Shared backup resource allocation in cloud services

This repository contains replication code and the [Repository Supplement](Supplement.pdf) for *A Data-Driven Robust Method for Shared Backup Resource Allocation in Cloud Services*.

**The study data and reference outputs are absent.** You can inspect the algorithms, compute calibration parameters and run individual simulation routines with your own inputs. The repository alone cannot reproduce or verify the full set of numerical results.

## How the code fits together

The model chooses backup facilities before the service configurations are known. Once a portfolio of configurations is realized, the provider allocates capacity from those facilities and buys any remaining capacity on the spot market.

| Step | Source | Role |
| --- | --- | --- |
| Simulate downtime | [Physical models](src/physical/) and [simulation driver](src/simulation.py) | The Java code models shared and dedicated backups in discrete time. The Python simulators generate continuous-time Markov chain paths and record downtime on a grid. |
| Determine backup requirements | [Catalog](src/catalog.py) | The distributionally robust rule checks each candidate backup level and every higher level. The other policies use empirical conditional value at risk, sample average approximation or mean downtime. |
| Minimize cost at a fixed risk | [Cost model](src/planning_model/model_original.py) and [network model](src/planning_model/solver_core.py) | The solver alternates between choosing facilities and finding a portfolio with the highest recourse cost. |
| Minimize risk under a budget | [Budget model](src/planning_model/model_extension.py) | The solver searches a finite set of risk thresholds while holding the calibrated radii fixed. |
| Evaluate the plans | [Planning driver](src/planning.py), [portfolio evaluation](src/evaluation.py) and [reporting](src/paper.py) | These modules coordinate the solves, compare plans on common portfolios and summarize the results. |

## A calculation without study data

With Python 3.12 in a virtual environment, run these commands from the repository root.

```console
python -m pip install numpy pandas scipy
python -c "import src.catalog as catalog; print(catalog.parameters(3000, 0.05))"
```

For a training sample of 3,000 observations and a target violation probability of 5%, the function returns the tail size, the binomial cutoff and the coefficient on the ordered distance. It uses a 5% service error allowance divided equally among five configurations. This calculation needs neither a simulator nor a solver. Selecting a backup level also requires downtime observations.

## Software for the other modules

The original replication environment used 64-bit Python 3.12.13 on Windows. [requirements.txt](requirements.txt) lists the Python package versions, including NumPy, pandas, SciPy, Matplotlib, Numba and llvmlite. The Python simulation kernels use Numba. The Java comparison requires a JDK with `java` and `javac` on the command path. The original environment used JDK 17.

Planning and portfolio evaluation require a separately licensed IBM ILOG CPLEX Optimization Studio runtime and its Python API. The study used Studio 22.2 and `cplex` 22.2.0.0. On Windows, set `CPLEX_STUDIO_DIR` to the Studio installation directory if the [loader](src/planning_model/backend.py) cannot locate it. On other systems, configure the matching Python API and native libraries through the local IBM installation.

## Inputs required for the study

Some source comments refer to files supplied with the original experiment environment. The following paths describe what the programs expect relative to the repository root. None of these directories is included here.

| Path | Required contents |
| --- | --- |
| `data/catalog/` | Physical settings, training histograms and metadata, holdout counts and risk thresholds |
| `data/instances/` | Facility and service parameters, distances, costs, configuration sets and the experiment schedule |
| `data/simulation/` | Simulation protocols, ordered samples, sampling summaries and policy mappings |
| `data/evaluation/` | The common portfolios used to evaluate each plan |
| `reference/` | Comparison records for the verification routines |

The [replication driver](reproduce.py) documents the original sequence of commands. Run `python reproduce.py --help` to see its options. Each execution mode first reads the original file manifest, `checksums.sha256`, which is also absent. Consequently, `smoke`, `full` and `verify` all stop before computation in this checkout.

For work with other inputs, see [the instance and risk table readers](src/planning_model/data.py) for the expected fields and [the homogeneous simulator](src/physical/homogeneous_simulator.py) for the arguments needed to generate paths directly.
