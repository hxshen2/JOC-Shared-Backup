# Shared backup resource allocation in cloud services

This repository provides the [Supplement](Supplement.pdf) and source code for *A Data-Driven Robust Method for Shared Backup Resource Allocation in Cloud Services* by Jin Li, Zhe Bai, and Huaxiao Shen.

The study examines how a cloud provider can choose backup facilities before service configurations are known, then allocate capacity and make spot purchases once the configurations are observed. The models use simulated downtime to determine the minimum backup requirements for each configuration.

## Citation

If you use the code, methods or results in your research, please cite our working paper.

> Li, Jin, Zhe Bai, and Huaxiao Shen. “A Data-Driven Robust Method for Shared Backup Resource Allocation in Cloud Services.” Working paper, submitted to *INFORMS Journal on Computing*.

## What you can run here

This public repository contains the code and Supplement only. The study data, reference outputs and computational manifest are not included. You can inspect the models, run individual simulation routines with your own inputs and reproduce the calibration example below.

From the repository root, use Python 3.12 in a virtual environment.

~~~console
python -m pip install numpy pandas scipy
python -c "from src.catalog import parameters; print(parameters(3000, 0.05))"
~~~

The expected result is `(150, 122, 27)`. With 3,000 training observations and a 5% risk target, the three numbers give the tail size, binomial cutoff and coefficient on the ordered distance. The service-level error allowance of 5% is divided equally among five configurations. Selecting a backup count also requires downtime observations.

## Guide to the code

| Task | Source |
|---|---|
| Simulate shared and dedicated backups and compare discrete and continuous-time models | [Simulation driver](src/simulation.py), [physical models and Java programs](src/physical/), [homogeneous downtime check](src/physical/analytic.py) |
| Convert observations into backup requirements | [Calibration and descending screening](src/catalog.py) |
| Choose facilities and allocate backup resources | [Fixed-risk model](src/planning_model/model_original.py), [budget model](src/planning_model/model_extension.py), [network optimization](src/planning_model/solver_core.py) |
| Evaluate the plans | [Planning](src/planning.py), [common portfolios](src/evaluation.py), [configuration budgets](src/gamma_report.py) |
| Construct the tables and figures | [Main comparisons](src/paper.py), [facility choices and risk floors](src/site_choices.py), [physical sensitivities and stopping rules](src/physical/figures.py) |
| Check the results | [Planning checks](src/planning_check.py), [portfolio checks](src/verification.py), [reported values](src/paper_checks.py), [computation times](src/author_timing.py) |

## Requirements for the complete study

The [replication driver](reproduce.py) documents the four workflows. Run `python reproduce.py --help` to see the options. All four modes, including `archive`, require the complete code and data package. They check `checksums.sha256` before computation. The required inputs include the downtime catalog, network instances, simulation protocols, evaluation portfolios and comparison records under `data/` and `reference/`.

The [archive dependencies](requirements-archive.txt) support the replay of stored results. The [full requirements](requirements.txt) also include the CPLEX Python API. The study used 64-bit Python 3.12.13 on Windows, IBM ILOG CPLEX Optimization Studio 22.2 with a full license, and JDK 17. Planning and portfolio evaluation require the licensed CPLEX runtime. The Java comparison requires both `java` and `javac` on PATH.
