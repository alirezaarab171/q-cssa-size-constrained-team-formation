# Q-CSSA: A Quantum-Computational Social Science Approach to Size-Constrained Team Formation in Multilayer Academic Networks

This repository contains the research code for formulating size-constrained team formation as a QUBO problem and studying exact optimisation, classical heuristics, and QAOA with standard X and Hamming-weight-preserving XY mixers.

## Data access and privacy

The original questionnaire data are **not included** in this repository. They contain interpersonal ratings and are available only by request, subject to the authors' approval and any applicable conditions. Researchers may contact Alireza Arab at **alireza.arab82@ut.ac.ir**. Approved reuse should cite the article and follow the conditions supplied by the authors.

This code-only repository intentionally excludes the study dataset, respondent-level ratings, study-derived result tables, parameter files derived from the study data, generated figures, run logs, manuscript files, and circuit archives. Do not commit private data or generated outputs.

For a local demonstration, the repository includes `make_synthetic_data.py`, which generates an artificial dataset with the required format. These synthetic values are **not the study data** and cannot reproduce the paper's numerical results.

## Main components

- `build_networks.py`, `network_stats.py`: network construction and network-level statistics.
- `build_qubo.py`, `solve_exact.py`: QUBO formulation, penalty checks, and exact optimisation.
- `classical_baselines.py`: classical heuristic baselines.
- `qaoa_core.py`, `run_qaoa.py`: QAOA implementation and experiment runner.
- `circuit_builders.py`, `make_circuits.py`, `validate_circuits.py`: quantum-circuit construction and validation.
- `summarise_results.py`, `qaoa_tables.py`, `plot_results.py`: result summarisation and plotting utilities.
- `tests/`: unit and consistency tests.

## Reproducibility environment

The numerical QAOA results reported in the paper were computed using the project's NumPy statevector simulator. Qiskit and Qiskit Aer were used to construct, transpile, export, and independently validate the quantum circuits. All reported quantum results are noiseless classical simulations; no quantum-hardware runs or quantum-advantage claims are made.

**Versions reported in the manuscript:**

- Python: 3.13.16
- NumPy: 2.5.4
- SciPy: 1.18.1
- pandas: 3.0.6
- Matplotlib: 3.11.2
- Qiskit: 2.6.0
- Qiskit Aer: 0.18.0

For the complete circuit-construction and validation workflow, see `requirements-qiskit-lock.txt`.

## Environment setup (Windows PowerShell)

Python 3.13 was used for the tested environment; Python 3.11 or newer is required for the full Qiskit/Aer workflow.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-qiskit-lock.txt
```

If you want to run the synthetic demonstration, generate its data locally first:

```powershell
python make_synthetic_data.py --out data/SYNTHETIC_demo_questionnaire.csv
python run_all.py --quick
python -m unittest discover -s tests -v
```

The generated CSV is ignored by Git. Output directories and logs are also ignored. A quick run on synthetic data is a workflow check only; it is not a reproduction of the reported study results.

## Using approved study data

After receiving access approval, keep the study dataset in a local, non-public location. Pass its path using the scripts' `--data` option where supported or adjust `config.yaml` locally. Never commit the data file, derived respondent-level data, or files containing the underlying pair weights.

## Citation

Q-CSSA: A Quantum-Computational Social Science Approach to Size-Constrained Team Formation in Multilayer Academic Networks. Add the final publication details and DOI here when available.

## Licence

A licence has not been added yet. Confirm the code-release rights with the relevant co-authors or rights holder before selecting a licence and making the repository public.
