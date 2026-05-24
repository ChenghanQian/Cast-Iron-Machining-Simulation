# Cast-Iron-Machining-Simulation
Discrete-event simulation model for cast iron production flow.
# Material Variability in Grey Cast Iron — Production-Flow Simulation Framework

This repository contains the simulation code, parameter files and reference data for the master's thesis:

> **Material Uncertainty in Cast Iron and Its Effects on Production Flow**
> Chenghan Qian, Division of Production and Materials Engineering, Lund University, 2026.

## Overview

The framework links representative compositional scenarios for grey cast iron to production-system behaviour and per-part unit cost through a four-layer reduced-order model:

1. **Material descriptor layer** — composition to reduced descriptors (CE, I_drift, I_res, I_local, H*, M*)
2. **Machining response layer** — descriptors to operation-specific multipliers (k_time, k_wear, λ_mult)
3. **Production-flow layer** — SimPy discrete-event simulation of a serial line (OP10 → Buffer1 → OP20 → Buffer2 → OP30)
4. **Cost layer** — production outputs to per-part unit cost (machine + tool + raw + scrap)

The framework is used to evaluate, under five material scenarios (S0 baseline, S1 CE drift, S2 local heterogeneity, S3 residual hardening, S4 combined adverse), the unavoidable per-part cost penalty that persists after per-scenario re-optimization of the OP30 cutting speed.

## Repository structure

```
.
├── README.md                       # this file
├── requirements.txt                # Python dependencies
├── LICENSE                         # MIT license
├── notebook/
│   └── thesis_simulation.ipynb     # full Jupyter notebook (all cells)
├── data/
│   ├── compositions.csv            # five-scenario element composition table
│   ├── operation_baseline.csv      # OP10/OP20/OP30 baseline parameters
│   └── cost_parameters.csv         # cost-layer baseline values
└── results/
    ├── sweep_raw_replications.csv  # all 13000+ Monte Carlo replications
    ├── sweep_summary.csv           # aggregated (scenario, v_ratio) means
    ├── cost_optima.csv             # per-scenario cost-optimal points
    └── cost_sensitivity.csv        # 27-combination sensitivity sweep
```

## Reproducibility

### Environment

Requires Python 3.9 or later. Install dependencies:

```bash
pip install -r requirements.txt
```

### Running the simulation

Open `notebook/thesis_simulation.ipynb` in JupyterLab or Jupyter Notebook and execute all cells in order. The notebook is self-contained and reproduces all numerical results, tables and figures of the thesis.

Expected wall-clock time on a standard laptop:
- Full v_ratio sweep (5 scenarios × 13 ratios × 200 replications = 13000 simulations): about 3 minutes
- Cost sensitivity sweep (27 parameter combinations, reusing simulation outputs): a few seconds
- Figure generation: a few seconds

### Random-seed convention

Each Monte Carlo replication uses a seed of the form:

```python
seed = 30000 + rep + int(v_ratio * 10000)
```

With this convention, the published numerical values (Tables 11–14 in the thesis and Appendix C tables) are reproducible to within numerical precision.

## Key parameter values

The baseline cutting-speed values used in the simulation are taken from the Seco Suggest cutting-data platform and verified against the academic literature on grey cast iron machining:

| Operation | Baseline cutting speed | Reference |
|---|---|---|
| OP10 face milling | 343 m/min | Seco Suggest; consistent with Bordin et al. (2024) |
| OP20 drilling | 155 m/min | Seco Suggest |
| OP30 heavy turning | 385 m/min | Seco Suggest; consistent with Twardowski et al. (2021) |

The Taylor exponent is set to n = 0.25, a value within the cemented-carbide-on-grey-cast-iron literature range.

## Headline numerical results

Under the cost structure documented in `data/cost_parameters.csv`:

| Scenario | Cost-optimal v_ratio | Min unit cost (EUR/part) | Unavoidable cost penalty |
|---|---|---|---|
| S0 baseline | 0.85 | 80.76 | 0.00% |
| S1 CE drift | 0.90 | 85.02 | +5.27% (€4.26/part) |
| S2 local heterogeneity | 0.90 | 81.79 | +1.28% (€1.03/part) |
| S3 residual hardening | 0.80 | 89.21 | +10.46% (€8.45/part) |
| S4 combined adverse | 0.85 | 90.44 | +11.98% (€9.68/part) |

The S3 residual hardening penalty remains in the range +9.05% to +12.42% across a 27-combination sensitivity sweep over scrap rate, raw-material cost and OP30 tool-change cost. See Appendix C.4 of the thesis or `results/cost_sensitivity.csv` for the full sensitivity data.

## Citation

If you use this code or its results, please cite the thesis:

```
@mastersthesis{Qian2026,
  author  = {Qian, Chenghan},
  title   = {Material Uncertainty in Cast Iron and Its Effects on Production Flow},
  school  = {Lund University, Faculty of Engineering (LTH),
             Division of Production and Materials Engineering},
  year    = {2026},
  type    = {Master's thesis},
  address = {Lund, Sweden}
}
```

## License

MIT License. See `LICENSE` for details.

## Contact

Chenghan Qian — Lund University, Division of Production and Materials Engineering.

For questions about the framework, calibration assumptions or extensions to other material systems, contact via the institutional channel listed in the thesis foreword.
