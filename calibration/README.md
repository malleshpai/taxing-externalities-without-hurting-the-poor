# Calibration to US air travel (Section 7)

Replication code for the US air travel calibration in Section 7 and the robustness checks in Online Appendix E of *Taxing Externalities without Hurting the Poor* (Mallesh M. Pai and Philipp Strack).

## Run

```bash
pip install -r requirements.txt
python run.py
```

`run.py` runs in about a second and regenerates every calibration output used in the paper:

| Output | Used in the paper as |
| --- | --- |
| `../img/income.pdf`, `flights.pdf`, `flightsByIncome.pdf`, `taxpicture.pdf`, `counterfactualflight.pdf` | Figures 1 to 5 |
| `output/optimal_taxes.tex` | Table 1 (`\input`) |
| `output/robustness.tex` | Table 2, Online Appendix (`\input`) |
| `output/numbers.tex` | Calibration numbers quoted in the text, as LaTeX macros |
| `output/results.json` | Machine-readable summary of all calibration results |

## Files

- `airtax.py`: Model calibration (WTP distribution fit, correlation fit, virtual values, optimal tax schedules, rebates, and linear-tax comparisons).
- `run.py`: Generates all figures, LaTeX tables, LaTeX number macros, and robustness variants.
- `data/`: Three small CSV data sets transcribed from the source documents in `../data/` (each file documents its source).

## Calibration steps

1. **WTP.** Demand is `x = (rho / price)^(1/a)` with `a = 1 / 1.146`. Consumption is rounded to the nearest integer and `(mu_rho, sigma_rho)` minimize the weighted squared distance to the survey shares of adults with 0, 1, ..., 8, 9+ trips (weight 10 on the top bin).
2. **Value for money.** Welfare weights are `i^(-gamma)` with `gamma = log 2 / log 10`, and log income is `N(4.2, 0.81)`, so `log theta_t ~ N(-s_t^2/2, s_t^2)` with `s_t = 0.9 gamma`.
3. **Correlation.** `q = corr(log rho, log theta_t)` and two WTP cutoffs are chosen to match the 3x3 YouGov table of air-travel frequency by income bracket. Then `beta = 1 + q s_t / s_rho` and `xi = (q s_rho + s_t) / s_v` with `s_v^2 = s_rho^2 + s_t^2 + 2 q s_rho s_t`.
4. **Taxes.** `x*(rho) = (J(rho) / (price + E[theta_d]))^(1/a)`, marginal tax `T'(x*(rho)) = (price + E[theta_d]) rho / J(rho) - price`, and `E[theta_d] = 50 exp(-s_t^2)` so that the Pigouvian tax is $50. The tax on the n-th trip is `T(n) - T(n-1)`. The rebate is `E[T(x*(rho))]`, verified in `run.py` against the revenue formula `int (rho - (1-H)/h) v(x*) dH - price * E[x*]`.
