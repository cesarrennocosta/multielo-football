# `multielo-football` ⚽🏆

**Multi-Dimensional Elo Rating Architectures & Poisson Prediction Hierarchy for International Football**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Website](https://img.shields.io/badge/website-live-success.svg)](https://cesarrennocosta.github.io/multielo-football/)

`multielo-football` is a research-grade Python library and data platform for computing multi-vector Elo rating architectures, analyzing tactical style spaces, and predicting international football match outcomes using Bivariate Poisson Generalized Linear Models ($M_{01}$–$M_{32}$).

---

## 🌟 Installation

Install locally or in editable development mode:

```bash
git clone https://github.com/cesarrennocosta/multielo-football.git
cd multielo-football/multielo_package
pip install -e .
```

Or install via `pip`:
```bash
pip install multielo-football
```

---

## 🚀 Quickstart

```python
import multielo

# 1. Load International Match Records
df = multielo.load_dataset()

# 2. Compute Standard Reference Ratings (3eloCh)
# Combines 1eloCh (overall strength) and 2eloODCh (tactical offense & defense)
df_rated = multielo.compute_ratings(df, system='3eloCh')

# 3. Predict Match Outcome using Model M32 (Bivariate Poisson GLM)
spain_ratings = {'elo': 2441.5, 'off': 2212.9, 'def': 2447.5}
england_ratings = {'elo': 2356.9, 'off': 2218.5, 'def': 2234.2}

pred = multielo.predict(spain_ratings, england_ratings, model_specs='M32', is_neutral=True)

print(f"P(Spain Win)     : {pred['p_win_a']*100:.1f}%")
print(f"P(Draw)          : {pred['p_draw']*100:.1f}%")
print(f"P(England Win)   : {pred['p_win_b']*100:.1f}%")
print(f"Most Likely Score: {pred['most_likely_score'][0]} - {pred['most_likely_score'][1]}")

# 4. Compute Loss Metrics
rps = multielo.compute_rps(pred['p_win_a'], pred['p_draw'], pred['p_win_b'], outcome='H')
esd = multielo.compute_esd(pred['score_matrix'], actual_g_a=2, actual_g_b=1)
print(f"RPS Loss: {rps:.4f} | ESD Loss: {esd:.4f}")
```

---

## 🏆 Supported Model Architectures

The library provides 5 **Standard Reference Models** alongside a comprehensive taxonomy of multi-scale Elo extensions:

### 🌟 Standard Reference Architectures (Recommended)

| Model Key | Architecture Name | Parameters | Target Metric | Description |
| :--- | :--- | :---: | :---: | :--- |
| `fifasum` / `fifa-sum` | **FIFA SUM Benchmark** | 0 (Fixed) | Baseline | Official FIFA/Coca-Cola World Ranking formula (neutral home advantage). |
| `eloratings` / `elorating.net` | **World Football Elo Benchmark** | 0 (Fixed) | Baseline | Standard World Football Elo benchmark ($H=100, D=400, K \in [20..60]$). |
| `1eloCh` / `1elo-ch` | **1-Elo Complete with Home Decay** | 11 | `CV_RPS_slow` | Optimized single-scale overall Elo with competition tiers and linear home advantage decay ($H(t): 204.70 \rightarrow 28.67$). |
| `2eloODCh` / `2elo-odch` | **2-Elo Offense+Defense with Home Decay** | 12 | `CV_Fast+ESD` | Decoupled offensive ($R^o$) & defensive ($R^d$) goal capacities with linear home advantage decay ($H_{\text{OD}}(t): 123.06 \rightarrow 12.99$). |
| `3eloCh` / `3elo-standard` | **Standard Production Tri-Vector** | 23 | Joint Production | Combines **`1eloCh`** ($R^e$) and **`2eloODCh`** ($R^o, R^d$) into a unified multi-vector production state. |

---

### 📚 Complete Multi-Scale Elo Taxonomy

#### 1. 1-Elo Family (Overall Strength Dynamics)
- **`1elo-simple` (`1eloS`, `1eloF`)**: 4-parameter baseline ($K_{\text{base}}, M_{\text{comp}}, H, D$).
- **`1eloG`**: 5-parameter model with discrete 2-goal margin multiplier ($G_2$).
- **`1eloX`**: 7-parameter model with continuous margin scaling ($a_{\text{margin}}, b_{\text{margin}}$).
- **`1elo-complete` (`1eloC`)**: 10-parameter model with tournament tiers ($K_{\text{WC}}, K_{\text{major}}, K_{\text{qual}}, K_{\text{minor}}, K_{\text{friendly}}$) and margin scaling.
- **`1eloCh` (`1elo-ch`)**: 11-parameter complete model with linear home decay ($H_{\text{start}} \rightarrow H_{\text{end}}$) — **[Standard Reference]**.

#### 2. 2-Elo Fast+Slow Family (Dual-Timescale Outcome Dynamics)
- **`2eloFS` (`2elo-fast-slow`)**: Decoupled fast form ($R_{\text{fast}}$) and slow structural quality ($R_{\text{slow}}$).
- **`2eloFSK`**: Tier-weighted dual-timescale model.
- **`2eloFSG`**: Goal difference margin weighted dual-timescale model.
- **`2eloFSC`**: Complete tier-weighted and margin-scaled dual-timescale model.

#### 3. 2-Elo Offense+Defense Family (Decoupled Goal Capacities)
- **`2eloOD` (`2elo-od`)**: 5-parameter decoupled attack ($R^o$) and defense ($R^d$) ratings.
- **`2eloODK`**: Tier-weighted offensive and defensive capacity ratings.
- **`2eloODG`**: Goal margin weighted offensive and defensive ratings.
- **`2eloODC`**: Complete tier-weighted and margin-scaled offensive and defensive ratings.
- **`2eloODCh` (`2elo-odch`)**: Complete tier-weighted offensive and defensive ratings with linear home decay — **[Standard Reference]**.

#### 4. 3-Elo Family (Tri-Vector Outcome + Tactical Style)
- **`3elo-hybrid` (`3eloH`)**: 8-parameter hybrid outcome ($R^e$) + decoupled style ($R^o, R^d$).
- **`3elo-complete` (`3eloC`)**: 12-parameter complete overall outcome + decoupled style.
- **`3eloCh` (`3elo-standard`)**: Standard production architecture combining `1eloCh` and `2eloODCh` — **[Standard Reference]**.

#### 5. 4-Elo Family (Quad-Vector Dual-Timescale + Tactical Style)
- **`4elo-multiscale` (`4elo`)**: 12-parameter model tracking $R_{\text{fast}}, R_{\text{slow}}, R^o, R^d$.
- **`4eloG` (`4eloOD+2G`, `4elo_2odc_2fsc`)**: Full 4-vector complete architecture with tier and margin scaling.

---

## 🤖 Automated Data Pipeline & Paper Freezing

- **Paper Dataset Freezing**: All academic paper evaluations, figures, and LaTeX tables are strictly frozen on the **2026 World Cup tournament conclusion baseline** (`paper/data/results_frozen_wc2026.csv`).
- **Live Website Pipeline**: Live match results are automatically downloaded from Kaggle via GitHub Actions and updated in the interactive Quarto web platform without modifying paper baselines:
  ```bash
  python paper/scripts/run_website_auto_update.py
  ```

---

## 📜 Academic Citation

If you use `multielo-football` or any of the multi-vector rating models in scientific research, please cite:

```bibtex
@article{rennocosta_csato_2026_multielo,
  title={Multi-Dimensional Elo Rating Architectures and Bivariate Poisson Models for International Football Forecasting},
  author={Renn{\'o}-Costa, C{\'e}sar and Csat{\'o}, L{\'a}szl{\'o}},
  journal={Working Paper},
  year={2026},
  url={https://github.com/cesarrennocosta/multielo-football}
}
```

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
