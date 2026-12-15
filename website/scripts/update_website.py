#!/usr/bin/env python3
"""
Automated MultiElo Football Website Updater (1EloCac + 2EloODCac + M25)
=======================================================================
1. Downloads the latest international match archive (1872-present) from:
   - cesarrennocosta/multiElo (daily Kaggle-synced mirror)
   - martj42/international_results (GitHub mirror)
   - kagglehub fallback / local cache fallback
2. Computes strictly causal, blowout-capped multi-vector ratings via
   multielo.compute_ratings(..., system='3elo-standard'):
   - 1EloCac (overall winning strength, C=6 cap, annual mean H_y)
   - 2EloODCac (decoupled offensive & defensive ratings, C=3 cap, annual mean H_y^OD)
3. Computes cross-era Top-10 Consensus Expected Dominance Indices (0-10 scale,
   ranks 3-8 trimmed active-team anchors over a rolling 24-month window).
4. Generates all interactive Quarto (.qmd) website pages in website/.
"""

import json
import math
import os
import shutil
import sys
import time
import urllib.request

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WEBSITE_DIR = os.path.dirname(SCRIPT_DIR)
PKG_ROOT = os.path.dirname(WEBSITE_DIR)
WEB_DATA_DIR = os.path.join(WEBSITE_DIR, "data")

if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

import multielo

D_OVERALL = 544.613377650048
D_OD = 1703.1959598265023

WC_VICTORIES = [
    ("Uruguay", "1950-07-16", "Uruguay '50"),
    ("Germany", "1954-07-04", "Germany '54"),
    ("Brazil", "1958-06-29", "Brazil '58"),
    ("Brazil", "1962-06-17", "Brazil '62"),
    ("England", "1966-07-30", "England '66"),
    ("Brazil", "1970-06-21", "Brazil '70"),
    ("Germany", "1974-07-07", "Germany '74"),
    ("Argentina", "1978-06-25", "Argentina '78"),
    ("Italy", "1982-07-11", "Italy '82"),
    ("Argentina", "1986-06-29", "Argentina '86"),
    ("Germany", "1990-07-08", "Germany '90"),
    ("Brazil", "1994-07-17", "Brazil '94"),
    ("France", "1998-07-12", "France '98"),
    ("Brazil", "2002-06-30", "Brazil '02"),
    ("Italy", "2006-07-09", "Italy '06"),
    ("Spain", "2010-07-11", "Spain '10"),
    ("Germany", "2014-07-13", "Germany '14"),
    ("France", "2018-07-15", "France '18"),
    ("Argentina", "2022-12-18", "Argentina '22"),
    ("Spain", "2026-07-19", "Spain '26"),
]

TEAM_COLORS = {
    "Spain": "#dc2626",
    "Brazil": "#16a34a",
    "Germany": "#1e293b",
    "Argentina": "#0891b2",
    "France": "#2563eb",
    "Italy": "#0284c7",
    "England": "#e11d48",
    "Netherlands": "#ea580c",
    "Uruguay": "#7c3aed",
    "Portugal": "#059669",
    "Hungary": "#15803d",
}


def download_latest_matches(target_csv):
    """Download latest international results CSV from public mirrors with fallbacks."""
    os.makedirs(os.path.dirname(target_csv), exist_ok=True)
    mirrors = [
        ("cesarrennocosta/multiElo (daily Kaggle mirror)",
         "https://raw.githubusercontent.com/cesarrennocosta/multiElo/main/data/results.csv"),
        ("martj42/international_results",
         "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"),
    ]
    downloaded = False
    for name, url in mirrors:
        try:
            print(f"Downloading latest results from {name}...")
            req = urllib.request.Request(url, headers={"User-Agent": "multielo-football-website/2.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            if len(data) > 100_000:
                with open(target_csv, "wb") as f:
                    f.write(data)
                downloaded = True
                print(f"  Synced {len(data):,} bytes -> {target_csv}")
                break
        except Exception as e:
            print(f"  Mirror {name} unavailable: {e}")

    if not downloaded:
        try:
            import kagglehub
            print("Trying kagglehub fallback...")
            path = kagglehub.dataset_download("martj42/international-football-results-from-1872-to-2017")
            for root, _, files in os.walk(path):
                if "results.csv" in files:
                    shutil.copy2(os.path.join(root, "results.csv"), target_csv)
                    downloaded = True
                    break
        except Exception as e:
            print(f"  kagglehub fallback unavailable: {e}")

    if not downloaded and not os.path.exists(target_csv):
        for fallback in [
            os.path.join(PKG_ROOT, "paper", "data", "world_cup_features_dataset.csv"),
            os.path.join(PKG_ROOT, "paper_scripts", "data", "results.csv"),
        ]:
            if os.path.exists(fallback):
                shutil.copy2(fallback, target_csv)
                downloaded = True
                print(f"  Using local fallback: {fallback}")
                break

    if not os.path.exists(target_csv):
        raise FileNotFoundError("Could not obtain international football results CSV.")

    df = pd.read_csv(target_csv, low_memory=False)
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["home_score", "away_score"]).sort_values("date").reset_index(drop=True)
    df["home_score"] = pd.to_numeric(df["home_score"], errors="coerce").fillna(0).astype(int)
    df["away_score"] = pd.to_numeric(df["away_score"], errors="coerce").fillna(0).astype(int)
    df["neutral"] = df["neutral"].astype(str).str.lower().isin(["true", "1", "yes"]).astype(int)
    print(f"Loaded {len(df):,} matches ({df['date'].min().strftime('%Y-%m-%d')} to {df['date'].max().strftime('%Y-%m-%d')}).")
    return df


def compute_team_history_and_indices(df_rated):
    """
    Build post-match team rating history and compute exact Top-10 Consensus Expected
    Dominance Indices (0-10 scale, trimmed ranks 3-8 across 24-month active teams)
    at every calendar date from 1950 onward.
    """
    t0 = time.time()
    print("Computing post-match team trajectories and Top-10 Expected Dominance anchors...")

    # Track live state across all matches chronologically to get exact date-end anchors
    r_elo, r_off, r_def, last_dt = {}, {}, {}, {}
    date_anchors = {}  # date -> (anc_elo, anc_off, anc_def)
    daily_no1 = []

    cutoff_1950 = pd.Timestamp("1950-01-01")
    for dt, grp in df_rated.groupby("date", sort=True):
        for row in grp.itertuples(index=False):
            h, a = row.home_team, row.away_team
            r_elo[h] = float(row.post_elo_home)
            r_elo[a] = float(row.post_elo_away)
            r_off[h] = float(row.post_off_home)
            r_off[a] = float(row.post_off_away)
            r_def[h] = float(row.post_def_home)
            r_def[a] = float(row.post_def_away)
            last_dt[h] = dt
            last_dt[a] = dt

        if dt >= cutoff_1950:
            active_cut = dt - pd.Timedelta(days=730)
            active = [t for t, d in last_dt.items() if d >= active_cut]
            if len(active) >= 8:
                elos = sorted((r_elo[t] for t in active), reverse=True)
                offs = sorted((r_off[t] for t in active), reverse=True)
                defs = sorted((r_def[t] for t in active), reverse=True)
                anc_e = float(np.mean(elos[2:8]))
                anc_o = float(np.mean(offs[2:8]))
                anc_d = float(np.mean(defs[2:8]))
            else:
                anc_e = float(np.mean([r_elo[t] for t in active]))
                anc_o = float(np.mean([r_off[t] for t in active]))
                anc_d = float(np.mean([r_def[t] for t in active]))
            date_anchors[dt] = (anc_e, anc_o, anc_d)

            # World #1 by overall 1EloCac rating
            top_t = max(active, key=lambda t: r_elo[t])
            idx_e = 10.0 / (1.0 + 10.0 ** ((anc_e - r_elo[top_t]) / D_OVERALL))
            idx_o = 10.0 / (1.0 + 10.0 ** ((anc_o - r_off[top_t]) / D_OD))
            idx_d = 10.0 / (1.0 + 10.0 ** ((anc_d - r_def[top_t]) / D_OD))
            daily_no1.append({
                "date": dt,
                "team": top_t,
                "elo": r_elo[top_t],
                "elo_off": r_off[top_t],
                "elo_def": r_def[top_t],
                "idx_elo": idx_e,
                "idx_off": idx_o,
                "idx_def": idx_d,
            })

    # Extract team-match long table (post-match ratings)
    h_df = df_rated[["date", "home_team", "away_team", "post_elo_home", "post_off_home", "post_def_home", "tournament"]].copy()
    h_df.columns = ["date", "team", "opponent", "elo", "elo_off", "elo_def", "tournament"]
    a_df = df_rated[["date", "away_team", "home_team", "post_elo_away", "post_off_away", "post_def_away", "tournament"]].copy()
    a_df.columns = ["date", "team", "opponent", "elo", "elo_off", "elo_def", "tournament"]
    df_hist = pd.concat([h_df, a_df], ignore_index=True).sort_values(["date", "team"]).reset_index(drop=True)

    # Map anchors onto modern-era rows (1950+)
    df_mod = df_hist[df_hist["date"] >= cutoff_1950].copy().reset_index(drop=True)
    anc_arr = np.array([date_anchors[d] for d in df_mod["date"]])
    df_mod["idx_elo"] = 10.0 / (1.0 + 10.0 ** ((anc_arr[:, 0] - df_mod["elo"].values) / D_OVERALL))
    df_mod["idx_off"] = 10.0 / (1.0 + 10.0 ** ((anc_arr[:, 1] - df_mod["elo_off"].values) / D_OD))
    df_mod["idx_def"] = 10.0 / (1.0 + 10.0 ** ((anc_arr[:, 2] - df_mod["elo_def"].values) / D_OD))
    df_mod["Q"] = 0.5 * (df_mod["idx_off"] + df_mod["idx_def"])
    df_mod["tilt"] = df_mod["idx_off"] - df_mod["idx_def"]

    print(f"  Built {len(df_mod):,} modern team-match records in {time.time() - t0:.2f}s.")
    return df_mod, pd.DataFrame(daily_no1), date_anchors


def fmt_rank_change(val):
    if val > 0:
        return f'<span style="color: #16a34a; font-weight: 600;">&#9650; {int(val)}</span>'
    if val < 0:
        return f'<span style="color: #dc2626; font-weight: 600;">&#9660; {abs(int(val))}</span>'
    return '<span style="color: #94a3b8;">-</span>'


def fmt_pts_change(val):
    if val > 0.05:
        return f'<span style="color: #16a34a; font-size: 0.85rem;">(+{val:.1f})</span>'
    if val < -0.05:
        return f'<span style="color: #dc2626; font-size: 0.85rem;">({val:.1f})</span>'
    return '<span style="color: #94a3b8; font-size: 0.85rem;">(0.0)</span>'


def fmt_tilt(val):
    if val > 0.15:
        return f'<span style="color: #dc2626; font-weight: 600;">+{val:.2f}</span>'
    if val < -0.15:
        return f'<span style="color: #2563eb; font-weight: 600;">{val:.2f}</span>'
    return f'<span style="color: #475569; font-weight: 600;">{val:+.2f}</span>'


def build_website():
    os.makedirs(WEB_DATA_DIR, exist_ok=True)
    results_csv = os.path.join(WEB_DATA_DIR, "results_latest.csv")
    df_matches = download_latest_matches(results_csv)

    print("Running 1EloCac + 2EloODCac (system='3elo-standard')...")
    df_rated = multielo.compute_ratings(df_matches.copy(), system="3elo-standard")
    df_mod, df_no1_all, date_anchors = compute_team_history_and_indices(df_rated)

    latest_dt = df_matches["date"].max()
    latest_match_str = latest_dt.strftime("%B %d, %Y")
    total_matches = len(df_matches)
    active_cutoff = latest_dt - pd.Timedelta(days=730)
    mom_dt = latest_dt - pd.Timedelta(days=30)

    # Latest active rankings (teams active within last 24 months)
    df_latest = df_mod.sort_values("date").groupby("team").last().reset_index()
    df_latest = df_latest[df_latest["date"] >= active_cutoff].copy().reset_index(drop=True)
    # Recompute exact current Dominance Indices using the latest date's active anchors
    anc_e, anc_o, anc_d = date_anchors[latest_dt]
    df_latest["idx_elo"] = 10.0 / (1.0 + 10.0 ** ((anc_e - df_latest["elo"].values) / D_OVERALL))
    df_latest["idx_off"] = 10.0 / (1.0 + 10.0 ** ((anc_o - df_latest["elo_off"].values) / D_OD))
    df_latest["idx_def"] = 10.0 / (1.0 + 10.0 ** ((anc_d - df_latest["elo_def"].values) / D_OD))
    df_latest["Q"] = 0.5 * (df_latest["idx_off"] + df_latest["idx_def"])
    df_latest["tilt"] = df_latest["idx_off"] - df_latest["idx_def"]

    df_mom = df_mod[df_mod["date"] <= mom_dt].sort_values("date").groupby("team").last().reset_index()
    df_mom = df_mom[df_mom["team"].isin(df_latest["team"])].copy()

    df_latest["rank_elo"] = df_latest["elo"].rank(ascending=False, method="min").astype(int)
    df_latest["rank_off"] = df_latest["elo_off"].rank(ascending=False, method="min").astype(int)
    df_latest["rank_def"] = df_latest["elo_def"].rank(ascending=False, method="min").astype(int)

    df_mom["rank_elo_mom"] = df_mom["elo"].rank(ascending=False, method="min").astype(int)
    df_mom["rank_off_mom"] = df_mom["elo_off"].rank(ascending=False, method="min").astype(int)
    df_mom["rank_def_mom"] = df_mom["elo_def"].rank(ascending=False, method="min").astype(int)

    df_merged = pd.merge(
        df_latest[["team", "date", "elo", "elo_off", "elo_def", "idx_off", "idx_def", "Q", "tilt", "rank_elo", "rank_off", "rank_def"]],
        df_mom[["team", "elo", "elo_off", "elo_def", "rank_elo_mom", "rank_off_mom", "rank_def_mom"]],
        on="team",
        how="left",
        suffixes=("", "_mom"),
    )
    for col, base in [("elo_mom", "elo"), ("elo_off_mom", "elo_off"), ("elo_def_mom", "elo_def"),
                      ("rank_elo_mom", "rank_elo"), ("rank_off_mom", "rank_off"), ("rank_def_mom", "rank_def")]:
        df_merged[col] = df_merged[col].fillna(df_merged[base])

    df_merged["rank_change_elo"] = df_merged["rank_elo_mom"] - df_merged["rank_elo"]
    df_merged["rank_change_off"] = df_merged["rank_off_mom"] - df_merged["rank_off"]
    df_merged["rank_change_def"] = df_merged["rank_def_mom"] - df_merged["rank_def"]
    df_merged["elo_change"] = df_merged["elo"] - df_merged["elo_mom"]
    df_merged["off_change"] = df_merged["elo_off"] - df_merged["elo_off_mom"]
    df_merged["def_change"] = df_merged["elo_def"] - df_merged["elo_def_mom"]
    df_merged = df_merged.sort_values("rank_elo").reset_index(drop=True)

    # Save lightweight summary CSV for local reference
    df_merged.to_csv(os.path.join(WEB_DATA_DIR, "world_rankings_latest.csv"), index=False)

    # =========================================================================
    # 1. index.qmd
    # =========================================================================
    top10_overall = df_merged.sort_values("rank_elo").head(10)
    top10_offense = df_merged.sort_values("rank_off").head(10)
    top10_defense = df_merged.sort_values("rank_def").head(10)

    def make_top10_rows(df_sub, rk_col, val_col, chg_col, rk_chg_col):
        out = ""
        for _, r in df_sub.iterrows():
            rk = int(r[rk_col])
            medal = "🥇 " if rk == 1 else ("🥈 " if rk == 2 else ("🥉 " if rk == 3 else f"{rk}. "))
            out += f"""
        <tr>
          <td><strong>{medal}{r['team']}</strong></td>
          <td style="text-align: right;"><strong>{r[val_col]:.1f}</strong> {fmt_pts_change(r[chg_col])}</td>
          <td style="text-align: center;">{fmt_rank_change(r[rk_chg_col])}</td>
        </tr>"""
        return out

    rows_overall = make_top10_rows(top10_overall, "rank_elo", "elo", "elo_change", "rank_change_elo")
    rows_offense = make_top10_rows(top10_offense, "rank_off", "elo_off", "off_change", "rank_change_off")
    rows_defense = make_top10_rows(top10_defense, "rank_def", "elo_def", "def_change", "rank_change_def")

    # Extract current top-2 ratings for live quickstart snippet
    t1 = top10_overall.iloc[0]
    t2 = top10_overall.iloc[1]

    leaderboards_html = f"""
<div style="background: #f8fafc; padding: 10px 18px; border-radius: 8px; border: 1px solid #cbd5e1; margin-bottom: 24px; font-weight: 600; color: #475569; display: inline-block;">
  📅 <strong>Data Last Updated:</strong> {latest_match_str} &nbsp;|&nbsp; ⚽ <strong>Total Matches:</strong> {total_matches:,} &nbsp;|&nbsp; ⚙️ <strong>Engine:</strong> <code>1EloCac</code> ($C=6$) &amp; <code>2EloODCac</code> ($C=3$) &nbsp;|&nbsp; 📊 <strong>Source:</strong> <a href="https://github.com/cesarrennocosta/multiElo" target="_blank" style="color: #2563eb; text-decoration: none;">multiElo Daily Kaggle Mirror (1872–{latest_dt.year})</a>
</div>

::: {{.row}}
::: {{.col-md-4}}
<div class="card-metric" style="background: #ffffff; color: #0f172a; border: 1px solid #cbd5e1; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05); padding: 18px;">
  <h4 style="color: #2563eb; font-weight: 700; border-bottom: 2px solid #2563eb; padding-bottom: 8px; margin-bottom: 12px;">
    🏆 Top 10 Overall (<code>1EloCac</code>)
  </h4>
  <table class="table table-sm table-hover" style="font-size: 0.92rem; margin-bottom: 0;">
    <thead>
      <tr style="color: #64748b;">
        <th>Team</th>
        <th style="text-align: right;">Elo Pts</th>
        <th style="text-align: center;">MoM</th>
      </tr>
    </thead>
    <tbody>
      {rows_overall}
    </tbody>
  </table>
</div>
:::

::: {{.col-md-4}}
<div class="card-metric" style="background: #ffffff; color: #0f172a; border: 1px solid #cbd5e1; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05); padding: 18px;">
  <h4 style="color: #d97706; font-weight: 700; border-bottom: 2px solid #d97706; padding-bottom: 8px; margin-bottom: 12px;">
    ⚔️ Top 10 Offense (<code>2EloODCac</code>)
  </h4>
  <table class="table table-sm table-hover" style="font-size: 0.92rem; margin-bottom: 0;">
    <thead>
      <tr style="color: #64748b;">
        <th>Team</th>
        <th style="text-align: right;">Off Pts</th>
        <th style="text-align: center;">MoM</th>
      </tr>
    </thead>
    <tbody>
      {rows_offense}
    </tbody>
  </table>
</div>
:::

::: {{.col-md-4}}
<div class="card-metric" style="background: #ffffff; color: #0f172a; border: 1px solid #cbd5e1; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05); padding: 18px;">
  <h4 style="color: #059669; font-weight: 700; border-bottom: 2px solid #059669; padding-bottom: 8px; margin-bottom: 12px;">
    🛡️ Top 10 Defense (<code>2EloODCac</code>)
  </h4>
  <table class="table table-sm table-hover" style="font-size: 0.92rem; margin-bottom: 0;">
    <thead>
      <tr style="color: #64748b;">
        <th>Team</th>
        <th style="text-align: right;">Def Pts</th>
        <th style="text-align: center;">MoM</th>
      </tr>
    </thead>
    <tbody>
      {rows_defense}
    </tbody>
  </table>
</div>
:::
:::
"""

    index_qmd = f"""---
title: "MultiElo Football"
subtitle: "Regularized Scalar (1EloCac) & Decoupled Offensive-Defensive (2EloODCac) Ratings for International Football"
format:
  html:
    page-layout: full
---

::: {{.hero-banner}}
# MultiElo Football

Strictly causal, blowout-capped Elo architectures (`1EloCac` &amp; `2EloODCac`) paired with Linear Bivariate Dixon–Coles scoreline modeling ($M_{{25}}$) across international men's football (1872–{latest_dt.year}).

[View Global Rankings](rankings.html){{.btn .btn-primary .btn-lg role="button"}}
[Explore World #1 Style Space](world_no1.html){{.btn .btn-outline-light .btn-lg role="button"}}
:::

```{{=html}}
{leaderboards_html}
```

---

## ⚡ Quickstart Python Package

Install `multielo-football` or run the standalone reference scripts from [`cesarrennocosta/multiElo`](https://github.com/cesarrennocosta/multiElo):

```bash
pip install git+https://github.com/cesarrennocosta/multielo-football.git
```

Compute `1EloCac` + `2EloODCac` ratings in Python:

```python
import multielo

# 1. Load International Match Dataset
df = multielo.load_dataset()

# 2. Compute Standard Production Ratings (1EloCac overall + 2EloODCac offense/defense)
df_rated = multielo.compute_ratings(df, system='3elo-standard')

# 3. Inspect Latest Ratings (e.g., {t1['team']} vs {t2['team']})
# {t1['team']}: Overall={t1['elo']:.1f}, Off={t1['elo_off']:.1f}, Def={t1['elo_def']:.1f}
# {t2['team']}: Overall={t2['elo']:.1f}, Off={t2['elo_off']:.1f}, Def={t2['elo_def']:.1f}
```

---

## 👨‍💻 Authors & Development

The `MultiElo Football` package, regularized Elo architectures (`1EloCac` and `2EloODCac`), and bivariate Dixon–Coles scoreline models were created by:

<div style="background: #f8fafc; padding: 18px 24px; border-radius: 10px; border: 1px solid #cbd5e1; margin-top: 12px; margin-bottom: 24px;">
  <p style="font-size: 1.1rem; margin-bottom: 8px; color: #0f172a;">
    👨‍🔬 <a href="https://orcid.org/0000-0003-0417-8108" target="_blank" style="color: #2563eb; font-weight: 700; text-decoration: none;">César Rennó-Costa</a> &amp; <a href="https://sites.google.com/view/laszlocsato" target="_blank" style="color: #2563eb; font-weight: 700; text-decoration: none;">László Csató</a>
  </p>
  <p style="color: #64748b; margin-bottom: 0;">
    Reference scripts and daily auto-updated CSV rankings are hosted at <a href="https://github.com/cesarrennocosta/multiElo" target="_blank" style="color: #2563eb; font-weight: 600;">cesarrennocosta/multiElo</a> and <a href="https://github.com/cesarrennocosta/multielo-football" target="_blank" style="color: #2563eb; font-weight: 600;">cesarrennocosta/multielo-football</a>.
  </p>
</div>
"""
    with open(os.path.join(WEBSITE_DIR, "index.qmd"), "w") as f:
        f.write(index_qmd)

    # =========================================================================
    # 2. rankings.qmd
    # =========================================================================
    full_rankings_rows = ""
    for _, r in df_merged.iterrows():
        rk = int(r["rank_elo"])
        medal = "🥇 " if rk == 1 else ("🥈 " if rk == 2 else ("🥉 " if rk == 3 else f"{rk}"))
        full_rankings_rows += f"""
        <tr>
          <td><strong>{medal}</strong></td>
          <td><strong>{r['team']}</strong></td>
          <td style="text-align: right;" data-sort="{r['elo']:.2f}"><strong>{r['elo']:.1f}</strong> {fmt_pts_change(r['elo_change'])}</td>
          <td style="text-align: center;" data-sort="{r['rank_change_elo']}">{fmt_rank_change(r['rank_change_elo'])}</td>
          <td style="text-align: right;" data-sort="{r['elo_off']:.2f}"><strong>{r['elo_off']:.1f}</strong> {fmt_pts_change(r['off_change'])}</td>
          <td style="text-align: center;" data-sort="{r['rank_change_off']}">{fmt_rank_change(r['rank_change_off'])}</td>
          <td style="text-align: right;" data-sort="{r['elo_def']:.2f}"><strong>{r['elo_def']:.1f}</strong> {fmt_pts_change(r['def_change'])}</td>
          <td style="text-align: center;" data-sort="{r['rank_change_def']}">{fmt_rank_change(r['rank_change_def'])}</td>
          <td style="text-align: right;" data-sort="{r['Q']:.3f}">{r['Q']:.2f}</td>
          <td style="text-align: right;" data-sort="{r['tilt']:.3f}">{fmt_tilt(r['tilt'])}</td>
        </tr>"""

    rankings_qmd = f"""---
title: "Global National Team Rankings & Tactical Profiles"
subtitle: "Interactive Sorting by Overall (1EloCac), Offensive & Defensive (2EloODCac), Quality (Q), and Tactical Tilt"
format:
  html:
    page-layout: full
---

This leaderboard ranks all **{len(df_merged)} active national teams** (at least one match in the past 24 months) evaluated under **`1EloCac`** (overall strength, $C = 6$ cap, causal annual $H_y$) and **`2EloODCac`** (decoupled offense and defense, $C = 3$ cap, causal annual $H_y^{{\\text{{OD}}}}$). Positive **Tilt ($\\Delta_{{\\text{{style}}}}$)** denotes an attack-tilted profile; negative tilt denotes a defense-tilted profile.

```{{=html}}
<div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px; flex-wrap: wrap; gap: 12px;">
  <div style="background: #f8fafc; padding: 10px 18px; border-radius: 8px; border: 1px solid #cbd5e1; font-weight: 600; color: #475569;">
    📅 <strong>Data Last Updated:</strong> {latest_match_str} &nbsp;|&nbsp; ⚽ <strong>Total Matches:</strong> {total_matches:,}
  </div>
  <div style="display: flex; gap: 8px; flex-wrap: wrap;">
    <button onclick="sortTableByCol(2)" class="btn btn-sm btn-primary" style="font-weight: 600;">🏆 Overall (1EloCac)</button>
    <button onclick="sortTableByCol(4)" class="btn btn-sm btn-warning" style="font-weight: 600; color: #78350f;">⚔️ Offense (2EloODCac)</button>
    <button onclick="sortTableByCol(6)" class="btn btn-sm btn-success" style="font-weight: 600;">🛡️ Defense (2EloODCac)</button>
    <button onclick="sortTableByCol(8)" class="btn btn-sm btn-info" style="font-weight: 600; color: #0c4a6e;">⚖️ Quality (Q)</button>
  </div>
</div>

<table id="rankingsTable" class="table table-striped table-hover" style="font-size: 0.93rem;">
  <thead>
    <tr style="background: #f1f5f9; color: #0f172a; cursor: pointer;">
      <th style="width: 65px;" onclick="sortTableByCol(0)">Rank</th>
      <th onclick="sortTableByCol(1)">National Team ⇕</th>
      <th style="text-align: right;" onclick="sortTableByCol(2)">Overall (1EloCac) ⇕</th>
      <th style="text-align: center;" onclick="sortTableByCol(3)">MoM ⇕</th>
      <th style="text-align: right;" onclick="sortTableByCol(4)">Offense (2EloODCac) ⇕</th>
      <th style="text-align: center;" onclick="sortTableByCol(5)">MoM ⇕</th>
      <th style="text-align: right;" onclick="sortTableByCol(6)">Defense (2EloODCac) ⇕</th>
      <th style="text-align: center;" onclick="sortTableByCol(7)">MoM ⇕</th>
      <th style="text-align: right;" onclick="sortTableByCol(8)">Quality Q ⇕</th>
      <th style="text-align: right;" onclick="sortTableByCol(9)">Tilt (Off−Def) ⇕</th>
    </tr>
  </thead>
  <tbody>
    {full_rankings_rows}
  </tbody>
</table>

<script type="text/javascript">
var currentSortCol = -1;
var sortAscending = false;
function sortTableByCol(colIdx) {{
    var table = document.getElementById("rankingsTable");
    if (!table) return;
    var tbody = table.getElementsByTagName("tbody")[0];
    var rows = Array.from(tbody.getElementsByTagName("tr"));
    if (currentSortCol === colIdx) {{
        sortAscending = !sortAscending;
    }} else {{
        currentSortCol = colIdx;
        sortAscending = (colIdx === 1);
    }}
    rows.sort(function(a, b) {{
        var cellA = a.getElementsByTagName("td")[colIdx];
        var cellB = b.getElementsByTagName("td")[colIdx];
        var valA = cellA.getAttribute("data-sort") || cellA.innerText.trim();
        var valB = cellB.getAttribute("data-sort") || cellB.innerText.trim();
        var numA = parseFloat(valA);
        var numB = parseFloat(valB);
        if (!isNaN(numA) && !isNaN(numB)) {{
            return sortAscending ? numA - numB : numB - numA;
        }}
        return sortAscending ? valA.localeCompare(valB) : valB.localeCompare(valA);
    }});
    for (var i = 0; i < rows.length; i++) {{
        var rankCell = rows[i].getElementsByTagName("td")[0];
        var medal = (i === 0) ? "🥇 " : ((i === 1) ? "🥈 " : ((i === 2) ? "🥉 " : (i + 1).toString()));
        rankCell.innerHTML = "<strong>" + medal + "</strong>";
        tbody.appendChild(rows[i]);
    }}
}}
</script>
```
"""
    with open(os.path.join(WEBSITE_DIR, "rankings.qmd"), "w") as f:
        f.write(rankings_qmd)

    # =========================================================================
    # 3. world_no1.qmd (World #1 tenures >= 90 days in Top-10 Expected Dominance)
    # =========================================================================
    df_no1_all["spell_id"] = (df_no1_all["team"] != df_no1_all["team"].shift()).cumsum()
    stints = []
    for _, grp in df_no1_all.groupby("spell_id"):
        grp = grp.sort_values("date").reset_index(drop=True)
        sd, ed = grp["date"].min(), grp["date"].max()
        if (ed - sd).days >= 90:
            cur = sd
            while cur <= ed:
                idx = (grp["date"] - cur).abs().idxmin()
                stints.append(grp.iloc[idx])
                cur += pd.Timedelta(days=90)
    df_no1_sampled = pd.DataFrame(stints).drop_duplicates(subset=["date", "team"]).reset_index(drop=True)
    unique_teams = sorted(df_no1_sampled["team"].unique())

    fig_no1 = go.Figure()
    for t in unique_teams:
        df_t = df_no1_sampled[df_no1_sampled["team"] == t]
        c = TEAM_COLORS.get(t, "#64748b")
        fig_no1.add_trace(go.Scatter(
            x=df_t["idx_def"],
            y=df_t["idx_off"],
            mode="markers",
            name=t,
            marker=dict(size=10, color=c, opacity=0.88, line=dict(width=1, color="#1e293b")),
            customdata=np.stack((df_t["date"].dt.strftime("%Y-%m-%d"), df_t["elo"].round(1), (df_t["idx_off"] - df_t["idx_def"]).round(2)), axis=-1),
            hovertemplate="<b>" + t + "</b><br>Date: %{customdata[0]}<br>Defensive Index: %{x:.2f}<br>Offensive Index: %{y:.2f}<br>Tilt (Off−Def): %{customdata[2]}<br>1EloCac: %{customdata[1]}<extra></extra>",
        ))

    wc_x, wc_y, wc_txt, wc_hov = [], [], [], []
    for tm, dt_str, label in WC_VICTORIES:
        dt_val = pd.to_datetime(dt_str)
        sub = df_mod[(df_mod["team"] == tm) & (df_mod["date"] >= dt_val - pd.Timedelta(days=14)) & (df_mod["date"] <= dt_val + pd.Timedelta(days=14))]
        if not sub.empty:
            rw = sub.iloc[-1]
            wc_x.append(rw["idx_def"])
            wc_y.append(rw["idx_off"])
            wc_txt.append(label)
            wc_hov.append(
                f"⭐ <b>{label}</b><br>Date: {rw['date'].strftime('%Y-%m-%d')}<br>"
                f"Defensive Index: {rw['idx_def']:.2f}<br>Offensive Index: {rw['idx_off']:.2f}<br>"
                f"Tilt (Off−Def): {rw['tilt']:+.2f}"
            )

    star_trace_idx = len(unique_teams)
    fig_no1.add_trace(go.Scatter(
        x=wc_x, y=wc_y,
        mode="markers+text",
        name="World Cup Champions (⭐)",
        text=wc_txt,
        textposition="top right",
        textfont=dict(size=11, color="#b45309", family="Inter, sans-serif"),
        marker=dict(symbol="star", size=17, color="#f59e0b", line=dict(width=1.4, color="#78350f")),
        hoverinfo="text",
        hovertext=wc_hov,
    ))
    fig_no1.add_trace(go.Scatter(
        x=[3.2, 6.8], y=[3.2, 6.8], mode="lines",
        line=dict(dash="dot", color="#94a3b8", width=1.4),
        hoverinfo="skip", showlegend=False,
    ))
    fig_no1.add_hline(y=5.0, line_dash="dash", line_color="#94a3b8")
    fig_no1.add_vline(x=5.0, line_dash="dash", line_color="#94a3b8")
    fig_no1.update_layout(
        template="plotly_white", paper_bgcolor="white", plot_bgcolor="white",
        height=720, showlegend=False,
        font=dict(color="#0f172a", family="Inter, sans-serif"),
        xaxis=dict(title="Defensive Dominance Index (5.0 = Top-10 Consensus)", range=[3.5, 6.7], gridcolor="#f1f5f9"),
        yaxis=dict(title="Offensive Dominance Index (5.0 = Top-10 Consensus)", range=[3.5, 6.7], gridcolor="#f1f5f9"),
    )

    no1_div_id = "world-no1-chart"
    plotly_inner_no1 = fig_no1.to_html(full_html=False, include_plotlyjs="cdn", div_id=no1_div_id)
    no1_boxes = "".join(
        f'<label style="color: {TEAM_COLORS.get(t, "#475569")}; font-weight: 600; cursor: pointer; background: #f8fafc; padding: 5px 10px; border-radius: 6px; border: 1px solid #cbd5e1; font-size: 0.9rem;">'
        f'<input type="checkbox" id="chk-no1-{i}" checked onchange="updateNo1Chart()"> {t}</label>'
        for i, t in enumerate(unique_teams)
    )
    control_no1 = f"""
<div class="team-selector-box" style="background: #f8fafc; padding: 16px; border-radius: 10px; margin-bottom: 18px; border: 1px solid #cbd5e1;">
  <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; flex-wrap: wrap; gap: 10px;">
    <div style="font-weight: 700; color: #0f172a; font-size: 1.05rem;">⚽ Filter World #1 Nations (1950–{latest_dt.year}):</div>
    <label style="color: #b45309; font-weight: 700; cursor: pointer; background: #fef3c7; padding: 6px 14px; border-radius: 20px; border: 1px solid #fde68a;">
      <input type="checkbox" id="chk-wc-stars" checked onchange="updateNo1Chart()"> ⭐ Highlight All 20 World Cup Champions
    </label>
  </div>
  <div style="display: flex; flex-wrap: wrap; gap: 8px;">{no1_boxes}</div>
</div>
<script type="text/javascript">
var defaultTeamColors = {json.dumps([TEAM_COLORS.get(t, "#64748b") for t in unique_teams])};
function updateNo1Chart() {{
    var gd = document.getElementById('{no1_div_id}');
    if (!gd) return;
    for (var i = 0; i < {len(unique_teams)}; i++) {{
        var chk = document.getElementById('chk-no1-' + i);
        if (chk && chk.checked) {{
            Plotly.restyle(gd, {{'marker.color': defaultTeamColors[i], 'marker.opacity': 0.88, 'marker.size': 10}}, [i]);
        }} else {{
            Plotly.restyle(gd, {{'marker.color': 'rgba(226, 232, 240, 0.22)', 'marker.opacity': 0.12, 'marker.size': 6}}, [i]);
        }}
    }}
    var showStars = document.getElementById('chk-wc-stars').checked;
    Plotly.restyle(gd, showStars ?
        {{'marker.color': '#f59e0b', 'marker.line.color': '#78350f', 'textfont.color': '#b45309', 'marker.size': 17, 'opacity': 1.0}} :
        {{'marker.color': 'rgba(226, 232, 240, 0.25)', 'marker.line.color': 'rgba(148, 163, 184, 0.3)', 'textfont.color': 'rgba(148, 163, 184, 0.3)', 'marker.size': 12, 'opacity': 0.3}},
        [{star_trace_idx}]);
}}
</script>
"""
    world_no1_qmd = f"""---
title: "World #1 Tactical Style Space"
subtitle: "Sustained World #1 Tenures & All 20 FIFA World Cup Champions in Top-10 Expected Dominance Space (1950–{latest_dt.year})"
format:
  html:
    page-layout: full
---

Quarterly snapshots of nations holding the **World #1 `1EloCac` ranking** for at least 90 consecutive days alongside all **20 FIFA World Cup champions (1950–2026)**, plotted in inflation-free **Top-10 Consensus Expected Dominance** coordinates under `2EloODCac`. Dashed crosshairs mark the `(5.0, 5.0)` contemporary Top-10 baseline; points above the dotted diagonal are attack-tilted and points below are defense-tilted.

```{{=html}}
{control_no1}
{plotly_inner_no1}
```
"""
    with open(os.path.join(WEBSITE_DIR, "world_no1.qmd"), "w") as f:
        f.write(world_no1_qmd)

    # =========================================================================
    # 4. ratings.qmd (Interactive Multi-Team Trajectories with Raw vs Index Toggle)
    # =========================================================================
    teams_cmp = ["Spain", "Brazil", "Germany", "Argentina", "Italy", "France", "England", "Netherlands", "Uruguay", "Portugal"]
    default_checked = ["Spain", "Brazil"]

    fig_unified = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10,
        subplot_titles=(
            "Top Panel: Overall Strength Rating (1EloCac)",
            "Bottom Panel: Decoupled 2EloODCac — Offensive (Solid) & Defensive (Dashed)",
        ),
    )
    for t in teams_cmp:
        sub = df_mod[df_mod["team"] == t].sort_values("date").reset_index(drop=True)
        c = TEAM_COLORS.get(t, "#334155")
        vis = t in default_checked
        fig_unified.add_trace(go.Scatter(x=sub["date"], y=sub["elo"], name=f"{t} (1EloCac)", line=dict(color=c, width=2.8), visible=vis), row=1, col=1)
        fig_unified.add_trace(go.Scatter(x=sub["date"], y=sub["elo_off"], name=f"{t} Off (2EloODCac)", line=dict(color=c, width=2.1, dash="solid"), visible=vis), row=2, col=1)
        fig_unified.add_trace(go.Scatter(x=sub["date"], y=sub["elo_def"], name=f"{t} Def (2EloODCac)", line=dict(color=c, width=2.1, dash="dash"), visible=vis), row=2, col=1)
        fig_unified.add_trace(go.Scatter(x=sub["date"], y=sub["idx_elo"], name=f"{t} Index Overall", line=dict(color=c, width=2.8), visible=False), row=1, col=1)
        fig_unified.add_trace(go.Scatter(x=sub["date"], y=sub["idx_off"], name=f"{t} Index Off", line=dict(color=c, width=2.1, dash="solid"), visible=False), row=2, col=1)
        fig_unified.add_trace(go.Scatter(x=sub["date"], y=sub["idx_def"], name=f"{t} Index Def", line=dict(color=c, width=2.1, dash="dash"), visible=False), row=2, col=1)

    for yr in range(1950, 2027, 4):
        wc_date = f"{yr}-06-15"
        fig_unified.add_vline(x=wc_date, line_dash="dot", line_color="rgba(148, 163, 184, 0.45)", line_width=1.1)
        fig_unified.add_annotation(x=wc_date, y=1.02, yref="y domain", text=f"'{str(yr)[2:]}", showarrow=False, font=dict(size=9, color="#64748b"), row=1, col=1)

    ratings_div_id = "ratings-unified-chart"
    fig_unified.update_layout(
        template="plotly_white", paper_bgcolor="white", plot_bgcolor="white",
        height=740, showlegend=False, margin=dict(t=50, b=40, l=65, r=40),
        font=dict(color="#0f172a", family="Inter, sans-serif"),
        xaxis=dict(gridcolor="#e2e8f0"),
        yaxis=dict(title="1EloCac Rating Points", gridcolor="#e2e8f0"),
        xaxis2=dict(gridcolor="#e2e8f0", rangeslider=dict(visible=True), type="date"),
        yaxis2=dict(title="2EloODCac Rating Points (Off / Def)", gridcolor="#e2e8f0"),
    )
    plotly_inner_unified = fig_unified.to_html(full_html=False, include_plotlyjs="cdn", div_id=ratings_div_id)
    team_boxes_html = "".join(
        f'<label style="color: {TEAM_COLORS.get(t, "#334155")}; font-weight: 600; cursor: pointer; background: #f8fafc; padding: 6px 12px; border-radius: 6px; border: 1px solid #cbd5e1;">'
        f'<input type="checkbox" id="chk-team-{i}" {"checked" if t in default_checked else ""} onchange="updateUnifiedRatingsChart()"> {t}</label>'
        for i, t in enumerate(teams_cmp)
    )
    control_unified = f"""
<div style="background: #f1f5f9; padding: 18px; border-radius: 10px; margin-bottom: 20px; border: 1px solid #cbd5e1;">
  <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 14px;">
    <div style="font-weight: 700; color: #0f172a; font-size: 1.05rem;">📈 Scale Mode:</div>
    <div style="display: flex; gap: 16px; background: #ffffff; padding: 6px 16px; border-radius: 20px; border: 1px solid #cbd5e1;">
      <label style="color: #0f172a; font-weight: 700; cursor: pointer; margin-bottom: 0;">
        <input type="radio" name="scaleMode" id="rad-mode-raw" checked onchange="updateUnifiedRatingsChart()"> 📊 Raw Elo Points
      </label>
      <label style="color: #2563eb; font-weight: 700; cursor: pointer; margin-bottom: 0;">
        <input type="radio" name="scaleMode" id="rad-mode-norm" onchange="updateUnifiedRatingsChart()"> 📏 Top-10 Dominance Index (0–10)
      </label>
    </div>
  </div>
  <hr style="border-color: #cbd5e1; margin: 12px 0;">
  <div style="font-weight: 600; color: #0f172a; margin-bottom: 10px;">⚽ Select National Teams:</div>
  <div style="display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 14px;">{team_boxes_html}</div>
  <hr style="border-color: #cbd5e1; margin: 12px 0;">
  <div style="display: flex; flex-wrap: wrap; gap: 18px;">
    <label style="color: #0f172a; font-weight: 600; cursor: pointer;"><input type="checkbox" id="chk-elo" checked onchange="updateUnifiedRatingsChart()"> Top: Overall (1EloCac)</label>
    <label style="color: #d97706; font-weight: 600; cursor: pointer;"><input type="checkbox" id="chk-off" checked onchange="updateUnifiedRatingsChart()"> Bottom: Offensive (Solid)</label>
    <label style="color: #2563eb; font-weight: 600; cursor: pointer;"><input type="checkbox" id="chk-def" checked onchange="updateUnifiedRatingsChart()"> Bottom: Defensive (Dashed)</label>
  </div>
</div>
<script type="text/javascript">
function updateUnifiedRatingsChart() {{
    var gd = document.getElementById('{ratings_div_id}');
    if (!gd) return;
    var isRaw = document.getElementById('rad-mode-raw').checked;
    var showElo = document.getElementById('chk-elo').checked;
    var showOff = document.getElementById('chk-off').checked;
    var showDef = document.getElementById('chk-def').checked;
    var vis = [];
    for (var i = 0; i < {len(teams_cmp)}; i++) {{
        var tc = document.getElementById('chk-team-' + i).checked;
        if (isRaw) {{ vis.push(tc && showElo, tc && showOff, tc && showDef, false, false, false); }}
        else       {{ vis.push(false, false, false, tc && showElo, tc && showOff, tc && showDef); }}
    }}
    Plotly.restyle(gd, {{visible: vis}});
    Plotly.relayout(gd, {{
        'yaxis.title.text': isRaw ? '1EloCac Rating Points' : 'Overall Dominance Index (5.0 = Top-10)',
        'yaxis2.title.text': isRaw ? '2EloODCac Rating Points (Off / Def)' : 'Off / Def Dominance Index (5.0 = Top-10)'
    }});
}}
</script>
"""
    ratings_qmd = f"""---
title: "Interactive Team Trajectories"
subtitle: "Compare 1EloCac Overall & 2EloODCac Offensive/Defensive Trajectories Across Eras (1950–{latest_dt.year})"
format:
  html:
    page-layout: full
---

Toggle between **Raw Elo Points** and **Top-10 Expected Dominance Indices (0–10 scale, 5.0 = contemporary Top-10 parity)** to compare squads across generations without global rating drift.

```{{=html}}
{control_unified}
{plotly_inner_unified}
```
"""
    with open(os.path.join(WEBSITE_DIR, "ratings.qmd"), "w") as f:
        f.write(ratings_qmd)

    # =========================================================================
    # 5. style_space.qmd (Multi-Decade Average Tactical Identities)
    # =========================================================================
    df_avg = df_mod.groupby("team")[["idx_def", "idx_off", "Q", "tilt", "elo"]].mean().reset_index()
    cnts = df_mod.groupby("team").size().rename("n_matches")
    df_avg = df_avg.merge(cnts, on="team")
    df_avg = df_avg[df_avg["n_matches"] >= 150].sort_values("Q", ascending=False).head(30)

    fig_style = px.scatter(
        df_avg, x="idx_def", y="idx_off", text="team",
        size="Q", color="tilt",
        color_continuous_scale="RdBu_r", color_continuous_midpoint=0.0,
        labels={"idx_def": "Defensive Dominance Index (5.0 = Top-10)", "idx_off": "Offensive Dominance Index (5.0 = Top-10)", "tilt": "Tilt (Off − Def)"},
        title=f"Multi-Decade Average Tactical Identities for Top 30 Nations (1950–{latest_dt.year})",
    )
    fig_style.add_trace(go.Scatter(x=[3.2, 5.8], y=[3.2, 5.8], mode="lines", line=dict(dash="dot", color="#94a3b8"), showlegend=False, hoverinfo="skip"))
    fig_style.add_hline(y=5.0, line_dash="dash", line_color="#94a3b8")
    fig_style.add_vline(x=5.0, line_dash="dash", line_color="#94a3b8")
    fig_style.update_traces(textposition="top center", selector=dict(mode="markers+text"))
    fig_style.update_layout(
        template="plotly_white", paper_bgcolor="white", plot_bgcolor="white",
        height=660, font=dict(color="#0f172a", family="Inter, sans-serif"),
        xaxis=dict(gridcolor="#f1f5f9"), yaxis=dict(gridcolor="#f1f5f9"),
    )
    style_space_qmd = f"""---
title: "Normalized Tactical Style Space"
subtitle: "Multi-Decade Offensive and Defensive Identities in Inflation-Free Coordinates (1950–{latest_dt.year})"
format:
  html:
    page-layout: full
---

Each nation is positioned by its 1950–{latest_dt.year} mean **Defensive Dominance Index** ($x$-axis) and **Offensive Dominance Index** ($y$-axis) under `2EloODCac`. Color encodes tactical tilt ($\\Delta_{{\\text{{style}}}} = \\text{{Index}}_{{\\text{{Off}}}} - \\text{{Index}}_{{\\text{{Def}}}}$, red = attack-tilted, blue = defense-tilted).

```{{=html}}
{fig_style.to_html(full_html=False, include_plotlyjs="cdn")}
```
"""
    with open(os.path.join(WEBSITE_DIR, "style_space.qmd"), "w") as f:
        f.write(style_space_qmd)

    # =========================================================================
    # 6. models.qmd (Updated 1EloCac, 2EloODCac, and M25 Documentation)
    # =========================================================================
    models_qmd = f"""---
title: "Methods & Model Architecture"
subtitle: "Regularized 1EloCac & 2EloODCac Rating Systems, Cross-Era Normalization, and Model M25"
format:
  html:
    page-layout: full
---

This page summarizes the production rating systems (**`1EloCac`** and **`2EloODCac`**) and the operational scoreline regression (**$M_{{25}}$**, Independent Linear Bivariate Dixon–Coles) powering the live leaderboards and tactical visualizations.

---

## 1. Production Rating Systems (`1EloCac` & `2EloODCac`)

### 1.1 Scalar Overall Strength (`1EloCac`)
For a match between home team $A$ and away team $B$ in calendar year $y$, expected win probability follows the logistic curve with causal annual home advantage $H_y$ ($h_m = H_y$ on non-neutral ground, $0$ on neutral ground):

$$W_e = \\frac{{1}}{{1 + 10^{{-(R_A + h_m - R_B)/D}}}}$$

Ratings update via $R_A^{{(t+1)}} = R_A^{{(t)}} + K_{{\\text{{tier}}}} \\cdot G(N_{{\\text{{eff}}}}) \\cdot (W - W_e)$, where $N_{{\\text{{eff}}}} = \\min(|g_A - g_B|, 6)$ caps blowout margins at $C = 6$ goals. At the end of each calendar year $y$, $H_y$ updates causally from the annual mean net Elo gain of home teams across non-neutral matches:

$$H_{{y+1}} = \\max\\!\\left(0,\\; H_y + K_H \\cdot \\frac{{1}}{{|\\mathcal{{M}}_y^{{\\text{{home}}}}|}} \\sum_{{m \\in \\mathcal{{M}}_y^{{\\text{{home}}}}}} \\Delta R_{{h,m}}\\right)$$

### 1.2 Decoupled Offensive & Defensive Ratings (`2EloODCac`)
Each nation maintains an offensive rating $R_{{\\text{{Off}}, i}}$ and a defensive rating $R_{{\\text{{Def}}, i}}$. Expected goal rates relative to $\\mu_{{\\text{{base}}}} = 1.35$ are:

$$\\hat{{\\mu}}_A = 1.35 \\cdot 10^{{(R_{{\\text{{Off}},A}} - R_{{\\text{{Def}},B}} + h_m)/D_{{\\text{{OD}}}}}}, \\qquad \\hat{{\\mu}}_B = 1.35 \\cdot 10^{{(R_{{\\text{{Off}},B}} - R_{{\\text{{Def}},A}} - h_m)/D_{{\\text{{OD}}}}}}$$

Ratings update via two zero-sum goal-residual exchanges ($N_{{\\text{{eff}}}} = \\min(|g_A - g_B|, 3)$, $C = 3$ goals):

$$\\Delta R_{{\\text{{Off}},A}} = -\\Delta R_{{\\text{{Def}},B}} = K_{{\\text{{eff}}}} (g_A - \\hat{{\\mu}}_A), \\qquad \\Delta R_{{\\text{{Off}},B}} = -\\Delta R_{{\\text{{Def}},A}} = K_{{\\text{{eff}}}} (g_B - \\hat{{\\mu}}_B)$$

Home advantage $H_y^{{\\text{{OD}}}}$ adapts causally at each year-end from the annual mean net transfer $\\frac{{1}}{{2}}(\\Delta R_{{\\text{{Off}},h,m}} + \\Delta R_{{\\text{{Def}},h,m}})$.

### Published Parameter Specifications

| System | Parameter | Description | Value |
| :--- | :--- | :--- | :---: |
| **`1EloCac`** | $K_{{\\text{{friendly}}}} / K_{{\\text{{minor}}}} / K_{{\\text{{qual}}}} / K_{{\\text{{major}}}} / K_{{\\text{{WC}}}}$ | Monotonic tier weights | `39.43 / 39.44 / 42.16 / 42.73 / 45.33` |
| | $G_2, a_{{\\text{{margin}}}}, b_{{\\text{{margin}}}}, C$ | Goal-margin scaling & cap | `1.886, 0.563, 0.904, C = 6` |
| | $H_0 (1872), K_H, D$ | Causal annual $H_y$ & scale divisor | `100.0, 0.1636, 544.61` |
| **`2EloODCac`** | $K_{{\\text{{friendly}}}} / K_{{\\text{{minor}}}} / K_{{\\text{{qual}}}} / K_{{\\text{{major}}}} / K_{{\\text{{WC}}}}$ | Monotonic tier weights | `24.48 / 24.49 / 24.49 / 29.54 / 35.32` |
| | $G_2^{{\\text{{od}}}}, a^{{\\text{{od}}}}, b^{{\\text{{od}}}}, C$ | Goal-margin scaling & cap | `1.283, 0.644, 0.177, C = 3` |
| | $H_0^{{\\text{{OD}}}} (1872), K_H^{{\\text{{OD}}}}, D_{{\\text{{OD}}}}, \\mu_{{\\text{{base}}}}$ | Causal annual $H_y^{{\\text{{OD}}}}$ & scale | `100.0, 4.00, 1703.20, 1.35` |

---

## 2. Linear Bivariate Dixon–Coles Scoreline Layer ($M_{{25}}$)

Joint scoreline probabilities over the truncated $11 \\times 11$ goal grid follow the bivariate Dixon–Coles distribution:

$$P(Y_A = x, Y_B = y \\mid \\lambda_m, \\mu_m, \\rho) = \\tau(x, y, \\lambda_m, \\mu_m, \\rho) \\, \\frac{{\\lambda_m^x e^{{-\\lambda_m}}}}{{x!}} \\, \\frac{{\\mu_m^y e^{{-\\mu_m}}}}{{y!}}$$

where $\\tau(0,0) = 1 - \\lambda_m\\mu_m\\rho$, $\\tau(1,0) = 1 + \\mu_m\\rho$, $\\tau(0,1) = 1 + \\lambda_m\\rho$, $\\tau(1,1) = 1 - \\rho$, and $\\tau = 1$ otherwise.

| Pipeline | Equation | Intercept ($\\beta_0$) | Rating Slope(s) | Neutral ($N_m$) | Dixon–Coles $\\rho$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`1EloCac` + $M_{{25}}$** | Home ($\\ln \\lambda$) | `+0.4452` | `+0.4588` ($\\Delta R / 400$) | `-0.1134` | `-0.0461` |
| | Away ($\\ln \\mu$) | `-0.0705` | `-0.4949` ($\\Delta R / 400$) | `+0.3063` | |
| **`2EloODCac` + $M_{{25}}$** | Home ($\\ln \\lambda$) | `+0.5044` | `+0.4326` ($\\tilde{{\\Delta r}}_{{\\text{{off}}}}$), `-0.0859` ($\\tilde{{\\Delta r}}_{{\\text{{def}}}}$) | `-0.1418` | `-0.0413` |
| | Away ($\\ln \\mu$) | `-0.0095` | `-0.0965` ($\\tilde{{\\Delta r}}_{{\\text{{off}}}}$), `+0.4573` ($\\tilde{{\\Delta r}}_{{\\text{{def}}}}$) | `+0.2696` | |

---

## 3. Cross-Era Top-10 Consensus Expected Dominance Index

At any date $t$, trimmed elite anchors $\\bar{{R}}_{{\\text{{Off}}}}^{{(t)}}$ and $\\bar{{R}}_{{\\text{{Def}}}}^{{(t)}}$ average ranks 3 through 8 among active nations (played within the last 24 months), mapping ratings onto a $0$–$10$ scale where $5.0$ marks contemporary Top-10 parity:

$$\\text{{Index}}_{{\\text{{Off}}, i}}^{{(t)}} = \\frac{{10}}{{1 + 10^{{(\\bar{{R}}_{{\\text{{Off}}}}^{{(t)}} - R_{{\\text{{Off}}, i}}^{{(t)}})/D_{{\\text{{OD}}}}}}}}, \\qquad \\text{{Index}}_{{\\text{{Def}}, i}}^{{(t)}} = \\frac{{10}}{{1 + 10^{{(\\bar{{R}}_{{\\text{{Def}}}}^{{(t)}} - R_{{\\text{{Def}}, i}}^{{(t)}})/D_{{\\text{{OD}}}}}}}}$$

Combined overall quality is $Q = \\tfrac{{1}}{{2}}(\\text{{Index}}_{{\\text{{Off}}}} + \\text{{Index}}_{{\\text{{Def}}}})$ and tactical tilt is $\\Delta_{{\\text{{style}}}} = \\text{{Index}}_{{\\text{{Off}}}} - \\text{{Index}}_{{\\text{{Def}}}}$.
"""
    with open(os.path.join(WEBSITE_DIR, "models.qmd"), "w") as f:
        f.write(models_qmd)

    print("Successfully built all 6 Quarto website pages in website/!")


if __name__ == "__main__":
    build_website()
