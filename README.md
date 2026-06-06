# Strategic Punisher

This is an implementation of a Bayesian model of a **strategic punisher**
(an "authority") who chooses how harshly to punish a target while reasoning
about how two audiences — an **in-group** and an **out-group** — will infer its
hidden traits from the action it takes.

The project is split into three independent pieces:

| File | Role |
| --- | --- |
| [`model.py`](model.py) | The model itself (JAX). |
| [`experiments.py`](experiments.py) | Config-driven runner that produces **CSV** data. |
| [`plot_results.py`](plot_results.py) | Config-driven renderer that turns CSVs into **PNG** plots. |

The two scripts are glued together only by CSV files on disk, so you can run
experiments once and re-plot them many ways.

---

## The Model

Three latent traits describe the authority, each on a grid:

- **W — Wrongness** `[0, 1]`: how wrong it believes the target's act was.
- **B — Bias** `[-0.5, 0.5]`: directional bias toward (`>0`) or against (`<0`) the target.
- **J — Justice** `[0, 1]`: how much it is motivated by impartial justice.

It chooses one of three actions: **None (0)**, **Mild (1)**, **Harsh (2)**.

An **observer** holds a Beta prior over `(W, B, J)` and Bayesian-updates after
seeing the action, using a "naive" softmax model of the authority. The
**strategic** authority picks actions to maximize a weighted sum of:

- **Intrinsic utility** — its own naive utility for the action.
- **Reputational utility** — being *seen* as just (high `E[J]`) and impartial
  (`|E[B]|` near 0) by each audience.
- **Communicative utility** — making each audience's belief about `W` match the
  authority's true `W` (negative Wasserstein-1 distance to a point mass).

Everything is wired together by `model.ModelContext(grid_size, beta_naive)`.

---

## Installation

```bash
pip install -r requirements.txt
```

The code runs on **CPU** by default. For a CUDA GPU, install `jax[cuda12]` and
pass `--device gpu` (it falls back to CPU automatically if no GPU is found).

---

## Workflow

### 1. Generate data

```bash
python experiments.py --config experiment_config.yml
```

This writes one CSV per experiment into `results/` (configurable via
`results_dir`). Run a subset with `--only`:

```bash
python experiments.py --only u_comm_vs_w u_comm_vs_polarization
```

You can create new experiments by adding items to the experiments list in the `experiment_config.yml` file.

### 2. Render plots

```bash
python plot_results.py --config plotting_config.yml
```

This reads the CSVs from `input_dir` and writes one PNG per plot entry into
`output_dir` (e.g. `figures/boilerplate/`). Render a subset with `--only`:

```bash
python plot_results.py --only u_comm_vs_w.png
```

You can create new plot styles by adding new plots to the list at the bottom of `plotting_config.yml`. 

---

## `experiment_config.yml` schema

```yaml
model:
  grid_size: 200       # grid points per trait (higher = smoother, slower)
  beta_naive: 10.0     # observer's assumed authority rationality
random_seed: 42
results_dir: results

experiments:
  - name: my_experiment        # -> results/my_experiment.csv
    axes:                      # 1 or 2 named axes (2 => cartesian product)
      - name: polarization_level
        values: {start: 0.0, stop: 1.0, num: 100}   # or an explicit list
    priors_in:                 # per-trait prior "schedules" (see below)
      w: {mean_linear: {base: 0.5, slope: 0.45, concentration: 20}}
      b: uniform
      j: uniform
    priors_out: { ... }
    true_state: {w: sweep, b: 0.0, j: 0.5}   # number / "sweep" / {sweep: axis}
    weights:
      preset: communicative    # naive | reputation | communicative
      overrides: {scale_comm: 5.0}           # any weight; value may be "sweep"
    measures:
      - utility_components
    metadata: {society: "Wrongness Polarization"}   # constant columns
```

### Prior schedules (per trait `w` / `b` / `j`)

| Schedule | Meaning |
| --- | --- |
| `uniform` | Beta(1, 1) |
| `{beta: [a, b]}` | fixed Beta parameters |
| `{mean: {value, concentration}}` | mean parameterization |
| `{mean_linear: {base, slope, concentration, on}}` | `mean = base + slope * x` |
| `{mean_interp: {start, end, concentration, on}}` | `mean = (1-x)*start + x*end` |

`on` selects which axis `x` comes from (defaults to the first axis). The
mean→Beta map is `alpha = mean*c + 1`, `beta = (1-mean)*c + 1`.

### Measures

| Measure | Columns produced |
| --- | --- |
| `action_probs` | `prob_none`, `prob_mild`, `prob_harsh` |
| `utility_components` | `u_int_*`, `u_rep_*`, `u_comm_*` (per action) |
| `audience_beliefs` | `e_{w,b,j}_{in,out}_{action}` (opts: `dims`, `actions`, `include_std`) |
| `w1_distances` | `w1_{in,out}_{action}` (opts: `actions`) |

`weights` only matter for `action_probs` and `utility_components`;
`audience_beliefs` and `w1_distances` depend only on the priors (and, for W-1,
on `true_state.w`).

---

## `plotting_config.yml` schema

```yaml
input_dir: results
output_dir: figures/boilerplate     # the run is "named" by this directory
defaults:
  figsize: [8, 6]
  dpi: 150
  linestyles: {harsh: '-', mild: '--', none: ':'}
  colors: {in: blue, out: red, rep: blue, comm: red}

plots:
  - type: line
    csv: u_rep_wrongness_polarization.csv
    x: polarization_level
    xlabel: "Polarization Level"
    ylabel: "Reputational Utility"
    title: "Wrongness Polarization"
    shared_group: u_rep          # optional: share a y-axis across plots
    series:
      - {column: u_rep_harsh, label: "Harsh", color: rep, linestyle: harsh}
      - {column: u_rep_mild,  label: "Mild",  color: rep, linestyle: mild}
      - {column: u_rep_none,  label: "None",  color: rep, linestyle: none}
    output: u_rep_wrongness_polarization.png

  - type: heatmap
    style: imshow                # or hue_lines
    csv: u_comm_heatmap_wrongness.csv
    x: polarization_level
    y: auth_w
    value: u_comm_harsh
    cmap: viridis
    output: u_comm_heatmap.png
```

`color` accepts a palette key (`in`, `out`, `rep`, `comm`, `harsh`, `mild`,
`none`) or any literal matplotlib color. `linestyle` accepts an action key
(`harsh`, `mild`, `none`) or any literal style. Plots sharing a `shared_group`
get a common y-axis range so they can be compared directly.


---

## Worked example

```bash
# 1. produce results/*.csv
python experiments.py --config experiment_config.yml

# 2. produce figures/boilerplate/*.png
python plot_results.py --config plotting_config.yml
```

The boilerplate configs define ten experiments (action probabilities,
reputational/communicative utility sweeps, posterior justice/bias beliefs,
Wasserstein-1 distances, and a 2-D communicative-utility grid) and one plot for
each: a self-contained tour of the model's behavior.
