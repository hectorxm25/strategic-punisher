"""Config-driven plotting for the Strategic Punisher model.

This script reads the CSV files produced by `experiments.py` and renders one
PNG per plot entry into an output directory named by the config.

Two plot types are supported:

    * line     -- one styled curve per `series` entry (per-action and/or
                  per-group lines vs an x column).
    * heatmap  -- either `hue_lines` (one line per value of a `hue` column,
                  colored by a colormap) or `imshow` (a 2-D color map of a
                  `value` column over an x/y grid).

Usage:
    python plot_results.py --config plotting_config.yml
    python plot_results.py --config plotting_config.yml --only u_comm_vs_w.png
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # headless backend (no display required)
import matplotlib.pyplot as plt


def _get_cmap(name, n):
    """Return a colormap resampled to ``n`` colors (matplotlib >= 3.6 API)."""
    return matplotlib.colormaps[name].resampled(n)


# -----------------------------------------------------------------------------
# DEFAULT STYLING
# -----------------------------------------------------------------------------
# These mirror the conventions used in the original visualizations:
#   actions   -> Harsh solid, Mild dashed, None dotted
#   audiences -> in-group blue, out-group red
#   utility   -> reputational blue, communicative red

DEFAULT_STYLE = {
    'figsize': [8, 6],
    'dpi': 150,
    'label_fontsize': 14,
    'tick_fontsize': 12,
    'title_fontsize': 14,
    'legend_fontsize': 11,
    'linewidth': 2.0,
    'ylim_margin': 0.05,
    'linestyles': {'harsh': '-', 'mild': '--', 'none': ':'},
    'colors': {
        'in': 'blue', 'out': 'red',
        'rep': 'blue', 'comm': 'red',
        'harsh': 'black', 'mild': 'gray', 'none': 'dimgray',
    },
}


def _merge_style(user_defaults):
    """Merge user-provided defaults over the built-in defaults (shallow + dicts)."""
    style = {k: (dict(v) if isinstance(v, dict) else v)
             for k, v in DEFAULT_STYLE.items()}
    for key, value in (user_defaults or {}).items():
        if isinstance(value, dict) and isinstance(style.get(key), dict):
            style[key].update(value)
        else:
            style[key] = value
    return style


def _resolve_color(value, style):
    """Resolve a color spec: a palette key (e.g. 'in') or a literal color."""
    if value is None:
        return None
    return style['colors'].get(value, value)


def _resolve_linestyle(value, style):
    """Resolve a linestyle spec: an action key (e.g. 'harsh') or a literal."""
    if value is None:
        return '-'
    return style['linestyles'].get(value, value)


# -----------------------------------------------------------------------------
# CSV CACHE
# -----------------------------------------------------------------------------

class CsvCache:
    """Reads CSVs once and caches them by resolved path."""

    def __init__(self, input_dir):
        self.input_dir = input_dir
        self._cache = {}

    def get(self, csv_name):
        path = csv_name
        if not os.path.isabs(path):
            path = os.path.join(self.input_dir, csv_name)
        if path not in self._cache:
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"CSV not found: {path}. Run experiments.py first."
                )
            self._cache[path] = pd.read_csv(path)
        return self._cache[path]


# -----------------------------------------------------------------------------
# SHARED Y-LIMITS
# -----------------------------------------------------------------------------

def compute_shared_ylims(plots, csv_cache, margin):
    """Compute a common (min, max) y-range for each ``shared_group``.

    Only line plots contribute. Plots in the same group share a y-axis so they
    can be compared directly (matching the original shared-axis behavior).
    """
    groups = {}
    for plot in plots:
        group = plot.get('shared_group')
        if group is None or plot.get('type', 'line') != 'line':
            continue
        df = csv_cache.get(plot['csv'])
        cols = [s['column'] for s in plot['series']]
        vmin = float(df[cols].min().min())
        vmax = float(df[cols].max().max())
        if group not in groups:
            groups[group] = [vmin, vmax]
        else:
            groups[group][0] = min(groups[group][0], vmin)
            groups[group][1] = max(groups[group][1], vmax)

    result = {}
    for group, (lo, hi) in groups.items():
        span = hi - lo
        result[group] = (lo - margin * span, hi + margin * span)
    return result


# -----------------------------------------------------------------------------
# RENDERERS
# -----------------------------------------------------------------------------

def _apply_axis_labels(ax, plot, style):
    ax.set_xlabel(plot.get('xlabel', plot.get('x', '')),
                  fontsize=style['label_fontsize'])
    ax.set_ylabel(plot.get('ylabel', ''), fontsize=style['label_fontsize'])
    if plot.get('title'):
        ax.set_title(plot['title'], fontsize=style['title_fontsize'])
    ax.tick_params(axis='both', which='major', labelsize=style['tick_fontsize'])


def render_line_plot(plot, csv_cache, style, shared_ylims):
    """Render a multi-series line plot."""
    df = csv_cache.get(plot['csv'])
    x = df[plot['x']]

    fig, ax = plt.subplots(figsize=style['figsize'])
    for s in plot['series']:
        ax.plot(
            x, df[s['column']],
            color=_resolve_color(s.get('color'), style),
            linestyle=_resolve_linestyle(s.get('linestyle'), style),
            linewidth=s.get('linewidth', style['linewidth']),
            label=s.get('label', s['column']),
        )

    _apply_axis_labels(ax, plot, style)

    # y-limits: explicit ylim wins; otherwise a shared-group range if any.
    if 'ylim' in plot:
        ax.set_ylim(plot['ylim'])
    elif plot.get('shared_group') in shared_ylims:
        ax.set_ylim(shared_ylims[plot['shared_group']])

    if plot.get('hline') is not None:
        ax.axhline(plot['hline'], color='k', linestyle='-', linewidth=0.5)

    if plot.get('legend', True):
        ax.legend(fontsize=style['legend_fontsize'],
                  loc=plot.get('legend_loc', 'best'))
    return fig


def render_heatmap(plot, csv_cache, style, shared_ylims):
    """Render a heatmap, either as hue-colored lines or a 2-D image."""
    df = csv_cache.get(plot['csv'])
    sub_style = plot.get('style', 'hue_lines')

    if sub_style == 'hue_lines':
        return _render_hue_lines(plot, df, style)
    if sub_style == 'imshow':
        return _render_imshow(plot, df, style)
    raise ValueError(
        f"Unknown heatmap style '{sub_style}'. Use 'hue_lines' or 'imshow'."
    )


def _render_hue_lines(plot, df, style):
    """One line per unique value of the ``hue`` column, colored by a colormap."""
    x_col, hue_col, value_col = plot['x'], plot['hue'], plot['value']
    hue_values = sorted(df[hue_col].unique())
    cmap = _get_cmap(plot.get('cmap', 'viridis'), len(hue_values))

    fig, ax = plt.subplots(figsize=style['figsize'])
    for i, hv in enumerate(hue_values):
        subset = df[np.isclose(df[hue_col], hv)].sort_values(x_col)
        ax.plot(subset[x_col], subset[value_col],
                color=cmap(i), linewidth=style['linewidth'],
                label=f"{plot.get('hue_label', hue_col)}={hv:.2f}")

    _apply_axis_labels(ax, plot, style)
    if 'ylim' in plot:
        ax.set_ylim(plot['ylim'])
    if plot.get('legend', True):
        ax.legend(fontsize=style['legend_fontsize'],
                  loc=plot.get('legend_loc', 'best'))
    return fig


def _render_imshow(plot, df, style):
    """A 2-D color map of ``value`` over the (x, y) grid."""
    x_col, y_col, value_col = plot['x'], plot['y'], plot['value']
    grid = df.pivot(index=y_col, columns=x_col, values=value_col)
    grid = grid.sort_index().sort_index(axis=1)

    x_vals = grid.columns.values.astype(float)
    y_vals = grid.index.values.astype(float)
    extent = [x_vals.min(), x_vals.max(), y_vals.min(), y_vals.max()]

    fig, ax = plt.subplots(figsize=style['figsize'])
    im = ax.imshow(grid.values, origin='lower', aspect='auto',
                   extent=extent, cmap=plot.get('cmap', 'viridis'))
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(plot.get('cbar_label', value_col),
                   fontsize=style['label_fontsize'])

    _apply_axis_labels(ax, plot, style)
    return fig


RENDERERS = {
    'line': render_line_plot,
    'heatmap': render_heatmap,
}


# -----------------------------------------------------------------------------
# CONFIG LOADING
# -----------------------------------------------------------------------------

def load_config(config_path):
    import yaml
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Render Strategic Punisher CSVs into single-panel PNGs."
    )
    parser.add_argument('--config', '-c', type=str, default='plotting_config.yml',
                        help="Path to the plotting config YAML.")
    parser.add_argument('--only', nargs='*', default=None,
                        help="Optional list of output filenames to render.")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))

    config_path = args.config
    if not os.path.isabs(config_path):
        config_path = os.path.join(script_dir, config_path)
    print(f"Loading config: {config_path}")
    config = load_config(config_path)

    style = _merge_style(config.get('defaults'))

    input_dir = config.get('input_dir', 'results')
    if not os.path.isabs(input_dir):
        input_dir = os.path.join(script_dir, input_dir)

    output_dir = config.get('output_dir', 'figures')
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(script_dir, output_dir)
    os.makedirs(output_dir, exist_ok=True)

    plots = config.get('plots', [])
    if args.only:
        plots = [p for p in plots if p.get('output') in args.only]

    csv_cache = CsvCache(input_dir)
    shared_ylims = compute_shared_ylims(plots, csv_cache, style['ylim_margin'])

    print(f"Input dir:  {input_dir}")
    print(f"Output dir: {output_dir}")
    print(f"Rendering {len(plots)} plot(s).\n")

    for i, plot in enumerate(plots, 1):
        ptype = plot.get('type', 'line')
        out_name = plot['output']
        print(f"[{i}/{len(plots)}] {ptype}: {out_name}")

        fig = RENDERERS[ptype](plot, csv_cache, style, shared_ylims)
        fig.tight_layout()

        out_path = os.path.join(output_dir, out_name)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        fig.savefig(out_path, dpi=style['dpi'], bbox_inches='tight')
        plt.close(fig)

    print("\nDone.")


if __name__ == "__main__":
    main()
