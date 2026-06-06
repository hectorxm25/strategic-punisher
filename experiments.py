"""Config-driven experiment runner for the Strategic Punisher model.

Creates CSV files for each experiment defined in the config file.

Conceptually, every experiment is a *single-shot sweep*: for each point of one
(or two) named axes the functionality performs the following steps:

    1. build the in-group and out-group audience priors from per-trait
       "schedules",
    2. build the authority's true state (W, B, J),
    3. build the strategic weights (an agent preset plus overrides), and
    4. record one or more "measures" (action probabilities, utility
       components, audience posterior beliefs, or Wasserstein-1 distances) for
       the three actions None / Mild / Harsh.

Each experiment produces exactly one wide-format CSV.

Usage:
    python experiments.py --config experiment_config.yml
    python experiments.py --config experiment_config.yml --only u_comm_vs_w
    python experiments.py --config experiment_config.yml --device gpu

The ``--device`` flag is parsed *before* JAX is imported so the backend can be
configured correctly.
"""

import argparse
import itertools
import os


# -----------------------------------------------------------------------------
# DEVICE CONFIGURATION (must happen before importing model / JAX)
# -----------------------------------------------------------------------------

def _configure_device(device):
    """Configure the JAX backend. Falls back to CPU if GPU is unavailable."""
    import jax
    if device == 'gpu':
        try:
            jax.config.update('jax_platform_name', 'gpu')
            jax.devices()  # force backend init; raises if no GPU
            return 'gpu'
        except Exception as exc:  # pragma: no cover - depends on hardware
            print(f"WARNING: GPU unavailable ({exc}); falling back to CPU.")
    jax.config.update('jax_platform_name', 'cpu')
    return 'cpu'


def _parse_device_arg():
    """Parse only ``--device`` early, before other imports."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cpu', 'gpu'])
    args, _ = parser.parse_known_args()
    return args.device


if __name__ == "__main__":
    _configure_device(_parse_device_arg())


import numpy as np
import pandas as pd
import yaml
import jax.numpy as jnp

from model import ModelContext, compute_wasserstein1_point_mass


# -----------------------------------------------------------------------------
# CONSTANTS
# -----------------------------------------------------------------------------

ACTION_IDX = {'none': 0, 'mild': 1, 'harsh': 2}
ACTION_NAME = {0: 'none', 1: 'mild', 2: 'harsh'}
TRAIT_DIMS = ('w', 'b', 'j')
VALID_MEASURES = (
    'action_probs', 'utility_components', 'audience_beliefs', 'w1_distances'
)

# The full set of strategic weight keys understood by the model.
WEIGHT_KEYS = (
    'scale_int', 'scale_rep', 'scale_comm',
    'w_J_in', 'w_J_out',
    'w_B_in_dir', 'w_B_out_dir',
    'w_B_in_neu', 'w_B_out_neu',
    'beta_strat',
)


# -----------------------------------------------------------------------------
# PARAMETER HELPERS
# -----------------------------------------------------------------------------

def get_beta_params(mean, concentration=10.0):
    """Convert a (mean, concentration) parameterization to Beta (alpha, beta).

    ``alpha = mean * c + 1`` and ``beta = (1 - mean) * c + 1``. The mean is
    clamped to [0, 1] so the resulting parameters are always valid.
    """
    mean = float(min(max(mean, 0.0), 1.0))
    alpha = mean * concentration + 1.0
    beta = (1.0 - mean) * concentration + 1.0
    return (alpha, beta)


def get_agent_weights(preset):
    """Return the base strategic-weights dict for a named agent preset.

    Presets mirror the original model's agent archetypes:

        * ``naive``         -- acts only on intrinsic utility.
        * ``reputation``    -- also wants to look just and impartial to both
                               audiences (justice + neutrality weights = 2).
        * ``communicative`` -- also wants audiences to agree with its W belief.
    """
    weights = {
        'scale_int': 1.0, 'scale_rep': 0.0, 'scale_comm': 0.0,
        'w_J_in': 0.0, 'w_J_out': 0.0,
        'w_B_in_dir': 0.0, 'w_B_out_dir': 0.0,
        'w_B_in_neu': 0.0, 'w_B_out_neu': 0.0,
        'beta_strat': 10.0,
    }
    if preset == 'naive':
        pass
    elif preset == 'reputation':
        weights['scale_rep'] = 5.0
        val = 2.0
        weights['w_J_in'] = val
        weights['w_J_out'] = val
        weights['w_B_in_neu'] = val
        weights['w_B_out_neu'] = val
    elif preset == 'communicative':
        weights['scale_comm'] = 5.0
    else:
        raise ValueError(
            f"Unknown weights preset '{preset}'. "
            f"Use one of: naive, reputation, communicative."
        )
    return weights


# -----------------------------------------------------------------------------
# AXIS / SCHEDULE / VALUE RESOLUTION
# -----------------------------------------------------------------------------

def parse_axis_values(spec):
    """Resolve an axis ``values`` spec into a concrete list of floats.

    Accepts either an explicit list, or a dict ``{start, stop, num}`` which is
    expanded with ``numpy.linspace``.
    """
    if isinstance(spec, dict):
        return [float(v) for v in
                np.linspace(spec['start'], spec['stop'], int(spec['num']))]
    if isinstance(spec, (list, tuple)):
        return [float(v) for v in spec]
    raise ValueError(f"Invalid axis values spec: {spec!r}")


def resolve_schedule(spec, axis_values, primary_axis):
    """Resolve a per-trait prior schedule to a Beta ``(alpha, beta)`` tuple.

    ``axis_values`` maps each axis name to its current value. ``primary_axis``
    is the default axis used by schedules that depend on a sweep variable but
    do not name one explicitly (via ``on:``).

    Supported schedule forms:

        uniform                                   -> Beta(1, 1)
        {beta: [a, b]}                            -> fixed Beta params
        {mean: {value, concentration}}            -> mean parameterization
        {mean_linear: {base, slope, concentration, on}}
                                                  -> mean = base + slope * x
        {mean_interp: {start, end, concentration, on}}
                                                  -> mean = (1-x)*start + x*end
    """
    if spec is None or spec == 'uniform':
        return (1.0, 1.0)

    if not isinstance(spec, dict):
        raise ValueError(f"Invalid prior schedule: {spec!r}")

    if 'beta' in spec:
        a, b = spec['beta']
        return (float(a), float(b))

    if 'mean' in spec:
        m = spec['mean']
        return get_beta_params(m['value'], m.get('concentration', 10.0))

    if 'mean_linear' in spec:
        m = spec['mean_linear']
        axis = m.get('on', primary_axis)
        x = axis_values[axis]
        mean = m['base'] + m['slope'] * x
        return get_beta_params(mean, m.get('concentration', 10.0))

    if 'mean_interp' in spec:
        m = spec['mean_interp']
        axis = m.get('on', primary_axis)
        x = axis_values[axis]
        mean = (1.0 - x) * m['start'] + x * m['end']
        return get_beta_params(mean, m.get('concentration', 10.0))

    raise ValueError(f"Unrecognized prior schedule keys: {list(spec)}")


def resolve_scalar(spec, axis_values, primary_axis):
    """Resolve a scalar config value that may be bound to a sweep axis.

    A plain number is returned as-is. The string ``"sweep"`` binds to the
    primary axis, and ``{sweep: <axis>}`` binds to the named axis.
    """
    if isinstance(spec, str) and spec == 'sweep':
        return float(axis_values[primary_axis])
    if isinstance(spec, dict) and 'sweep' in spec:
        axis = spec['sweep']
        axis = primary_axis if axis in (None, True) else axis
        return float(axis_values[axis])
    return float(spec)


def build_priors(prior_cfg, axis_values, primary_axis):
    """Build a ``(w_params, b_params, j_params)`` prior tuple from config."""
    prior_cfg = prior_cfg or {}
    return tuple(
        resolve_schedule(prior_cfg.get(dim, 'uniform'), axis_values, primary_axis)
        for dim in TRAIT_DIMS
    )


def build_true_state(true_cfg, axis_values, primary_axis):
    """Build the authority's true ``{'w','b','j'}`` state from config."""
    true_cfg = true_cfg or {}
    defaults = {'w': 1.0, 'b': 0.0, 'j': 1.0}
    return {
        dim: resolve_scalar(true_cfg.get(dim, defaults[dim]),
                            axis_values, primary_axis)
        for dim in TRAIT_DIMS
    }


def build_weights(weights_cfg, axis_values, primary_axis):
    """Build the full strategic-weights dict from a preset plus overrides."""
    weights_cfg = weights_cfg or {}
    preset = weights_cfg.get('preset', 'naive')
    weights = get_agent_weights(preset)

    for key, value in (weights_cfg.get('overrides') or {}).items():
        if key not in WEIGHT_KEYS:
            raise ValueError(
                f"Unknown weight key '{key}'. Valid keys: {WEIGHT_KEYS}"
            )
        weights[key] = resolve_scalar(value, axis_values, primary_axis)

    return weights


# -----------------------------------------------------------------------------
# MEASURES
# -----------------------------------------------------------------------------
# Each measure returns a flat dict of column-name -> float for a single row.
# Tensors are built once per row and shared across the requested measures.

def _measure_action_probs(ctx, t_in, t_out, true_state, weights, opts):
    probs = np.asarray(ctx.get_strategic_action_probs(
        t_in, t_out, true_state['w'], true_state['b'], true_state['j'], weights
    ))
    return {
        'prob_none': float(probs[0]),
        'prob_mild': float(probs[1]),
        'prob_harsh': float(probs[2]),
    }


def _measure_utility_components(ctx, t_in, t_out, true_state, weights, opts):
    utils = ctx.get_utility_components(
        t_in, t_out, true_state['w'], true_state['b'], true_state['j'], weights
    )
    out = {}
    for a_idx, name in ACTION_NAME.items():
        out[f'u_int_{name}'] = utils[a_idx]['u_int']
        out[f'u_rep_{name}'] = utils[a_idx]['u_rep']
        out[f'u_comm_{name}'] = utils[a_idx]['u_comm']
    return out


def _measure_audience_beliefs(ctx, t_in, t_out, true_state, weights, opts):
    dims = opts.get('dims', list(TRAIT_DIMS))
    actions = [ACTION_IDX[a] for a in opts.get('actions',
                                               ['none', 'mild', 'harsh'])]
    include_std = bool(opts.get('include_std', False))

    out = {}
    for a_idx in actions:
        name = ACTION_NAME[a_idx]
        m_in = ctx.get_metrics(ctx.observer_update(t_in, a_idx))
        m_out = ctx.get_metrics(ctx.observer_update(t_out, a_idx))
        for d in dims:
            out[f'e_{d}_in_{name}'] = float(m_in[f'e_{d}'])
            out[f'e_{d}_out_{name}'] = float(m_out[f'e_{d}'])
            if include_std:
                out[f'std_{d}_in_{name}'] = float(m_in[f'std_{d}'])
                out[f'std_{d}_out_{name}'] = float(m_out[f'std_{d}'])
    return out


def _measure_w1_distances(ctx, t_in, t_out, true_state, weights, opts):
    actions = [ACTION_IDX[a] for a in opts.get('actions',
                                               ['none', 'mild', 'harsh'])]
    out = {}
    for a_idx in actions:
        name = ACTION_NAME[a_idx]
        post_in = ctx.observer_update(t_in, a_idx)
        post_out = ctx.observer_update(t_out, a_idx)
        p_w_in = jnp.sum(post_in, axis=(1, 2))
        p_w_out = jnp.sum(post_out, axis=(1, 2))
        out[f'w1_in_{name}'] = float(compute_wasserstein1_point_mass(
            p_w_in, true_state['w'], ctx.W_GRID))
        out[f'w1_out_{name}'] = float(compute_wasserstein1_point_mass(
            p_w_out, true_state['w'], ctx.W_GRID))
    return out


MEASURE_FNS = {
    'action_probs': _measure_action_probs,
    'utility_components': _measure_utility_components,
    'audience_beliefs': _measure_audience_beliefs,
    'w1_distances': _measure_w1_distances,
}


def _normalize_measures(measures_cfg):
    """Normalize the ``measures`` config into ``[(name, options_dict), ...]``.

    Each entry may be a bare string (e.g. ``action_probs``) or a single-key
    dict carrying options (e.g. ``{audience_beliefs: {dims: [j]}}``).
    """
    normalized = []
    for entry in measures_cfg:
        if isinstance(entry, str):
            name, opts = entry, {}
        elif isinstance(entry, dict) and len(entry) == 1:
            name, opts = next(iter(entry.items()))
            opts = opts or {}
        else:
            raise ValueError(f"Invalid measure entry: {entry!r}")
        if name not in VALID_MEASURES:
            raise ValueError(
                f"Unknown measure '{name}'. Valid: {VALID_MEASURES}"
            )
        normalized.append((name, opts))
    return normalized


# -----------------------------------------------------------------------------
# MODEL CONTEXT CACHE
# -----------------------------------------------------------------------------

_CTX_CACHE = {}


def get_model_context(grid_size, beta_naive):
    """Return a cached ``ModelContext`` for the given (grid_size, beta_naive)."""
    key = (int(grid_size), float(beta_naive))
    if key not in _CTX_CACHE:
        print(f"  Building ModelContext (grid_size={key[0]}, "
              f"beta_naive={key[1]}) ...")
        _CTX_CACHE[key] = ModelContext(key[0], key[1])
    return _CTX_CACHE[key]


# -----------------------------------------------------------------------------
# EXPERIMENT EXECUTION
# -----------------------------------------------------------------------------

def run_experiment(exp, global_model_cfg):
    """Run one experiment definition and return its results DataFrame.

    Args:
        exp: A single experiment config dict.
        global_model_cfg: The top-level ``model`` config (grid_size,
            beta_naive); experiments may override these via their own
            ``model`` block.

    Returns:
        A pandas DataFrame with one row per axis combination.
    """
    # Resolve model settings (experiment-level override merged over global).
    model_cfg = dict(global_model_cfg)
    model_cfg.update(exp.get('model', {}))
    ctx = get_model_context(model_cfg['grid_size'], model_cfg['beta_naive'])

    # Parse axes.
    axes_cfg = exp['axes']
    if not (1 <= len(axes_cfg) <= 2):
        raise ValueError(
            f"Experiment '{exp['name']}' must have 1 or 2 axes, "
            f"got {len(axes_cfg)}."
        )
    axis_names = [a['name'] for a in axes_cfg]
    primary_axis = axis_names[0]
    axis_value_lists = [parse_axis_values(a['values']) for a in axes_cfg]

    measures = _normalize_measures(exp['measures'])
    metadata = exp.get('metadata', {}) or {}

    rows = []
    for combo in itertools.product(*axis_value_lists):
        axis_values = dict(zip(axis_names, combo))

        priors_in = build_priors(exp.get('priors_in'), axis_values, primary_axis)
        priors_out = build_priors(exp.get('priors_out'), axis_values, primary_axis)
        true_state = build_true_state(exp.get('true_state'), axis_values,
                                      primary_axis)
        weights = build_weights(exp.get('weights'), axis_values, primary_axis)

        t_in = ctx.create_prior_tensor(*priors_in)
        t_out = ctx.create_prior_tensor(*priors_out)

        row = {name: float(val) for name, val in axis_values.items()}
        row.update(metadata)
        for name, opts in measures:
            row.update(MEASURE_FNS[name](ctx, t_in, t_out, true_state,
                                         weights, opts))
        rows.append(row)

    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# CONFIG LOADING & VALIDATION
# -----------------------------------------------------------------------------

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def validate_config(config):
    """Light validation of required top-level structure."""
    if 'model' not in config:
        raise ValueError("Config must contain a 'model' block.")
    for key in ('grid_size', 'beta_naive'):
        if key not in config['model']:
            raise ValueError(f"model.{key} is required.")
    if 'experiments' not in config or not config['experiments']:
        raise ValueError("Config must contain a non-empty 'experiments' list.")

    seen = set()
    for exp in config['experiments']:
        if 'name' not in exp:
            raise ValueError("Every experiment needs a 'name'.")
        if exp['name'] in seen:
            raise ValueError(f"Duplicate experiment name: {exp['name']}")
        seen.add(exp['name'])
        for required in ('axes', 'measures'):
            if required not in exp:
                raise ValueError(
                    f"Experiment '{exp['name']}' is missing '{required}'."
                )


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Run Strategic Punisher experiments and write CSVs."
    )
    parser.add_argument('--config', '-c', type=str,
                        default='experiment_config.yml',
                        help="Path to the experiment config YAML.")
    parser.add_argument('--only', nargs='*', default=None,
                        help="Optional list of experiment names to run "
                             "(default: all).")
    parser.add_argument('--device', type=str, default='cpu',
                        choices=['cpu', 'gpu'],
                        help="Compute device (configured before JAX import).")
    args = parser.parse_args()

    # Resolve config path relative to this script if not absolute.
    config_path = args.config
    if not os.path.isabs(config_path):
        config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   config_path)

    print(f"Loading config: {config_path}")
    config = load_config(config_path)
    validate_config(config)

    seed = config.get('random_seed', None)
    if seed is not None:
        np.random.seed(int(seed))

    # Resolve the results directory relative to this script if not absolute.
    results_dir = config.get('results_dir', 'results')
    if not os.path.isabs(results_dir):
        results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   results_dir)
    os.makedirs(results_dir, exist_ok=True)

    experiments = config['experiments']
    if args.only:
        experiments = [e for e in experiments if e['name'] in args.only]
        if not experiments:
            print(f"No experiments matched --only {args.only}.")
            return

    print(f"Results directory: {results_dir}")
    print(f"Running {len(experiments)} experiment(s).\n")

    for i, exp in enumerate(experiments, 1):
        name = exp['name']
        print(f"[{i}/{len(experiments)}] {name}")
        df = run_experiment(exp, config['model'])
        csv_path = os.path.join(results_dir, f"{name}.csv")
        df.to_csv(csv_path, index=False)
        print(f"    -> {csv_path}  ({len(df)} rows, {len(df.columns)} cols)\n")

    print("Done.")


if __name__ == "__main__":
    main()
