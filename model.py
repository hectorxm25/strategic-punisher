"""Strategic Punisher model.

This module implements a Bayesian model of a *strategic punisher* (an
"authority") who chooses a punishment action while reasoning about how two
audiences -- an in-group and an out-group -- will update their beliefs about
the authority's hidden traits.

Three latent traits describe the authority:

    W  -- Wrongness:   how wrong the authority believes the target's act was,
                       in [0, 1].
    B  -- Bias:        directional bias toward (B > 0) or against (B < 0) the
                       target, in [-0.5, 0.5].
    J  -- Justice:     how much the authority is motivated by impartial
                       justice, in [0, 1].

The authority can take one of three actions:

    0 = None   (do nothing)
    1 = Mild   (mild punishment)
    2 = Harsh  (harsh punishment)

An *observer* (audience member) holds a prior over (W, B, J) and performs a
Bayesian update after seeing the authority's action, using a "naive" model of
the authority (a softmax over a simple utility). The strategic authority, in
turn, picks actions to maximize a weighted sum of:

    * Intrinsic utility    -- the authority's own naive utility for the action.
    * Reputational utility -- being *seen* as just (high E[J]) and impartial
                              (E[B] near 0) by each audience.
    * Communicative utility -- making each audience's belief about W match the
                              authority's true W (negative Wasserstein-1
                              distance to a point mass at the true W).

JAX is used for fast, vectorized grid computations. Device configuration
(CPU/GPU) should be set by the calling script *before* importing this module.
"""

import jax
import jax.numpy as jnp
from jax import vmap
from jax.scipy.stats import beta


# -----------------------------------------------------------------------------
# GRID SETUP
# -----------------------------------------------------------------------------

def setup_grids(grid_size):
    """Build the discretized grids for the latent traits W, B and J.

    Args:
        grid_size: Number of points along each trait axis.

    Returns:
        Tuple ``(W_GRID, B_GRID, J_GRID)`` of 1-D ``jnp`` arrays.
    """
    W_GRID = jnp.linspace(0.0, 1.0, grid_size)   # Wrongness in [0, 1]
    B_GRID = jnp.linspace(-0.5, 0.5, grid_size)  # Bias in [-0.5, 0.5]
    J_GRID = jnp.linspace(0.0, 1.0, grid_size)   # Justice in [0, 1]
    return W_GRID, B_GRID, J_GRID


# -----------------------------------------------------------------------------
# ACTION CONSTANTS
# -----------------------------------------------------------------------------
# The action space is fixed: None (0), Mild (1), Harsh (2). Each action has an
# associated severity and a cost imposed on the target. The defaults below
# follow Radkani et al.: the authority is not penalized for the action itself
# (COST_SELF is all zeros), so the focus is on the cost to the target.

ACTIONS = jnp.array([0, 1, 2])             # None, Mild, Harsh
DEFAULT_SEVERITY = jnp.array([0.0, 0.5, 1.0])
DEFAULT_COST_TARGET = jnp.array([0.0, -0.5, -1.0])
DEFAULT_COST_SELF = jnp.array([0.0, 0.0, 0.0])

# Backwards-compatible module-level aliases (used as defaults throughout).
SEVERITY = DEFAULT_SEVERITY
COST_TARGET = DEFAULT_COST_TARGET
COST_SELF = DEFAULT_COST_SELF


# -----------------------------------------------------------------------------
# NAIVE UTILITY & LIKELIHOODS
# -----------------------------------------------------------------------------

def compute_naive_utility(a_idx, w, b, j, severity=SEVERITY,
                          cost_target=COST_TARGET, cost_self=COST_SELF):
    """Compute the naive (non-strategic) utility of an action.

    The naive utility has three additive terms:

        * Bias term:    ``b * cost_target[a]`` -- a biased authority gains
                        utility from harming (or sparing) the target.
        * Justice term: ``-j * |severity[a] - w|`` -- a just authority wants
                        the punishment severity to match the perceived
                        wrongness ``w``.
        * Self term:    ``cost_self[a]`` -- any cost the action imposes on the
                        authority itself.

    All arguments other than ``a_idx`` may be scalars or broadcastable arrays,
    enabling evaluation over a whole grid at once.
    """
    u_bias = b * cost_target[a_idx]
    dist = jnp.abs(severity[a_idx] - w)
    u_justice = j * (-dist)
    u_self = cost_self[a_idx]
    return u_bias + u_justice + u_self


def precompute_likelihoods(W_GRID, B_GRID, J_GRID, beta_naive,
                           severity=SEVERITY, cost_target=COST_TARGET,
                           cost_self=COST_SELF):
    """Precompute the observer's likelihood tensor ``P(action | W, B, J)``.

    For every grid point the naive utility of each action is computed, then a
    softmax (sharpness ``beta_naive``) maps utilities to action probabilities.
    The result has shape ``(n_actions, |W|, |B|, |J|)``.
    """
    w_mesh, b_mesh, j_mesh = jnp.meshgrid(W_GRID, B_GRID, J_GRID, indexing='ij')

    def get_grid_utility(a_idx):
        return compute_naive_utility(
            a_idx, w_mesh, b_mesh, j_mesh, severity, cost_target, cost_self
        )

    utilities = vmap(get_grid_utility)(ACTIONS)
    # Numerical stability: subtract the per-grid-point max before exponentiating.
    utilities = utilities - jnp.max(utilities, axis=0)
    probs = jax.nn.softmax(beta_naive * utilities, axis=0)
    return probs


# -----------------------------------------------------------------------------
# OBSERVER INFERENCE & METRICS
# -----------------------------------------------------------------------------

def make_observer_update(likelihood_tensor):
    """Return a Bayesian ``observer_update(prior, action)`` function.

    Given a prior over (W, B, J) and an observed action, it multiplies by the
    precomputed likelihood and renormalizes to obtain the posterior.
    """
    @jax.jit
    def observer_update(prior_tensor, action_idx):
        likelihood = likelihood_tensor[action_idx]
        unnorm_post = prior_tensor * likelihood
        posterior = unnorm_post / (jnp.sum(unnorm_post) + 1e-10)
        return posterior

    return observer_update


def make_get_metrics(W_GRID, B_GRID, J_GRID):
    """Return a ``get_metrics(posterior)`` function for the given grids.

    The returned function marginalizes a joint (W, B, J) distribution and
    reports the mean and standard deviation of each trait.
    """
    @jax.jit
    def get_metrics(posterior_tensor):
        # Marginal distributions for each trait.
        p_w = jnp.sum(posterior_tensor, axis=(1, 2))
        p_b = jnp.sum(posterior_tensor, axis=(0, 2))
        p_j = jnp.sum(posterior_tensor, axis=(0, 1))

        # Expectations.
        e_w = jnp.sum(p_w * W_GRID)
        e_b = jnp.sum(p_b * B_GRID)
        e_j = jnp.sum(p_j * J_GRID)

        # Variances (clamped at 0 to guard against tiny negative round-off).
        var_w = jnp.sum(p_w * (W_GRID ** 2)) - e_w ** 2
        var_b = jnp.sum(p_b * (B_GRID ** 2)) - e_b ** 2
        var_j = jnp.sum(p_j * (J_GRID ** 2)) - e_j ** 2

        return {
            'e_w': e_w, 'std_w': jnp.sqrt(jnp.maximum(0.0, var_w)),
            'e_b': e_b, 'std_b': jnp.sqrt(jnp.maximum(0.0, var_b)),
            'e_j': e_j, 'std_j': jnp.sqrt(jnp.maximum(0.0, var_j)),
        }

    return get_metrics


# -----------------------------------------------------------------------------
# COMMUNICATIVE UTILITY HELPER
# -----------------------------------------------------------------------------

def compute_wasserstein1_point_mass(p_w, w_true, W_GRID):
    """Wasserstein-1 distance between a discrete distribution and a point mass.

    For a point mass at ``w_true``,
        ``W_1(P, delta_{w_true}) = E_P[|W - w_true|] = sum_i p(w_i) |w_i - w_true|``.

    Args:
        p_w: Probability distribution over ``W_GRID`` (sums to 1).
        w_true: The authority's true point belief about wrongness.
        W_GRID: The grid of W values.

    Returns:
        The (scalar) Wasserstein-1 distance.
    """
    abs_distances = jnp.abs(W_GRID - w_true)
    return jnp.sum(p_w * abs_distances)


# -----------------------------------------------------------------------------
# STRATEGIC PLANNER
# -----------------------------------------------------------------------------

def make_get_strategic_action_probs(observer_update, get_metrics, W_GRID,
                                    severity=SEVERITY, cost_target=COST_TARGET,
                                    cost_self=COST_SELF):
    """Build the strategic planner functions.

    The planner evaluates the total strategic utility of each action and
    returns a softmax policy over actions. The total utility for an action is

        scale_int  * u_int   +   scale_rep * u_rep   +   scale_comm * u_comm

    where the three components are:

        u_int  -- intrinsic naive utility at the authority's true (W, B, J).
        u_rep  -- reputational: be seen as just (E[J] high) and impartial
                  (|E[B]| low) by both audiences.
        u_comm -- communicative: negative summed Wasserstein-1 distance between
                  each audience's posterior over W and a point mass at the
                  true W (i.e. make audiences agree with the authority on W).

    Args:
        observer_update: Bayesian update function (from ``make_observer_update``).
        get_metrics: Posterior summary function (from ``make_get_metrics``).
        W_GRID: The W grid (used for the communicative utility term).
        severity, cost_target, cost_self: Action cost arrays.

    Returns:
        Tuple ``(get_strategic_action_probs, get_utility_components)``:

        * ``get_strategic_action_probs(prior_in, prior_out, w, b, j, weights)``
          returns a length-3 softmax policy over actions (jitted).
        * ``get_utility_components(prior_in, prior_out, w, b, j, weights)``
          returns a Python dict ``{a_idx: {'u_int', 'u_rep', 'u_comm'}}`` with
          the un-scaled components for each action (handy for analysis/plots).
    """

    def _utility_components(prior_in, prior_out, true_w, true_b, true_j,
                            weights, a_idx):
        """Return the three (un-scaled) utility components for one action.

        Shared by both the policy path and the diagnostic component path so the
        math is defined exactly once.
        """
        # A. Intrinsic utility at the authority's true traits.
        u_int = compute_naive_utility(
            a_idx, true_w, true_b, true_j, severity, cost_target, cost_self
        )

        # B. Reputational utility: how each audience would perceive the
        #    authority's justice (E[J]) and impartiality (|E[B]|) after the act.
        post_in = observer_update(prior_in, a_idx)
        metrics_in = get_metrics(post_in)
        post_out = observer_update(prior_out, a_idx)
        metrics_out = get_metrics(post_out)

        u_rep = (
            weights['w_J_in'] * metrics_in['e_j']
            + weights['w_J_out'] * metrics_out['e_j']
            - weights['w_B_in_neu'] * jnp.abs(metrics_in['e_b'])
            - weights['w_B_out_neu'] * jnp.abs(metrics_out['e_b'])
        )

        # C. Communicative utility: minimize the Wasserstein-1 distance between
        #    each audience's marginal belief over W and the true W. Utility is
        #    the negative summed distance (closer agreement = higher utility).
        p_w_in = jnp.sum(post_in, axis=(1, 2))
        p_w_out = jnp.sum(post_out, axis=(1, 2))
        w1_in = compute_wasserstein1_point_mass(p_w_in, true_w, W_GRID)
        w1_out = compute_wasserstein1_point_mass(p_w_out, true_w, W_GRID)
        u_comm = -1.0 * (w1_in + w1_out)

        return u_int, u_rep, u_comm

    @jax.jit
    def get_strategic_action_probs(prior_in, prior_out, true_w, true_b, true_j,
                                   weights):
        def total_utility(a_idx):
            u_int, u_rep, u_comm = _utility_components(
                prior_in, prior_out, true_w, true_b, true_j, weights, a_idx
            )
            return (
                weights['scale_int'] * u_int
                + weights['scale_rep'] * u_rep
                + weights.get('scale_comm', 0.0) * u_comm
            )

        strat_utilities = vmap(total_utility)(ACTIONS)
        # Higher beta_strat -> the authority follows utility more strictly.
        return jax.nn.softmax(weights['beta_strat'] * strat_utilities)

    def get_utility_components(prior_in, prior_out, true_w, true_b, true_j,
                               weights):
        """Return the per-action utility breakdown as plain Python floats."""
        results = {}
        for a_idx in [0, 1, 2]:
            u_int, u_rep, u_comm = _utility_components(
                prior_in, prior_out, true_w, true_b, true_j, weights, a_idx
            )
            results[a_idx] = {
                'u_int': float(u_int),
                'u_rep': float(u_rep),
                'u_comm': float(u_comm),
            }
        return results

    return get_strategic_action_probs, get_utility_components


# -----------------------------------------------------------------------------
# PRIOR TENSOR CREATION
# -----------------------------------------------------------------------------

def create_prior_tensor(w_params, b_params, j_params, W_GRID, B_GRID, J_GRID):
    """Build a joint prior tensor over (W, B, J) from per-trait Beta params.

    Each trait's marginal is a Beta distribution evaluated on its grid and
    normalized to sum to 1. The B grid is shifted from [-0.5, 0.5] into [0, 1]
    before evaluating its Beta density. The joint prior is the outer product of
    the three (independent) marginals.

    Args:
        w_params, b_params, j_params: ``(alpha, beta)`` tuples for each trait.
        W_GRID, B_GRID, J_GRID: The trait grids.

    Returns:
        A ``(|W|, |B|, |J|)`` joint-prior tensor.
    """
    pdf_w = beta.pdf(W_GRID, *w_params)
    pdf_w /= pdf_w.sum()

    # Shift B from [-0.5, 0.5] to [0, 1] so the Beta density is well-defined.
    pdf_b = beta.pdf(B_GRID + 0.5, *b_params)
    pdf_b /= pdf_b.sum()

    pdf_j = beta.pdf(J_GRID, *j_params)
    pdf_j /= pdf_j.sum()

    return jnp.einsum('i,j,k->ijk', pdf_w, pdf_b, pdf_j)


# -----------------------------------------------------------------------------
# MODEL CONTEXT
# -----------------------------------------------------------------------------

class ModelContext:
    """Bundle of all model state for a given grid size and rationality.

    Args:
        grid_size: Number of grid points per trait axis.
        beta_naive: Observer's assumed rationality of the authority (softmax
            sharpness used in the likelihood).
        severity, cost_target, cost_self: Optional overrides for the action
            cost arrays (default to the module-level constants).
    """

    def __init__(self, grid_size, beta_naive, severity=DEFAULT_SEVERITY,
                 cost_target=DEFAULT_COST_TARGET, cost_self=DEFAULT_COST_SELF):
        self.grid_size = grid_size
        self.beta_naive = beta_naive
        self.severity = severity
        self.cost_target = cost_target
        self.cost_self = cost_self

        # Trait grids.
        self.W_GRID, self.B_GRID, self.J_GRID = setup_grids(grid_size)

        # Observer likelihood tensor P(action | W, B, J).
        self.LIKELIHOOD_TENSOR = precompute_likelihoods(
            self.W_GRID, self.B_GRID, self.J_GRID, beta_naive,
            severity, cost_target, cost_self
        )

        # Bound inference + planning functions.
        self.observer_update = make_observer_update(self.LIKELIHOOD_TENSOR)
        self.get_metrics = make_get_metrics(
            self.W_GRID, self.B_GRID, self.J_GRID
        )
        self.get_strategic_action_probs, self.get_utility_components = (
            make_get_strategic_action_probs(
                self.observer_update, self.get_metrics, self.W_GRID,
                severity, cost_target, cost_self
            )
        )

    def create_prior_tensor(self, w_params, b_params, j_params):
        """Build a joint prior tensor using this context's grids."""
        return create_prior_tensor(
            w_params, b_params, j_params,
            self.W_GRID, self.B_GRID, self.J_GRID
        )
