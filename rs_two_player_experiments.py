import numpy as np
import matplotlib.pyplot as plt
import time
from tqdm import tqdm
from scipy.optimize import linprog
from scipy.special import logsumexp
import warnings
from pathlib import Path

try:
    import torch
    _TORCH_AVAILABLE = True
    _TORCH_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - optional dependency
    torch = None
    _TORCH_AVAILABLE = False
    _TORCH_IMPORT_ERROR = exc


def save_current_figure(plots_dir, filename, dpi=160):
    """Save current matplotlib figure and close it."""
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    out_path = plots_dir / filename
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"Saved plot: {out_path}")


def make_minimax_solver_config(
    minimax_mode="linprog",
    compute_backend="auto",
    mw_iters=80,
    mw_eta=0.7,
):
    """
    Build a solver config used by value extraction routines.

    minimax_mode:
        "linprog" -> exact but slow
        "mw"      -> multiplicative-weights approximation

    compute_backend (for mw mode):
        "auto", "numpy", "torch-cpu", "torch-cuda"
    """
    minimax_mode = minimax_mode.lower()
    compute_backend = compute_backend.lower()

    if minimax_mode not in {"linprog", "mw"}:
        raise ValueError("minimax_mode must be 'linprog' or 'mw'")

    if minimax_mode == "linprog":
        return {
            "mode": "linprog",
            "engine": "numpy",
            "device": "cpu",
            "mw_iters": int(mw_iters),
            "mw_eta": float(mw_eta),
            "description": "linprog (exact, CPU)",
        }

    if compute_backend == "auto":
        if _TORCH_AVAILABLE and torch.cuda.is_available():
            compute_backend = "torch-cuda"
        else:
            compute_backend = "numpy"
    # compute_backend = "numpy"
    # print(compute_backend)
    if compute_backend == "numpy":
        return {
            "mode": "mw",
            "engine": "numpy",
            "device": "cpu",
            "mw_iters": int(mw_iters),
            "mw_eta": float(mw_eta),
            "description": f"mw (numpy, iters={int(mw_iters)})",
        }

    if compute_backend in {"torch-cpu", "torch-cuda"}:
        if not _TORCH_AVAILABLE:
            warnings.warn(
                f"PyTorch is unavailable ({_TORCH_IMPORT_ERROR}); falling back to numpy backend."
            )
            return {
                "mode": "mw",
                "engine": "numpy",
                "device": "cpu",
                "mw_iters": int(mw_iters),
                "mw_eta": float(mw_eta),
                "description": f"mw (numpy fallback, iters={int(mw_iters)})",
            }

        if compute_backend == "torch-cuda":
            if not torch.cuda.is_available():
                warnings.warn("CUDA is unavailable; using torch-cpu backend instead.")
                device = "cpu"
                desc = f"mw (torch-cpu, iters={int(mw_iters)})"
            else:
                device = "cuda"
                desc = f"mw (torch-cuda, iters={int(mw_iters)})"
        else:
            device = "cpu"
            desc = f"mw (torch-cpu, iters={int(mw_iters)})"

        return {
            "mode": "mw",
            "engine": "torch",
            "device": device,
            "mw_iters": int(mw_iters),
            "mw_eta": float(mw_eta),
            "description": desc,
        }

    raise ValueError(
        "compute_backend must be one of: auto, numpy, torch-cpu, torch-cuda"
    )


def _batched_mw_minimax_numpy(payoff_batch, iters, eta):
    """Approximate batched minimax values with mirror descent (numpy)."""
    payoff_batch = np.asarray(payoff_batch, dtype=float)
    batch_size, m, n = payoff_batch.shape

    log_x = np.zeros((batch_size, m), dtype=float)
    log_y = np.zeros((batch_size, n), dtype=float)

    for _ in range(iters):
        x = np.exp(log_x - logsumexp(log_x, axis=1, keepdims=True))
        y = np.exp(log_y - logsumexp(log_y, axis=1, keepdims=True))

        ay = np.einsum("bmn,bn->bm", payoff_batch, y)
        xa = np.einsum("bm,bmn->bn", x, payoff_batch)

        log_x += eta * ay
        log_y -= eta * xa

    x = np.exp(log_x - logsumexp(log_x, axis=1, keepdims=True))
    y = np.exp(log_y - logsumexp(log_y, axis=1, keepdims=True))
    values = np.einsum("bm,bmn,bn->b", x, payoff_batch, y)
    return values, x, y


def _batched_mw_minimax_torch(payoff_batch_t, iters, eta):
    """Approximate batched minimax values with mirror descent (torch)."""
    batch_size, m, n = payoff_batch_t.shape
    dtype = payoff_batch_t.dtype
    device = payoff_batch_t.device

    log_x = torch.zeros((batch_size, m), dtype=dtype, device=device)
    log_y = torch.zeros((batch_size, n), dtype=dtype, device=device)

    for _ in range(iters):
        x = torch.softmax(log_x, dim=1)
        y = torch.softmax(log_y, dim=1)

        ay = torch.einsum("bmn,bn->bm", payoff_batch_t, y)
        xa = torch.einsum("bm,bmn->bn", x, payoff_batch_t)

        log_x = log_x + eta * ay
        log_y = log_y - eta * xa

    x = torch.softmax(log_x, dim=1)
    y = torch.softmax(log_y, dim=1)
    values = torch.einsum("bm,bmn,bn->b", x, payoff_batch_t, y)
    return values, x, y


def solve_zero_sum_game(A, return_strategies=False, method="highs"):
    """
    Solve the zero-sum matrix game with payoff matrix A for the row player:
        val(A) = min_y max_x x^T A y

    Parameters
    ----------
    A : ndarray, shape (m, n)
        Payoff matrix for player 1 (row player).
    return_strategies : bool
        If True, return (value, x_opt, y_opt).
        If False, return value only.
    method : str
        Method for scipy.optimize.linprog.

    Returns
    -------
    value : float
        Minimax value of the matrix game.
    x_opt : ndarray, shape (m,), optional
        Optimal mixed strategy for the row player.
    y_opt : ndarray, shape (n,), optional
        Optimal mixed strategy for the column player.
    """
    A = np.asarray(A, dtype=float)
    m, n = A.shape

    # Row player LP:
    # maximize v
    # subject to A^T x >= v 1, x >= 0, sum x = 1
    #
    # Convert to linprog minimization:
    # minimize -v
    # subject to -A^T x + v 1 <= 0
    c = np.zeros(m + 1)
    c[-1] = -1.0

    A_ub = np.hstack([-A.T, np.ones((n, 1))])
    b_ub = np.zeros(n)

    A_eq = np.zeros((1, m + 1))
    A_eq[0, :m] = 1.0
    b_eq = np.array([1.0])

    bounds = [(0.0, None)] * m + [(None, None)]

    res_x = linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method=method,
    )
    if not res_x.success:
        raise RuntimeError(f"Row-player LP failed: {res_x.message}")

    x_opt = np.clip(res_x.x[:m], 0.0, None)
    if x_opt.sum() <= 0:
        x_opt = np.ones(m) / m
    else:
        x_opt = x_opt / x_opt.sum()

    value = float(res_x.x[-1])

    if not return_strategies:
        return value

    # Column player LP:
    # minimize w
    # subject to A y <= w 1, y >= 0, sum y = 1
    c2 = np.zeros(n + 1)
    c2[-1] = 1.0

    A_ub2 = np.hstack([A, -np.ones((m, 1))])
    b_ub2 = np.zeros(m)

    A_eq2 = np.zeros((1, n + 1))
    A_eq2[0, :n] = 1.0
    b_eq2 = np.array([1.0])

    bounds2 = [(0.0, None)] * n + [(None, None)]

    res_y = linprog(
        c2,
        A_ub=A_ub2,
        b_ub=b_ub2,
        A_eq=A_eq2,
        b_eq=b_eq2,
        bounds=bounds2,
        method=method,
    )
    if not res_y.success:
        raise RuntimeError(f"Column-player LP failed: {res_y.message}")

    y_opt = np.clip(res_y.x[:n], 0.0, None)
    if y_opt.sum() <= 0:
        y_opt = np.ones(n) / n
    else:
        y_opt = y_opt / y_opt.sum()

    return value, x_opt, y_opt


def minmax_value(A, solver_cfg=None):
    if solver_cfg is None:
        solver_cfg = make_minimax_solver_config()

    if solver_cfg["mode"] == "linprog":
        return solve_zero_sum_game(A, return_strategies=False)

    iters = solver_cfg["mw_iters"]
    eta = solver_cfg["mw_eta"]
    A = np.asarray(A, dtype=float)

    if solver_cfg["engine"] == "numpy":
        values, _, _ = _batched_mw_minimax_numpy(A[None, :, :], iters, eta)
        return float(values[0])

    A_t = torch.as_tensor(A, dtype=torch.float32, device=solver_cfg["device"]).unsqueeze(0)
    values_t, _, _ = _batched_mw_minimax_torch(A_t, iters, eta)
    return float(values_t.item())

def generate_random_zero_sum_game(
    states=50,
    actions=5,
    reward_low=0.0,
    reward_high=1.0,
    self_loop_bonus=None,
    seed=100,
):
    """
    Generate a random finite two-player zero-sum stochastic game.

    Shapes:
        P[a1, a2, s, s_next]
        R[a1, a2, s]

    Returns
    -------
    P : ndarray, shape (A, A, S, S)
    R : ndarray, shape (A, A, S)
    """
    rng = np.random.default_rng(seed)

    if self_loop_bonus is None:
        self_loop_bonus = states

    P = rng.random((actions, actions, states, states))
    R = rng.uniform(reward_low, reward_high, size=(actions, actions, states))

    diag = np.arange(states)
    P[:, :, diag, diag] += self_loop_bonus
    P /= P.sum(axis=-1, keepdims=True)

    return P, R

def extract_values_from_Q(Q, solver_cfg=None):
    """
    Q shape: (S, A1, A2)
    Returns V[s] = val(Q[s]).
    """
    if solver_cfg is None:
        solver_cfg = make_minimax_solver_config()

    Q = np.asarray(Q, dtype=float)

    if solver_cfg["mode"] == "linprog":
        S = Q.shape[0]
        V = np.zeros(S)
        for s in range(S):
            V[s] = minmax_value(Q[s], solver_cfg=solver_cfg)
        return V

    iters = solver_cfg["mw_iters"]
    eta = solver_cfg["mw_eta"]

    if solver_cfg["engine"] == "numpy":
        values, _, _ = _batched_mw_minimax_numpy(Q, iters, eta)
        return values

    Q_t = torch.as_tensor(Q, dtype=torch.float32, device=solver_cfg["device"])
    values_t, _, _ = _batched_mw_minimax_torch(Q_t, iters, eta)
    return values_t.detach().cpu().numpy()


def extract_policies_from_Q(Q, solver_cfg=None):
    """
    Extract saddle-point mixed strategies statewise from Q.

    Returns
    -------
    x_policy : ndarray, shape (S, A1)
    y_policy : ndarray, shape (S, A2)
    values   : ndarray, shape (S,)
    """
    if solver_cfg is None:
        solver_cfg = make_minimax_solver_config()

    Q = np.asarray(Q, dtype=float)
    S, A1, A2 = Q.shape

    if solver_cfg["mode"] == "linprog":
        x_policy = np.zeros((S, A1))
        y_policy = np.zeros((S, A2))
        values = np.zeros(S)
        for s in range(S):
            values[s], x_policy[s], y_policy[s] = solve_zero_sum_game(
                Q[s], return_strategies=True
            )
        return x_policy, y_policy, values

    iters = solver_cfg["mw_iters"]
    eta = solver_cfg["mw_eta"]

    if solver_cfg["engine"] == "numpy":
        values, x_policy, y_policy = _batched_mw_minimax_numpy(Q, iters, eta)
        return x_policy, y_policy, values

    Q_t = torch.as_tensor(Q, dtype=torch.float32, device=solver_cfg["device"])
    values_t, x_t, y_t = _batched_mw_minimax_torch(Q_t, iters, eta)
    return (
        x_t.detach().cpu().numpy(),
        y_t.detach().cpu().numpy(),
        values_t.detach().cpu().numpy(),
    )

def discounted_reference_value_iteration(
    P,
    R,
    gamma,
    tol=1e-10,
    max_iter=10000,
    show_progress=True,
    solver_cfg=None,
):
    """
    Exact discounted minimax reference using value iteration.

    Returns
    -------
    V_ref : ndarray, shape (S,)
    Q_ref : ndarray, shape (S, A1, A2)
    err_hist : ndarray
    """
    if solver_cfg is None:
        solver_cfg = make_minimax_solver_config()

    A1, A2, S, _ = P.shape
    V = np.zeros(S)
    err_hist = []

    for _ in tqdm(
        range(max_iter),
        desc="Value Iteration",
        disable=not show_progress,
    ):
        continuation = np.einsum("absk,k->abs", P, V)
        Q_ref = (R + gamma * continuation).transpose(2, 0, 1)
        V_new = extract_values_from_Q(Q_ref, solver_cfg=solver_cfg)

        err = np.max(np.abs(V_new - V))
        err_hist.append(err)
        V = V_new

        if err < tol:
            break

    return V, Q_ref, np.array(err_hist)

def compute_w_star(P, gamma):
    """
    Optimal relaxation parameter:
        w* = min_{a1,a2,s} 1 / (1 - gamma * P[a1,a2,s,s])
    """
    p_self = np.diagonal(P, axis1=2, axis2=3)
    return float(np.min(1.0 / (1.0 - gamma * p_self)))


def empirical_w_from_counts(counts, gamma):
    """
    Model-free estimator of w* from visit counts.
    counts[a1, a2, s, s_next]
    """
    totals = counts.sum(axis=-1)
    diag_counts = np.diagonal(counts, axis1=2, axis2=3)

    w_est = 1.0 / (1.0 - gamma)
    mask = totals > 0
    if np.any(mask):
        p_self_hat = np.zeros_like(totals, dtype=float)
        p_self_hat[mask] = diag_counts[mask] / totals[mask]
        w_est = min(w_est, float(np.min(1.0 / (1.0 - gamma * p_self_hat[mask]))))
    return float(w_est)


def discounted_generalized_minimax_q_learning(
    P,
    R,
    gamma,
    V_ref=None,
    w_mode="standard",       # "standard", "optimal", "adaptive"
    max_iterations=1000,
    total_runs=50,
    step_exp=0.5,            # 0.5 reproduces your code; 0.6 is more SA-friendly
    reset_every=100,
    seed=123,
    eval_every=None,
    return_final_Qs=False,
    show_progress=True,
    solver_cfg=None,
):
    """
    Asynchronous one-sample generalized minimax Q-learning.

    Returns a dictionary with final errors and optional learning curves.
    """
    if solver_cfg is None:
        solver_cfg = make_minimax_solver_config()

    rng = np.random.default_rng(seed)
    A1, A2, S, _ = P.shape

    w_star = compute_w_star(P, gamma)

    final_errors = np.zeros(total_runs)
    learning_curves = [] if (eval_every is not None and V_ref is not None) else None
    w_histories = np.zeros((max_iterations, total_runs))
    final_Qs = [] if return_final_Qs else None

    run_bar = tqdm(
        range(total_runs),
        desc=f"Runs ({w_mode})",
        disable=not show_progress,
        position=0,
        leave=True,
    )

    for run in run_bar:
        Q = rng.random((S, A1, A2))
        counts = np.zeros((A1, A2, S, S), dtype=np.int64)
        value_cache = extract_values_from_Q(Q, solver_cfg=solver_cfg)
        cache_dirty = np.zeros(S, dtype=bool)

        state = rng.integers(S)
        w = 1.0 if w_mode != "optimal" else w_star

        curve = []

        for n in tqdm(
            range(max_iterations),
            desc=f"Iter run {run + 1}/{total_runs}",
            disable=not show_progress,
            position=1,
            leave=False,
        ):
            if (reset_every is not None) and (n % reset_every == 0):
                state = rng.integers(S)

            a1 = rng.integers(A1)
            a2 = rng.integers(A2)

            s_new = rng.choice(S, p=P[a1, a2, state])
            r = R[a1, a2, state]
            counts[a1, a2, state, s_new] += 1

            if cache_dirty[state]:
                value_cache[state] = minmax_value(Q[state], solver_cfg=solver_cfg)
                cache_dirty[state] = False

            if cache_dirty[s_new]:
                value_cache[s_new] = minmax_value(Q[s_new], solver_cfg=solver_cfg)
                cache_dirty[s_new] = False

            if w_mode == "standard":
                w = 1.0
            elif w_mode == "optimal":
                w = w_star
            elif w_mode == "adaptive":
                w_new = empirical_w_from_counts(counts, gamma)
                alpha_w = (n + 1) ** (-step_exp)
                w = (1.0 - alpha_w) * w + alpha_w * w_new
            else:
                raise ValueError("w_mode must be one of: standard, optimal, adaptive")

            w_histories[n, run] = w

            current_value = value_cache[state]
            next_value = value_cache[s_new]

            target = w * (r + gamma * next_value) + (1.0 - w) * current_value

            visits = counts[a1, a2, state].sum()
            alpha = visits ** (-step_exp)

            Q[state, a1, a2] += alpha * (target - Q[state, a1, a2])
            cache_dirty[state] = True

            state = s_new

            if (eval_every is not None) and (V_ref is not None) and ((n + 1) % eval_every == 0):
                V_est = extract_values_from_Q(Q, solver_cfg=solver_cfg)
                curve.append(np.linalg.norm(V_ref - V_est))
                value_cache = V_est.copy()
                cache_dirty[:] = False

        V_est = extract_values_from_Q(Q, solver_cfg=solver_cfg)
        if V_ref is not None:
            final_errors[run] = np.linalg.norm(V_ref - V_est)
            run_bar.set_postfix(mean_err=f"{final_errors[: run + 1].mean():.3e}")

        if learning_curves is not None:
            learning_curves.append(np.array(curve))

        if return_final_Qs:
            final_Qs.append(Q.copy())

    out = {
        "final_errors": final_errors,
        "mean_error": float(final_errors.mean()) if V_ref is not None else None,
        "std_error": float(final_errors.std()) if V_ref is not None else None,
        "learning_curves": learning_curves,
        "w_histories": w_histories,
        "w_star": w_star,
    }

    if return_final_Qs:
        out["final_Qs"] = np.array(final_Qs)

    return out

def risk_sensitive_reference_value_iteration(
    P,
    R,
    theta,
    q_ref_triplet=(0, 0, 0),  # (state_ref, a1_ref, a2_ref)
    tol=1e-10,
    max_iter=10000,
    show_progress=True,
    solver_cfg=None,
):
    """
    Reference solver for the risk-sensitive minimax eigenproblem.

    We first iterate on the relative value h with state normalization
    h(s_ref) = 1, then build Q and rescale it so that
        Q(s_ref, a1_ref, a2_ref) = lambda.

    Returns
    -------
    dict with keys:
        lambda
        rho
        h_rel
        Q_ref
        lambda_history
    """
    if solver_cfg is None:
        solver_cfg = make_minimax_solver_config()

    A1, A2, S, _ = P.shape
    s_ref, a1_ref, a2_ref = q_ref_triplet

    # Relative value iteration on h
    h = np.ones(S)
    lambda_hist = []

    for _ in tqdm(
        range(max_iter),
        desc="Risk-sensitive reference VI",
        disable=not show_progress,
    ):
        continuation = np.einsum("absk,k->abs", P, h)
        A_all = (np.exp(theta * R) * continuation).transpose(2, 0, 1)
        g = extract_values_from_Q(A_all, solver_cfg=solver_cfg)

        lam = g[s_ref]
        h_new = g / lam

        err = np.max(np.abs(h_new - h))
        lambda_hist.append(lam)
        h = h_new

        if err < tol:
            break

    # Recompute once more using converged h
    continuation = np.einsum("absk,k->abs", P, h)
    A_all = (np.exp(theta * R) * continuation).transpose(2, 0, 1)
    g = extract_values_from_Q(A_all, solver_cfg=solver_cfg)

    lam = g[s_ref]
    h = g / lam

    # Build raw Q from h
    continuation = np.einsum("absk,k->abs", P, h)
    Q_raw = (np.exp(theta * R) * continuation / lam).transpose(2, 0, 1)

    # Rescale so that Q_ref[s_ref, a1_ref, a2_ref] = lam
    scale = lam / Q_raw[s_ref, a1_ref, a2_ref]
    Q_ref = scale * Q_raw

    # Extract statewise values from Q_ref and normalize at s_ref
    h_from_Q = extract_values_from_Q(Q_ref, solver_cfg=solver_cfg)
    h_rel = h_from_Q / h_from_Q[s_ref]

    return {
        "lambda": float(lam),
        "rho": float(np.log(lam)),
        "h_rel": h_rel,
        "Q_ref": Q_ref,
        "lambda_history": np.array(lambda_hist),
    }

def risk_sensitive_minimax_q_learning(
    P,
    R,
    theta,
    ref=None,
    q_ref_triplet=(0, 0, 0),   # reference triplet used in denominator
    max_iterations=1000,
    total_runs=50,
    step_exp=0.5,
    reset_every=100,
    seed=456,
    eval_every=None,
    positivity_floor=1e-12,
    return_final_Qs=False,
    show_progress=True,
    solver_cfg=None,
):
    """
    Normalized risk-sensitive minimax Q-learning.

    Update:
        Q_{n+1}(s,a,b) = Q_n(s,a,b) + alpha_n [ exp(theta r) val(Q_n(s')) / Q_n(ref) - Q_n(s,a,b) ]
    """
    if solver_cfg is None:
        solver_cfg = make_minimax_solver_config()

    rng = np.random.default_rng(seed)
    A1, A2, S, _ = P.shape
    s_ref, a1_ref, a2_ref = q_ref_triplet

    if ref is None:
        ref = risk_sensitive_reference_value_iteration(
            P, R, theta, q_ref_triplet=q_ref_triplet, solver_cfg=solver_cfg
        )

    lam_ref = ref["lambda"]
    rho_ref = ref["rho"]
    h_ref = ref["h_rel"]
    Q_ref = ref["Q_ref"]

    rho_errors = np.zeros(total_runs)
    h_errors = np.zeros(total_runs)
    q_errors = np.zeros(total_runs)

    learning_curves = [] if eval_every is not None else None
    final_Qs = [] if return_final_Qs else None

    run_bar = tqdm(
        range(total_runs),
        desc="Runs (risk-sensitive)",
        disable=not show_progress,
        position=0,
        leave=True,
    )

    for run in run_bar:
        Q = rng.random((S, A1, A2)) + 0.5   # strictly positive initialization
        counts = np.zeros((A1, A2, S, S), dtype=np.int64)
        value_cache = extract_values_from_Q(Q, solver_cfg=solver_cfg)
        cache_dirty = np.zeros(S, dtype=bool)

        state = rng.integers(S)
        curve = []

        for n in tqdm(
            range(max_iterations),
            desc=f"Iter run {run + 1}/{total_runs}",
            disable=not show_progress,
            position=1,
            leave=False,
        ):
            if (reset_every is not None) and (n % reset_every == 0):
                state = rng.integers(S)

            a1 = rng.integers(A1)
            a2 = rng.integers(A2)

            s_new = rng.choice(S, p=P[a1, a2, state])
            r = R[a1, a2, state]

            counts[a1, a2, state, s_new] += 1

            if cache_dirty[s_new]:
                value_cache[s_new] = minmax_value(Q[s_new], solver_cfg=solver_cfg)
                cache_dirty[s_new] = False

            next_value = value_cache[s_new]

            denom = max(Q[s_ref, a1_ref, a2_ref], positivity_floor)
            target = np.exp(theta * r) * next_value / denom


            visits = counts[a1, a2, state].sum()
            alpha = visits ** (-step_exp)

            Q[state, a1, a2] += alpha * (target - Q[state, a1, a2])
            Q[state, a1, a2] = max(Q[state, a1, a2], positivity_floor)
            cache_dirty[state] = True

            state = s_new

            if (eval_every is not None) and ((n + 1) % eval_every == 0):
                h_est = extract_values_from_Q(Q, solver_cfg=solver_cfg)
                h_est_rel = h_est / h_est[s_ref]
                lam_est = max(Q[s_ref, a1_ref, a2_ref], positivity_floor)
                rho_est = np.log(lam_est)

                curve.append([
                    abs(rho_est - rho_ref),
                    np.linalg.norm(h_est_rel - h_ref),
                ])
                value_cache = h_est.copy()
                cache_dirty[:] = False

        h_est = extract_values_from_Q(Q, solver_cfg=solver_cfg)
        h_est_rel = h_est / h_est[s_ref]
        lam_est = max(Q[s_ref, a1_ref, a2_ref], positivity_floor)
        rho_est = np.log(lam_est)

        # Since Q is scale-sensitive, compare after rescaling to the same reference lambda
        scale = lam_ref / lam_est
        Q_scaled = scale * Q

        rho_errors[run] = abs(rho_est - rho_ref)
        h_errors[run] = np.linalg.norm(h_est_rel - h_ref)
        q_errors[run] = np.linalg.norm(Q_scaled - Q_ref)
        run_bar.set_postfix(mean_rho=f"{rho_errors[: run + 1].mean():.3e}")

        if learning_curves is not None:
            learning_curves.append(np.array(curve))

        if return_final_Qs:
            final_Qs.append(Q.copy())

    out = {
        "rho_errors": rho_errors,
        "h_errors": h_errors,
        "q_errors": q_errors,
        "mean_rho_error": float(rho_errors.mean()),
        "std_rho_error": float(rho_errors.std()),
        "mean_h_error": float(h_errors.mean()),
        "std_h_error": float(h_errors.std()),
        "mean_q_error": float(q_errors.mean()),
        "std_q_error": float(q_errors.std()),
        "learning_curves": learning_curves,
        "reference": ref,
    }

    if return_final_Qs:
        out["final_Qs"] = np.array(final_Qs)

    return out

def empirical_risk_sensitive_score(cumulative_returns, theta, horizon):
    """
    Estimate:
        (1/T) log E[exp(theta * R_T)]
    from Monte Carlo samples of R_T.
    """
    cumulative_returns = np.asarray(cumulative_returns, dtype=float)
    if abs(theta) < 1e-12:
        return float(cumulative_returns.mean() / horizon)

    return float(
        (logsumexp(theta * cumulative_returns) - np.log(len(cumulative_returns))) / horizon
    )


def _sample_categorical_numpy(rng, probs):
    """Sample one categorical action per row in probs (numpy)."""
    cdf = np.cumsum(probs, axis=1)
    u = rng.random((probs.shape[0], 1))
    idx = (u > cdf).sum(axis=1)
    return np.minimum(idx, probs.shape[1] - 1)


def simulate_stationary_policy_pair(
    P,
    R,
    x_policy,
    y_policy,
    horizon=200,
    n_episodes=5000,
    gamma=None,
    theta=None,
    seed=999,
    show_progress=False,
    compute_backend="auto",
):
    """
    Simulate a stationary mixed policy pair.

    Parameters
    ----------
    x_policy : ndarray, shape (S, A1)
    y_policy : ndarray, shape (S, A2)

    Returns
    -------
    dict of empirical performance statistics.
    """
    compute_backend = compute_backend.lower()

    if compute_backend == "auto":
        compute_backend = (
            "torch-cuda" if (_TORCH_AVAILABLE and torch.cuda.is_available()) else "numpy"
        )

    if compute_backend not in {"numpy", "torch-cpu", "torch-cuda"}:
        raise ValueError(
            "compute_backend must be one of: auto, numpy, torch-cpu, torch-cuda"
        )

    if compute_backend in {"torch-cpu", "torch-cuda"} and not _TORCH_AVAILABLE:
        warnings.warn(
            f"PyTorch is unavailable ({_TORCH_IMPORT_ERROR}); falling back to numpy simulation."
        )
        compute_backend = "numpy"

    if compute_backend == "torch-cuda" and not torch.cuda.is_available():
        warnings.warn("CUDA is unavailable; falling back to torch-cpu simulation.")
        compute_backend = "torch-cpu"

    rng = np.random.default_rng(seed)
    A1, A2, S, _ = P.shape

    if compute_backend == "numpy":
        states = rng.integers(S, size=n_episodes)
        cumulative_returns = np.zeros(n_episodes)
        discounted_returns = np.zeros(n_episodes) if gamma is not None else None
        gpow = 1.0

        for _ in tqdm(
            range(horizon),
            desc="Policy simulation horizon",
            disable=not show_progress,
            leave=False,
        ):
            probs_a1 = x_policy[states]
            probs_a2 = y_policy[states]

            a1 = _sample_categorical_numpy(rng, probs_a1)
            a2 = _sample_categorical_numpy(rng, probs_a2)

            rewards = R[a1, a2, states]
            cumulative_returns += rewards

            if gamma is not None:
                discounted_returns += gpow * rewards
                gpow *= gamma

            transition_probs = P[a1, a2, states]
            states = _sample_categorical_numpy(rng, transition_probs)
    else:
        device = "cuda" if compute_backend == "torch-cuda" else "cpu"
        if device == "cuda":
            torch.cuda.manual_seed_all(seed)
        torch.manual_seed(seed)

        P_t = torch.as_tensor(P, dtype=torch.float32, device=device)
        R_t = torch.as_tensor(R, dtype=torch.float32, device=device)
        x_t = torch.as_tensor(x_policy, dtype=torch.float32, device=device)
        y_t = torch.as_tensor(y_policy, dtype=torch.float32, device=device)

        states_t = torch.randint(low=0, high=S, size=(n_episodes,), device=device)
        cumulative_t = torch.zeros(n_episodes, dtype=torch.float32, device=device)
        discounted_t = (
            torch.zeros(n_episodes, dtype=torch.float32, device=device)
            if gamma is not None
            else None
        )
        gpow = 1.0

        for _ in tqdm(
            range(horizon),
            desc=f"Policy simulation horizon ({device})",
            disable=not show_progress,
            leave=False,
        ):
            probs_a1 = x_t.index_select(0, states_t)
            probs_a2 = y_t.index_select(0, states_t)
            a1 = torch.multinomial(probs_a1, num_samples=1, replacement=True).squeeze(1)
            a2 = torch.multinomial(probs_a2, num_samples=1, replacement=True).squeeze(1)

            rewards_t = R_t[a1, a2, states_t]
            cumulative_t += rewards_t

            if gamma is not None:
                discounted_t += gpow * rewards_t
                gpow *= gamma

            transition_probs_t = P_t[a1, a2, states_t]
            states_t = torch.multinomial(
                transition_probs_t, num_samples=1, replacement=True
            ).squeeze(1)

        cumulative_returns = cumulative_t.detach().cpu().numpy()
        discounted_returns = (
            discounted_t.detach().cpu().numpy() if gamma is not None else None
        )

    out = {
        "cumulative_returns": cumulative_returns,
        "mean_cumulative": float(cumulative_returns.mean()),
        "std_cumulative": float(cumulative_returns.std()),
        "q05_cumulative": float(np.quantile(cumulative_returns, 0.05)),
        "q50_cumulative": float(np.quantile(cumulative_returns, 0.50)),
        "q95_cumulative": float(np.quantile(cumulative_returns, 0.95)),
    }

    if gamma is not None:
        out["discounted_returns"] = discounted_returns
        out["mean_discounted"] = float(discounted_returns.mean())
        out["std_discounted"] = float(discounted_returns.std())

    if theta is not None:
        out["risk_sensitive_estimate"] = empirical_risk_sensitive_score(
            cumulative_returns, theta, horizon
        )

    return out

def plot_scalar_learning_curves(curves, eval_every, label):
    if curves is None or len(curves) == 0:
        return

    min_len = min(len(c) for c in curves)
    arr = np.stack([c[:min_len] for c in curves], axis=0)

    x = np.arange(1, min_len + 1) * eval_every
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)

    plt.plot(x, mean, label=label)
    plt.fill_between(x, mean - std, mean + std, alpha=0.2)


def plot_risk_sensitive_curves(curves, eval_every, metric_index=0, label=None):
    """
    metric_index = 0 for rho error
    metric_index = 1 for h error
    """
    if curves is None or len(curves) == 0:
        return

    min_len = min(len(c) for c in curves)
    arr = np.stack([c[:min_len, metric_index] for c in curves], axis=0)

    x = np.arange(1, min_len + 1) * eval_every
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)

    plt.plot(x, mean, label=label)
    plt.fill_between(x, mean - std, mean + std, alpha=0.2)

if __name__ == "__main__":
    # -------------------------
    # Common problem parameters
    # -------------------------
    states = 50
    actions = 5
    gamma = 0.6
    theta = 0.1          # try also -0.3, 0.1, 0.5
    max_iterations = 100000
    total_runs = 25
    eval_every = 20
    minimax_mode = "linprog"       # "linprog" (exact, slower) or "mw" (faster, approximate)
    compute_backend = "numpy"  # "auto", "numpy", "torch-cpu", "torch-cuda"
    mw_iters = 60
    mw_eta = 0.7

    solver_cfg = make_minimax_solver_config(
        minimax_mode=minimax_mode,
        compute_backend=compute_backend,
        mw_iters=mw_iters,
        mw_eta=mw_eta,
    )
    plots_dir = Path("plots")
    print(f"\nUsing minimax backend: {solver_cfg['description']}")

    # -------------------------
    # Generate one common game
    # -------------------------
    P, R = generate_random_zero_sum_game(
        states=states,
        actions=actions,
        reward_low=0.0,
        reward_high=1.0,
        self_loop_bonus=states,
        seed=100,
    )

    # ======================================================
    # Part A: Discounted minimax experiments (paper-style)
    # ======================================================
    print("\n=== Discounted minimax reference ===")
    t0 = time.time()
    V_ref, Q_ref_disc, vi_hist = discounted_reference_value_iteration(
        P, R, gamma, solver_cfg=solver_cfg
    )
    print(f"Reference VI finished in {time.time() - t0:.2f} seconds")
    print(f"Final VI residual = {vi_hist[-1]:.4e}")

    print("\n=== Standard minimax Q-learning ===")
    t0 = time.time()
    std_res = discounted_generalized_minimax_q_learning(
        P, R, gamma,
        V_ref=V_ref,
        w_mode="standard",
        max_iterations=max_iterations,
        total_runs=total_runs,
        step_exp=0.5,       # reproduces your code
        reset_every=100,
        seed=101,
        eval_every=eval_every,
        return_final_Qs=True,
        solver_cfg=solver_cfg,
    )
    print(f"Mean error = {std_res['mean_error']:.6f}, Std = {std_res['std_error']:.6f}")
    print(f"Time = {time.time() - t0:.2f} seconds")

    print("\n=== Generalized optimal minimax Q-learning ===")
    t0 = time.time()
    opt_res = discounted_generalized_minimax_q_learning(
        P, R, gamma,
        V_ref=V_ref,
        w_mode="optimal",
        max_iterations=max_iterations,
        total_runs=total_runs,
        step_exp=0.5,
        reset_every=100,
        seed=102,
        eval_every=eval_every,
        return_final_Qs=True,
        solver_cfg=solver_cfg,
    )
    print(f"w* = {opt_res['w_star']:.6f}")
    print(f"Mean error = {opt_res['mean_error']:.6f}, Std = {opt_res['std_error']:.6f}")
    print(f"Time = {time.time() - t0:.2f} seconds")

    print("\n=== Generalized model-free minimax Q-learning ===")
    t0 = time.time()
    adapt_res = discounted_generalized_minimax_q_learning(
        P, R, gamma,
        V_ref=V_ref,
        w_mode="adaptive",
        max_iterations=max_iterations,
        total_runs=total_runs,
        step_exp=0.5,
        reset_every=100,
        seed=103,
        eval_every=eval_every,
        return_final_Qs=True,
        solver_cfg=solver_cfg,
    )
    print(f"Mean error = {adapt_res['mean_error']:.6f}, Std = {adapt_res['std_error']:.6f}")
    print(f"Time = {time.time() - t0:.2f} seconds")

    # Learning curve plot for discounted algorithms
    plt.figure(figsize=(8, 5))
    plot_scalar_learning_curves(std_res["learning_curves"], eval_every, "Standard minimax")
    plot_scalar_learning_curves(opt_res["learning_curves"], eval_every, "Generalized optimal")
    plot_scalar_learning_curves(adapt_res["learning_curves"], eval_every, "Generalized adaptive")
    plt.xlabel("Iterations")
    plt.ylabel(r"$\|V^* - \hat V_n\|_2$")
    plt.title("Discounted minimax learning curves")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    save_current_figure(plots_dir, "discounted_minimax_learning_curves.png")

    # Average adaptive-w plot
    plt.figure(figsize=(8, 4))
    plt.plot(adapt_res["w_histories"].mean(axis=1))
    plt.axhline(opt_res["w_star"], color="red", linestyle="--", label=r"$w^*$")
    plt.xlabel("Iterations")
    plt.ylabel("Average adaptive w")
    plt.title("Adaptive relaxation parameter")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    save_current_figure(plots_dir, "adaptive_relaxation_parameter.png")

    # ======================================================
    # Part B: Risk-sensitive minimax experiments
    # ======================================================
    print("\n=== Risk-sensitive reference ===")
    t0 = time.time()
    rs_ref = risk_sensitive_reference_value_iteration(
        P, R, theta=theta, q_ref_triplet=(0, 0, 0), solver_cfg=solver_cfg
    )
    print(f"lambda* = {rs_ref['lambda']:.6f}")
    print(f"rho*    = {rs_ref['rho']:.6f}")
    print(f"Time = {time.time() - t0:.2f} seconds")

    print("\n=== Risk-sensitive minimax Q-learning ===")
    t0 = time.time()
    rs_res = risk_sensitive_minimax_q_learning(
        P, R,
        theta=theta,
        ref=rs_ref,
        q_ref_triplet=(0, 0, 0),
        max_iterations=max_iterations,
        total_runs=total_runs,
        step_exp=0.7,
        reset_every=100,
        seed=104,
        eval_every=eval_every,
        return_final_Qs=True,
        solver_cfg=solver_cfg,
    )
    print(f"Mean rho error = {rs_res['mean_rho_error']:.6f}, Std = {rs_res['std_rho_error']:.6f}")
    print(f"Mean h error   = {rs_res['mean_h_error']:.6f}, Std = {rs_res['std_h_error']:.6f}")
    print(f"Mean Q error   = {rs_res['mean_q_error']:.6f}, Std = {rs_res['std_q_error']:.6f}")
    print(f"Time = {time.time() - t0:.2f} seconds")

    # Risk-sensitive learning curves
    plt.figure(figsize=(8, 5))
    plot_risk_sensitive_curves(rs_res["learning_curves"], eval_every, metric_index=0, label=r"$|\hat\rho_n-\rho^*|$")
    plt.xlabel("Iterations")
    plt.ylabel("Absolute rho error")
    plt.title(f"Risk-sensitive learning curve (theta={theta})")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    save_current_figure(plots_dir, "risk_sensitive_rho_error_curve.png")

    plt.figure(figsize=(8, 5))
    plot_risk_sensitive_curves(rs_res["learning_curves"], eval_every, metric_index=1, label=r"$\|\hat h_n-h^*\|_2$")
    plt.xlabel("Iterations")
    plt.ylabel("Relative value error")
    plt.title(f"Risk-sensitive relative-value learning curve (theta={theta})")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    save_current_figure(plots_dir, "risk_sensitive_h_error_curve.png")

    # ======================================================
    # Part C: Cross-objective policy comparison
    # ======================================================
    # Use the first run from each algorithm as an illustration
    Q_std = std_res["final_Qs"][0]
    Q_rs  = rs_res["final_Qs"][0]

    x_std, y_std, _ = extract_policies_from_Q(Q_std, solver_cfg=solver_cfg)
    x_rs, y_rs, _   = extract_policies_from_Q(Q_rs, solver_cfg=solver_cfg)

    eval_std = simulate_stationary_policy_pair(
        P, R, x_std, y_std,
        horizon=200,
        n_episodes=5000,
        gamma=gamma,
        theta=theta,
        seed=200,
        show_progress=True,
        compute_backend=compute_backend,
    )

    eval_rs = simulate_stationary_policy_pair(
        P, R, x_rs, y_rs,
        horizon=200,
        n_episodes=5000,
        gamma=gamma,
        theta=theta,
        seed=201,
        show_progress=True,
        compute_backend=compute_backend,
    )

    print("\n=== Cross-objective policy evaluation ===")
    print("Discounted-trained policy:")
    print(f"  mean discounted return     = {eval_std['mean_discounted']:.6f}")
    print(f"  risk-sensitive estimate    = {eval_std['risk_sensitive_estimate']:.6f}")
    print(f"  mean cumulative return     = {eval_std['mean_cumulative']:.6f}")
    print(f"  std cumulative return      = {eval_std['std_cumulative']:.6f}")
    print(f"  5%-quantile cumulative     = {eval_std['q05_cumulative']:.6f}")

    print("Risk-sensitive-trained policy:")
    print(f"  mean discounted return     = {eval_rs['mean_discounted']:.6f}")
    print(f"  risk-sensitive estimate    = {eval_rs['risk_sensitive_estimate']:.6f}")
    print(f"  mean cumulative return     = {eval_rs['mean_cumulative']:.6f}")
    print(f"  std cumulative return      = {eval_rs['std_cumulative']:.6f}")
    print(f"  5%-quantile cumulative     = {eval_rs['q05_cumulative']:.6f}")
