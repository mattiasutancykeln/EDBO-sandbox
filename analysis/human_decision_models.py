"""
Human decision model for the EDBO arylation game.

Per-dimension decision tree trained on human game data (first 20 steps).
Exports `train_trees` and `score_trajectory` for computing human-likeness
of LLM campaign trajectories.
"""

import os
import numpy as np
import pandas as pd
from collections import defaultdict
from typing import List, Optional, Union
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.preprocessing import LabelEncoder
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

MAX_STEP = 20
DIMS = ["temp", "conc", "solvent", "ligand", "base"]
CAT_DIMS = ["solvent", "ligand", "base"]
FEAT_NAMES = [f"n_{d}" for d in DIMS] + ["best_yield"] + [f"best_{d}" for d in DIMS]

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")


# ═══════════════════════════════════════════════════════════════
#  Data helpers
# ═══════════════════════════════════════════════════════════════

def load_game_data(path):
    """Parse arylation_game_summary.csv into participant trajectories."""
    df = pd.read_csv(path)
    participants = []
    for i, row in df.iterrows():
        meta = dict(
            id=i, area=row["area"],
            expertise=row["expertise"], experience=row["experience"],
        )
        traj = []
        for s in range(1, 101):
            y = row.get(f"yield_{s}")
            if pd.isna(y):
                break
            vals = [row.get(f"{c}_{s}") for c in ["temp", "conc", "solvent", "ligand", "base"]]
            if any(pd.isna(v) for v in vals):
                break
            traj.append(dict(
                y=float(y),
                temp=int(float(vals[0])),
                conc=round(float(vals[1]), 3),
                solvent=str(vals[2]),
                ligand=str(vals[3]),
                base=str(vals[4]),
            ))
        participants.append(dict(meta=meta, traj=traj))
    return participants


def gather_levels(participants):
    """All unique levels per dimension across the full dataset."""
    lvl = defaultdict(set)
    for p in participants:
        for e in p["traj"]:
            for d in DIMS:
                lvl[d].add(e[d])
    return {d: sorted(v, key=str) for d, v in lvl.items()}


def history_features(traj, t):
    """Summarise steps 0..t-1 into a flat feature dict."""
    h = traj[:t]
    if not h:
        return None
    f = {}
    for d in DIMS:
        f[f"n_{d}"] = len(set(e[d] for e in h))
    f["best_yield"] = max(e["y"] for e in h)
    best = max(h, key=lambda e: e["y"])
    for d in DIMS:
        f[f"best_{d}"] = best[d]
    return f


def _feature_vec(feat_dict, le):
    """Convert feature dict to numeric array for the tree."""
    x = [feat_dict[f"n_{d}"] for d in DIMS] + [feat_dict["best_yield"]]
    for d in DIMS:
        v = feat_dict[f"best_{d}"]
        x.append(le[d].transform([v])[0] if d in CAT_DIMS else v)
    return np.array(x)


def _extract_dataset(participants, le, max_step=MAX_STEP):
    """Build (X, y_per_dim) arrays from participant trajectories."""
    rows, tgts = [], {d: [] for d in DIMS}
    for p in participants:
        tr = p["traj"]
        for t in range(1, min(len(tr), max_step)):
            f = history_features(tr, t)
            if f is None:
                continue
            rows.append(_feature_vec(f, le))
            for d in DIMS:
                tgts[d].append(le[d].transform([tr[t][d]])[0])
    return np.array(rows), {d: np.array(v) for d, v in tgts.items()}


# ═══════════════════════════════════════════════════════════════
#  Training & scoring API
# ═══════════════════════════════════════════════════════════════

def train_trees(participants, verbose=True):
    """
    Train per-dimension decision trees on human game data.

    - 80/20 participant-level split for evaluation reporting
    - Final returned trees are retrained on ALL participants

    Returns (trees, label_encoders, levels, eval_summary).
    """
    lvl = gather_levels(participants)
    le = {}
    for d in DIMS:
        le[d] = LabelEncoder().fit(sorted(lvl[d], key=str))

    # ── 80/20 split for evaluation ──────────────────────────
    np.random.seed(42)
    n = len(participants)
    perm = np.random.permutation(n)
    k = int(0.8 * n)
    train_p = [participants[i] for i in perm[:k]]
    test_p  = [participants[i] for i in perm[k:]]

    X_tr, y_tr = _extract_dataset(train_p, le)
    X_te, y_te = _extract_dataset(test_p, le)

    split_trees = {}
    summary = {}
    for d in DIMS:
        tree = DecisionTreeClassifier(
            max_depth=4, min_samples_leaf=10,
            class_weight="balanced", random_state=42,
        ).fit(X_tr, y_tr[d])
        split_trees[d] = tree
        summary[d] = dict(
            train_acc=round(tree.score(X_tr, y_tr[d]), 3),
            test_acc=round(tree.score(X_te, y_te[d]), 3),
            random=round(1.0 / len(lvl[d]), 3),
            n_levels=len(lvl[d]),
        )

    if verbose:
        print(f"  Split: {len(train_p)} train / {len(test_p)} test participants")
        print(f"         {len(X_tr)} train / {len(X_te)} test samples\n")
        hdr = f"  {'Dim':<10} {'Lvls':>5} {'Random':>7} {'Train':>7} {'Test':>7}"
        print(hdr)
        print("  " + "─" * (len(hdr.strip()) - 2))
        for d in DIMS:
            s = summary[d]
            print(f"  {d:<10} {s['n_levels']:>5} {s['random']:>7.3f} "
                  f"{s['train_acc']:>7.3f} {s['test_acc']:>7.3f}")
        for d in DIMS:
            cls = [str(c) for c in le[d].classes_]
            txt = export_text(split_trees[d], feature_names=FEAT_NAMES,
                              class_names=cls)
            s = summary[d]
            print(f"\n{'='*60}")
            print(f"TREE: {d.upper()}  (train={s['train_acc']:.3f}  "
                  f"test={s['test_acc']:.3f}  random={s['random']:.3f})")
            print(f"{'='*60}")
            print(txt)

    # ── convergence plot (uses split trees + test set) ──────
    _plot_convergence(test_p, split_trees, le, lvl)

    # ── retrain on ALL data for the production model ────────
    X_all, y_all = _extract_dataset(participants, le)
    trees = {}
    for d in DIMS:
        trees[d] = DecisionTreeClassifier(
            max_depth=4, min_samples_leaf=10,
            class_weight="balanced", random_state=42,
        ).fit(X_all, y_all[d])

    return trees, le, lvl, summary


def fit_production_trees(participants):
    """
    Train per-dimension trees on **all** participants (no hold-out, no plots).
    Use with :func:`score_trajectory` for agent / LLM trajectories.
    """
    lvl = gather_levels(participants)
    le = {}
    for d in DIMS:
        le[d] = LabelEncoder().fit(sorted(lvl[d], key=str))
    X_all, y_all = _extract_dataset(participants, le)
    trees = {}
    for d in DIMS:
        trees[d] = DecisionTreeClassifier(
            max_depth=4,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=42,
        ).fit(X_all, y_all[d])
    return trees, le, lvl


def load_direct_arylation_human_scorer(game_csv_path):
    """``(trees, le, lvl)`` for human-likeness scoring on direct-arylation index trajectories."""
    parts = load_game_data(str(game_csv_path))
    return fit_production_trees(parts)


def pooled_game_human_likeness_curve(
    game_summary_csv: Union[str, os.PathLike],
    *,
    max_timestep: Optional[int] = None,
) -> pd.DataFrame:
    """
    Mean ± SEM of human-likeness scores **across game participants** at each trajectory index.

    Uses the same trees as production scoring: ``fit_production_trees`` on **all** rows in
    ``game_summary_csv`` (same as LLM scoring — participants are in the training set, so this
    is an in-sample reference, not an independent human baseline).

    Returns columns: ``timestep`` (1-based, aligned with tabulated CSV), ``human_likeness_mean``,
    ``human_likeness_sem``, ``n_participants`` (count with finite score at that step).
    """
    path = str(game_summary_csv)
    participants = load_game_data(path)
    if not participants:
        return pd.DataFrame(
            columns=["timestep", "human_likeness_mean", "human_likeness_sem", "n_participants"]
        )
    trees, le, lvl = fit_production_trees(participants)
    per_scores: List[np.ndarray] = []
    for p in participants:
        traj = p["traj"]
        if not traj:
            continue
        per_scores.append(score_trajectory(traj, trees, le, lvl))
    if not per_scores:
        return pd.DataFrame(
            columns=["timestep", "human_likeness_mean", "human_likeness_sem", "n_participants"]
        )
    max_idx = max(len(s) for s in per_scores)
    upper = max_idx if max_timestep is None else min(max_idx, int(max_timestep))
    rows = []
    for t_idx in range(upper):
        vals = [
            float(s[t_idx])
            for s in per_scores
            if t_idx < len(s) and np.isfinite(s[t_idx])
        ]
        arr = np.array(vals, dtype=float)
        if arr.size == 0:
            m, sem, n = float("nan"), float("nan"), 0
        else:
            m = float(np.mean(arr))
            sem = float(np.std(arr, ddof=1) / np.sqrt(arr.size)) if arr.size > 1 else 0.0
            n = int(arr.size)
        rows.append(
            {
                "timestep": t_idx + 1,
                "human_likeness_mean": m,
                "human_likeness_sem": sem,
                "n_participants": n,
            }
        )
    return pd.DataFrame(rows)


def _fitness_for_game_step(step: dict, condition_df: pd.DataFrame, fitness_col: str = "fitness") -> float:
    """Map one game step to grid fitness; fall back to recorded yield if no row matches."""
    conc = float(step["conc"])
    cdf = condition_df
    sel = (
        (cdf["Temp_C"].astype(int) == int(step["temp"]))
        & (np.isclose(cdf["Concentration"].to_numpy(dtype=float), conc, rtol=0.0, atol=1e-5))
        & (cdf["Solvent"].astype(str) == str(step["solvent"]))
        & (cdf["Ligand"].astype(str) == str(step["ligand"]))
        & (cdf["Base"].astype(str) == str(step["base"]))
    )
    hit = cdf.loc[sel]
    if hit.empty:
        return float(step["y"])
    return float(hit.iloc[0][fitness_col])


def pooled_game_best_fitness_curve(
    game_summary_csv: Union[str, os.PathLike],
    condition_df: pd.DataFrame,
    *,
    fitness_col: str = "fitness",
    max_timestep: Optional[int] = None,
) -> pd.DataFrame:
    """
    Pooled **best-so-far fitness** (same units as ``condition_df[fitness_col]``) across game participants.

    For each participant, each trajectory step updates cumulative max fitness using
    :func:`_fitness_for_game_step` (grid match, else game yield). Timesteps are
    1-based to align with tabulated BO CSVs.
    """
    parts = load_game_data(str(game_summary_csv))
    per_best: List[np.ndarray] = []
    for p in parts:
        traj = p["traj"]
        if not traj:
            continue
        running = -np.inf
        out = []
        for step in traj:
            fv = _fitness_for_game_step(step, condition_df, fitness_col)
            running = max(running, fv)
            out.append(running)
        per_best.append(np.array(out, dtype=float))
    if not per_best:
        return pd.DataFrame(
            columns=["timestep", "best_fitness_mean", "best_fitness_sem", "n_participants"]
        )
    max_len = max(len(x) for x in per_best)
    upper = max_len if max_timestep is None else min(max_len, int(max_timestep))
    rows = []
    for t_idx in range(upper):
        vals = [float(x[t_idx]) for x in per_best if t_idx < len(x)]
        arr = np.array(vals, dtype=float)
        if arr.size == 0:
            m, sem, n = float("nan"), float("nan"), 0
        else:
            m = float(np.mean(arr))
            sem = float(np.std(arr, ddof=1) / np.sqrt(arr.size)) if arr.size > 1 else 0.0
            n = int(arr.size)
        rows.append(
            {
                "timestep": t_idx + 1,
                "best_fitness_mean": m,
                "best_fitness_sem": sem,
                "n_participants": n,
            }
        )
    return pd.DataFrame(rows)


def score_trajectory(traj, trees, le, lvl):
    """
    Score a trajectory for human-likeness.

    Args:
        traj: list of dicts with keys {y, temp, conc, solvent, ligand, base}
        trees, le, lvl: from train_trees()

    Returns:
        1-D array, length == len(traj).  scores[0] is NaN (no history).
        Each subsequent value is the mean P(actual_choice | history) across
        the five dimensions.
    """
    scores = np.full(len(traj), np.nan)
    for t in range(1, len(traj)):
        f = history_features(traj, t)
        if f is None:
            continue
        try:
            x = _feature_vec(f, le).reshape(1, -1)
        except (ValueError, KeyError):
            continue

        dim_probs = []
        for d in DIMS:
            try:
                actual_enc = le[d].transform([traj[t][d]])[0]
            except (ValueError, KeyError):
                dim_probs.append(1.0 / len(lvl[d]))
                continue
            proba = trees[d].predict_proba(x)[0]
            classes = list(trees[d].classes_)
            if actual_enc in classes:
                dim_probs.append(proba[classes.index(actual_enc)])
            else:
                dim_probs.append(1.0 / len(lvl[d]))
        scores[t] = float(np.mean(dim_probs))
    return scores


def indices_to_trajectory(indices, condition_df):
    """Map integer dataset indices to a trajectory of condition dicts."""
    traj = []
    for idx in indices:
        if idx < 0 or idx >= len(condition_df):
            continue
        row = condition_df.iloc[idx]
        traj.append(dict(
            y=float(row["fitness"]),
            temp=int(row["Temp_C"]),
            conc=round(float(row["Concentration"]), 3),
            solvent=str(row["Solvent"]),
            ligand=str(row["Ligand"]),
            base=str(row["Base"]),
        ))
    return traj


# ═══════════════════════════════════════════════════════════════
#  Convergence plot
# ═══════════════════════════════════════════════════════════════

def _plot_convergence(test_parts, trees, le, lvl):
    """Per-step accuracy & confidence on held-out participants."""
    os.makedirs(FIG_DIR, exist_ok=True)

    step_data = {d: {} for d in DIMS}
    for d in DIMS:
        for step in range(1, MAX_STEP):
            correct = total = mp = 0
            for p in test_parts:
                tr = p["traj"]
                if step >= min(len(tr), MAX_STEP):
                    continue
                f = history_features(tr, step)
                if f is None:
                    continue
                x = _feature_vec(f, le).reshape(1, -1)
                actual = le[d].transform([tr[step][d]])[0]
                if trees[d].predict(x)[0] == actual:
                    correct += 1
                mp += trees[d].predict_proba(x)[0].max()
                total += 1
            if total:
                step_data[d][step] = dict(
                    acc=correct / total, max_prob=mp / total,
                    random=1.0 / len(lvl[d]))

    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)

    ax = axes[0]
    for d in DIMS:
        steps = sorted(step_data[d])
        ax.plot(steps, [step_data[d][s]["acc"] for s in steps],
                "s-", label=d, alpha=.7, ms=4)
        ax.axhline(1.0 / len(lvl[d]), color="grey", ls=":", alpha=.25)
    ax.set_ylabel("Accuracy (test)")
    ax.set_title("Per-step tree accuracy on held-out participants")
    ax.legend(fontsize=8, ncol=5, loc="upper left")
    ax.set_ylim(0, 1)

    ax = axes[1]
    for d in DIMS:
        steps = sorted(step_data[d])
        ax.plot(steps, [step_data[d][s]["max_prob"] for s in steps],
                "o-", label=d, alpha=.7, ms=4)
        ax.axhline(1.0 / len(lvl[d]), color="grey", ls=":", alpha=.25)
    ax.set_xlabel("Step")
    ax.set_ylabel("Mean  max P(level | features)")
    ax.set_title("Tree confidence over steps (test set)")
    ax.legend(fontsize=8, ncol=5, loc="upper left")
    ax.set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "convergence_by_step.png"),
                dpi=150, bbox_inches="tight")
    plt.close()


# ═══════════════════════════════════════════════════════════════
#  Visualizations  (heatmaps, dim-change graph, transitions)
# ═══════════════════════════════════════════════════════════════

def _experts(participants):
    exp = [p for p in participants if p["meta"]["experience"] != "No experience"]
    exp.sort(key=lambda p: (
        {"Above 10 years": 0, "5_10 years": 1, "1_5 years": 2}.get(
            p["meta"]["experience"], 3),
        p["meta"]["expertise"],
    ))
    return exp


def viz_dim_change_graph(experts, out):
    """Fraction of experts changing each dimension at each step."""
    mat = np.zeros((len(DIMS), MAX_STEP - 1))
    n = np.zeros(MAX_STEP - 1)
    for p in experts:
        tr = p["traj"]
        for t in range(1, min(len(tr), MAX_STEP)):
            n[t - 1] += 1
            for di, d in enumerate(DIMS):
                if tr[t][d] != tr[t - 1][d]:
                    mat[di, t - 1] += 1
    mat /= np.where(n > 0, n, 1)

    fig, ax = plt.subplots(figsize=(16, 3.5))
    sns.heatmap(
        mat, xticklabels=range(2, MAX_STEP + 1),
        yticklabels=[d.capitalize() for d in DIMS],
        cmap="YlOrRd", annot=True, fmt=".2f",
        ax=ax, vmin=0, vmax=1, linewidths=0.5,
    )
    ax.set_xlabel("Step")
    ax.set_title(f"Decision graph — fraction of experts changing each dimension  (n={len(experts)})")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "decision_graph_dim_changes.png"),
                dpi=150, bbox_inches="tight")
    plt.close()


def viz_agg_heatmaps(experts, lvl, out):
    """Aggregate selection frequency per level per step."""
    for dim in CAT_DIMS:
        lv = lvl[dim]
        mat = np.zeros((len(lv), MAX_STEP))
        n = np.zeros(MAX_STEP)
        for p in experts:
            tr = p["traj"]
            for t in range(min(len(tr), MAX_STEP)):
                mat[lv.index(tr[t][dim]), t] += 1
                n[t] += 1
        mat /= np.where(n > 0, n, 1)

        h = max(3.5, len(lv) * 0.5)
        fig, ax = plt.subplots(figsize=(16, h))
        sns.heatmap(
            mat, xticklabels=range(1, MAX_STEP + 1), yticklabels=lv,
            cmap="YlOrRd", annot=True, fmt=".2f",
            ax=ax, vmin=0, linewidths=0.5,
        )
        ax.set_xlabel("Step")
        ax.set_ylabel(dim.capitalize())
        ax.set_title(f"{dim.capitalize()} selection frequency — experts  (n={len(experts)})")
        plt.tight_layout()
        plt.savefig(os.path.join(out, f"heatmap_{dim}.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()

    for dim in ["temp", "conc"]:
        ch = np.zeros(MAX_STEP - 1)
        n = np.zeros(MAX_STEP - 1)
        for p in experts:
            tr = p["traj"]
            for t in range(1, min(len(tr), MAX_STEP)):
                n[t - 1] += 1
                if tr[t][dim] != tr[t - 1][dim]:
                    ch[t - 1] += 1
        frac = np.divide(ch, n, where=n > 0)
        fig, ax = plt.subplots(figsize=(16, 1.8))
        sns.heatmap(
            frac.reshape(1, -1), xticklabels=range(2, MAX_STEP + 1),
            yticklabels=[f"{dim} changed"], cmap="YlOrRd",
            annot=True, fmt=".2f", ax=ax, vmin=0, vmax=1, linewidths=0.5,
        )
        ax.set_title(f"{dim.capitalize()}: fraction who changed  (experts)")
        plt.tight_layout()
        plt.savefig(os.path.join(out, f"heatmap_{dim}.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()


def viz_transitions(experts, lvl, out):
    """Transition matrix P(next_level | current_level) per categorical dim."""
    for dim in CAT_DIMS:
        lv = lvl[dim]
        nl = len(lv)
        T = np.zeros((nl, nl))
        for p in experts:
            tr = p["traj"]
            for t in range(min(len(tr) - 1, MAX_STEP - 1)):
                T[lv.index(tr[t][dim]), lv.index(tr[t + 1][dim])] += 1
        rs = T.sum(axis=1, keepdims=True)
        Tn = np.divide(T, rs, where=rs > 0)

        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            Tn, xticklabels=lv, yticklabels=lv, cmap="Blues",
            annot=True, fmt=".2f", ax=ax, linewidths=0.5,
        )
        ax.set_xlabel(f"Next {dim}")
        ax.set_ylabel(f"Current {dim}")
        ax.set_title(f"{dim.capitalize()} transition probabilities — experts, steps 1–{MAX_STEP}")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(os.path.join(out, f"transitions_{dim}.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()


def run_viz(participants):
    os.makedirs(FIG_DIR, exist_ok=True)
    experts = _experts(participants)
    lvl = gather_levels(participants)
    print(f"\nExperts: {len(experts)} / {len(participants)} participants")
    print("  → Dimension-change decision graph …")
    viz_dim_change_graph(experts, FIG_DIR)
    print("  → Aggregate heatmaps …")
    viz_agg_heatmaps(experts, lvl, FIG_DIR)
    print("  → Transition matrices …")
    viz_transitions(experts, lvl, FIG_DIR)
    print(f"  All figures saved to {FIG_DIR}/")


# ═══════════════════════════════════════════════════════════════
#  Main  (standalone training + viz)
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    csv_path = os.path.join(HERE, "..", "data", "arylation_game_summary.csv")
    print("Loading game data …")
    parts = load_game_data(csv_path)
    print(f"Loaded {len(parts)} participants\n")

    print("=" * 60)
    print("DECISION TREE TRAINING  (80/20 participant split)")
    print("=" * 60)
    trees, le, lvl, summary = train_trees(parts, verbose=True)
    print("  Saved convergence_by_step.png")

    print("\n" + "=" * 60)
    print("EXPERT VISUALIZATIONS")
    print("=" * 60)
    run_viz(parts)

    print("\nDone.")
