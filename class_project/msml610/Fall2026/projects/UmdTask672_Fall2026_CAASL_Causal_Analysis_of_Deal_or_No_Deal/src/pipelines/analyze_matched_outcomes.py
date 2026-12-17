"""Compare Deal behavior after losses versus non-losses in similar game states.

Exploratory observational matching, NOT a causal estimate. Preserve the original
analyze_previous_outcomes.py for all prior paper results.

Run:
python -m src.pipelines.analyze_matched_outcomes \
 --input outputs/runs/RUN_ID/features.csv --output-dir outputs/matched_outcomes
"""
import argparse
import ast
from pathlib import Path
from src.pipelines.evaluate_humans import parse_pipeline_args, write_pipeline_metadata
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def board_cv(raw):
    try:
        a = np.asarray(ast.literal_eval(raw) if isinstance(raw, str) else raw, dtype=float)
        if len(a) < 2 or not np.isfinite(a).all() or a.mean() <= 0:
            return np.nan
        return a.std(ddof=0) / a.mean()
    except (ValueError, TypeError, SyntaxError):
        return np.nan


def prepare(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(path)
    required = ['show_id', 'round', 'decision', 'normalized_luck', 'offer_ev_ratio',
                'board_ev', 'board_list']
    missing = sorted(set(required) - set(df))
    if missing:
        raise ValueError(f'Missing columns: {missing}')
    df = df.copy()
    if df['show_id'].isna().any():
        raise ValueError(f"show_id: {df['show_id'].isna().sum()} rows are missing")
    for column in ['round', 'decision', 'offer_ev_ratio', 'board_ev', 'normalized_luck']:
        values = df[column]
        if not pd.api.types.is_numeric_dtype(values):
            raise ValueError(f'{column}: {len(df)} rows require numeric values')
        invalid = ~np.isfinite(values)
        if column == 'normalized_luck':
            invalid &= values.notna()
        elif column == 'decision':
            invalid |= ~values.isin([0, 1])
        elif column in ['round', 'board_ev']:
            invalid |= values <= 0
        else:
            invalid |= values < 0
        if invalid.any():
            raise ValueError(f'{column}: {invalid.sum()} rows have invalid values')
    df['board_cv'] = df.board_list.map(board_cv)
    reasons = pd.Series('', index=df.index)
    missing_history = df.normalized_luck.isna()
    reasons.loc[missing_history & df['round'].eq(1)] = 'missing_first_round_history'
    reasons.loc[missing_history & ~df['round'].eq(1)] = 'missing_history'
    invalid_board = ~np.isfinite(df.board_cv)
    reasons.loc[invalid_board] += ';undefined_board_cv'
    reasons = reasons.str.strip(';')
    excluded = df.loc[reasons.ne('')].assign(exclusion_reason=reasons[reasons.ne('')])
    df = df.loc[reasons.eq('')].copy()
    df['log_ev'] = np.log1p(df.board_ev)
    df['log_offer_ratio'] = np.log1p(df.offer_ev_ratio)
    df['loss'] = (df.normalized_luck < 0).astype(int)
    return df, excluded


def match(df: pd.DataFrame, caliper: float, seed: int) -> pd.DataFrame:
    # Match on same actual round. Standardized distance uses only game conditions,
    # never outcome (Deal) or previous loss magnitude.
    columns = ['log_offer_ratio', 'log_ev', 'board_cv']
    pairs = []
    rng = np.random.default_rng(seed)
    for rnd, group in df.groupby('round'):
        losses = group[group.loss == 1].copy()
        nonloss = group[group.loss == 0].copy()
        if losses.empty or nonloss.empty:
            continue
        scaler = StandardScaler().fit(group[columns])
        a = scaler.transform(losses[columns])
        b = scaler.transform(nonloss[columns])
        # One-to-one matching without replacement, using nearest available pair.
        # Shuffle ties reproducibly, then sort candidate pairs by distance.
        candidates = []
        for i in rng.permutation(len(a)):
            d = np.linalg.norm(b - a[i], axis=1)
            different_show = nonloss.show_id.to_numpy() != losses.iloc[i].show_id
            for j in np.where((d <= caliper) & different_show)[0]:
                candidates.append((float(d[j]), int(i), int(j)))
        candidates.sort(key=lambda x: x[0])
        used_a, used_b = set(), set()
        for dist, i, j in candidates:
            if i in used_a or j in used_b:
                continue
            used_a.add(i); used_b.add(j)
            x, y = losses.iloc[i], nonloss.iloc[j]
            pairs.append({
                'round': rnd, 'loss_show_id': x.show_id, 'nonloss_show_id': y.show_id,
                'loss_deal': int(x.decision), 'nonloss_deal': int(y.decision),
                'loss_ev_change': x.normalized_luck,
                'nonloss_ev_change': y.normalized_luck,
                'distance': dist,
                **{f'loss_{k}': float(x[k]) for k in columns},
                **{f'nonloss_{k}': float(y[k]) for k in columns},
            })
    return pd.DataFrame(pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/matched_outcomes'))
    parser.add_argument('--caliper', type=float, default=0.75,
                        help='Maximum standardized Euclidean distance (default 0.75)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--bootstrap-reps', type=int, default=1000)
    args = parse_pipeline_args(parser)
    if args.caliper <= 0 or args.bootstrap_reps < 0:
        parser.error('caliper must be positive and bootstrap-reps nonnegative')
    df, excluded = prepare(args.input)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    excluded.to_csv(out / 'exclusions.csv', index=False)
    pairs = match(df, args.caliper, args.seed)
    if pairs.empty:
        raise ValueError('No matches found. Try --caliper 1.0; do not interpret an empty comparison.')
    pairs.to_csv(out / 'matched_pairs.csv', index=False)
    differences = (pairs.loss_deal - pairs.nonloss_deal).to_numpy()
    rng = np.random.default_rng(args.seed)
    # Cluster bootstrap on shows, since shows can appear in multiple matched pairs.
    # Reweight unique shows and weight each pair by both of its show weights.
    shows = np.unique(np.r_[pairs.loss_show_id.to_numpy(), pairs.nonloss_show_id.to_numpy()])
    show_to_idx = {v: i for i, v in enumerate(shows)}
    left = np.array([show_to_idx[v] for v in pairs.loss_show_id])
    right = np.array([show_to_idx[v] for v in pairs.nonloss_show_id])
    boot = []
    for _ in range(args.bootstrap_reps):
        counts = np.bincount(rng.integers(len(shows), size=len(shows)), minlength=len(shows))
        weights = counts[left] * counts[right]
        if weights.sum() > 0:
            boot.append(float(np.average(differences, weights=weights)))
    results = {
        'n_eligible_decisions': len(df),
        'n_matched_pairs': len(pairs),
        'matched_loss_deal_rate': pairs.loss_deal.mean(),
        'matched_nonloss_deal_rate': pairs.nonloss_deal.mean(),
        'difference_loss_minus_nonloss': differences.mean(),
        'bootstrap_ci_lower_95': np.quantile(boot, .025) if boot else np.nan,
        'bootstrap_ci_upper_95': np.quantile(boot, .975) if boot else np.nan,
        'mean_matching_distance': pairs.distance.mean(),
        'fraction_loss_rows_matched': len(pairs) / max(1, df.loss.sum()),
        'fraction_nonloss_rows_matched': len(pairs) / max(1, (1-df.loss).sum()),
    }
    pd.DataFrame([results]).to_csv(out / 'matched_summary.csv', index=False)
    balance = []
    for key in ['log_offer_ratio', 'log_ev', 'board_cv']:
        x, y = pairs[f'loss_{key}'], pairs[f'nonloss_{key}']
        sd = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
        balance.append({'variable': key, 'loss_mean': x.mean(), 'nonloss_mean': y.mean(),
                        'standardized_mean_difference': (x.mean()-y.mean())/sd if sd > 0 else np.nan})
    pd.DataFrame(balance).to_csv(out / 'matching_balance.csv', index=False)
    write_pipeline_metadata(out, {
        **vars(args), "pipeline": "analyze_matched_outcomes",
        "resolved": {"matching_columns": ['log_offer_ratio', 'log_ev', 'board_cv'],
        "bootstrap_quantiles": [.025, .975], "matching": "same_round_cross_show_without_replacement"},
    }, [args.input], pd.concat([
        df[["show_id", "round"]].assign(split="eligible"),
        excluded[["show_id", "round"]].assign(split="excluded"),
    ], ignore_index=True))
    print(f'Eligible decisions: {len(df)}; excluded: {len(excluded)}; matched pairs: {len(pairs)}')
    print(f'Loss Deal rate: {results["matched_loss_deal_rate"]:.1%}')
    print(f'Non-loss Deal rate: {results["matched_nonloss_deal_rate"]:.1%}')
    print(f'Difference (loss - nonloss): {results["difference_loss_minus_nonloss"]:+.1%}')
    print(f'Exploratory show-cluster bootstrap 95% interval: '
          f'[{results["bootstrap_ci_lower_95"]:+.1%}, {results["bootstrap_ci_upper_95"]:+.1%}]')
    print(f'Loss observations matched: {results["fraction_loss_rows_matched"]:.1%}')
    print('Check matching_balance.csv: absolute standardized differences ideally < 0.1.')
    print('CAUTION: This is NOT causal. Current game state/offer may be affected by prior outcomes;')
    print('unmeasured factors and selection into later rounds remain. Matching only assesses')
    print('whether the association persists in comparable observed game states.')
    print(f'Saved matched_summary.csv, matching_balance.csv, matched_pairs.csv to {out}')

if __name__ == '__main__':
    main()
