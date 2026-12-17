"""Previous-outcome analysis using the existing baseline features.csv.

Run: python -m src.pipelines.analyze_previous_outcomes --input outputs/runs/RUN_ID/features.csv

Observational prediction only: improvements do not establish causal effects.
"""
import argparse
import ast
from pathlib import Path
from src.pipelines.evaluate_humans import parse_pipeline_args, write_pipeline_metadata
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm

BASE = ['round', 'offer_ev_ratio']
MODELS = {
    'A_current_conditions': BASE,
    'B_plus_previous_EV_change': BASE + ['normalized_luck'],
    'C_plus_outcome_history': BASE + ['normalized_luck', 'prior_negative_streak', 'prior_negative_share'],
}


def make_data(frame: pd.DataFrame) -> pd.DataFrame:
    required = {'show_id', 'round', 'decision', 'offer_ev_ratio', 'normalized_luck'}
    if missing := required - set(frame.columns):
        raise ValueError(f'Missing baseline columns: {sorted(missing)}')
    df = frame.copy().sort_values(['show_id', 'round']).reset_index(drop=True)
    if df.duplicated(['show_id', 'round']).any():
        raise ValueError('Duplicate show/round observations: inspect the baseline sample')
    if df['show_id'].isna().any():
        raise ValueError(f"show_id: {df['show_id'].isna().sum()} rows are missing")
    for column in ['round', 'decision', 'offer_ev_ratio', 'normalized_luck']:
        values = df[column]
        if not pd.api.types.is_numeric_dtype(values):
            raise ValueError(f'{column}: {len(df)} rows require numeric values')
        invalid = ~np.isfinite(values)
        if column == 'normalized_luck':
            invalid &= values.notna()
        elif column == 'decision':
            invalid |= ~values.isin([0, 1])
        elif column == 'round':
            invalid |= values <= 0
        else:
            invalid |= values < 0
        if invalid.any():
            raise ValueError(f'{column}: {invalid.sum()} rows have invalid values')
    df['prior_negative_streak'] = 0
    df['prior_negative_share'] = np.nan
    # The current normalized_luck is the change between the preceding offer round
    # and the current offer round. Streak/share include ONLY changes known by now.
    for _, idx in df.groupby('show_id', sort=False).groups.items():
        streak, n_negative, n_valid = 0, 0, 0
        for i in idx:
            value = df.at[i, 'normalized_luck']
            if pd.notna(value):
                n_valid += 1
                if value < 0:
                    streak += 1
                    n_negative += 1
                else:
                    streak = 0
            df.at[i, 'prior_negative_streak'] = streak
            df.at[i, 'prior_negative_share'] = n_negative / n_valid if n_valid else np.nan
    df['decision'] = df['decision'].astype(int)
    return df


def metrics(y, probability):
    prediction = (probability >= 0.5).astype(int)
    result = {
        'n': len(y), 'n_deals': int(y.sum()),
        'agreement': accuracy_score(y, prediction),
        'balanced_accuracy': balanced_accuracy_score(y, prediction),
        'deal_f1': f1_score(y, prediction, zero_division=0),
        'deal_precision': precision_score(y, prediction, zero_division=0),
        'deal_recall': recall_score(y, prediction, zero_division=0),
        'roc_auc': roc_auc_score(y, probability) if len(np.unique(y)) == 2 else np.nan,
    }
    return result



def association_analysis(df, out):
    """Cluster-robust associations; same complete-case rows for all specifications.

    Results are observational. One row = one offer decision; EV changes are
    between observed offer rounds. Round-one observations lack previous changes.
    """
    variables = ['show_id', 'decision', 'round', 'offer_ev_ratio',
                 'normalized_luck', 'prior_negative_streak', 'prior_negative_share']
    subset = df[variables].replace([np.inf, -np.inf], np.nan).dropna().copy()
    # A 0.1 change in normalized_luck is a ten-percentage-point change in
    # EV relative to the previous EV. Log-transform offer ratio because rare
    # near-zero EV boards create very large ratios.
    subset['ev_change_10pp'] = subset['normalized_luck'] / 0.1
    subset['log_offer_ratio_0p1'] = np.log1p(subset['offer_ev_ratio']) / 0.1
    specifications = {
        'A_current_conditions': ['round', 'log_offer_ratio_0p1'],
        'B_plus_previous_EV_change': ['round', 'log_offer_ratio_0p1', 'ev_change_10pp'],
        'C_plus_outcome_history': ['round', 'log_offer_ratio_0p1', 'ev_change_10pp',
                                   'prior_negative_streak', 'prior_negative_share'],
    }
    rows, fit_rows, fitted = [], [], {}
    for name, predictors in specifications.items():
        X = sm.add_constant(subset[predictors], has_constant='add')
        result = sm.GLM(subset.decision, X, family=sm.families.Binomial()).fit(
            cov_type='cluster', cov_kwds={'groups': subset.show_id}, maxiter=200)
        fitted[name] = result
        ci = result.conf_int()
        for variable in result.params.index:
            coef = float(result.params[variable])
            rows.append({'model': name, 'variable': variable, 'coefficient_log_odds': coef,
                         'odds_ratio': float(np.exp(np.clip(coef, -700, 700))),
                         'or_ci_lower_95': float(np.exp(np.clip(ci.loc[variable, 0], -700, 700))),
                         'or_ci_upper_95': float(np.exp(np.clip(ci.loc[variable, 1], -700, 700))),
                         'p_value': float(result.pvalues[variable]),
                         'cluster_robust_se': float(result.bse[variable]),
                         'n_decisions': len(subset), 'n_shows': subset.show_id.nunique()})
        fit_rows.append({'model': name, 'n_decisions': len(subset),
                         'n_shows': subset.show_id.nunique(),
                         'aic': float(result.aic), 'log_likelihood': float(result.llf)})
    pd.DataFrame(rows).to_csv(out / 'association_odds_ratios.csv', index=False)
    pd.DataFrame(fit_rows).to_csv(out / 'association_model_fit.csv', index=False)
    # Illustrative fitted probabilities, not individual counterfactual effects.
    # Keep other C-model covariates at their sample medians.
    median = subset[['round', 'log_offer_ratio_0p1', 'prior_negative_streak',
                     'prior_negative_share']].median().to_dict()
    scenarios = []
    for change in [-.2, 0, .2]:
        point = {'const': 1., **median, 'ev_change_10pp': change / .1}
        predictors = specifications['C_plus_outcome_history']
        x = pd.DataFrame([{k: point[k] for k in ['const'] + predictors}])
        probability = float(fitted['C_plus_outcome_history'].predict(x).iloc[0])
        scenarios.append({'previous_EV_change_pct': change*100,
                          'predicted_deal_probability': probability,
                          'round_held_at': median['round'],
                          'offer_ratio_held_at': np.expm1(median['log_offer_ratio_0p1']*.1)})
    pd.DataFrame(scenarios).to_csv(out / 'association_example_probabilities.csv', index=False)
    print('\nCluster-robust association analysis (observational; same complete-case sample):')
    print(f'{len(subset)} decisions across {subset.show_id.nunique()} shows')
    table = pd.DataFrame(rows)
    print(table.loc[table.variable.eq('ev_change_10pp'),
                    ['model','odds_ratio','or_ci_lower_95','or_ci_upper_95','p_value']].to_string(
                        index=False, float_format=lambda v: f'{v:.4f}'))
    print('Saved association_odds_ratios.csv, association_model_fit.csv, '
          'association_example_probabilities.csv')
    print('Interpretation: odds ratio is per +10 percentage points of previous EV change.')
    print('Caution: controlling for current offer/EV may condition on a mediator of prior outcomes.')



def robustness_analysis(df, out):
    """Sensitivity checks, not causal identification or independent confirmations."""
    needed = ['show_id', 'decision', 'round', 'offer_ev_ratio', 'normalized_luck',
              'prior_negative_streak', 'prior_negative_share', 'board_list']
    missing = set(needed) - set(df.columns)
    if missing:
        print(f'Robustness checks skipped; missing: {sorted(missing)}')
        return

    def board_cv(value):
        try:
            values = np.asarray(ast.literal_eval(value) if isinstance(value, str) else value,
                                dtype=float)
            if len(values) < 2 or not np.isfinite(values).all() or values.mean() <= 0:
                return np.nan
            return float(values.std(ddof=0) / values.mean())
        except (ValueError, SyntaxError, TypeError):
            return np.nan

    sample = df[needed].copy()
    sample['board_cv'] = sample.board_list.map(board_cv)
    sample = sample.replace([np.inf, -np.inf], np.nan).dropna().copy()
    sample['ev_change_10pp'] = sample.normalized_luck / .1
    sample['log_offer_ratio_0p1'] = np.log1p(sample.offer_ev_ratio) / .1
    sample['prior_loss'] = (sample.normalized_luck < 0).astype(float)
    sample['ev_change_winsor_10pp'] = (sample.normalized_luck.clip(
        lower=sample.normalized_luck.quantile(.01),
        upper=sample.normalized_luck.quantile(.99)) / .1)
    sample['log_board_cv'] = np.log1p(sample.board_cv)

    base = ['round', 'log_offer_ratio_0p1']
    cases = [
        ('original_previous_EV', sample, base + ['ev_change_10pp'], 'ev_change_10pp'),
        ('control_board_uncertainty', sample,
         base + ['log_board_cv', 'ev_change_10pp'], 'ev_change_10pp'),
        ('control_uncertainty_and_history', sample,
         base + ['log_board_cv', 'ev_change_10pp', 'prior_negative_streak',
                 'prior_negative_share'], 'ev_change_10pp'),
        ('winsorize_extreme_EV_changes', sample,
         base + ['log_board_cv', 'ev_change_winsor_10pp'], 'ev_change_winsor_10pp'),
        ('loss_vs_nonloss', sample,
         base + ['log_board_cv', 'prior_loss'], 'prior_loss'),
    ]
    # Actual round number, NOT thirds of each show's observed decisions.
    late = sample[sample['round'] >= sample['round'].median()].copy()
    cases.append(('later_actual_rounds', late,
                  base + ['log_board_cv', 'ev_change_10pp'], 'ev_change_10pp'))
    output = []
    for name, part, predictors, target in cases:
        n_deals = int(part.decision.sum())
        if part.show_id.nunique() < 20 or n_deals < 10 or part.decision.nunique() < 2:
            print(f'Skipping {name}: insufficient shows or Deal observations')
            continue
        X = sm.add_constant(part[predictors], has_constant='add')
        try:
            fit = sm.GLM(part.decision, X, family=sm.families.Binomial()).fit(
                cov_type='cluster', cov_kwds={'groups': part.show_id}, maxiter=200)
            ci = fit.conf_int().loc[target]
            coefficient = float(fit.params[target])
            output.append({
                'check': name, 'tested_variable': target,
                'n_decisions': len(part), 'n_shows': part.show_id.nunique(),
                'n_deals': n_deals, 'odds_ratio': float(np.exp(np.clip(coefficient, -700, 700))),
                'or_ci_lower_95': float(np.exp(np.clip(ci.iloc[0], -700, 700))),
                'or_ci_upper_95': float(np.exp(np.clip(ci.iloc[1], -700, 700))),
                'p_value': float(fit.pvalues[target]),
                'direction': 'positive' if coefficient > 0 else 'negative',
                'aic': float(fit.aic),
            })
        except (ValueError, np.linalg.LinAlgError) as error:
            print(f'Skipping {name}: {error}')
    result = pd.DataFrame(output)
    result.to_csv(out / 'robustness_checks.csv', index=False)
    print('\nRobustness checks (associations, not causal effects):')
    if len(result):
        print(result[['check', 'n_decisions', 'n_deals', 'odds_ratio',
                      'or_ci_lower_95', 'or_ci_upper_95', 'p_value']].to_string(
                          index=False, float_format=lambda v: f'{v:.4f}'))
    print('Saved robustness_checks.csv')
    print('Caution: these are exploratory multiple tests; p-values are unadjusted.')
    print('Board uncertainty = SD of remaining prizes divided by their mean.')
    print('AIC is not directly comparable across checks using different rows.')
    print('Controlling for current board and offer can condition on variables affected by earlier outcomes.')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/previous_outcomes'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--test-size', type=float, default=0.3)
    parser.add_argument('--bootstrap-reps', type=int, default=500)
    args = parse_pipeline_args(parser)
    if not 0 < args.test_size < 1 or args.bootstrap_reps < 0:
        parser.error('test-size must be between 0 and 1; bootstrap-reps must be >= 0')
    df = make_data(pd.read_csv(args.input))
    splitter = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=args.seed)
    train_idx, test_idx = next(splitter.split(df, df.decision, groups=df.show_id))
    train, test = df.iloc[train_idx], df.iloc[test_idx]
    if train.decision.nunique() != 2 or test.decision.nunique() != 2:
        raise ValueError('Both train and test need Deal and No Deal; try another seed')
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    comparison, predictions = [], test[['show_id', 'round', 'decision']].copy()
    for name, columns in MODELS.items():
        model = Pipeline([
            ('preprocess', ColumnTransformer([('numeric', Pipeline([
                ('impute', SimpleImputer(strategy='median', add_indicator=True)),
                ('scale', StandardScaler()),
            ]), columns)])),
            ('logistic', LogisticRegression(max_iter=2000, random_state=args.seed)),
        ])
        model.fit(train[columns], train.decision)
        p = model.predict_proba(test[columns])[:, 1]
        predictions[name] = p
        comparison.append({'model': name, **metrics(test.decision, p)})
    comparison = pd.DataFrame(comparison)
    comparison.to_csv(out / 'test_model_comparison.csv', index=False)
    predictions.to_csv(out / 'test_predictions.csv', index=False)
    # Cluster bootstrap: resample SHOWS (not rows) from the untouched test set.
    # This describes uncertainty in paired model differences, not causal effects.
    rng = np.random.default_rng(args.seed)
    ids = test.show_id.unique()
    positions = {sid: np.flatnonzero(test.show_id.to_numpy() == sid) for sid in ids}
    rows = []
    if args.bootstrap_reps:
        y = test.decision.to_numpy()
        for _ in range(args.bootstrap_reps):
            selected = rng.choice(ids, size=len(ids), replace=True)
            loc = np.concatenate([positions[sid] for sid in selected])
            if len(np.unique(y[loc])) < 2:
                continue
            base = metrics(y[loc], predictions['A_current_conditions'].to_numpy()[loc])
            for name in list(MODELS)[1:]:
                new = metrics(y[loc], predictions[name].to_numpy()[loc])
                for measure in ('balanced_accuracy', 'deal_f1', 'roc_auc'):
                    rows.append({'model': name, 'metric': measure, 'difference': new[measure] - base[measure]})
    if rows:
        boot = pd.DataFrame(rows).groupby(['model', 'metric']).difference.agg(
            lower_95=lambda s: s.quantile(.025), upper_95=lambda s: s.quantile(.975),
            median='median').reset_index()
        boot.to_csv(out / 'bootstrap_differences_vs_A.csv', index=False)
    print(f'Baseline: {len(df)} decisions, {df.show_id.nunique()} shows')
    print(f'Train: {len(train)} decisions / {train.show_id.nunique()} shows; '
          f'test: {len(test)} decisions / {test.show_id.nunique()} shows')
    print('\nHeld-out results (not causal estimates):')
    print(comparison.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    association_analysis(df, out)
    robustness_analysis(df, out)
    write_pipeline_metadata(out, {
        **vars(args), "pipeline": "analyze_previous_outcomes", "resolved": {"models": MODELS,
        "prediction_threshold": 0.5, "logistic_max_iter": 2000,
        "association_max_iter": 200, "bootstrap_quantiles": [.025, .975],
        "robustness_winsor_quantiles": [.01, .99], "ev_change_scale": .1,
        "robustness_min_shows": 20, "robustness_min_deals": 10,
        "association_sample": "complete_cases", "robustness_late_round": "sample_median"},
    }, [args.input], pd.concat([
        train[["show_id", "round"]].assign(split="train"),
        test[["show_id", "round"]].assign(split="test"),
    ], ignore_index=True))
    print(f'\nSaved results to {out}')
    print('NOTE: EV change is measured between OBSERVED offer rounds, not individual case draws.')


if __name__ == '__main__':
    main()
