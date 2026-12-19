"""Export paper evidence from completed baseline and extension runs."""

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import io
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import subprocess
import sys

import numpy as np
import pandas as pd

from src.pipelines.evaluate_humans import load_audited_run

SHOW_ID = "show_id"
ROUND = "round"
DECISION = "decision"
OFFER = "bank_offer"
EV = "board_ev"
TOL = 1e-9


def paper_statistics(
    features: pd.DataFrame, shortfalls: pd.DataFrame, best_gamma: pd.DataFrame,
) -> pd.DataFrame:
    """Return supplemental statistics with explicit denominators and definitions."""
    required = {SHOW_ID, OFFER, EV, DECISION}
    if required - set(features):
        raise ValueError(f"features: missing columns {sorted(required - set(features))}")
    values = features[[OFFER, EV, DECISION]]
    if not all(pd.api.types.is_numeric_dtype(values[column]) for column in values):
        raise ValueError(f"bank_offer, board_ev, decision: {len(values)} rows require numbers")
    invalid = ~np.isfinite(values).all(axis=1) | values.lt(0).any(axis=1) | ~features[DECISION].isin([0, 1])
    if invalid.any():
        raise ValueError(f"bank_offer, board_ev, decision: {invalid.sum()} invalid rows")
    accepted = shortfalls.loc[shortfalls.accepted]
    ties = features.loc[features[OFFER].eq(features[EV])]
    no_deal = features[DECISION].eq(0)
    rows = [
        ("signed_gap_sd", accepted.signed_shortfall.std(ddof=1), len(accepted), "sample standard deviation; ddof=1"),
        ("exact_ties", len(ties), len(features), "bank_offer equals board_ev exactly"),
        ("exact_ties_accepted", ties[DECISION].eq(1).sum(), len(ties), "accepted exact ties"),
        ("exact_ties_rejected", ties[DECISION].eq(0).sum(), len(ties), "rejected exact ties"),
        ("always_no_deal_correct", no_deal.sum(), len(features), "observed No Deal decisions"),
        ("always_no_deal_total", len(features), len(features), "all eligible decisions"),
        ("always_no_deal_agreement", no_deal.mean(), len(features), "fraction; multiply by 100 for percent"),
        ("tied_best_gamma_shows", best_gamma.n_tied_gammas.gt(1).sum(), len(best_gamma), "shows with multiple best agreement gammas"),
    ]
    return pd.DataFrame(rows, columns=["statistic", "value", "denominator", "definition"])


def _git(project: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=project, check=True, capture_output=True, text=True,
    ).stdout.strip()


def compare_numbers(runs: Path, paper: Path) -> pd.DataFrame:
    """Compare empirical paper claims with freshly computed values at printed precision."""
    root = runs
    base=next((root/'runs').iterdir())
    read=lambda path:pd.read_csv(path)
    f=read(base/'features.csv'); c=read(base/'decision_comparison.csv'); a=read(base/'accepted_offer_shortfalls.csv')
    accepted=a.loc[a.accepted]; accepted_clean=accepted.loc[~accepted.show_id.eq(4)]
    s=read(base/'summary.csv'); stages=read(base/'stage_counts.csv')
    risk=read(root/'smooth_1000/test_model_comparison.csv').set_index('model')
    selection=read(root/'smooth_1000/model_selection.csv').iloc[0]
    history=read(root/'history/test_model_comparison.csv').set_index('model')
    association=read(root/'history/association_odds_ratios.csv').set_index(['model','variable'])
    fits=read(root/'history/association_model_fit.csv').set_index('model')
    examples=read(root/'history/association_example_probabilities.csv')
    robust=read(root/'history/robustness_checks.csv').set_index('check')
    matching=read(root/'matching/matched_summary.csv').iloc[0]
    balance=read(root/'matching/matching_balance.csv')
    boots=read(root/'history/bootstrap_differences_vs_A.csv').set_index(['model','metric'])
    patterns=read(root/'patterns/risk_best_gamma_by_show.csv')
    rows=[]
    num=r'[-+]?\d+(?:,\d{3})*(?:\.\d+)?'

    def check(claim,quoted,actual):
        value=str(quoted).replace(',','').lstrip('+')
        decimals=len(value.split('.')[1]) if '.' in value else 0
        rendered=f'{float(actual):.{decimals}f}'
        expected=f'{float(value):.{decimals}f}'
        rows.append(dict(claim=claim,paper_value=quoted,reproduced_value=float(actual),reproduced_display=rendered,matches=rendered==expected))

    def prose(file,pattern,actual):
        match=re.search(pattern,(paper/file).read_text(),re.S)
        if match is None:
            raise ValueError(f'Missing paper claim: {pattern}')
        assert len(match.groups())==len(actual),(pattern,match.groups(),actual)
        for i,(quoted,value) in enumerate(zip(match.groups(),actual),1):
            check(f'{file}: {pattern[:70]} [{i}]',quoted,value)

    def summary(stat,sample='all'):
        return s.loc[s['sample'].eq(sample)&s.group_by.eq('all')&s.statistic.eq(stat)].iloc[0]

    def table(file,label,data):
        blocks=re.findall(r'\\begin\{table\}.*?\\end\{table\}',(paper/file).read_text(),re.S)
        block=next(block for block in blocks if '\\label{'+label+'}' in block)
        content=re.search(r'\\begin\{tabular\}[^\n]*\n(.*?)\\end\{tabular\}',block,re.S).group(1)
        index=0
        for line in content.splitlines():
            if '&' not in line or index>=len(data):
                continue
            cells=line.split('&')
            expected=data[index]
            if len(expected)!=len(cells)-1:
                continue
            tokens=[re.findall(num,cell) for cell in cells[1:]]
            if not all(len(value)==1 for value in tokens):
                continue
            for column,(token,value) in enumerate(zip(tokens,expected),1):
                check(f'{file}: {label}, row {index+1}, column {column}',token[0],value)
            index+=1
        if index!=len(data):
            raise ValueError(f'Table coverage incomplete: {label}: {index}/{len(data)}')

    table('03_data.tex','tab:sample_flow',stages[['rows','shows']].to_numpy().tolist())
    cells=['agree_deal','agree_no_deal','accept_below_ev','reject_at_or_above_ev']
    counts=c.cell.value_counts()
    table('05_results.tex','tab:decisions',[[counts[cell],100*counts[cell]/len(c)] for cell in cells]+[[len(c),100]])
    gap_rows=[('offer_weighted_disagreement_rate',100),('mean_within_show_disagreement_rate',100),('signed_mean',1),('signed_median',1),('share_below_ev',100)]
    table('05_results.tex','tab:gap_intervals',[[summary(stat)[column]*scale for column in ['estimate','lower','upper']] for stat,scale in gap_rows])
    table('05_results.tex','tab:sensitivity',[[len(a),len(a)-1],[len(accepted),len(accepted_clean)],[accepted.signed_shortfall.mean(),accepted_clean.signed_shortfall.mean()],[accepted.signed_shortfall.median(),accepted_clean.signed_shortfall.median()],[100*accepted.below_ev.eq(True).mean(),100*accepted_clean.below_ev.eq(True).mean()]])
    table('05_results.tex','tab:risk',(risk[['agreement_rate','balanced_accuracy','deal_f1']]*100).to_numpy().tolist())
    models=['A_current_conditions','B_plus_previous_EV_change','C_plus_outcome_history']
    table('05_results.tex','tab:prediction',[[history.loc[model,'agreement']*100,history.loc[model,'balanced_accuracy']*100,history.loc[model,'deal_f1']*100,history.loc[model,'roc_auc']] for model in models])
    offset_rows=[]
    text=(paper/'05_results.tex').read_text()
    block=next(block for block in re.findall(r'\\begin\{table\}.*?\\end\{table\}',text,re.S) if '\\label{tab:risk_offsets}' in block)
    for offset in [100,1000,10000]:
        frame=read(root/f'smooth_{offset}/test_model_comparison.csv')
        for values in frame.to_dict('records'):
            offset_rows.append((offset,values))
    lines=[line for line in block.splitlines() if '&' in line][1:]
    assert len(lines)==len(offset_rows)
    for line,(offset,values) in zip(lines,offset_rows):
        cells=line.split('&')
        tokens=re.findall(num,cells[0])+re.findall(num,cells[2])+re.findall(num,cells[3])+re.findall(num,cells[4])
        for index,(quoted,actual) in enumerate(zip(tokens,[offset,values['intercept'],values['slope'],values['balanced_accuracy']*100,values['deal_f1']*100])):
            check(f'tab:risk_offsets: {offset} {values["model"]}, value {index+1}',quoted,actual)

    prose('03_data.tex',r'Whole-show exclusions total (\d+)',[stages.iloc[0].shows-f.show_id.nunique()])
    prose('03_data.tex',r'Of the ([\d,]+) eligible offers, the ([\d,]+) first offers.*?leaving ([\d,]+) decisions',[len(f),f.normalized_luck.isna().sum(),f.normalized_luck.notna().sum()])
    flag=f.loc[f.offer_above_board_max].iloc[0]
    prose('03_data.tex',r'show (\d+), round (\d+), offer (\d+), board \$\[(\d+),(\d+)\]\$, and EV ([\d.]+)\.',[flag.show_id,flag['round'],flag.bank_offer,*ast.literal_eval(flag.board_list),flag.board_ev])
    prose('05_results.tex',r'Across ([\d,]+) eligible offers in (\d+) shows, contestants agree.*?in ([\d,]+) cases \(([\d.]+)\\%\)',[len(c),f.show_id.nunique(),c.ev_strategy.eq(c.decision).sum(),100*c.ev_strategy.eq(c.decision).mean()])
    d=summary('offer_weighted_disagreement_rate')
    prose('05_results.tex',r'overall disagreement rate is ([\d.]+)\\%, with a 95\\% show-bootstrap interval of \[([\d.]+)\\%, ([\d.]+)\\%\]',[d.estimate*100,d.lower*100,d.upper*100])
    prose('05_results.tex',r'always-No-Deal comparator agrees.*?on ([\d.]+)\\%',[(f.decision==0).mean()*100])
    ties=f.loc[f.bank_offer.eq(f.board_ev)]
    for label,expected,value in [('exact ties',8,len(ties)),('ties accepted',3,ties.decision.eq(1).sum()),('ties rejected',5,ties.decision.eq(0).sum())]:
        check(label,str(expected),value)
    prose('05_results.tex',r'Of (\d+) eligible shows, (\d+) contain an accepted offer and (\d+) never accept',[len(a),len(accepted),len(a)-len(accepted)])
    prose('05_results.tex',r'(\d+) of (\d+) \(([\d.]+)\\%\) accept below',[accepted.below_ev.eq(True).sum(),len(accepted),100*accepted.below_ev.eq(True).mean()])
    prose('05_results.tex',r'mean signed gap.*?is ([\d,.]+).*?median is ([\d,]+).*?standard deviation is ([\d,.]+)\.',[accepted.signed_shortfall.mean(),accepted.signed_shortfall.median(),accepted.signed_shortfall.std(ddof=1)])
    prose('05_results.tex',r'show (\d+), whose flagged acceptance occurs at round (\d+), leaves (\d+) shows, including (\d+) accepting shows.*?from ([\d,.]+) to ([\d,.]+)\.',[flag.show_id,flag['round'],len(a)-1,len(accepted_clean),accepted.signed_shortfall.mean(),accepted_clean.signed_shortfall.mean()])
    prose('05_results.tex',r'median changes from ([\d,]+) to ([\d,]+).*?from ([\d.]+)\\% to ([\d.]+)\\%',[accepted.signed_shortfall.median(),accepted_clean.signed_shortfall.median(),accepted.below_ev.eq(True).mean()*100,accepted_clean.below_ev.eq(True).mean()*100])
    for count,round_number in re.findall(r'(\d+) (?:acceptances )?in round (\d+)',text):
        check(f'acceptances in round {round_number}',count,accepted['round'].eq(int(round_number)).sum())
    prose('05_results.tex',r'evaluation on (\d+) held-out decisions, including (\d+) Deals',[risk.iloc[0].n_decisions,risk.iloc[0].n_deals])
    prose('05_results.tex',r'selects \$a=([\d.]+)\$ and \$b=([\d.]+)\$',[selection.selected_intercept,selection.selected_slope])
    prose('05_results.tex',r'(\d+) of (\d+) shows have multiple equally best-fitting',[patterns.n_tied_gammas.gt(1).sum(),len(patterns)])
    for model,pattern in [
        ('B_plus_previous_EV_change',r'Model B estimates an odds ratio of ([\d.]+) \(95\\% CI ([\d.]+) to ([\d.]+)\)'),
        ('C_plus_outcome_history',r'Model C estimates ([\d.]+) \(([\d.]+) to ([\d.]+), \$p=([\d.]+)\$\)'),
    ]:
        columns=['odds_ratio','or_ci_lower_95','or_ci_upper_95']+(['p_value'] if model.startswith('C_') else [])
        prose('05_results.tex',pattern,[association.loc[(model,'ev_change_10pp'),column] for column in columns])
    prose('05_results.tex',r'negative streak.*?\(\$p=([\d.]+)\$\)',[association.loc[('C_plus_outcome_history','prior_negative_streak'),'p_value']])
    prose('05_results.tex',r'at round (\d+) and an offer ratio of ([\d.]+).*?probabilities of ([\d.]+)\\%, ([\d.]+)\\% and ([\d.]+)\\%',[examples.round_held_at.iloc[0],examples.offer_ratio_held_at.iloc[0],*(examples.predicted_deal_probability*100)])
    for name,pattern in [
        ('control_board_uncertainty',r'odds ratio to ([\d.]+) \(([\d.]+) to ([\d.]+)\)'),
        ('loss_vs_nonloss',r'OR ([\d.]+), 95\\% CI ([\d.]+) to ([\d.]+), \$p=([\d.]+)\$'),
    ]:
        columns=['odds_ratio','or_ci_lower_95','or_ci_upper_95']+(['p_value'] if name=='loss_vs_nonloss' else [])
        prose('05_results.tex',pattern,[robust.loc[name,column] for column in columns])
    prose('05_results.tex',r'prediction on (\d+) decisions from (\d+) shows, including (\d+) Deals',[history.iloc[0]['n'],read(root/'history/sample_ids.csv').query("split=='test'").show_id.nunique(),history.iloc[0].n_deals])
    predictions=read(root/'history/test_predictions.csv')
    prose('05_results.tex',r'Always predicting No Deal yields ([\d.]+)\\% agreement but (\d+)\\% balanced accuracy',[predictions.decision.eq(0).mean()*100,50])
    prose('05_results.tex',r'by only ([\d.]+) percentage points',[100*(history.loc[models[2],'balanced_accuracy']-history.loc[models[0],'balanced_accuracy'])])
    boot=boots.loc[(models[2],'balanced_accuracy')]
    prose('05_results.tex',r'spans \$(-?[\d.]+)\$ to \$([\d.]+)\$ percentage points',[boot.lower_95*100,boot.upper_95*100])
    prose('05_results.tex',r'AIC falls from ([\d.]+) to ([\d.]+)',[fits.loc[models[0],'aic'],fits.loc[models[2],'aic']])
    prose('05_results.tex',r'retains (\d+) pairs from ([\d,]+) eligible decisions, covering ([\d.]+)\\% of loss observations and ([\d.]+)\\% of nonloss observations',[matching.n_matched_pairs,matching.n_eligible_decisions,matching.fraction_loss_rows_matched*100,matching.fraction_nonloss_rows_matched*100])
    prose('05_results.tex',r'are ([\d.]+) for offer attractiveness, ([\d.]+) for board EV and ([\d.]+) for board uncertainty',balance.standardized_mean_difference.abs().tolist())
    prose('05_results.tex',r'rates are ([\d.]+)\\% after a loss and ([\d.]+)\\% otherwise, a difference of ([\d.]+) percentage points \(95\\% interval \$(-?[\d.]+)\$ to \$([\d.]+)\$\)',[matching.matched_loss_deal_rate*100,matching.matched_nonloss_deal_rate*100,matching.difference_loss_minus_nonloss*100,matching.bootstrap_ci_lower_95*100,matching.bootstrap_ci_upper_95*100])


    commands={item['label']:item['settings'] for item in json.loads((root/'commands.json').read_text())}
    config=json.loads((base/'config.json').read_text())
    risk_ids=read(root/'smooth_1000/sample_ids.csv')
    prediction_ids=read(root/'history/sample_ids.csv')
    def split_counts(ids):
        return [ids.loc[ids.split.eq(split),'show_id'].nunique() for split in ['train','test']]
    prose('03_data.tex',r'fixes included series to ([\d.]+), ([\d.]+), and ([\d.]+)',config['series'])
    prose('03_data.tex',r'excludes special-show flags (\d+) .*?, (\d+) .*?, and (\d+)',config['exclude_special_show_flags'])
    prose('04_methodology.tex',r'bootstrap with ([\d,]+) replicates and seed (\d+)',[config['bootstrap_reps'],config['seed']])
    prose('04_methodology.tex',r'where \$w=(\d+)\$',[commands['risk_1000']['wealth_offset']])
    prose('04_methodology.tex',r'grid ranges from \$(-?[\d.]+)\$ to \$([\d.]+)\$ in increments of \$([\d.]+)\$',[min(commands['risk_1000']['gammas']),max(commands['risk_1000']['gammas']),np.diff(commands['risk_1000']['gammas']).mean()])
    prose('04_methodology.tex',r'on (\d+) training shows and evaluated on (\d+) held-out shows',split_counts(risk_ids))
    prose('04_methodology.tex',r'same ([\d,]+) complete decisions',[int(fits.n_decisions.iloc[0])])
    prose('04_methodology.tex',r'predictive experiment retains all ([\d,]+) eligible rows',[len(f)])
    prose('04_methodology.tex',r'split into (\d+) training and (\d+) test shows;.*?risk split of (\d+) training and (\d+) test shows',split_counts(prediction_ids)+split_counts(risk_ids))
    prose('04_methodology.tex',r'classification threshold is ([\d.]+)\.',[json.loads((root/'history/manifest.json').read_text())['resolved_settings']['prediction_threshold']])
    prose('04_methodology.tex',r'using (\d+) replicates and seed (\d+)\.',[commands['history']['bootstrap_reps'],commands['history']['seed']])
    prose('04_methodology.tex',r'caliper of ([\d.]+)\.',[commands['matching']['caliper']])
    prose('04_methodology.tex',r'uses ([\d,]+) show-resampling replicates',[commands['matching']['bootstrap_reps']])
    prose('05_results.tex',r'same training shows, (\d+) held-out decisions',[risk.iloc[0].n_decisions])
    exclusions=read(root/'matching/exclusions.csv')
    check('requested first-offer exclusions','291',len(exclusions))
    check('requested always-No-Deal numerator','1895',f.decision.eq(0).sum())
    check('requested always-No-Deal denominator','2136',len(f))
    assert exclusions.exclusion_reason.eq('missing_first_round_history').all()
    assert set(risk_ids.loc[risk_ids.split.eq('train'),'show_id']).isdisjoint(risk_ids.loc[risk_ids.split.eq('test'),'show_id'])
    assert set(prediction_ids.loc[prediction_ids.split.eq('train'),'show_id']).isdisjoint(prediction_ids.loc[prediction_ids.split.eq('test'),'show_id'])
    for offset in [100,1000,10000]:
        pd.testing.assert_frame_equal(risk_ids,read(root/f'smooth_{offset}/sample_ids.csv'),check_exact=True)

    checks = pd.DataFrame(rows)
    failed = checks.loc[~checks.matches]
    if len(failed):
        raise ValueError("Paper values differ; stop before exporting:\n" + failed.to_string(index=False))
    return checks


def main() -> None:
    """Validate completed runs and export their evidence and provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    args = parser.parse_args()
    runs = args.runs.resolve()
    project = Path(__file__).resolve().parents[1]
    evidence = project / "paper/evidence"
    baseline_runs = sorted((runs / "runs").iterdir())
    if len(baseline_runs) != 1:
        raise ValueError("runs: exactly one completed baseline run is required")
    baseline = baseline_runs[0]
    features, config = load_audited_run(baseline)
    comparison = compare_numbers(runs, project / "paper")
    if comparison.empty or not comparison.matches.eq(True).all():
        raise ValueError("number_comparison: paper values differ; stop before exporting")
    sources = {
        "stage_counts.csv": baseline / "stage_counts.csv",
        "summary.csv": baseline / "summary.csv",
        "risk_test_comparison.csv": runs / "smooth_1000/test_model_comparison.csv",
        "history_test_comparison.csv": runs / "history/test_model_comparison.csv",
        "matched_summary.csv": runs / "matching/matched_summary.csv",
        "matching_balance.csv": runs / "matching/matching_balance.csv",
        "model_selection.csv": runs / "smooth_1000/model_selection.csv",
        "exclusions.csv": runs / "matching/exclusions.csv",
    }
    for name in (
        "association_example_probabilities.csv", "association_model_fit.csv",
        "association_odds_ratios.csv", "bootstrap_differences_vs_A.csv", "robustness_checks.csv",
    ):
        sources[name] = runs / "history" / name
    tables = {name: pd.read_csv(path) for name, path in sources.items()}
    tables["paper_statistics.csv"] = paper_statistics(
        features, pd.read_csv(baseline / "accepted_offer_shortfalls.csv"),
        pd.read_csv(runs / "patterns/risk_best_gamma_by_show.csv"),
    )
    risk_ids = pd.read_csv(runs / "smooth_1000/sample_ids.csv")
    for output, source in (
        ("risk_split_ids.csv", risk_ids),
        ("prediction_split_ids.csv", pd.read_csv(runs / "history/sample_ids.csv")),
    ):
        tables[output] = source[[SHOW_ID, "split"]].drop_duplicates().reset_index(drop=True)
    offset_tables = []
    for offset in (100, 1000, 10000):
        directory = runs / f"smooth_{offset}"
        pd.testing.assert_frame_equal(risk_ids, pd.read_csv(directory / "sample_ids.csv"), check_exact=True)
        offset_tables.append(pd.read_csv(directory / "test_model_comparison.csv").assign(wealth_offset=offset))
    tables["risk_offset_sensitivity.csv"] = pd.concat(offset_tables, ignore_index=True)
    tables["number_comparison.csv"] = comparison
    for name, table in tables.items():
        previous = evidence / name
        if previous.exists():
            pd.testing.assert_frame_equal(
                pd.read_csv(previous), pd.read_csv(io.StringIO(table.to_csv(index=False))),
                check_exact=False, rtol=0, atol=TOL,
            )
    for name, table in tables.items():
        table.to_csv(evidence / name, index=False)
    commands = json.loads((runs / "commands.json").read_text())
    commands.append({"command": [sys.executable, "-m", "paper.make_evidence", "--runs", str(runs)], "cwd": str(project)})
    tracked_status = _git(project, "status", "--untracked-files=no", "--porcelain")
    manifest = {
        "code_commit": _git(project, "log", "-1", "--format=%H", "--", "src", "configs", "data"),
        "paper_commit": _git(project, "rev-parse", "HEAD"),
        "run_start_commit": (runs / "clean_commit.txt").read_text().strip(),
        "run_start_dirty": False,
        "dirty": bool(tracked_status), "tracked_status": tracked_status,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "commands": commands, "baseline_settings": config,
        "python_version": platform.python_version(),
        "package_versions": {name: version(name) for name in (
            "numpy", "pandas", "scipy", "scikit-learn", "statsmodels", "matplotlib",
        )},
        "input_sha256": {
            str(path.relative_to(project)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [project / config["raw_path"], project / "data/raw/zbw/readme.rs.txt",
                         *sorted((project / "paper").rglob("*.tex"))]
        },
        "output_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in sorted(evidence.glob("*.csv"))},
        "sample_counts": {
            "eligible_offers": len(features), "eligible_shows": features[SHOW_ID].nunique(),
            "first_offer_exclusions": len(tables["exclusions.csv"]),
            "risk_split": tables["risk_split_ids.csv"].groupby("split").size().to_dict(),
            "prediction_split": tables["prediction_split_ids.csv"].groupby("split").size().to_dict(),
        },
        "number_comparisons": len(comparison), "number_mismatches": 0,
        "previous_evidence_comparison_atol": TOL,
    }
    (evidence / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(f"Exported {len(tables)} evidence tables; {len(comparison)} paper-number checks passed.")


if __name__ == "__main__":
    main()
