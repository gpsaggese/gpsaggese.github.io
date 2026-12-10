#!/usr/bin/env python

"""
Run Phase B offline, in bulk: check the model servers, generate answers at
every decoding setting, export them to the response store, judge them, and
calibrate the judge on MT-Bench.

Every step appends to a CSV file in the run folder, so a step can be stopped
and started again at any time. The UI and tournaments only read the response
store. Run it from the project folder.

# Usage Example

- Check that the servers apply every sampler parameter and seed:
> llm_arena_run.py probe --config configs/phase_b.json

- Generate a pilot: the first 2 questions of each category, every setting:
> llm_arena_run.py generate --config configs/phase_b.json --per_category 2

- Judge the pilot's scheduled matches in both orders and write the vote log:
> llm_arena_run.py judge --config configs/phase_b.json --per_category 2

- Generate every question, both turns, 4 requests at a time, then write the store:
> llm_arena_run.py generate --config configs/phase_b.json --workers 4
> llm_arena_run.py export --config configs/phase_b.json

- Print answer lengths, judge diagnostics and first ratings:
> llm_arena_run.py summary --config configs/phase_b.json

- Judge 300 MT-Bench items the experts voted on, next to GPT-4:
> llm_arena_run.py calibrate --config configs/phase_b.json --items 300

Import as:

import class_project.msml610.Fall2026.projects.UmdTask992_MSML610_Fall2026_Build_an_LLM_Arena.llm_arena_run as larun
"""

import argparse
import datetime
import json
import logging
import os
from typing import Dict, List, Optional

import pandas as pd

import helpers.hdbg as hdbg
import helpers.hparser as hparser

import class_project.msml610.Fall2026.projects.UmdTask992_MSML610_Fall2026_Build_an_LLM_Arena.llm_arena_utils as lautils

_LOG = logging.getLogger(__name__)


def load_config(path: str, *, base_url: Optional[str] = None) -> dict:
    """
    Read a run config and check its decoding settings.

    :param path: JSON config file
    :param base_url: if given, the server address of every client
    :return: config dict
    """
    with open(path, encoding="utf-8") as f:
        config = json.load(f)
    if base_url:
        for entry in config["contestants"] + [config["judge"]]:
            entry["client"]["base_url"] = base_url
    for entry in config["contestants"]:
        for name, setting in {**entry["settings"], **entry.get("extra_settings", {})}.items():
            lautils.check_setting(name, setting)
    return config


def get_paths(config: dict) -> Dict[str, str]:
    """
    Return the files a run writes, all in the config's `out_dir`.

    :param config: run config
    :return: file name -> path
    """
    names = {
        "answers": "answers.csv",
        "judgments": "judgments.csv",
        "votes": "judge_votes.csv",
        "calibration": "calibration_judgments.csv",
        "run_log": "run_log.jsonl",
    }
    return {key: os.path.join(config["out_dir"], name) for key, name in names.items()}


def get_main_contestants(config: dict) -> List[str]:
    """
    List the contestants judged against each other: every model at every main setting.

    :param config: run config
    :return: contestant ids
    """
    return [lautils.make_contestant_id(c["model"], s) for c in config["contestants"] for s in c["settings"]]


def get_matches(config: dict, questions: pd.DataFrame, turns: List[int], per_pair: Optional[int]) -> pd.DataFrame:
    """
    List the matches to judge, in both orders.

    Every pair of main contestants plays `per_pair` scheduled questions (all
    questions when None). The config's extra pairs, such as the same setting
    under two seeds, play every question, since they measure the judge's noise.

    :param config: run config
    :param questions: questions to draw from
    :param turns: turns to judge
    :param per_pair: questions per main pair, None for all
    :return: data frame with question_id, turn, first and second
    """
    main_pairs = lautils.all_pairs(get_main_contestants(config))
    extra_pairs = [tuple(p) for p in config.get("extra_pairs", [])]
    question_ids = questions["question_id"].unique()
    if per_pair:
        main = lautils.schedule_matches(questions, main_pairs, per_pair=per_pair, turns=turns, seed=config["seed"])
    else:
        main = lautils.get_matches(question_ids, main_pairs, turns=turns)
    extra = lautils.get_matches(question_ids, extra_pairs, turns=turns)
    return pd.concat([main, extra], ignore_index=True)


def get_all_contestants(config: dict) -> List[str]:
    """
    List every contestant a bulk run generates: main and extra settings of every model.

    :param config: run config
    :return: contestant ids
    """
    return [
        lautils.make_contestant_id(c["model"], s)
        for c in config["contestants"]
        for s in {**c["settings"], **c.get("extra_settings", {})}
    ]


def get_questions(config: dict, per_category: Optional[int]) -> pd.DataFrame:
    """
    Load the MT-Bench questions, or the first few of each category for a pilot.

    :param config: run config
    :param per_category: questions per category, None for all 80
    :return: output of `lautils.load_mt_bench_questions()`
    """
    questions = lautils.load_mt_bench_questions(config["data_dir"])
    if per_category is not None:
        questions = lautils.select_questions(questions, per_category)
    return questions


def log_run(config: dict, step: str, clients: Dict[str, object], args: argparse.Namespace) -> None:
    """
    Append the config, the command and the server versions of one step to the run log.

    :param config: run config
    :param step: command name
    :param clients: label -> chat client
    :param args: parsed command-line arguments
    """
    entry = {
        "time": datetime.datetime.now().isoformat(timespec="seconds"),
        "step": step,
        "args": {k: v for k, v in vars(args).items() if k != "func"},
        "clients": {label: client.describe() for label, client in clients.items()},
        "config": config,
    }
    path = get_paths(config)["run_log"]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def run_probe(config: dict, args: argparse.Namespace) -> None:
    """
    Check that each server applies our sampler parameters, their "off" values and seeds.

    :param config: run config
    :param args: parsed command-line arguments
    """
    for entry in config["contestants"]:
        client = lautils.make_client(entry["client"])
        print(f"\n{entry['model']}: {client.describe()}")
        print(lautils.probe_client(client, {**entry["settings"], **entry.get("extra_settings", {})}).to_string(index=False))
        print(lautils.probe_parameters(client).to_string(index=False))
    judge = lautils.make_client(config["judge"]["client"])
    print(f"\nJudge {config['judge']['id']}: {judge.describe()}")
    print(lautils.probe_client(judge, {"greedy": lautils.GREEDY}).to_string(index=False))


def run_generate(config: dict, args: argparse.Namespace) -> None:
    """
    Generate the answers of every model at every setting, main and extra.

    :param config: run config
    :param args: parsed command-line arguments
    """
    questions = get_questions(config, args.per_category)
    path = get_paths(config)["answers"]
    for entry in config["contestants"]:
        client = lautils.make_client(entry["client"])
        log_run(config, "generate", {entry["model"]: client}, args)
        lautils.generate_answers(
            questions,
            client,
            path,
            model=entry["model"],
            settings={**entry["settings"], **entry.get("extra_settings", {})},
            source=config["source"],
            turns=args.turns or config["turns"],
            seed=config["seed"],
            max_tokens=config["max_tokens"],
            workers=args.workers or config.get("workers", 1),
        )
    print(lautils.summarize_answers(lautils.load_answers(path)).to_string())


def run_judge(config: dict, args: argparse.Namespace) -> None:
    """
    Judge the scheduled matches in both orders on the questions that have both answers, and write the vote log.

    :param config: run config
    :param args: parsed command-line arguments
    """
    paths = get_paths(config)
    bank = lautils.load_answers(paths["answers"])
    questions = get_questions(config, args.per_category)
    per_pair = args.per_pair if args.per_pair is not None else config["judge"].get("questions_per_pair")
    turns = args.turns or config["judge"].get("turns", config["turns"])
    matches = get_matches(config, questions, turns, per_pair or None)
    available = set(zip(bank["question_id"], bank["turn"], bank["contestant"]))
    ready = [
        all((q, t, c) in available for t in range(1, turn + 1) for c in (first, second))
        for q, turn, first, second in matches.itertuples(index=False)
    ]
    _LOG.info("%d of %d matches have both answers", sum(ready), len(matches))
    judge = lautils.make_client(config["judge"]["client"])
    log_run(config, "judge", {config["judge"]["id"]: judge}, args)
    judgments = lautils.judge_matches(
        bank,
        matches[pd.Series(ready, index=matches.index, dtype=bool)],
        judge,
        paths["judgments"],
        judge_id=config["judge"]["id"],
        prompts=lautils.load_judge_prompts(config["data_dir"]),
        references=lautils.load_reference_answers(config["data_dir"]),
        source=config["source"],
        max_tokens=config["judge"]["max_tokens"],
        retry_errors=args.retry_errors,
        workers=args.workers or config.get("workers", 1),
    )
    lautils.judgments_to_votes(judgments, bank).to_csv(paths["votes"], index=False)
    print(lautils.summarize_judgments(judgments).to_string(index=False))


def run_export(config: dict, args: argparse.Namespace) -> None:
    """
    Report the responses still missing and write every response to the response store.

    :param config: run config
    :param args: parsed command-line arguments
    """
    answers = lautils.load_answers(get_paths(config)["answers"])
    questions = lautils.load_mt_bench_questions(config["data_dir"])
    coverage = lautils.check_coverage(answers, get_all_contestants(config), questions["question_id"].unique(), config["turns"])
    print(
        f"{int(coverage['present'].sum())} of {int(coverage['expected'].sum())} responses present, "
        f"{int(coverage['cut'].sum())} stopped at the token limit"
    )
    missing = coverage[coverage["missing"] > 0]
    if not missing.empty:
        print("Still missing (run generate again):")
        print(missing.to_string(index=False))
    path = lautils.save_responses(answers, config["store"])
    print(f"Wrote {len(answers)} responses to {path} ({os.path.getsize(path) / 1e6:.1f} MB)")


def run_summary(config: dict, args: argparse.Namespace) -> None:
    """
    Print answer lengths, judge diagnostics and a first leaderboard of the main contestants.

    :param config: run config
    :param args: parsed command-line arguments
    """
    paths = get_paths(config)
    bank = lautils.load_answers(paths["answers"])
    print(lautils.summarize_answers(bank).to_string())
    judgments = lautils.load_judgments(paths["judgments"])
    if judgments.empty:
        return
    print("\n" + lautils.summarize_judgments(judgments).to_string(index=False))
    votes = lautils.judgments_to_votes(judgments, bank)
    main = set(get_main_contestants(config))
    votes = votes[votes["contestant_a"].isin(main) & votes["contestant_b"].isin(main)]
    for turn, per_turn in votes.groupby("turn"):
        print(f"\nRatings from both orders, turn {turn} ({len(per_turn)} votes)")
        print(lautils.fit_bradley_terry(per_turn).round(1).to_string())


def run_calibrate(config: dict, args: argparse.Namespace) -> None:
    """
    Judge a sample of MT-Bench items the experts voted on and compare agreement with GPT-4's.

    Both judges are scored on the same items, with the two orders of our judge
    merged the way FastChat merged GPT-4's.

    :param config: run config
    :param args: parsed command-line arguments
    """
    raw = lautils.load_mt_bench(config["data_dir"])
    bank = lautils.build_answer_bank(raw)
    votes = lautils.build_vote_log(raw)
    experts = lautils.select_group(votes, "expert")
    matches = lautils.matches_from_votes(experts, n_items=args.items, seed=config["seed"])
    judge = lautils.make_client(config["judge"]["client"])
    log_run(config, "calibrate", {config["judge"]["id"]: judge}, args)
    judgments = lautils.judge_matches(
        bank,
        matches,
        judge,
        get_paths(config)["calibration"],
        judge_id=config["judge"]["id"],
        prompts=lautils.load_judge_prompts(config["data_dir"]),
        references=lautils.load_reference_answers(config["data_dir"]),
        source="mt_bench",
        max_tokens=config["judge"]["max_tokens"],
        retry_errors=args.retry_errors,
    )
    print(lautils.summarize_judgments(judgments).to_string(index=False))
    judge_votes = lautils.combine_orders(lautils.judgments_to_votes(judgments, bank))
    items = judge_votes[lautils.ITEM_COLUMNS].drop_duplicates()
    gpt4 = lautils.select_group(votes, "gpt4_pair").merge(items, on=lautils.ITEM_COLUMNS)
    table = lautils.agreement_table(
        {
            f"{config['judge']['id']} vs. experts": lautils.match_votes(experts, judge_votes),
            "GPT-4 judge vs. experts": lautils.match_votes(experts, gpt4),
        },
        seed=config["seed"],
    )
    print(f"\nAgreement with the experts on the same {len(items)} items")
    print(table.round(3).to_string(index=False))


def _parse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=hparser.CustomHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, func in (
        ("probe", run_probe),
        ("generate", run_generate),
        ("export", run_export),
        ("judge", run_judge),
        ("summary", run_summary),
        ("calibrate", run_calibrate),
    ):
        command = commands.add_parser(
            name,
            help=func.__doc__.strip().splitlines()[0],
            formatter_class=hparser.CustomHelpFormatter,
        )
        command.add_argument("--config", default="configs/phase_b.json", help="Run config")
        command.add_argument(
            "--base_url",
            default=None,
            help="Server address for every client, e.g. http://host.docker.internal:11434",
        )
        if name in ("generate", "judge"):
            command.add_argument("--per_category", type=int, default=None, help="Only the first N questions of each category")
            command.add_argument("--turns", type=int, nargs="+", default=None, help="Turns to run instead of the config's")
        if name in ("generate", "judge"):
            command.add_argument("--workers", type=int, default=None, help="Requests sent at the same time instead of the config's")
        if name == "judge":
            command.add_argument("--per_pair", type=int, default=None, help="Questions per pair instead of the config's; 0 for all")
        if name in ("judge", "calibrate"):
            command.add_argument("--retry_errors", action="store_true", help="Judge again the matches with no verdict")
        if name == "calibrate":
            command.add_argument("--items", type=int, default=300, help="Expert-voted items to judge, in both orders")
        hparser.add_verbosity_arg(command)
        command.set_defaults(func=func)
    return parser


def _main(parser: argparse.ArgumentParser) -> None:
    args = parser.parse_args()
    hdbg.init_logger(verbosity=args.log_level, use_exec_path=True)
    config = load_config(args.config, base_url=args.base_url)
    args.func(config, args)


if __name__ == "__main__":
    _main(_parse())
