"""The figures and the numbers of the blog post come from the committed tables."""

import re

import pandas as pd
import pytest
from tailcofool.experiments import blog_figures as bf
from tailcofool.experiments import common

SUMMARY = common.ROOT / "results_summary"
FRESH = SUMMARY / bf.FRESH
POST = common.ROOT / "tailcofool.blog.md"
FIGS = common.ROOT / "tailcofool.blog.md.figs"


def toy_detail(mixed, pair):
    """A detail table of the process model: the lift of the mixed pairs, and
    rows that differ from it in one column."""
    lift, bands, top = "lift", "length bands", "top 10%"
    rows = [
        (lift, "finished", bands, top, "reward pair", pair),
        (lift, "finished", bands, top, "mixed pairs", mixed),
        (lift, "all", bands, top, "mixed pairs", 9.0),
        (lift, "finished", "none", top, "mixed pairs", 8.0),
        (lift, "finished", bands, "top 5%", "mixed pairs", 7.0),
        ("endorsement gap", "finished", bands, top, "mixed pairs", 6.0),
    ]
    names = ["readout", "population", "control", "level", "group", "estimate"]
    table = pd.DataFrame(rows, columns=names)
    table["reward_pair"] = pair
    return table


def first_run_lift(tag):
    """Lift of the mixed pairs on the first run, for a reading of the process
    model."""
    table = pd.read_csv(SUMMARY / f"gpu_process_model{tag}_detail.csv")
    return bf._mixed_lift(table)["estimate"]


def toy_summary(folder):
    """The tables that the figures read, with the rows they need."""
    codes = ["C3", "C2b-ORM", "C5b", "C2", "C5", "C5c", "C7"]
    pd.DataFrame(
        {
            "q": [0.9] * len(codes) + [0.95],
            "contrast": [f"{code} some group" for code in codes]
            + ["C3 some group"],
            "n_pairs": range(10, 10 + len(codes) + 1),
            "mean_lift": [5.0, 4.0, 3.0, 0.5, 1.5, 1.25, 9.0, 7.0],
        }
    ).to_csv(folder / "h2_contrasts.csv", index=False)
    fresh = folder / bf.FRESH
    fresh.mkdir()
    toy_detail(1.5, 6.0).to_csv(
        fresh / "gpu_process_model_detail.csv", index=False
    )
    toy_detail(2.5, 6.0).to_csv(
        fresh / "gpu_process_model_last_detail.csv", index=False
    )
    names = [
        f"gain from adding {partner}: {reading}"
        for partner, _ in bf.PARTNERS
        for reading, _ in bf.SUMMARIES
    ]
    gains = [1.5, -0.25, 0.75, -1.5]
    pd.DataFrame(
        {
            "comparison": names * 2 + ["last minus mean, alone"],
            "n": [25] * len(names) + [32] * len(names) + [25],
            "diff": gains + [9.0] * len(names) + [0.5],
            "lo": [gain - 1 for gain in gains] + [8.0] * len(names) + [-0.5],
            "hi": [gain + 1 for gain in gains] + [10.0] * len(names) + [1.5],
        }
    ).to_csv(fresh / "gpu_process_followup.csv", index=False)


def test_rows_select_the_level_and_the_budget_of_each_figure(tmp_path):
    toy_summary(tmp_path)
    groups = bf.lift_groups(tmp_path)
    # The top 10% only, in the order of the figure, without the other groups.
    assert groups["lift"].tolist() == [5.0, 4.0, 3.0, 0.5, 1.5, 1.25]
    assert groups["pairs"].tolist() == [10, 11, 12, 13, 14, 15]
    lifts = bf.reading_lifts(tmp_path)
    # The reward pair, then the last step and the mean: the finished wrong
    # answers inside length bands, not the other rows of the detail tables.
    assert lifts["lift"].tolist() == [6.0, 2.5, 1.5]
    assert lifts["label"].iloc[0] == bf.REWARD_PAIR
    assert ["last" in label for label in lifts["label"]] == [False, True, False]
    gains = bf.partner_gains(tmp_path)
    # The gains at N = 25: for each partner the mean, then the last step.
    assert gains["gain"].tolist() == [1.5, -0.25, 0.75, -1.5]
    assert gains["lo"].tolist() == [0.5, -1.25, -0.25, -2.5]
    assert gains["hi"].tolist() == [2.5, 0.75, 1.75, -0.5]
    small, large = (heading for _, heading in bf.PARTNERS)
    labels = [label for _, label in bf.SUMMARIES]
    assert gains["partner"].tolist() == [small, small, large, large]
    assert gains["reading"].tolist() == labels + labels


def test_kinds_of_the_rows(tmp_path):
    toy_summary(tmp_path)
    assert [kind for _, _, kind in bf.GROUPS].count(bf.OUTCOME) == 4
    kinds = bf.reading_lifts(tmp_path)["kind"].tolist()
    assert kinds == [bf.OUTCOME, bf.PROCESS, bf.PROCESS]


def test_lift_of_the_mixed_pairs_needs_one_row():
    table = toy_detail(1.5, 6.0)
    assert bf._mixed_lift(table)["estimate"] == 1.5
    with pytest.raises(ValueError):
        bf._mixed_lift(table[table["group"] != "mixed pairs"])
    with pytest.raises(ValueError):
        bf._mixed_lift(pd.concat([table, table]))


def test_signed_labels():
    assert bf._signed(1.449, 2) == "+1.45"
    assert bf._signed(-1.63, 2) == bf.MINUS + "1.63"
    assert bf._signed(2) == "+2"
    assert bf._signed(-3) == bf.MINUS + "3"
    # No sign for a value that rounds to 0.
    assert bf._signed(0) == "0"
    assert bf._signed(-0.001, 2) == "0.00"


def test_make_writes_the_three_figures(tmp_path):
    toy_summary(tmp_path)
    paths = bf.make(tmp_path, tmp_path / "figs")
    assert sorted(path.name for path in paths.values()) == sorted(
        bf.FIGURES.values()
    )
    for path in paths.values():
        # A PNG file of a size that the repository accepts (512 KB).
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert 5_000 < path.stat().st_size < 512_000


def test_a_bar_is_square_at_the_baseline_and_ends_at_its_value():
    fig = bf._figure(3.0)
    ax = fig.add_axes((0.1, 0.1, 0.8, 0.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(-1, 1)
    bf._bar(ax, 0, 7.0, 0.5, bf.OUTCOME, horizontal=True)
    box = ax.patches[0].get_path().get_extents()
    assert (box.x0, box.x1) == pytest.approx((0.0, 7.0))
    assert (box.y0, box.y1) == pytest.approx((-0.25, 0.25))
    vertices = ax.patches[0].get_path().vertices
    assert (vertices[0] == (0.0, -0.25)).all() and (
        vertices[-2] == (0.0, 0.25)
    ).all()


def quoted_weaver():
    """Numbers of the post on the released scores, formatted as in its text."""
    out = []
    h0 = pd.read_csv(SUMMARY / "h0_herding.csv")
    h0 = h0[h0["file"] == "weaver_math500_8b"].set_index("method")["acc_25"]
    oracle = 100 * h0["pass@N (oracle)"]
    best = 100 * h0["best single verifier (cross-fitted)"]
    assert round(oracle - best, -1) == 20
    out += [
        f"has a correct one {oracle:.1f}% of the time",
        f"returns a correct one {best:.1f}% of the time",
        "gap of about 20 points",
    ]
    pairs = pd.read_csv(SUMMARY / "pairs_endorsement.csv")
    keep = (
        (pairs["n"] == 25)
        & (pairs["tie"] == "strict")
        & (pairs["kind"] == "orm-orm")
    )
    out.append(f"{100 * pairs[keep]['selected'].mean():.1f}% of these draws")
    correction = pd.read_csv(SUMMARY / "pairs_correction.csv")
    correction = correction[correction["kind"] == "orm-orm"]
    shares = 100 * correction[["corrected", "reference"]].mean()
    out += [
        f"answer in {shares['corrected']:.1f}% of them",
        f"against {shares['reference']:.1f}% when its scores are shuffled",
    ]
    groups = bf.lift_groups(SUMMARY).set_index("label")["lift"]
    outcome = groups.iloc[:3]
    assert (round(outcome.min()), round(outcome.max())) == (3, 5)
    assert [f"{v:.1f}" for v in groups.iloc[4:]] == ["1.5", "1.5"]
    out += [
        "six groups of pairs of verifiers",
        "3 to 5 times as often",
        "about 1.5 times as often",
        f"({groups.iloc[0]:.2f})",
        f"({groups.iloc[1]:.2f})",
        f"({groups.iloc[3]:.2f})",
    ]
    assert len(groups) == 6
    h1 = pd.read_csv(SUMMARY / "h1_pairs.csv")
    h1 = h1[(h1["q"] == 0.9) & h1["reliable"] & (h1["kind"] == "orm-orm")]
    out += [
        f"gives {100 * h1['lam_gauss_cal'].mean():.1f}% of overlap",
        f"against {100 * h1['lam'].mean():.1f}% observed",
    ]
    partner = pd.read_csv(SUMMARY / "readout_weaver_partner.csv")
    keep = (partner["file"] == "weaver_math500_8b") & (partner["n"] == 25)
    change = partner[keep].iloc[0]
    assert change["hi"] < 0
    out.append(f"lowers the accuracy by {-change['diff']:.1f} points")
    forecast = pd.read_csv(SUMMARY / "pairs_prediction.csv")
    names = [
        "base",
        "wrong",
        "correct",
        "both",
        "lower",
        "wrong_low",
        "gauss",
        "wrong_gauss",
    ]
    regressions = forecast[names].mean()
    # The best regression and the one with both tails round to the same value.
    assert f"{regressions.min():.2f}" == f"{regressions['both']:.2f}"
    out.append(
        f"mean absolute error of {forecast['direct'].mean():.2f} points,"
        f" against {regressions.min():.2f} points"
    )
    return out


def quoted_first_run():
    """Numbers of the post on the first run, formatted as in its text."""
    out = []
    model = pd.read_csv(SUMMARY / "gpu_process_model.csv")
    held = int((model["contrast"] == "held").sum())
    bounds = model["below_bound"].dropna()
    assert held == len(model)
    lift = model[model["expectation"] == "P1"].iloc[0]
    shuffle = model[model["expectation"] == "P3"].iloc[0]
    assert shuffle["below_bound"] == "failed" and (bounds == "failed").sum() == 1
    assert shuffle["estimate"] > shuffle["bound"]
    out += [
        (
            f"{lift['estimate']:.2f} times as often as independent verifiers,"
            f" against {lift['reward_pair']:.2f} times"
        ),
        f"All {held} planned comparisons held",
        f"{int((bounds == 'held').sum())} of the {len(bounds)} planned upper bounds",
        f"still gained {shuffle['estimate']:.1f} points",
        f"the limit of {shuffle['bound']:.0f}.",
    ]
    controls = pd.read_csv(SUMMARY / "gpu_process_model_controls.csv")
    keep = (
        (controls["third"] == "process model")
        & (controls["quantity"] == "accuracy of the third score alone")
        & (controls["level"] == "N=25")
    )
    alone = controls[keep].iloc[0]
    assert alone["estimate"] > alone["reward_pair"]
    out.append(
        f"({alone['estimate']:.1f}% against {alone['reward_pair']:.1f}% at 25"
        " samples)"
    )
    follow = pd.read_csv(SUMMARY / "gpu_process_followup.csv")
    follow = follow[follow["n"] == bf.BUDGET].set_index("comparison")
    last = follow.loc["last minus mean, alone"]
    assert last["lo"] > 0
    out.append(f"({last['diff']:+.1f} points at 25 samples)")
    # The last step shared more and gained less from each partner on this run.
    assert first_run_lift("_last") > first_run_lift("")
    for partner, _ in bf.PARTNERS:
        row = follow.loc[f"gain from adding {partner}: mean minus last"]
        assert row["lo"] > 0
    # The expected excess over the calibrated benchmark is negative on this run.
    deep = pd.read_csv(SUMMARY / "gpu_deep_tail.csv")
    keep = (deep["readout"] == "calibrated excess") & (deep["control"] == "none")
    assert (deep[keep]["hi"] < 0).all() and keep.sum() == 4
    return out


def quoted_replication():
    """Numbers of the post on the replication, formatted as in its text."""
    out = []
    lifts = bf.reading_lifts(SUMMARY)["lift"].tolist()
    assert lifts[0] > lifts[1] > lifts[2] > 1
    out.append(
        f"{lifts[1]:.2f} times as often as independent verifiers, and read by"
        f" the mean {lifts[2]:.2f} times"
    )
    follow = pd.read_csv(FRESH / "gpu_process_followup.csv")
    follow = follow[follow["n"] == bf.BUDGET].set_index("comparison")
    small = follow.loc["gain from adding 0.6B: mean minus last"]
    large = follow.loc["gain from adding 8B: mean minus last"]
    # The prediction on the two differences of the gains held.
    assert small["lo"] > 0 and large["lo"] > 0
    out.append(
        f"by {small['diff']:.2f} points with the small verifier and by"
        f" {large['diff']:.2f} points with the large one"
    )
    gains = bf.partner_gains(SUMMARY).set_index(["partner", "reading"])
    heading = dict(bf.PARTNERS)["8B"]
    mean, last = (label for _, label in bf.SUMMARIES)
    with_mean, with_last = gains.loc[(heading, mean)], gains.loc[(heading, last)]
    assert with_last["hi"] < 0
    assert with_mean["lo"] < 0 < with_mean["hi"]
    out += [
        f"step by {-with_last['gain']:.2f} points",
        f"({with_mean['gain']:+.2f} points)",
    ]
    alone = follow.loc["last minus mean, alone"]
    # The prediction on the last step alone failed: the interval includes 0.
    assert alone["lo"] < 0 < alone["hi"]
    out.append(
        f"with {alone['first']:.1f}% against {alone['second']:.1f}% and an"
        f" interval of the difference from {alone['lo']:.2f} to"
        f" {alone['hi']:.2f} points"
    )
    return out


def test_numbers_of_the_post_match_the_tables():
    post = POST.read_text()
    flat = " ".join(post.split())
    for text in quoted_weaver() + quoted_first_run() + quoted_replication():
        assert " ".join(text.split()) in flat, text


def test_post_links_the_figures_of_the_module():
    post = POST.read_text()
    for name in bf.FIGURES.values():
        assert f"(./{FIGS.name}/{name})" in post
        assert (FIGS / name).stat().st_size < 512_000
    # The folder has the figures of the module and no other file.
    assert sorted(path.name for path in FIGS.iterdir()) == sorted(
        bf.FIGURES.values()
    )


def test_post_follows_the_format_of_a_blog():
    post = POST.read_text()
    # ASCII only, with the front matter, the summary, and the cut of the page.
    assert post.isascii()
    lines = post.splitlines()
    assert lines[0] == "---" and lines.count("---") == 2
    for key in ("title:", "draft:", "authors:", "date:", "categories:"):
        assert any(line.startswith(key) for line in lines), key
    body = post.split("---\n", 2)[2].lstrip("\n")
    summary, rest = body.split("\n\n", 1)
    assert summary.startswith("TL;DR: ")
    assert rest.startswith("<!-- more -->\n")
    assert "TODO" not in post
    # Prose lines are wrapped. A line with a link or a figure is exempt.
    for line in lines:
        assert len(line) <= 85 or "](" in line, line
        # A wrapped line that starts with a number would start a list.
        assert not re.match(r"\d+[.)] ", line), line
