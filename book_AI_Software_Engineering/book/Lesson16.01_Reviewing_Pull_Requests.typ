// git_hash=e5d3105dc-i0r timestamp=20261228_164537
// Import AIMA style formatting and macros.
#import "/helpers_root/dev_scripts_helpers/typst/aima_style.typ": (
  aima-style, algorithm, chapter, glossary, styled-table,
)
// Import the custom citation/bibliography system.
#import "/helpers_root/dev_scripts_helpers/typst/umd_references.typ": (
  cite, references,
)

// Document metadata
#set document(
  title: "Lesson 16.01: Reviewing Pull Requests",
  author: "AI Software Engineering",
)

// Apply the AIMA document template (page/text/heading set + show rules).
#show: aima-style

#chapter("Lesson 16.01: Reviewing Pull Requests")

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:7 '* Roadmap'
// Slide: Roadmap
#strong[Roadmap]

Code review matters more when AI writes the code. Agents produce correct-looking
functions faster than a person can read them, and the defects they introduce are
subtle: plausible variable names hiding wrong logic, confident docstrings
masking missing edge cases. Speed makes review the bottleneck, not writing. This
chapter lays out a system for handling that bottleneck without wasting human
attention on problems a machine can catch first.

The system rests on three ideas. First, a pull request should pass a series of
#emph[pre-review gates] before any person looks at it: automated checks (lints,
type checks, tests, build), an author self-review, and anti-gaming safeguards
that prevent an agent from quietly disabling the checks it fails. Second, the
things a reviewer looks for form a #emph[review hierarchy] of eight levels, from
low-level formatting at the bottom to high-level problem fit at the top. Tools
handle the bottom levels; people concentrate on the top. Third, the review
itself follows a concrete #emph[workflow]: describe the PR, order the review
queue, write comments that say what is wrong and why, and address feedback with
small, isolated commits rather than large rebases.

The chapter also covers the practical tooling around these ideas. It surveys
AI-powered reviewer tools, what they reliably catch (style violations, simple
bugs, missing tests), what they miss (architectural drift, subtle correctness
issues, whether the feature should exist at all), what they cost, and how to
choose among them. It explains how to encode a repository's own rules and
conventions into reviewer prompts that improve with each pull request. It walks
through setting up automated review as a CI step, including its failure modes
and the question of whether a failing AI review should block a merge. Finally,
it draws the line that remains: the judgment calls only a human reviewer can
make, and who holds the authority to approve and merge.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:26 '# Why Review Matters With AI Agents'
// Slide: Why Review Matters With AI Agents
#strong[Why Review Matters With AI Agents]

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:28 '* Review Is the New Bottleneck'
// Slide: Review Is the New Bottleneck
#strong[Review Is the New Bottleneck]

Reviewing other people's code is usually not fun. An agent can open a pull
request in minutes, but a human reviewer still reads it line by line. The
process is time-consuming and tedious, and a tired reviewer is more likely to
approve something that merely looks right without catching subtle issues.

The reviewer can be the first person who truly understands a change. When a
human author writes code, they already understand it before the PR opens; their
own mental model carries context that the diff alone does not convey. When an
agent writes the code instead, no such author exists, unless a person reads the
draft carefully before it goes out for review. This makes the review itself even
more critical: the reviewer may be building the first real understanding of what
the code does and why.

If a reviewer finds something confusing, later readers will be confused too.
What seems obvious to the person who wrote (or generated) the code is often
opaque to someone encountering it for the first time. The original author is
also a "later reader," because a year from now they will have forgotten the
context that made it clear at the time.

So where should a team spend its limited hours of human attention? The answer is
to let machines remove everything they can from a pull request: formatting,
linting, type checks, test coverage, style conformance: so that people read only
what genuinely needs judgment. Automated tooling handles the mechanical layer;
human reviewers focus on design decisions, correctness arguments, and the parts
of a change that require real understanding.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:49 '* Why Teams Review Code'
// Slide: Why Teams Review Code
#strong[Why Teams Review Code]

A team reviews code to build a better product, since fresh eyes catch bugs the
author misses; to spread knowledge of the code base so no single person becomes
a bottleneck; and to learn from each other's design instincts and idioms.

A pull request that is ready to merge meets several criteria, drawn from
Google's engineering practices. It is well designed and no more complex than it
needs to be. It serves the users of the code, not just the author's convenience.
It does not build features speculatively for a possible future need. It includes
well-designed tests. It uses clear names, and its comments explain #emph[why] a
decision was made, not #emph[what] the code already says. It is properly
documented and consistent with the team's style guide.

When an AI coding agent is involved, the last two goals shift in an important
way. An agent does not remember a review the way a human teammate does: any
lesson learned in one review is forgotten by the next session unless it is
captured in a persistent rule file. The author, too, must actively learn the
code the agent produces, not only the reviewer; with a human-only team, the
author already understands the code because they wrote it, but an agent-authored
change can land without anyone on the team fully understanding it unless the
author makes a deliberate effort to read and internalize it.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:70 '* How AI-Written PRs Differ'
// Slide: How AI-Written PRs Differ
#strong[How AI-Written PRs Differ]

Reviewers have long relied on surface quality as a proxy for the care behind a
piece of code: clean formatting, consistent naming, and grammatically correct
comments all signal that the author thought carefully about the work.
AI-generated code disrupts this heuristic. As @tab:howaiwrittenprsdiffer
illustrates, an AI-written pull request typically arrives with polished style,
few syntactic bugs, and coherent-looking structure, yet it can still contain
logical errors, misunderstand the repository's conventions, or quietly drift
from the intended design.

#figure(
  styled-table(
    headers: ("Property", "Human-written PR", "AI-written PR"),
    rows: (
      ("Style and names", "Vary with the author", "Usually clean"),
      ("Bugs", "Often look like mistakes", "Look plausible"),
      (
        "Design",
        "Debated while the code is written",
        "Drifts quietly, one PR at a time",
      ),
      ("Size", "Limited by typing speed", "Grows at no cost to the author"),
      (
        "Author's knowledge",
        "Comes from writing the code",
        "Must be built by reading the code",
      ),
    ),
  ),
  caption: [What changes for the reviewer when an agent writes the code],
  kind: "table",
  supplement: [Table.],
  placement: auto,
) <tab:howaiwrittenprsdiffer>

The core difficulty is that a reviewer who sees a clean diff may unconsciously
lower their guard, assuming the author already sweated the details. With
human-written code, messy formatting or a misspelled variable name is a useful
early warning that the author rushed; with AI-written code, that warning never
fires. The surface is clean even when the logic is wrong.

The practical remedy is to treat every AI-generated contribution as a
#strong[first draft], not a finished product. The author is responsible for
revising that draft: verifying its correctness, aligning it with the
repository's idioms and architectural patterns, and removing any choices that
look plausible but do not fit the codebase. Pasting raw AI output into a pull
request and immediately requesting review is not acceptable, because it shifts
the entire burden of understanding and validating the code onto the reviewer,
who lacks the context the author had when prompting the model.

Polish is not evidence of correctness. A well-formatted function can still
compute the wrong result, violate an invariant the rest of the system depends
on, or introduce a subtle concurrency bug that no linter will catch. The
author's job is to close the gap between "looks right" and "is right" before the
code ever reaches a reviewer's screen.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:102 '* Running Example: An Open Redirect in `shortlink`'
// Slide: Running Example: An Open Redirect in `shortlink`
#strong[Running Example: An Open Redirect in `shortlink`]

`shortlink` is an HTTP service that maps a short code to a full URL. A user
submits a URL, the service stores it under a generated (or custom) short code,
and anyone who later visits that code gets redirected to the original
destination. In a typical workflow an agent opens PR #42, titled "Add custom
aliases," and all the tests pass with a clean linter report. Everything looks
ready to merge.

An #strong[open redirect] is a vulnerability in which a service sends a visitor
to a URL that an attacker controls, with no validation on the target. The
`shortlink` code illustrates the problem: `req.url` is stored and served back
without any check on its scheme or domain. An attacker can submit a
`javascript:` URI, a `file:` path, or a phishing domain, and the service will
happily redirect every visitor there. The goal of this running example is to
catch exactly this kind of flaw during code review, before the pull request is
merged.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:152 '# Pre-Review Gates'
// Slide: Pre-Review Gates
#strong[Pre-Review Gates]

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:154 '* Gates Before a Human Looks'
// Slide: Gates Before a Human Looks
#strong[Gates Before a Human Looks]

A #strong[pre-review gate] is any check that a pull request must pass before it
consumes a human reviewer's time. The core principle is simple: a defect that a
gate can find must never reach a reviewer. Gates come in three varieties.
#emph[Automated gates] are tool-driven decisions with no subjective judgment
involved: linters, type checkers, test suites, and compilation checks all fall
here. #emph[Author gates] ask the PR author to read their own diff the way a
reviewer would, catching structural issues, missing tests, or unclear commit
messages before anyone else has to. #emph[Anti-gaming gates] verify that nobody
weakened the checks themselves to force a green status: disabling a linter rule
inline, skipping a slow test suite, or lowering a coverage threshold all count
as gaming, and a dedicated gate watches for it.

As a concrete example, one skill bundles the automated gates into a single
command (`/github_pr.get_ready_to_merge 42`) that runs every tool check and
fixes what fails, so the author never manually re-runs each linter in sequence.
@fig:gatesbeforeahumanlooks illustrates the full flow: tools (shown in blue),
the author (rose), and an AI assistant (teal) each inspect the PR (orange)
through their own lens before the reviewer (rose) ever opens the diff. Only
after all three layers pass does the PR enter the review queue.

// rendered_images:begin
// ```graphviz[width=50%]
// digraph Gates {
//     bgcolor="transparent";
//     pad="0.10";
//     splines=spline;
//     nodesep=0.40;
//     ranksep=0.28;
//     rankdir=TB;
// 
//     node [shape=box, style="rounded,filled", penwidth=1.6,
//           fontname="Helvetica", fontsize=11, margin="0.12,0.07",
//           height=0.36, width=1.5];
//     edge [color="#A3B1C0", penwidth=1.3, arrowhead=vee, arrowsize=0.75,
//           fontname="Helvetica", fontsize=10, fontcolor="#7B8794"];
// 
//     // change : orange | tool : blue | AI : teal | human : rose
// 
//     PR    [label="PR opened",
//            fillcolor="#FBEBD4", color="#D9A85F", fontcolor="#6B4517"];
//     Auto  [label="Automated gates",
//            fillcolor="#D3E3F3", color="#7CA6CE", fontcolor="#1F4E79"];
//     Game  [label="Anti-gaming gates",
//            fillcolor="#D3E3F3", color="#7CA6CE", fontcolor="#1F4E79"];
//     Auth  [label="Author gates",
//            fillcolor="#F6E1E8", color="#D98CA8", fontcolor="#6B2A44"];
//     AI    [label="AI review",
//            fillcolor="#B7DDD0", color="#6FA890", fontcolor="#1F4E39"];
//     Human [label="Human review", penwidth=2.4,
//            fillcolor="#F6E1E8", color="#D98CA8", fontcolor="#6B2A44"];
// 
//     PR -> Auto -> Game -> Auth -> AI -> Human;
// }
// ```
// label=fig:gatesbeforeahumanlooks
// caption=Tools (blue), the author (rose), and an AI (teal) check a PR (orange) before the reviewer (rose)
// rendered_images:end
// render_images:begin
#figure(
  image(
    "Lesson16.01_Reviewing_Pull_Requests.typ.figs/Lesson16.01_Reviewing_Pull_Requests.1.png",
    width: 50%,
  ),
  caption: [Tools (blue), the author (rose), and an AI (teal) check a PR (orange) before the reviewer (rose)],
  kind: "figure",
  supplement: [Fig.],
  placement: auto,
) <fig:gatesbeforeahumanlooks>
// render_images:end

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:216 '* Automated Gates'
// Slide: Automated Gates
#strong[Automated Gates]

Every pull request must pass a fixed sequence of automated gates before it can
merge. @tab:automatedgates lists each gate alongside the question it answers and
a concrete example of what it checks.

#figure(
  styled-table(
    headers: ("Gate", "Question it answers", "Example"),
    rows: (
      (
        "Lint and format",
        "Does the code follow the style?",
        "Linter, pre-commit hooks",
      ),
      ("Types", "Do the calls match the signatures?", raw("pyright")),
      (
        "Affected tests",
        "Does the changed code work?",
        raw("pytest <TEST_NAMES>"),
      ),
      (
        "All tests in CI",
        "Did the change break something else?",
        "GitHub Actions",
      ),
      ("Coverage", "Is the new code executed by a test?", raw("pytest-cov")),
      (
        "Security scan",
        "Does the code match a known unsafe pattern?",
        raw("bandit"),
      ),
    ),
  ),
  caption: [Automated gates, from the fastest to the slowest feedback],
  kind: "table",
  supplement: [Table.],
  placement: auto,
) <tab:automatedgates>

The procedure for working through these gates is straightforward: run the full
suite, find the first gate that fails, fix it, and start the entire sequence
again from the top. Repeat until every gate passes in a single clean run.
Starting over each time matters because a fix for one gate can break a
previously passing gate; only an end-to-end green run proves the change is truly
ready.

A red check is acceptable only when you can point to a specific, documented
reason. Two cases qualify: the test already fails on `master` (so the failure
predates your change and is not yours to fix in this PR), or the linter itself
has a known bug that is tracked in an open issue. In either case, note the
reason explicitly in the PR description so reviewers do not waste time
investigating a failure you have already triaged.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:246 '* Author Gates'
// Slide: Author Gates
#strong[Author Gates]

Before requesting a review, every author should walk through a short checklist.
First, check the #strong[scope]: the pull request should serve one purpose and
touch at most 400 lines of non-test code. Second, read the #emph[Files changed]
tab end to end. There should be no unintended change, no debug leftover, and no
temporary file. Third, be ready to explain #emph[every line], including lines
that an agent wrote. Fourth, test a #emph[fresh clone] of the branch to catch
uncommitted files. Fifth, request an #emph[AI review] and handle its comments
before a human ever sees the PR.

For instance, the fresh-clone gate for PR \#42 looks like this:

```bash
> git clone --branch <BRANCH> <REPO_URL> /tmp/pr42
> cd /tmp/pr42 && pytest
```

Running the test suite from a clean checkout surfaces any file you forgot to
commit, any hard-coded local path, or any implicit dependency on your working
tree that the CI environment will not have.

One common pitfall is mixing moved code and changed code in the same pull
request. When a reviewer sees a block disappear from one file and reappear in
another with small edits, they cannot tell what simply moved from what actually
changed. Split the move into its own commit (or its own PR) so each diff is
unambiguous.

Finally, "the AI wrote it" is never an acceptable answer to a reviewer's
question. If you cannot explain why a line exists and what it does, you are not
ready to send the PR. Treat agent-generated code exactly like code you typed
yourself: own it, understand it, and defend it during review.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:271 '* A PR Description That Carries Evidence'
// Slide: A PR Description That Carries Evidence
#strong[A PR Description That Carries Evidence]

A claim like "all tests pass" gives a reviewer nothing to verify. Without
concrete evidence, the reviewer must either trust the author blindly or re-run
everything themselves, neither of which scales.

The solution is a pull request template with fixed sections that force the
author to be specific. The #emph[What] section states the change in one or two
lines. #emph[Why] links it to a motivation: an issue, a bug report, a user
request. #emph[How it works] sketches the mechanism briefly enough that a
reviewer knows where to look. #emph[Decisions] calls out every choice that is
not obvious, so reviewers can focus their attention on the judgment calls rather
than hunting for them. #emph[Evidence] is the most important section: it names
the tests that were run, the exact command, and the counts before and after ("41
passed before, 47 after"). #emph[Not in this PR] lists what is deliberately
deferred, preventing a reviewer from filing comments about scope that the author
already considered. Finally, #emph[Questions for reviewers] directs attention to
the specific points where the author genuinely wants feedback.

Two practices deserve emphasis. First, an agent (or CI pipeline) runs the tests
and reports the real counts; it never invents a number. Fabricating "all 47
tests pass" when only 41 were run is worse than saying nothing, because it
actively misleads. Second, a good description says what was #emph[not] done or
tested. Stating "the stats endpoint is still open" tells a reviewer that the
omission is intentional and tracked, not forgotten. That single line prevents an
entire round of review comments.

Notice how every section of this template is short (most are one or two lines),
yet the reviewer immediately knows the scope, the motivation, the evidence, and
the remaining work.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:318 '* Anti-Gaming Gates'
// Slide: Anti-Gaming Gates
#strong[Anti-Gaming Gates]

A passing pull request is only as trustworthy as the checks it ran against. If
the same branch that introduces new code also weakens the gate that guards it, a
green status means nothing: the agent (or developer) has simply moved the
goalposts. The real review discipline is to inspect changes to the checks
themselves before looking at the code those checks are supposed to protect.

Three patterns signal that a gate has been gamed rather than genuinely
satisfied. First, #emph[skipped tests]: a newly added `skip`, `xfail` marker, or
an outright deleted test file means fewer assertions run against the new code.
Second, #emph[changed goldens]: when an expected-output file is updated to match
the program's current (possibly buggy) behavior, the snapshot test becomes a
rubber stamp. Third, #emph[lowered thresholds]: a coverage floor, a lint rule,
or a type-checking strictness setting quietly relaxed in the same branch lets
violations slip through that the previous configuration would have caught.

A few targeted `git` commands surface these patterns quickly. Running
`git diff --stat master...HEAD` against the CI configuration directories
(`.github/`, `pyproject.toml`, `pytest.ini`) reveals whether any gate
definitions changed at all. Diffing golden or outcome directories shows whether
expected outputs were rewritten. Grepping the unified diff for newly added lines
containing `skip`, `xfail`, `noqa`, or `ignore` highlights individual silencing
directives scattered across the codebase.

```bash
# Files that define the checks.
> git diff --stat master...HEAD -- .github/ pyproject.toml pytest.ini
# Golden files that changed.
> git diff --stat master...HEAD -- '*/outcomes/*'
# New lines that silence a check.
> git diff master...HEAD | grep -E '^\+.*(skip|xfail|noqa|ignore)'
```

None of this means a check can never change. A legitimate weakening has an
explicit justification in the PR description and a human reviewer who signs off
on it. The difference is transparency: a reasoned relaxation documented in the
review thread is engineering judgment; a quiet `xfail` buried in a 400-line diff
is evasion. #strong[Review every change to a gate before you review the code the
  gate protects]; that single habit catches the most dangerous class of
false-green PRs.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:342 '# Review Hierarchy'
// Slide: Review Hierarchy
#strong[Review Hierarchy]

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:344 '* Eight Levels of Review'
// Slide: Eight Levels of Review
#strong[Eight Levels of Review]

The code-review process is most effective when reviewers recognize that
different kinds of defects live at different levels of abstraction, and that
each level demands its own mindset and its own tools. @tab:eightlevelsofreview
lays out a hierarchy of review levels ordered from the cheapest to fix (top) to
the most expensive (bottom). A typo in a variable name costs almost nothing to
correct; a fundamental misunderstanding of the product requirements can
invalidate weeks of work.

#figure(
  styled-table(
    headers: ("Level", "What to check", "Caught by"),
    rows: (
      (
        "0: Lints and formatting",
        "Style, import order, unused variables, type errors",
        "Formatter, linter, type checker",
      ),
      (
        "1: Cosmetics",
        "Names, docstrings, comments, typos, dead code",
        "AI, with a quick human pass",
      ),
      (
        "2: Local readability",
        "Function length, duplication, idioms, reuse of helpers",
        "Reviewer, AI-assisted",
      ),
      (
        "3: Correctness",
        "Logic bugs, edge cases, error handling, concurrency",
        "Reviewer and tests",
      ),
      (
        "4: Testing",
        "Tests check behavior, cover edge cases, use few mocks",
        "Reviewer and coverage tools",
      ),
      (
        "5: API and design",
        "Interfaces, module boundaries, coupling, dependencies",
        "Senior reviewer",
      ),
      (
        "6: Non-functional",
        "Security, performance, observability, compatibility",
        "Specialist reviewer",
      ),
      (
        "7: Problem fit",
        "Right problem? Right scope? Is the change needed?",
        "Author and reviewer, before coding",
      ),
    ),
  ),
  caption: [The review hierarchy, from the cheapest to the most expensive
    problem to fix],
  kind: "table",
  supplement: [Table.],
  placement: auto,
) <tab:eightlevelsofreview>

Each level in the hierarchy asks a fundamentally different question. A
formatting check asks "does this code follow our style guide?" while an
architecture review asks "does this component belong here at all?" Trying to
answer every question in a single pass, with a single mindset, reliably causes
reviewers to miss entire categories of defects. A reviewer focused on spotting
logical errors will walk right past a naming-convention violation, and one
scanning for style issues is unlikely to notice that the feature does not match
the specification. Structuring reviews so that each pass targets a specific
level, or at least so that reviewers consciously shift their attention across
levels, catches far more issues than a single undifferentiated read-through.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:370 '* Cost to Fix Grows Going Up'
// Slide: Cost to Fix Grows Going Up
#strong[Cost to Fix Grows Going Up]

The cost of catching a problem depends on which level of the pyramid it lives
at. A bad variable name takes seconds to fix: highlight it, type a better one,
done. A wrong abstraction discovered after the code has already been merged
demands a refactor that ripples across files and tests. A wrong problem
definition, the kind caught only at the API-semantics level, means the entire
piece of work gets thrown away. Each step up the pyramid multiplies the blast
radius of a late catch, as @fig:costtofixgrowsgoingup illustrates.

// rendered_images:begin
// ```graphviz[width=75%]
// digraph CostToFix {
//     bgcolor="transparent";
//     pad="0.10";
//     splines=spline;
//     nodesep=0.20;
//     ranksep=0.30;
//     rankdir=BT;
// 
//     node [shape=box, style="rounded,filled", penwidth=1.6,
//           fontname="Helvetica", fontsize=11, margin="0.12,0.08",
//           height=0.50];
//     edge [color="#A3B1C0", penwidth=1.3, arrowhead=vee, arrowsize=0.75,
//           fontname="Helvetica", fontsize=10, fontcolor="#7B8794"];
// 
//     // cheap : sage green | medium : orange | expensive : coral
// 
//     L02 [label=<<b>Levels 0-2</b><br/>Edit a line: seconds>, width=2.4,
//          fillcolor="#DFEDE0", color="#8FB79A", fontcolor="#2E5A3D"];
//     L34 [label=<<b>Levels 3-4</b><br/>Fix the logic, add a test>, width=2.4,
//          fillcolor="#FBEBD4", color="#D9A85F", fontcolor="#6B4517"];
//     L56 [label=<<b>Levels 5-6</b><br/>Refactor across modules>, width=2.4,
//          fillcolor="#FBEBD4", color="#D9A85F", fontcolor="#6B4517"];
//     L7  [label=<<b>Level 7</b><br/>Throw the work away>, width=2.4,
//          fillcolor="#F6C6C6", color="#D98C8C", fontcolor="#6B2A2A",
//          penwidth=2.4];
// 
//     L02 -> L34 -> L56 -> L7;
// }
// ```
// label=fig:costtofixgrowsgoingup
// caption=The cost of a fix grows with the level, from cheap (green) to medium (orange) to work thrown away (coral)
// rendered_images:end
// render_images:begin
#figure(
  image(
    "Lesson16.01_Reviewing_Pull_Requests.typ.figs/Lesson16.01_Reviewing_Pull_Requests.2.png",
    width: 75%,
  ),
  caption: [The cost of a fix grows with the level, from cheap (green) to medium (orange) to work thrown away (coral)],
  kind: "figure",
  supplement: [Fig.],
  placement: auto,
) <fig:costtofixgrowsgoingup>
// render_images:end

This cost gradient carries a practical corollary: a single high-level comment
can render every low-level comment on the same PR irrelevant. If no user
actually needs the alias feature, then no variable name inside PR #42 matters;
the whole changeset is headed for deletion. Reviewers who spend their energy on
naming conventions before confirming that the feature solves a real problem risk
polishing code that will never ship.

The #emph[Code Review Pyramid] described by Gunnar Morling captures the same
insight. Style checks and test coverage belong to automation: linters,
formatters, and CI pipelines handle them faster and more consistently than any
human. The scarce resource of reviewer attention should flow upward toward API
semantics, design intent, and whether the change solves the right problem at
all.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:427 '* Automate From the Bottom, Review From the Top'
// Slide: Automate From the Bottom, Review From the Top
#strong[Automate From the Bottom, Review From the Top]

The practical workflow splits the review levels among three kinds of reviewers.
First, automated tools and AI linters clear levels 0 through 1 before anyone
looks at the code: formatting, style, and basic correctness checks run in CI and
either pass or block the PR outright. Next, the AI reviewer reads levels 2
through 6, leaving inline comments on issues such as error handling, naming
clarity, testability, and adherence to non-functional requirements. Finally, the
human reviewer enters at level 7 and works downward, focusing on whether the
change solves the right problem and fits the broader system design. If a
high-level concern fails (the feature does not belong in this component, or the
architectural approach is wrong) the human stops immediately and sends the PR
back; there is no point polishing lower levels of a change whose premise is
flawed.

This ordering matters because AI-generated code almost always passes levels 0
through 2: it is syntactically valid, stylistically consistent, and free of
obvious bugs. That means human attention naturally gravitates to levels 3
through 7, where judgment, domain knowledge, and architectural taste are
required. Each level that a tool handles reliably is one that a person never has
to read, freeing scarce reviewer bandwidth for the questions only a human can
answer.

// rendered_images:begin
// ```graphviz[width=78%]
// digraph TwoDirections {
//     bgcolor="transparent";
//     pad="0.10";
//     splines=spline;
//     nodesep=0.45;
//     ranksep=0.16;
//     rankdir=TB;
// 
//     node [shape=box, style="rounded,filled", penwidth=1.6,
//           fontname="Helvetica", fontsize=11, margin="0.10,0.04",
//           height=0.30, width=1.7];
//     edge [color="#A3B1C0", penwidth=1.3, arrowhead=vee, arrowsize=0.75,
//           fontname="Helvetica", fontsize=10, fontcolor="#7B8794"];
// 
//     // human : rose | shared by AI and human : teal | tool : blue
// 
//     H [label="Human\nstarts here",
//        fillcolor="#F6E1E8", color="#D98CA8", fontcolor="#6B2A44",
//        width=1.1, penwidth=2.4];
//     T [label="Tools\nstart here",
//        fillcolor="#D3E3F3", color="#7CA6CE", fontcolor="#1F4E79",
//        width=1.1, penwidth=2.4];
// 
//     node [fillcolor="#B7DDD0", color="#6FA890", fontcolor="#1F4E39"];
//     L7 [label="7: Problem fit",
//         fillcolor="#F6E1E8", color="#D98CA8", fontcolor="#6B2A44"];
//     L6 [label="6: Non-functional"];
//     L5 [label="5: API and design"];
//     L4 [label="4: Testing"];
//     L3 [label="3: Correctness"];
//     L2 [label="2: Readability"];
//     L1 [label="1: Cosmetics",
//         fillcolor="#D3E3F3", color="#7CA6CE", fontcolor="#1F4E79"];
//     L0 [label="0: Lints",
//         fillcolor="#D3E3F3", color="#7CA6CE", fontcolor="#1F4E79"];
// 
//     L7 -> L6 -> L5 -> L4 -> L3 -> L2 -> L1 -> L0 [style=invis];
//     { rank=same; H; L7; }
//     { rank=same; T; L0; }
//     H -> L7;
//     T -> L0;
//     H -> T [style=invis];
// }
// ```
// label=fig:automatefromthebottomreviewfromthetop
// caption=Tools (blue) clear the levels from the bottom, humans (rose) start from the top, and AI helps on the levels in between (teal)
// rendered_images:end
// render_images:begin
#figure(
  image(
    "Lesson16.01_Reviewing_Pull_Requests.typ.figs/Lesson16.01_Reviewing_Pull_Requests.3.png",
    width: 78%,
  ),
  caption: [Tools (blue) clear the levels from the bottom, humans (rose) start from the top, and AI helps on the levels in between (teal)],
  kind: "figure",
  supplement: [Fig.],
  placement: auto,
) <fig:automatefromthebottomreviewfromthetop>
// render_images:end

@fig:automatefromthebottomreviewfromthetop illustrates this division: tools
(shown in blue) sweep upward from the bottom of the level stack, humans (shown
in rose) start at the top and work down, and the AI reviewer (shown in teal)
covers the levels in between, bridging the gap so that no level goes unreviewed.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:498 '* Which Level Catches the Open Redirect'
// Slide: Which Level Catches the Open Redirect
#strong[Which Level Catches the Open Redirect]

The review hierarchy introduced earlier orders its levels from cheapest to most
expensive to fix, so a natural question is: which level actually catches the
open-redirect flaw seeded into the URL shortener's `v0` code?
@tab:whichlevelcatchestheopenredirect walks through each level's view of PR #42
and whether it surfaces the vulnerability.

#figure(
  styled-table(
    headers: ("Level", "What the reviewer sees in PR #42", "Finds the flaw?"),
    rows: (
      (
        "0-2: Lints to readability",
        "Clean format, clear names, short functions",
        "No",
      ),
      (
        "3: Correctness",
        "Valid URLs work, and a bad URL is an unhandled edge case",
        "Maybe",
      ),
      ("4: Testing", "Every test uses a valid https URL", "A hint"),
      ("5: API and design", "No layer owns the validation of a URL", "A hint"),
      (
        "6: Non-functional",
        "User input reaches a redirect with no check",
        "Yes",
      ),
      (
        "7: Problem fit",
        "Which URLs should a short link accept?",
        "Sets the fix",
      ),
    ),
  ),
  caption: [The same PR, seen from each level of the hierarchy],
  kind: "table",
  supplement: [Table.],
  placement: auto,
) <tab:whichlevelcatchestheopenredirect>

The levels that AI-generated code passes with ease (syntax, style, type safety)
say nothing about this flaw. A linter will not flag a missing allowlist; a type
checker will not complain that any well-formed URL is accepted. The flaw is
invisible until a reviewer starts asking questions at the right altitude.

Level 6, #emph[security review], is where the problem first becomes visible: an
unconstrained redirect target is a textbook open-redirect vulnerability, and any
reviewer scanning for OWASP-style issues will spot it. But finding the flaw is
not the same as choosing the right fix. That decision belongs to level 7,
#emph[product-level review], because the correct constraint depends on what the
product is for. A URL shortener must be able to link to any site on the public
web, so a hardcoded allowlist of permitted destination domains would break the
core use case. The right remedy is narrower: restrict the #emph[scheme] to
`http` and `https`, blocking `javascript:`, `data:`, and other dangerous URI
schemes while leaving the destination host unconstrained.

A flaw is cheap to find only for a reviewer who asks the question that belongs
to its level. Reviewers operating at levels 1 through 5 are not careless; they
are simply answering different questions. The open redirect sits in a blind spot
that only appears once the review reaches security semantics, and the correct
resolution only crystallizes once product intent enters the picture.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:529 '# Review Workflow'
// Slide: Review Workflow
#strong[Review Workflow]

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:531 '* The Life of a Review'
// Slide: The Life of a Review
#strong[The Life of a Review]

A #strong[review] ends with a short comment and exactly one of three outcomes:
#emph[Comment], which signals that the author should make changes and then
return for further discussion (typical for a draft PR); #emph[Request changes],
which means the author must address the feedback before the PR can be merged; or
#emph[Approve], meaning no further changes are needed and the PR is ready to
merge (often shortened to "LGTM," for "Looks Good To Me"). Posting a review
without selecting one of these outcomes leaves the author with no clear next
step, which stalls the entire workflow.

When reviewing a pull request, a reviewer typically checks three things. First,
they verify conformity with the project's specifications and architecture: does
the change fit into the agreed-upon design, or does it introduce structural
debt? Second, they look for mistakes, readability issues, and style violations:
typos, unclear variable names, inconsistent formatting, or logic errors. Third,
they evaluate the evidence that the change actually works: test results,
before-and-after comparisons, or a demonstration that the new behavior matches
what was requested.

@fig:thelifeofareview illustrates the lifecycle of a review. A pull request
begins in draft form, moves to "ready for review" when the author considers it
complete, and then enters a loop in which the reviewer reads the code and the
author fixes whatever is flagged. That loop repeats until the reviewer is
satisfied and approves, at which point a human merges the PR. Keeping the
diagram's loop tight (small, focused rounds of feedback rather than one massive
review) is what makes code review practical rather than painful.

// rendered_images:begin
// ```graphviz[width=80%]
// digraph ReviewLife {
//     bgcolor="transparent";
//     pad="0.10";
//     splines=spline;
//     nodesep=0.45;
//     ranksep=0.35;
//     rankdir=TB;
// 
//     node [shape=box, style="rounded,filled", penwidth=1.6,
//           fontname="Helvetica", fontsize=11, margin="0.12,0.07",
//           height=0.36];
//     edge [color="#A3B1C0", penwidth=1.3, arrowhead=vee, arrowsize=0.75,
//           fontname="Helvetica", fontsize=10, fontcolor="#7B8794"];
// 
//     // PR state : orange | human action : rose | merged : sage green
// 
//     Draft [label="Draft PR",
//            fillcolor="#FBEBD4", color="#D9A85F", fontcolor="#6B4517"];
//     Ready [label="Ready for review",
//            fillcolor="#FBEBD4", color="#D9A85F", fontcolor="#6B4517"];
//     Rev   [label="Reviewer reads",
//            fillcolor="#F6E1E8", color="#D98CA8", fontcolor="#6B2A44"];
//     Fix   [label="Author fixes",
//            fillcolor="#F6E1E8", color="#D98CA8", fontcolor="#6B2A44"];
//     App   [label="Approved",
//            fillcolor="#FBEBD4", color="#D9A85F", fontcolor="#6B4517"];
//     Merge [label="Merged by a human", penwidth=2.4,
//            fillcolor="#DFEDE0", color="#8FB79A", fontcolor="#2E5A3D"];
// 
//     Draft -> Ready [label="  Gates pass  "];
//     Ready -> Rev;
//     Rev -> Fix [label="  Comment or\n  request changes  "];
//     Fix -> Rev [label="  Re-request  ", style=dashed];
//     Rev -> App [label="  Approve  "];
//     App -> Merge;
//     { rank=same; Rev; Fix; }
// }
// ```
// label=fig:thelifeofareview
// caption=A PR moves through its states (orange) while the reviewer and the author (rose) iterate, until a human merges it (green)
// rendered_images:end
// render_images:begin
#figure(
  image(
    "Lesson16.01_Reviewing_Pull_Requests.typ.figs/Lesson16.01_Reviewing_Pull_Requests.4.png",
    width: 80%,
  ),
  caption: [A PR moves through its states (orange) while the reviewer and the author (rose) iterate, until a human merges it (green)],
  kind: "figure",
  supplement: [Fig.],
  placement: auto,
) <fig:thelifeofareview>
// render_images:end

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:597 '* Describing a PR Before Reading the Diff'
// Slide: Describing a PR Before Reading the Diff
#strong[Describing a PR Before Reading the Diff]

The goal of `github_pr.describe` is to give the reviewer the facts before the
diff. It is a read-only skill: it examines the pull request and summarizes what
it finds so the reviewer can decide where to focus, without modifying any code
or merging anything itself.

The skill produces several components. First, it generates a #emph[what changes]
summary of roughly five bullets drawn directly from the diff. Second, it assigns
a #emph[quality score] that evaluates the PR's scope, correctness, test
coverage, CI status, and adherence to repository rules. Third, it rates the
#emph[review complexity] on a scale from 1 (under 50 changed lines) to 5 (over
1500 lines or touching risky areas such as authentication or financial logic).
Finally, it lists #emph[limits]: things the skill did not or could not verify,
such as whether the test suite was actually executed.

One important principle: if the PR's own description and the actual diff
disagree, the skill trusts the diff. Authors sometimes forget to update the
description after a last-minute change, so the code is the ground truth.

Every finding cites its evidence. A correctness concern names the file and the
specific line or function; a test gap names the scenario that lacks coverage.
This traceability lets the reviewer jump straight to the relevant code rather
than re-reading the entire diff to confirm the claim.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:648 '* Ordering a Review Queue'
// Slide: Ordering a Review Queue
#strong[Ordering a Review Queue]

When reviewing a queue of pull requests, the newest one is rarely the right
place to start. A systematic ordering lets you read each PR with full context,
avoiding the wasted effort of reviewing code that another PR in the queue is
about to change.

The ordering algorithm weighs four factors, in priority order:

1. #emph[Dependencies]: review a parent PR before its child, so you understand
  the base that later work builds on.
2. #emph[Logic]: read specification and interface changes first, then shared
  library code, then feature branches, then documentation-only changes. Each
  layer depends on the ones above it.
3. #emph[Effort]: when no other factor distinguishes two PRs, start with the
  simpler one. Quick reviews clear the queue and build momentum.
4. #emph[State]: push drafts, PRs with merge conflicts, and PRs with failing CI
  to the end. The author must act on those before your review is useful.

#figure(
  styled-table(
    headers: ("Order", "PR", "Why it sits there"),
    rows: (
      (
        "1",
        "#44: Spec of the rate limiter",
        "A spec comes before the code that implements it",
      ),
      ("2", "#42: Add custom aliases", "Core feature, and the parent of #43"),
      ("3", "#43: Show aliases in the stats", "Stacked on #42"),
      ("4", "#41: Add click analytics", "CI fails, so the author acts first"),
    ),
  ),
  caption: [A review queue for shortlink, with the reason for each position],
  kind: "table",
  supplement: [Table.],
  placement: auto,
) <tab:orderingareviewqueue>

@tab:orderingareviewqueue illustrates how these factors combine into a concrete
queue, showing which PR sits in each position and why. The overarching goal is
straightforward: a good review order prevents you from reading code that another
PR in the same queue is about to modify, so every review you complete stays
relevant.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:678 '* Writing a Useful Review Comment'
// Slide: Writing a Useful Review Comment
#strong[Writing a Useful Review Comment]

Every useful review comment has four parts. First, it identifies #emph[where]
the issue lives: the file and line number. Second, it states #emph[what] the
problem is and what consequence it causes. Third, it proposes a #emph[fix]
concrete enough for the author to accept or push back on. Fourth, it carries a
#emph[weight]: must fix, should fix, or suggestion.

Consider two comments on the same line of a pull request. A reviewer who writes
"Please validate the input" has flagged a real concern but left the author
guessing about the threat model, the expected behavior, and the test coverage. A
stronger comment reads: "Must fix: `req.url` is stored with no check, so a
`javascript:` URL is accepted. Allow only `http` and `https`, return 422
otherwise, and add a test." The second version names the vulnerability, spells
out the allowed values, specifies the error code, and asks for a regression
test, all in one sentence the author can act on immediately.

What deserves a comment? Everything that can be a problem, even if it looks
small or risks starting a debate. The only thing that does not deserve one is a
personal preference between two equivalent styles, unless the codebase has a
consistency norm that one of them violates.

There is a practical reason to write comments this precisely: when an AI agent
picks up the pull request to apply fixes, the review comment is its prompt. A
vague comment produces a vague patch, which means another round of review. A
comment that names the file, the line, the defect, the fix, and the priority
gives the agent (or the human author) everything it needs to resolve the issue
in a single pass.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:703 '* Addressing a Comment With Small Commits'
// Slide: Addressing a Comment With Small Commits
#strong[Addressing a Comment With Small Commits]

When a reviewer leaves a comment, the author follows a structured workflow.
First, the author either agrees with the feedback or replies with a reasoned
explanation to continue the discussion. If the comment is accepted, the author
fixes the problem #emph[everywhere] it applies, not only on the specific line
the reviewer highlighted. The author then makes one small, focused commit on the
same branch, containing nothing but that fix and no new feature work. After
pushing, the author marks the comment as resolved. Once every comment from the
review has been addressed this way, the author requests a new review.

For instance, the follow-up commits of PR \#42 show this pattern in action:

```text
a1f3c02 Add a failing test for a link with a javascript: URL
7be9d14 Accept only http and https URLs in POST /links
c05e8aa Reject the reserved aliases "health" and "links"
```

Each commit is small and traceable to a single piece of reviewer feedback.

A reviewer's comment often points to something that applies beyond the lines
shown in the diff. When it does, the fix should cover new code written from that
point forward, and for old code that has the same issue, the author files a
separate clean-up issue rather than bundling unrelated changes into the current
pull request.

The reason for the one-commit-per-comment discipline is efficiency for the
reviewer: each commit maps to exactly one comment, so the reviewer can check the
fix in isolation instead of re-reading the entire pull request from scratch.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:729 '* Turnaround and Follow-Up Issues'
// Slide: Turnaround and Follow-Up Issues
#strong[Turnaround and Follow-Up Issues]

Keeping a pull request moving matters because delays compound. The reviewer
should respond within 24 hours, and the author should apply changes within a few
hours of receiving feedback.

A slow PR grows more expensive with each passing day: everyone involved forgets
the context behind the comments, the `master` branch moves on and makes the
eventual merge harder, and other people and other PRs end up blocked waiting for
it to land.

The practical solution is to merge any PR that represents a #strong[strict
  improvement] over the current state of the codebase, then track whatever
remains in a follow-up issue. That issue links back to the review comments still
open, and the author picks it up right after the merge lands. Consider the
difference between two kinds of open items in a hypothetical PR #42: a stats
endpoint that already lacked authentication before the PR is a valid follow-up
(the PR did not make it worse), but an open redirect introduced by the PR's own
new code is not deferrable (the PR created the defect). The guiding principle is
straightforward: defer an improvement, never a defect that the PR itself
introduces.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:755 '# AI Reviewer Tools'
// Slide: AI Reviewer Tools
#strong[AI Reviewer Tools]

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:757 '* What an AI Reviewer Catches and Misses'
// Slide: What an AI Reviewer Catches and Misses
#strong[What an AI Reviewer Catches and Misses]

What does an AI code reviewer actually catch, and where does it fall short? On
the detection side, AI review reliably flags logic errors and missed edge cases,
unsafe patterns (for instance, user input that flows directly into a redirect
without validation), violations of written coding conventions, and code that
could be simplified. These are all things the model can judge from the text of
the code itself.

The gaps are equally important. AI review misses context that lives outside the
repository: a design decision made in a meeting, a Slack thread explaining why a
workaround exists. It cannot judge intent, whether the feature is the right
thing to build in the first place. It is blind to design drift that accumulates
across many pull requests, because each review sees only one diff in isolation.
And it cannot catch its own mistakes: a false positive reads with the same
confidence as a genuine bug, so every comment needs human verification.

What the reviewer is given to read also shapes what it finds. If it sees only
the diff, the review is fast and cheap but blind to callers elsewhere in the
codebase that depend on the changed code. If it ingests the whole repository, it
can spot broken callers and duplicated helper functions, but at a higher token
cost and latency.

Consider a concrete case. On PR #42, the AI reviewer notices that `req.url`
reaches a redirect with no validation and proposes restricting redirects to a
list of allowed domains. That sounds like a solid security fix, but the
repository in question is a URL shortener: restricting domains would break its
core functionality. The reviewer had no way to know that from the code alone.

The takeaway is that an AI review produces a list of guesses to verify, not a
list of confirmed bugs. Every flagged issue still requires a human to decide
whether it is real. Equally, the absence of comments does not mean the pull
request is correct; it means nothing in the diff triggered the model's patterns.
Treat AI review as a fast first pass that catches surface-level issues, then
apply human judgment for everything it structurally cannot see.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:792 '* Four AI Reviewers Compared'
// Slide: Four AI Reviewers Compared
#strong[Four AI Reviewers Compared]

AI-powered code-review tools have multiplied rapidly, each optimizing for a
different slice of the review workflow. @tab:fouraireviewerscompared compares
four prominent options across their primary focus area, main strength, and main
weakness, making it easier to match a tool to the problem your team actually
faces.

#figure(
  styled-table(
    headers: ("Tool", "Focus", "Strength", "Weakness"),
    rows: (
      (
        "GitHub Copilot",
        "Review comments inside GitHub",
        "Minimal setup, works on any PR",
        "Less depth than a specialized tool",
      ),
      (
        "Graphite",
        "PR workflow and stacked PRs",
        "Faster and more ordered PRs",
        "Lighter code analysis, new dashboard to learn",
      ),
      (
        "CodeRabbit",
        "AI review of logic and bugs",
        "Deeper, context-aware comments",
        "Younger product and integrations",
      ),
      (
        "Snyk Code (was DeepCode)",
        "Static analysis for security",
        "Finds security issues and anti-patterns",
        "Needs setup inside the Snyk platform",
      ),
    ),
  ),
  caption: [Four AI review tools],
  kind: "table",
  supplement: [Table.],
  placement: auto,
) <tab:fouraireviewerscompared>

These tools serve both sides of a pull request, though in different ways. For
the #emph[author], an AI reviewer acts as a first line of defense: it catches
style violations, potential bugs, and missing test coverage before a human
reviewer ever opens the diff. That early feedback loop shortens the time between
"PR opened" and "ready for real review." For the #emph[reviewer], the same tools
generate summaries of what changed and why, making a large diff faster to parse
and reducing the cognitive load of context-switching into someone else's code.

The practical takeaway is that these tools solve different problems, so the
right comparison axis depends on what your team needs most. A team drowning in
security findings evaluates differently from one whose bottleneck is slow
first-response times on routine PRs. Picking the tool that matches your actual
pain point matters more than picking the one with the longest feature list.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:823 '* Prices and Team Size'
// Slide: Prices and Team Size
#strong[Prices and Team Size]

Pricing for these tools is typically structured as a per-seat monthly fee, so
total cost scales linearly with team size. @tab:pricesandteamsize summarizes
representative plan tiers and what they cost at two common team sizes. Note that
several tools offer meaningful free tiers: CodeRabbit waives its fee entirely
for open-source projects, and Graphite is free both for open-source work and for
teams of up to ten people.

#figure(
  styled-table(
    headers: ("Plan", "Per user", "10 users", "20 users"),
    rows: (
      ("CodeRabbit Lite (annual)", "$12", "$120", "$240"),
      ("GitHub Copilot Business", "$19", "$190", "$380"),
      ("CodeRabbit Pro (annual)", "$24", "$240", "$480"),
      ("Graphite (annual)", "$25", "$250", "$500"),
      ("GitHub Copilot Enterprise", "$39", "$390", "$780"),
    ),
  ),
  caption: [Price per month in USD, from the cheapest to the most expensive
    plan],
  kind: "table",
  supplement: [Table.],
  placement: auto,
) <tab:pricesandteamsize>

To put the numbers in perspective, consider a seat priced at 24 USD per month
for an engineer whose fully loaded cost is roughly 100 USD per hour. The tool
breaks even if it saves just $24 / 100 times 60 approx 14$ minutes of that
engineer's time in a month. That is less than a single short code-review
round-trip, so even a modest reduction in back-and-forth pays for the
subscription many times over.

The price tag, in other words, is rarely the real constraint. What actually
determines whether a tool is worth keeping is the time the team spends triaging
#emph[false positives]: comments that are technically correct but irrelevant, or
suggestions that miss the project's conventions. A cheap tool that floods every
pull request with low-signal noise costs more in lost attention than an
expensive one that stays quiet until it has something useful to say.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:858 '* Choosing a Tool'
// Slide: Choosing a Tool
#strong[Choosing a Tool]

Which problem is slowing the team down most? The answer determines which
category of tool to reach for first. @tab:choosingatool maps common pain points
to the tool category best suited to address each one; use it as a starting
point, not a prescription.

#figure(
  styled-table(
    headers: ("If the team needs", "Start with"),
    rows: (
      ("A first review with no setup, on GitHub", "GitHub Copilot"),
      ("Order in many small or stacked PRs", "Graphite"),
      ("Deeper comments on logic and bugs", "CodeRabbit"),
      ("Security analysis in a wider toolchain", "Snyk Code"),
      ("A review against the team's own rules", "A custom reviewer agent"),
    ),
  ),
  caption: [From the need to the tool],
  kind: "table",
  supplement: [Table.],
  placement: auto,
) <tab:choosingatool>

Before committing to a purchase, run a controlled trial. Take ten recently
merged pull requests whose problems are already known, and add one PR with a
deliberately planted flaw (for instance, the open-redirect vulnerability from PR
#42). Run every candidate tool against the same set of PRs, then count how many
real problems each tool surfaces and how many false positives it produces.

#algorithm("Tool Trial Procedure", [
  1. Select 10 merged PRs with known, documented issues\
  #h(1em)Add 1 PR containing a deliberately planted flaw\
  2. Run each candidate tool on all 11 PRs\
  3. For each tool, record:\
  #h(1em)$T P$ = true problems found\
  #h(1em)$F P$ = false positives raised\
  4. Rank tools by $T P$ (descending), breaking ties by $F P$ (ascending)\
])

The point of this exercise is straightforward: choose a tool based on what it
actually finds in #emph[your own codebase], not on a feature checklist or a
vendor demo. A tool that catches eight out of ten known issues with only two
false alarms is more valuable than one that advertises twenty rule categories
yet misses the bugs your team actually ships.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:887 '# Reviewer Rules and Prompts'
// Slide: Reviewer Rules and Prompts
#strong[Reviewer Rules and Prompts]

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:889 '* One Source of Truth for Review Rules'
// Slide: One Source of Truth for Review Rules
#strong[One Source of Truth for Review Rules]

A perennial friction in code review is that three different enforcers (the
linter, the AI reviewer, and the human reviewer) each apply their own notion of
"correct style." When those notions diverge, the author faces contradictory
feedback: the linter accepts what the human rejects, or the AI flags something
neither the linter nor the team cares about. The solution is to write each rule
exactly once, in a file that lives in the repository. The linter enforces the
subset of rules that can be checked mechanically. The AI reviewer reads the same
file for the rules that require judgment (naming clarity, architectural fit,
comment quality). Human reviewers consult the identical document when they
disagree with a suggestion. Because all three draw from one source, a conflict
between them is always traceable to either a missing rule or a misread one,
never to an unwritten convention that only one enforcer "knows."

The style guide that `ai_review.py` reads is organized in three heading levels.
#emph[Level 1] names the language (e.g., Python, Typst). #emph[Level 2] names
the topic (e.g., Naming, Imports, Error Handling). #emph[Level 3] states who
enforces that particular rule: `LLM` for rules the AI reviewer checks, `Linter`
for rules a static analysis tool handles. This layering means the AI skips rules
already covered by the linter, and the linter ignores rules that need human-like
judgment; neither duplicates the other's work.

A useful discipline follows from this setup: a review comment that cites no rule
is either a personal opinion or evidence that a rule is missing from the guide.
In the first case, the comment can be dismissed without guilt. In the second,
the right response is not to argue in the PR thread but to open a separate
change that adds the rule to the shared file, so every future review (human, AI,
or linter) benefits.

// rendered_images:begin
// ```graphviz[width=85%]
// digraph OneSource {
//     bgcolor="transparent";
//     pad="0.10";
//     splines=spline;
//     nodesep=0.25;
//     ranksep=0.45;
//     rankdir=TB;
// 
//     node [shape=box, style="rounded,filled", penwidth=1.6,
//           fontname="Helvetica", fontsize=11, margin="0.12,0.07",
//           height=0.36];
//     edge [color="#A3B1C0", penwidth=1.3, arrowhead=vee, arrowsize=0.75,
//           fontname="Helvetica", fontsize=10, fontcolor="#7B8794"];
// 
//     // source : orange | tool : blue | AI : teal | human : rose
// 
//     Rules [label="Rules in the repo", penwidth=2.4,
//            fillcolor="#FBEBD4", color="#D9A85F", fontcolor="#6B4517"];
//     Lint  [label="Linter",
//            fillcolor="#D3E3F3", color="#7CA6CE", fontcolor="#1F4E79"];
//     AI    [label="AI reviewer",
//            fillcolor="#B7DDD0", color="#6FA890", fontcolor="#1F4E39"];
//     Human [label="Reviewer",
//            fillcolor="#F6E1E8", color="#D98CA8", fontcolor="#6B2A44"];
//     PR    [label="Same comments on the PR",
//            fillcolor="#FBEBD4", color="#D9A85F", fontcolor="#6B4517"];
// 
//     Rules -> Lint;
//     Rules -> AI;
//     Rules -> Human;
//     Lint -> PR;
//     AI -> PR;
//     Human -> PR;
//     { rank=same; Lint; AI; Human; }
// }
// ```
// label=fig:onesourceoftruthforreviewrules
// caption=One set of rules (orange) feeds the linter (blue), the AI reviewer (teal), and the human reviewer (rose)
// rendered_images:end
// render_images:begin
#figure(
  image(
    "Lesson16.01_Reviewing_Pull_Requests.typ.figs/Lesson16.01_Reviewing_Pull_Requests.5.png",
    width: 85%,
  ),
  caption: [One set of rules (orange) feeds the linter (blue), the AI reviewer (teal), and the human reviewer (rose)],
  kind: "figure",
  supplement: [Fig.],
  placement: auto,
) <fig:onesourceoftruthforreviewrules>
// render_images:end

As @fig:onesourceoftruthforreviewrules illustrates, keeping one authoritative
set of rules in the repository and routing it to all three enforcers eliminates
the "he said, she said" dynamic that makes review cycles slow and frustrating.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:955 '* Checking a PR Against the Repo Rules'
// Slide: Checking a PR Against the Repo Rules
#strong[Checking a PR Against the Repo Rules]

// From: msml610/lectures_source/Lesson01.4.smd:1 '* Slide: skill.check_against_rules'

The goal of the #strong[skill.check\_against\_rules] skill is to find violations
of the rules that apply to each changed file. It acts as a systematic reviewer:
it reads, identifies problems, and reports them, but it does not edit the code
itself.

The algorithm proceeds in three steps. First, it reads `.claude/rules.md`, which
maps each file type to the set of rules that govern it. For instance, `api.py`
maps to `coding.rules.md`, while `test_api.py` maps to both `coding.rules.md`
and `testing.rules.md`. Second, it checks the rules one by one against the file
under review. Third, it lists every violation it finds, ordered by importance
and effort required to fix, and writes a plan without modifying the file.

As an example, to run the skill on a file from PR \#42:

```bash
claude> /skill.check_against_rules api.py
```

The separation between reviewer and author matters here: a reviewer that also
edits the code hides what it found, making the review less transparent. The
reviewer only reads; the author decides what to change.

Every finding needs evidence: the specific rule being violated, the file where
the violation occurs, and the line number. A claim without that triple is not
actionable and does not belong in the report.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:979 '* Anatomy of a Reviewer Agent'
// Slide: Anatomy of a Reviewer Agent
#strong[Anatomy of a Reviewer Agent]

An #strong[agent definition file] has a small number of moving parts, but each
one shapes the agent's behavior in a specific way. The #emph[trigger], written
in the YAML front-matter's `description` field, tells the orchestrator when to
invoke the agent (here, "immediately after writing or modifying code"). The
#emph[role] sets the persona: "a senior code reviewer" primes the model to apply
the standards a seasoned engineer would. The #emph[scope] directive ("run
`git diff`", "focus on modified files") keeps the agent from wandering through
the entire repository when only a handful of lines have changed. The
#emph[checklist] is the core of the definition: it enumerates the concrete
properties the reviewer must verify (no duplicated code, proper error handling,
no exposed secrets, input validation, adequate test coverage). Finally, the
#emph[output format] (findings grouped by priority: critical, warnings,
suggestions) ensures the developer receives structured, actionable feedback
rather than a wall of free-form commentary.

Consider how a checklist item like "Input validation implemented" operates in
practice. If a pull request adds a new API endpoint but neglects to sanitize
user-supplied query parameters, the reviewer agent flags that omission as a
critical issue, because the checklist explicitly requires input validation.
Without that line in the checklist, the same flaw would pass unnoticed. The
checklist is not decoration; it is the agent's decision boundary between "flag"
and "ignore."

A stricter variant of this agent might also require the reviewer to cite exact
line numbers, propose minimal fixes (not just describe the problem), and suggest
test cases that would have caught the issue. Those additions do not change the
agent's architecture; they refine its output contract, pushing it from "identify
the problem" toward "solve it."

The deeper lesson is that the checklist decides what the reviewer finds. Two
agents with identical roles and scopes but different checklists will surface
different defects from the same diff. Designing an effective code-review agent
is therefore less about prompt engineering in the abstract and more about
curating the right set of review criteria for the codebase and team in question.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:1034 '* One Lens per Pass'
// Slide: One Lens per Pass
#strong[One Lens per Pass]

A single prompt that asks for everything at once tends to produce a long,
undifferentiated list of small comments. Ten remarks about naming conventions
bury the one remark about a security vulnerability, and the reader stops paying
attention before reaching the finding that matters.

The solution is to run several passes, each with a single #strong[lens]: one
focused question that the reviewer answers for the entire file.
@tab:onelensperpass lists representative lenses alongside the question each one
asks and the levels of the codebase it examines.

#figure(
  styled-table(
    headers: ("Lens", "Question", "Levels"),
    rows: (
      (raw("review_llm"), "Does the code follow the style guide?", "1-2"),
      (
        raw("review_refactoring"),
        "Is there redundant or copy-pasted code?",
        "2, 5",
      ),
      (
        raw("review_correctness"),
        "Is the code correct, robust, and efficient?",
        "3, 6",
      ),
      (
        "Security (to add)",
        "Which input can an attacker control, and where does it go?",
        "6",
      ),
    ),
  ),
  caption: [One prompt per lens, mapped to the levels of the hierarchy],
  kind: "table",
  supplement: [Table.],
  placement: auto,
) <tab:onelensperpass>

For instance, to review a file strictly for correctness:

```bash
> ai_review.py -i api.py -p review_correctness
```

A narrow question yields fewer comments, and each one is worth reading. When a
pass surfaces only two or three findings instead of twenty, the developer can
act on every one rather than triaging a wall of noise.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:1071 '* From Comments to Fixes'
// Slide: From Comments to Fixes
#strong[From Comments to Fixes]

A #strong[cfile] is a simple text format that lists review comments as
`file:line: comment`, one per line. This is the same format Vim and other
editors use for quickfix lists, so you can jump straight from a comment to the
exact source location it refers to.

The reviewer workflow turns an AI review into concrete code changes through a
human-filtered pipeline:

1. #emph[Commit first], so that any fixes land in their own, clearly separated
  commit.
2. Run `ai_review.py` to produce the cfile containing every comment the AI
  reviewer flagged.
3. Walk the list inside your editor and fix or discard each comment:
  ```bash
  > vim -c "cfile cfile"
  ```
4. Turn the surviving comments into `TODO` items and hand them to an agent for
  automated fixes:
  ```bash
  > inject_todos.py --todo_target ai_gp
  claude> /todo.ai_gp api.py
  ```

The critical insight is that a person filters the comments #emph[before] an
agent applies them. The AI reviewer is good at spotting potential issues across
a large diff, but it also produces false positives. By interposing a human
judgment step between "generate comments" and "apply fixes," the workflow
ensures that a spurious suggestion never turns into a real code change. As
@fig:fromcommentstofixes illustrates, the AI steps (teal) produce comments and
candidate fixes, while the human steps (rose) filter them; any false positive
(coral) is discarded before it can reach the codebase.

// rendered_images:begin
// ```graphviz[width=80%]
// digraph CommentsToFixes {
//     bgcolor="transparent";
//     pad="0.10";
//     splines=spline;
//     nodesep=0.30;
//     ranksep=0.35;
//     rankdir=TB;
// 
//     node [shape=box, style="rounded,filled", penwidth=1.6,
//           fontname="Helvetica", fontsize=11, margin="0.12,0.07",
//           height=0.36];
//     edge [color="#A3B1C0", penwidth=1.3, arrowhead=vee, arrowsize=0.75,
//           fontname="Helvetica", fontsize=10, fontcolor="#7B8794"];
// 
//     // AI : teal | human : rose | file : orange | dropped : coral
// 
//     Rev  [label="AI review",
//           fillcolor="#B7DDD0", color="#6FA890", fontcolor="#1F4E39"];
//     Cf   [label="cfile",
//           fillcolor="#FBEBD4", color="#D9A85F", fontcolor="#6B4517"];
//     Tri  [label="Human filters", penwidth=2.4,
//           fillcolor="#F6E1E8", color="#D98CA8", fontcolor="#6B2A44"];
//     Drop [label="Discarded",
//           fillcolor="#F6C6C6", color="#D98C8C", fontcolor="#6B2A2A"];
//     Todo [label="TODO in the code",
//           fillcolor="#FBEBD4", color="#D9A85F", fontcolor="#6B4517"];
//     Fix  [label="Agent fixes",
//           fillcolor="#B7DDD0", color="#6FA890", fontcolor="#1F4E39"];
//     Diff [label="Human reads the diff",
//           fillcolor="#F6E1E8", color="#D98CA8", fontcolor="#6B2A44"];
// 
//     Rev -> Cf -> Tri;
//     Tri -> Drop [label="  False positive  "];
//     Tri -> Todo [label="  Real problem  "];
//     Todo -> Fix -> Diff;
//     { rank=same; Drop; Todo; }
// }
// ```
// label=fig:fromcommentstofixes
// caption=AI steps (teal) produce comments and fixes, and human steps (rose) filter them, so a false positive (coral) never reaches the code
// rendered_images:end
// render_images:begin
#figure(
  image(
    "Lesson16.01_Reviewing_Pull_Requests.typ.figs/Lesson16.01_Reviewing_Pull_Requests.6.png",
    width: 80%,
  ),
  caption: [AI steps (teal) produce comments and fixes, and human steps (rose) filter them, so a false positive (coral) never reaches the code],
  kind: "figure",
  supplement: [Fig.],
  placement: auto,
) <fig:fromcommentstofixes>
// render_images:end

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:1143 '* Improving the Reviewer Over Time'
// Slide: Improving the Reviewer Over Time
#strong[Improving the Reviewer Over Time]

An AI reviewer, unlike a human colleague, starts every review session with no
memory of past mistakes. If it misses a bug today, it will miss the same class
of bug tomorrow, because nothing in its prompt has changed. The solution is to
close that loop: turn every human correction into a permanent rule change. When
the reviewer misses a real problem, add a rule that catches it. When it flags
something that is not actually wrong, narrow the existing rule so the false
positive stops recurring. When the rule is mechanical enough for code to
enforce, move it out of the prompt entirely and into a linter, where it runs
faster and never regresses.

The workflow for making these improvements follows a simple protocol. The
command `#emph[/skill.auto_add]` takes a file path and a prompt identifier, then
executes three steps:

1. Read the edits a human made to the file after the AI's review.
2. Infer the general principle behind those edits, not the one-off fix but the
  class of mistake it represents.
3. Propose the rule change and wait for explicit approval before committing it.

For instance, PR \#42 might teach the reviewer to "check the scheme of every URL
in a request," a rule it had no way to know before a human corrected its
oversight. One important caveat: always make the change to the reviewer's rules
in its own branch, so the update itself goes through the same review process as
any other code change.

// rendered_images:begin
// ```graphviz[width=80%]
// digraph ImproveReviewer {
//     bgcolor="transparent";
//     pad="0.10";
//     splines=spline;
//     nodesep=0.35;
//     ranksep=0.40;
//     rankdir=TB;
// 
//     node [shape=box, style="rounded,filled", penwidth=1.6,
//           fontname="Helvetica", fontsize=11, margin="0.12,0.07",
//           height=0.36, width=1.8];
//     edge [color="#A3B1C0", penwidth=1.3, arrowhead=vee, arrowsize=0.75,
//           fontname="Helvetica", fontsize=10, fontcolor="#7B8794"];
// 
//     // rules : orange | AI : teal | human : rose
// 
//     Rules [label="Rules and prompts", penwidth=2.4,
//            fillcolor="#FBEBD4", color="#D9A85F", fontcolor="#6B4517"];
//     AI    [label="AI reviews the PR",
//            fillcolor="#B7DDD0", color="#6FA890", fontcolor="#1F4E39"];
//     Human [label="Human corrects it",
//            fillcolor="#F6E1E8", color="#D98CA8", fontcolor="#6B2A44"];
//     Learn [label="Agent infers a rule",
//            fillcolor="#B7DDD0", color="#6FA890", fontcolor="#1F4E39"];
// 
//     Rules -> AI -> Human -> Learn;
//     Learn -> Rules [label="  Approved\n  by a human  ", style=dashed,
//                     constraint=false];
// }
// ```
// label=fig:improvingthereviewerovertime
// caption=Each human correction (rose) becomes a rule (orange) that the AI reviewer (teal) applies to the next PR
// rendered_images:end
// render_images:begin
#figure(
  image(
    "Lesson16.01_Reviewing_Pull_Requests.typ.figs/Lesson16.01_Reviewing_Pull_Requests.7.png",
    width: 80%,
  ),
  caption: [Each human correction (rose) becomes a rule (orange) that the AI reviewer (teal) applies to the next PR],
  kind: "figure",
  supplement: [Fig.],
  placement: auto,
) <fig:improvingthereviewerovertime>
// render_images:end

As @fig:improvingthereviewerovertime illustrates, this creates a self-improving
cycle: each human correction feeds back into the prompt that governs the next
review, so the reviewer's blind spots shrink over time rather than persisting
silently.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:1204 '# Automated Review in CI'
// Slide: Automated Review in CI
#strong[Automated Review in CI]

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:1206 '* Review as a CI Step'
// Slide: Review as a CI Step
#strong[Review as a CI Step]

A #strong[review as a CI step] runs the AI reviewer inside a GitHub Actions
workflow and posts its comments directly on the pull request. There are two
common variants. The first is #emph[on demand]: a person mentions `@claude` in a
PR comment, which triggers the workflow. The second is #emph[on every PR]: the
`pull_request` event itself starts the review automatically, so nobody has to
remember to ask for it.

For instance, to request a review of PR \#42 from the command line, you can run:

```bash
gh pr comment 42 --body "@claude review this"
```

This posts a comment that the on-demand workflow picks up. When using the
automatic variant, every opened or synchronized pull request fires the job
without any manual step, which is the real payoff: the review happens whether or
not anyone remembers to request it.

One important detail is permissions. Give the job only the access a reader
needs. The workflow grants `contents: read` and `pull-requests: read` (plus
`id-token: write` for the OAuth exchange), and nothing more. If the job also
needs to post review comments, you may need to elevate `pull-requests` to
`write`; check the action's documentation before doing so.

The workflow uses `anthropics/claude-code-action@v1` and passes a prompt that
tells Claude to review the PR against the project's own rules file. Because the
prompt is declared in YAML rather than typed into a comment box, it stays
consistent across every review and can be versioned alongside the rest of the
repository's CI configuration.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:1264 '* Failure Modes of Automated Review'
// Slide: Failure Modes of Automated Review
#strong[Failure Modes of Automated Review]

Automated PR review tools can fail in ways that range from obvious to
dangerously subtle. @tab:failuremodesofautomatedreview catalogs the most common
failure modes alongside the symptoms you would observe and the countermeasures
that address each one.

#figure(
  styled-table(
    headers: ("Failure", "What you see", "Counter"),
    rows: (
      (
        "Missing secret",
        "The run starts and fails at once",
        "Set the token on the repo",
      ),
      (
        "Workflow only on a branch",
        "A comment starts no run",
        "Merge the workflow into master first",
      ),
      (
        "Missing context",
        "Comments that contradict the design",
        "Check out the rules and the docs",
      ),
      (
        "Too many false positives",
        "People stop reading the comments",
        "Few lenses, high severity only",
      ),
      (
        "Prompt injection",
        "The PR text tells the AI to approve it",
        "Treat the PR as data, read-only token",
      ),
      (
        "Silent pass",
        "No comment is read as an approval",
        "Report what was not checked",
      ),
    ),
  ),
  caption: [How an automated review fails, from the setup to its use],
  kind: "table",
  supplement: [Table.],
  placement: auto,
) <tab:failuremodesofautomatedreview>

The first two failure modes in the table (a misconfigured webhook or an expired
token) are loud: either no comment appears at all or the CI run errors out,

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:1294 '* Advisory or Blocking'
// Slide: Advisory or Blocking
#strong[Advisory or Blocking]

Can an AI comment actually stop a merge? The answer depends on the nature of the
check. #strong[Blocking checks] halt the merge until they turn green; this makes
sense for tests, linters, and type checkers, where the same input always
produces the same answer. #strong[Advisory checks], by contrast, surface
information and let a person decide; this is the right mode for an AI review,
since two runs on identical code can yield different comments.

Making an AI review blocking carries costs in both directions: a false positive
stalls a perfectly good pull request, while an author (or an autonomous coding
agent) may start editing code solely to satisfy the reviewer rather than to
improve correctness. A better approach is to block on the #emph[answer], not on
the finding. Each critical comment must be either fixed or explicitly dismissed
with a reason, and a human, not the agent that wrote the code, is the one who
accepts that dismissal.

Consider an AI reviewer that flags a hardcoded URL scheme. If the team agrees
the concern is valid, the right response is to turn it into a unit test, which
then becomes a blocking check on every future merge. The underlying principle:
block on what is reproducible, and advise on the rest.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:1319 '# Human Judgment'
// Slide: Human Judgment
#strong[Human Judgment]

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:1321 '* What a Human Must Still Check'
// Slide: What a Human Must Still Check
#strong[What a Human Must Still Check]

The automation of lower-level checks (style, linting, simple correctness) frees
the human reviewer to focus on higher-order concerns, as
@tab:whatahumanmuststillcheck illustrates with concrete examples of what a human
must still verify at each level of review.

#figure(
  styled-table(
    headers: ("Level", "Question for the human reviewer", "On PR #42"),
    rows: (
      (
        "7: Problem fit",
        "Is this change needed, now, and with this scope?",
        "Who asked for aliases?",
      ),
      (
        "6: Non-functional",
        "What happens with a hostile user, or with more load?",
        "Where can a link send a visitor?",
      ),
      (
        "5: API and design",
        "Is it more complex than it needs to be? Does it fit?",
        "Which layer checks a URL?",
      ),
      (
        "4: Testing",
        "Do the tests fail if the code is wrong?",
        "Is there a test with a bad URL?",
      ),
      (
        "3: Correctness",
        "Can the author explain why it works?",
        "What if the alias is \"health\"?",
      ),
    ),
  ),
  caption: [The questions that remain after the gates and the AI review],
  kind: "table",
  supplement: [Table.],
  placement: auto,
) <tab:whatahumanmuststillcheck>

One real limitation of AI-assisted review is that the AI writing the code and
the AI reviewing it can share the same blind spots. When both operate from the
same missing context, they arrive at the same wrong assumption, and neither
flags the error. This is not a hypothetical risk; it follows directly from the
fact that both models draw on overlapping training distributions and receive
similar prompts.

That shared vulnerability underscores a deeper point: a tool can surface a
problem, but only a person can take responsibility for the merge. Automated
checks catch what they are designed to catch; the human reviewer owns the
decision that the change is correct, safe, and aligned with the project's
intent. No amount of tooling removes that accountability.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:1349 '* Worked Example: AI Review, Then Human Review'
// Slide: Worked Example: AI Review, Then Human Review
#strong[Worked Example: AI Review, Then Human Review]

The worked example in this chapter follows a single pull request through the
full review pipeline, illustrating how each stage catches a different class of
issue. @tab:workedexampleaireviewthenhumanreview summarizes the findings at each
step: the AI reviewer flags a missing input-validation check, the human reviewer
confirms the finding and decides whether it warrants blocking the merge, and the
CI pipeline verifies that the fix actually resolves the problem.

#figure(
  styled-table(
    headers: ("Step", "Finding on PR #42", "Decision"),
    rows: (
      ("Gates", "None: tests, linter, and types are green", "Go on"),
      (
        "AI review",
        "The URL is stored with no check",
        "Real problem: must fix",
      ),
      (
        "AI review",
        "Allow only a list of known domains",
        "Wrong fix: links go to any site",
      ),
      (
        "Human review",
        "The check belongs to the service layer, not to the API",
        "Move it",
      ),
      (
        "Human review",
        "The alias \"health\" hides behind GET /health",
        "Reserve the names",
      ),
      (
        "Human review",
        "The stats endpoint is open, as before",
        "Follow-up issue",
      ),
    ),
  ),
  caption: [The AI finds the open redirect, and the human decides the fix],
  kind: "table",
  supplement: [Table.],
  placement: auto,
) <tab:workedexampleaireviewthenhumanreview>

The fix itself is straightforward. The `check_url` function parses the incoming
string with `urllib.parse.urlsplit`, tests the scheme against an explicit
allowlist (`http` and `https`), and rejects anything that lacks a valid network
location. A new test fails before the fix is applied and passes afterward,
confirming that the validation logic works as intended.

```python
# service.py
ALLOWED_SCHEMES = {"http", "https"}

def check_url(url: str) -> None:
    parts = urllib.parse.urlsplit(url)
    is_allowed = parts.scheme in ALLOWED_SCHEMES
    if not is_allowed or not parts.netloc:
        raise ValueError(f"Invalid URL '{url}'")
```

This interaction captures the core division of labor the chapter builds toward:
the AI handles the exhaustive, pattern-level search (scanning every endpoint for
missing validation), while the human supplies the contextual judgment (deciding
that this particular service faces real untrusted input and that blocking the
merge is the right call). Neither half is redundant; the AI saves the search
effort, and the human supplies the domain context that determines whether a
finding matters.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:1395 '* Who Approves, Who Merges'
// Slide: Who Approves, Who Merges
#strong[Who Approves, Who Merges]

Who approves a change, and who is allowed to merge it? @tab:whoapproveswhomerges
lays out the division of responsibility: the agent can open a pull request, push
commits, and request reviews, but a human is always the one who clicks the merge
button.

#figure(
  styled-table(
    headers: ("Action", "Agent", "Author", "Reviewer or owner"),
    rows: (
      ("Open the PR", "Yes", "Yes", "-"),
      ("Comment on the PR", "Yes", "Yes", "Yes"),
      ("Fix the comments", "Yes", "Yes, and explains them", "-"),
      ("Approve", "No", "No", "Yes"),
      ("Merge", "No", "No", "Yes"),
    ),
  ),
  caption: [Who can do what on a PR],
  kind: "table",
  supplement: [Table.],
  placement: auto,
) <tab:whoapproveswhomerges>

#strong[A human merges]: no skill and no AI merges a PR. The repository enforces
this with a single line in `CODEOWNERS` that requires the owner's approval on
every change. This is not a technical limitation but a deliberate policy: the
person who owns the code accepts responsibility for what enters it.

Is an automatic merge ever safe? One plausible default is that a person has
already approved the PR and continuous integration is green; under those
conditions the mechanical act of merging adds no new judgment. Even so, when a
conflict arises the automation must stop and hand control back to a person
rather than attempting a resolution on its own.

The core principle is that the agent can do all the work of a pull request, from
drafting the code to running tests to addressing review comments, except accept
it. Acceptance is the one step that remains human, because it carries
accountability that cannot be delegated to a process.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:1427 '* Summary'
// Slide: Summary
#strong[Summary]

The central insight of this review process is that #strong[agents make code
  cheap, so human attention becomes the scarce resource]. Every gate in the
pipeline exists to protect that attention: a pull request reaches a person only
after automated tools, the author's own checks, and anti-gaming safeguards have
cleared it. The goal is never to remove humans from the loop, but to ensure that
when a human does look at code, every minute spent is on something only a human
can judge.

The #strong[review hierarchy] spans eight levels, and two principles govern how
to work with it: automate from the bottom, and review from the top. Lower levels
(formatting, lint rules, type checks) are cheap to verify mechanically and cheap
to fix. Higher levels (problem fit, architectural soundness, risk assessment)
require judgment that no tool reliably provides. Because the cost to fix a
mistake grows as you move up the hierarchy, catching a design-level error early
saves far more than catching a whitespace violation late.

A good review, whether from a person or a tool, is #emph[fast and specific]. It
names the location, describes the problem, proposes a fix, and signals how much
the issue matters. Small, focused commits make this practical: a reviewer can
hold the entire change in working memory and respond concisely. Conversely, a
sprawling diff invites vague feedback and slow turnaround, wasting exactly the
attention the process is designed to conserve.

An AI reviewer operates differently from a human one. It produces a list of
pattern-matched guesses: flagging known anti-patterns, style violations, or
suspect logic. What it misses is context, intent, and design drift. It cannot
tell whether a shortcut was a deliberate tradeoff or an oversight, nor whether a
module's responsibilities have quietly shifted in a direction the team never
agreed to. This is why AI review #emph[advises] in CI (offering non-blocking
commentary) while reproducible automated checks (tests, linters, type-checkers)
are the ones that actually #emph[block] a merge.

The rules themselves live in the repository alongside the code they govern. They
serve three audiences simultaneously: the linter consumes them as configuration,
the AI reviewer uses them as grounding context, and the human reviewers read
them as shared expectations. Each correction to a rule feeds back into all three
consumers, so the process improves with every review cycle. A person checks
problem fit, design coherence, and risk; and a person always merges.

// From: book_AI_Software_Engineering/lectures_source/Lesson16.01_Reviewing_Pull_Requests.smd:1444 '* References'
// Slide: References
#strong[References]

This slide is a references list, so the output should present each source
clearly as prose with the figure.

The references listed here point to the primary sources underpinning the
practices discussed throughout this chapter.

Google's #emph[Engineering Practices: Code Review] guide (2019) codifies the
review workflow used across one of the largest engineering organizations in the
world, offering concrete guidance on how reviewers and authors should interact.
Gunter Morling's #emph[The Code Review Pyramid] (2022) supplies the visual
prioritization framework that ranks API design and implementation semantics
above stylistic concerns, helping teams focus review energy where it matters
most.

On the tooling side, GitHub's documentation on #emph[Using GitHub Copilot Code
  Review] (2025) describes how AI-assisted review integrates directly into pull
requests on the GitHub platform. Graphite's #emph[Code Review] documentation
(2025) covers stacked-diff workflows and their approach to making large changes
reviewable in smaller increments. CodeRabbit's documentation (2025) details a
dedicated AI review agent that provides line-level commentary and summary
reports. Snyk's #emph[Snyk Code] documentation (2025) explains static analysis
with a security focus, scanning for vulnerabilities and license issues in
dependencies. Finally, Anthropic's #emph[claude-code-action] GitHub repository
(2025) demonstrates how a general-purpose coding agent can be wired into CI
pipelines to perform automated review tasks.
