# How to Use GitHub with LLMs

Access is not authorization. Agents start read-only. Humans approve every transition
from planning to implementation, publication, and production

## Required Workflow

- [ ] Prepare the task: a human defines the repository, owner and approver, goal,
      acceptance criteria, constraints, out-of-scope work, and verification
- [ ] Read-only discovery: the agent inspects permitted context and returns
      questions, expected files, commands, tests, risks, and a plan. It does not
      create a branch, edit files, run mutating commands, or change external state
- [ ] Gate 1, approve implementation: a human approves the current plan. Only then
      may the agent create the task branch and work locally
- [ ] Gates 2 and 3, review and publish: the agent stops with the full diff, git
      status, commands run, test results, assumptions, and risks. A human then
      approves the specific commit, push, draft pull request, or Asana update
- [ ] Gate 4, final action: a qualified human reviews the pull request and CI. Merge,
      migration, release, and deployment each require separate approval

## Required Task Brief

- Repository and human owner / approver
- Goal and observable acceptance criteria
- Context and files to read first
- Constraints and out-of-scope work
- Exact verification commands and manual checks
- Any impact on security, permissions, money movement, business logic, data,
  infrastructure, migrations, or deployment

## Access

- Local supervised work: use [GitHub CLI](https://cli.github.com/manual/gh_auth)
  with the human operator's identity and browser login (gh auth login, gh auth
  status, gh auth setup-git)
- Hosted or team-wide work: use a
  [GitHub App](https://docs.github.com/en/apps/creating-github-apps/registering-a-github-app/choosing-permissions-for-a-github-app)
  installed only on the required repositories, with minimum permissions
- Temporary API work: use a
  [fine-grained personal access token](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens)
  restricted to the required repositories and permissions, with a short expiration
- Read is enough for discovery. Write is the normal ceiling for implementation
  agents. Maintain and Admin remain human-only by default. Technical access never
  replaces an approval gate

## Hard Rules

- Never push directly to main. Use a task branch and a human-reviewed pull
  request
- Never expose tokens, production credentials, customer data, wallet or payment
  secrets, or confidential legal and fundraising material
- Never merge, deploy, change repository access or protections, edit workflows,
  rewrite history, delete data, or broaden scope without explicit approval for that
  action
- Protect main with required human approval, passing checks, resolved review
  conversations, and no force pushes or deletion
- If the scope or diff changes materially, return to human review. Never report
  an unrun check as passing

## Definition of Done

- An approved pull request links the Asana task and states the outcome, affected
  files, verification results, risks, high-impact changes, and rollback notes where
  relevant
- The approved work passed the applicable gates, a qualified human accepted the
  result, and Asana records the outcome

## Open Items

- [ ] Document how to check procedures in GitHub with Claude (or other LLMs)

## Sources

- [`all.use_github.how_to_guide.md`](https://github.com/gpsaggese/helpers/blob/master/docs/work_organization/all.use_github.how_to_guide.md):
  issue and PR workflows
- [`all.create_pr_with_claude_code.how_to_guide.md`](https://github.com/gpsaggese/helpers/blob/master/docs/tools/ai/all.create_pr_with_claude_code.how_to_guide.md):
  steps to create a PR with Claude Code
- [`github.rules.md`](https://github.com/gpsaggese/helpers/blob/master/.claude/skills/github.rules.md): GitHub rules for agents
