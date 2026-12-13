# How to Connect Claude to Services

Status: incomplete

## Services to Connect

- Email (read only)
- Google Drive
- Asana

## Automation

- Learn the manual process before you automate it
- Put together prompts for the tasks that you do by hand
- Use the agent skills in "Sources"

## Open Items

- [ ] Document the setup steps for each service

## Sources

- [`asana.update_from_email`](/.claude/skills/asana.update_from_email/SKILL.md): read
  the emails since the last update and plan the changes to the Asana tasks
- [`asana.apply_tasks`](/.claude/skills/asana.apply_tasks/SKILL.md): apply an Asana
  plan one task at a time
- [`email.reply`](/.claude/skills/email.reply/SKILL.md): reply to an email
- [`email.prepare_draft`](/.claude/skills/email.prepare_draft/SKILL.md): prepare an
  email draft
- [`gws.use`](/.claude/skills/gws.use/SKILL.md): use the Google Workspace CLI
