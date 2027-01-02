# How to Manage an Asana Task

## Principles

- Track non-technical tasks in Asana, and implementation work in GitHub Projects
  (see the tab _"How to use the communication channels"_)
- Every task has a result, for example a document or an update to a Google Sheet
- Do not close a task before its output exists. If you close a task that waits
  for a meeting, and the meeting does not happen, the task is lost

## Create a Task

- [ ] Name the task "Action \+ name" (e.g., "Connect with XYZ")
- [ ] Assign an owner, if relevant
- [ ] Set the due date. Do not set one for a perpetual work in progress (WIP) task
      For dates, tag a team member
- [ ] Start the name of a perpetual WIP task with `LEAVE OPEN WIP |`
- [ ] Add a description of 1-2 sentences: instance, person, objective
  - For a large task, use the headings Goal, Links, and Plan
- [ ] Set the Status field: InProgress, Blocked, Paused, WaitOnResponse,
      WaitForMeeting, or NeedAction
- [ ] Make sure that the task is not private
- [ ] Add comments in chronological order, one instance per comment
- [ ] Update the parent repos and documents: tracker spreadsheet (people and
      emails, applications, milestones), Asana, and GitHub board

## Email Tasks (inbound and Outbound)

- Outbound email: follow "Send" in the tab
  _"How to write and process emails"_
- [ ] Add an Asana task (for outbound email, after you send it)
- [ ] Name the task with the rule in "Create a Task"
- [ ] Several entities: create one task for each lead
- [ ] Add a description of 1-2 sentences about the last instance: next steps, how,
      who, where, when, and for what
- [ ] Set the due date to 1 week from delivery, or to 3 days for an intro, unless
      instructed otherwise
- [ ] Copy the whole email chain into the task, oldest first, one comment per email
- [ ] If the entity is not in the tracker spreadsheet, add it and update the
      knowledge base

## Subtasks

- Use subtasks only for actions. Give each lead its own task
- If a subtask has information that belongs in the trackers, create it like the
  parent task (description, date, etc.) and link the information to the documents

## Meeting Tasks

- Move the due date to the date of the meeting
- Close the task only when the meeting happened, the result is in Asana, and the
  follow-up tasks are filed
- For an external meeting, fill the meeting tracker. See _"How to set up meetings"_

## Milestone Tasks

- Describe each milestone task with:
  - The goal
  - What is needed, with owners and task links
  - What the milestone unlocks

## Review a Task

- After the work is done, create a separate review task, e.g., "Implement v0.3 of
  ..." and "Review v0.3 of ..."
- The person who does the work must make sure that others review it
- You cannot close the review task until all the review subtasks are complete
- For the full procedure, see the tab _"How to give feedback"_

- [ ] Create one review subtask for each reviewer
- [ ] Assign each review subtask to its reviewer
- [ ] Add the link to the output in each review subtask
- [ ] Follow up with the reviewers until they complete the review

## Complete a Task

- [ ] For a review task, make sure that all the review subtasks are complete.
      For a doing task, make sure that its review task exists, if it needs a
      review (see "Review a Task")
- [ ] Add a comment with the current status
- [ ] Embed the necessary links (Drive, Slack, etc.)
- [ ] Check off the task
- [ ] Notify the team on Slack, with the Asana task link
- Perpetual WIP task: leave it open, add a status comment, and notify the team on
  Slack

## Sources

- [`all.asana_process.how_to_guide.md`](https://github.com/gpsaggese/helpers/blob/master/docs/work_organization/all.asana_process.how_to_guide.md):
  task titles, due dates, status reports, and milestones
- [`asana.rules.md`](https://github.com/gpsaggese/helpers/blob/master/.claude/skills/asana.rules.md): rules that agents use for task
  names, status, and due dates
