# LOR AI Workflows

## Summary

- This document explains how to use the Claude skills that write the letters of
  recommendation (LOR) of the students of GP, and fill in the portals of the
  programs
- The rules that the skills follow are in `<PROMPTS>/lor.rules.md`, with
  `<PROMPTS>` = `/Users/saggese/src/umd_classes1/prompts`
- The process that a student follows is in
  [`recommendation_letters.how_to_guide.md`](/research_policies/recommendation_letters.how_to_guide.md)
- Claude writes the letters and fills in the portals
  - The user reviews each letter, one at a time, and submits it in the portal
- If the guide and the rules disagree, the guide wins, and Claude tells the user

## Where the Files Live

- The skills, the rules, and the templates are public
  - They are in `<PROMPTS>` of this repo (`umd_classes1`)
  - They hold no student data and no private data
- The data is private
  - It is in the private notes repo, which is the working dir of every run
  - Never copy it to a public repo, an issue, a PR, or a memory file

| What | Where | Repo |
| --- | --- | --- |
| Skills | `<PROMPTS>/.claude/skills/lor.0*/` | `umd_classes1` |
| Rules | `<PROMPTS>/lor.rules.md` | `umd_classes1` |
| Templates and seal | `<PROMPTS>/.claude/templates/lor.*` | `umd_classes1` |
| Bio and CV of GP | `<PROMPTS>/info_about_gp.md`, `website/docs/02_cv.md` | `umd_classes1` |
| Letterhead | `<PROMPTS>/UMD_Letterhead_Saggese.docx` | `umd_classes1` |
| Contact data and signature | `student_paperwork/` | notes |
| Tracker: one tab for each student | LOR Google Sheet, URL in `prompts/config.md` `## LOR Tracker` | Google Drive |
| Copy of the tracker tab, notes, letters | `lor/` | notes |
| Earlier signed letters, copied for the layout | `lor_signed/` | notes |
| Mailboxes and calendars | `prompts/config.md` | notes |
| Class grades | `classes/` | notes |

## Set Up a Session

- Open Claude Code in the notes repo, and add the prompts dir
  ```bash
  > cc --add-dir ~/src/umd_classes1/prompts
  ```
- Without `--add-dir`, the skills `/lor.01.create_tracker`, `/lor.02.write`, and
  `/lor.03.submit` do not show up
- Connect these tools to Claude:
  - Superhuman Mail, for the emails of the student and the colleges
  - Google Drive, for the folder of the student
    - The skills use the Drive connector, and never Chrome, to read the folder
  - Chrome, to fill in the portals
- Install `pandoc`, `typst`, `pdftotext`, and `pdfinfo`, to build the PDFs
  - Claude does not install a tool without asking
- Set up the Google credentials of `from_gsheet.py` and `to_gsheet.py`, as
  `helpers_root/dev_scripts_helpers/google/README.md` says
- Put the URL of the LOR Google Sheet in `prompts/config.md` `## LOR Tracker`

## The Workflow

- The three skills run in order, once for each student
  ```text
  student email  ->  /lor.01.create_tracker  ->  tracker tab + notes file
  tracker        ->  /lor.02.write           ->  plan + letters (markdown)
  letters        ->  /lor.03.submit          ->  PDF + review + portal filled
                                                 you press Submit
  ```
- The skills do not call each other
  - They share only the tracker: the tab `<INPUT_REF>` of the LOR Google Sheet,
    and the notes file `lor/lor.write.<INPUT_REF>.notes.md`
  - Each skill tells you which skill to run next
- Each skill updates the tracker right after each change, and not at the end of the
  run
- No skill sends an email, and no skill submits a letter
  - Drafts are created only when you ask for them
  - A submitted letter cannot be taken back

## The Skills

| Skill | Use it to |
| --- | --- |
| `/lor.01.create_tracker` | Read the request, the Drive folder, and the college emails, and write the tracker |
| `/lor.02.write` | Write the plan and one markdown letter for each program |
| `/lor.03.submit` | Build the PDFs, get your review, and fill in the portals, one program at a time |

## Create the Tracker

- Run it when a student sends a request, and again when a new email arrives
  ```text
  /lor.01.create_tracker <EMAIL_TEXT>|<INPUT_REF>
  ```
- Use the pasted email, or a file with it, for a new student
- Use `<INPUT_REF>` of an earlier run, e.g., `Alex_Doe`, to refresh it
- The skill:
  - Reads the request email, the files in the Drive folder of the student, and the
    emails of the colleges
  - Writes one row for each program, with the due dates and the public portal URL
  - Lists the open questions, e.g., a missing transcript or an unknown date
  - Asks you about each program whose official page it cannot read (for the
    sole-author rule), and about a note that you already sent a letter
- `<INPUT_REF>` is the name of the Drive folder, `FirstName_LastName`
- It writes no letter, builds no PDF, and opens no portal

## Write the Letters

- Run
  ```text
  /lor.02.write <INPUT_REF> [--only_plan]
  ```
- The skill:
  - Writes the plan `lor/lor.write.<INPUT_REF>.md` first
  - Finds the grades of the student in `classes/`, and the facts about the projects
  - Checks each claim of the letter against a source, and lists the claims with no
    source
  - Asks you for the judgment that only GP can give: the strengths compared to
    other students, the areas for growth, and a rank or a percentile
    - It gives you the class records with the questions
    - It writes `[GP: <WHAT_IS_MISSING>]` in the letter, if you do not answer
  - Writes `lor/lor.write.<INPUT_REF>.<PROGRAM>.md` for each program, and runs
    `git add` on it
- Use `--only_plan` to write the plan, and stop
  - The skill does not read the grades and the Drive folder: it lists them as steps
- A letter with a `[GP: ...]` marker is not ready for your review
  - `/lor.03.submit` skips it, and tells you to run `/lor.02.write`

## Submit the Letters

- Run
  ```text
  /lor.03.submit <INPUT_REF> [<PROGRAM>...] [--only_plan]
  ```
- The skill takes the programs one by one, in the order of the working date
- For each program, it:
  - Builds the PDF from the markdown letter, and writes its path in the column
    `PDF` of the tracker
  - Asks you to review the letter, and waits for your approval
  - Finds the portal link in the mailbox, and fills in the form with the approved
    letter
  - Stops before the final button
- It works on one program at a time
  - It does not build the next PDF, and does not open the next portal, before you
    answer for the current one
- Use `--only_plan` to write `lor/lor.submit.<INPUT_REF>.md`, and stop
  - The plan has no side effect: no PDF, no portal, and no change to the tracker
- The PDF build stops if the letter has a `[GP: ...]` marker, a `<NAME>` placeholder,
  more than two pages, or text that the PDF lost

### Review a Letter

- Read the PDF, and answer with one of:
  - Approve: the skill sets `approved`, and saves the SHA-256 of the markdown file in
    `Letter hash`
  - An exact change: the skill edits the markdown file, builds the PDF again, and
    asks for a new approval
  - A rewrite: run `/lor.02.write` again
- If the markdown file changes after the approval, the hash differs, and the skill
  asks for a new review

### Learn From Your Changes

- When you ask for a change in the review, the skill proposes a general rule, e.g.,
  "End the letter with one short line with my email"
  - It skips a fix that is only about this letter, e.g., a fact or a typo
  - After an edit by hand, say the rule in the review
- It saves a rule in `lor/lor.lessons.md` of the notes repo only if you say yes
- `/lor.02.write` follows these rules in the next letters, for every student
- To keep a rule for good, move it into `lor.rules.md` yourself, and check that it
  has no data of a student, since that repo is public

### Fill In a Portal

- The skill opens the portal in Chrome, and fills in the form from
  `student_paperwork/paperwork_info.md` and the approved letter
- You see the filled form, check it, and press Submit yourself
- Tell the skill that you submitted the letter: it sets `submitted`
  - It never sets `submitted` because the form looks complete
- The skill never writes a private portal link, a token, or a password in a file
  - The column `Portal` of the tracker holds only the public URL

## The Tracker

- One tab for each student in the LOR Google Sheet, named `<INPUT_REF>`
  - One row for each program: dates, `Sole author`, portal, status, letter hash, the
    path of the PDF, and notes
  - You can read and edit it in the browser
  - Each skill downloads the tab before a change, and uploads it right after
- `lor/lor.write.<INPUT_REF>.tracker.csv` is the copy of the tab in Git, so Git keeps
  its history
- `lor/lor.write.<INPUT_REF>.notes.md` has the data of the student, the open
  questions, the class records, your judgment, and the claims
- The `Status` of a program follows this order:

| Status | Set by | Meaning |
| --- | --- | --- |
| `to_write` | `/lor.01.create_tracker` | No letter yet |
| `drafted` | `/lor.02.write` | Letter written, you did not approve it |
| `approved` | `/lor.03.submit` | You approved the letter, and the PDF is built |
| `waiting_link` | `/lor.03.submit` | No portal link yet |
| `ready` | `/lor.03.submit` | Portal link available |
| `filled` | `/lor.03.submit` | Form filled, you did not submit yet |
| `submitted` | `/lor.01.create_tracker`, `/lor.03.submit` | You sent the letter in the portal, or you confirm that you already sent it |
| `received` | `/lor.03.submit` | The portal shows the letter as received |
| `removed` | `/lor.01.create_tracker`, `/lor.03.submit` | The program left the list |

## The Files of a Run

- All the files are in `lor/` of the notes repo
  - `lor.write.<INPUT_REF>.tracker.csv`: the copy of the tracker tab
  - `lor.write.<INPUT_REF>.notes.md`: the notes of the student
  - `lor.write.<INPUT_REF>.md`: the plan of `/lor.02.write`
  - `lor.write.<INPUT_REF>.<PROGRAM>.md`: the letter of one program, in Git
  - `lor.write.<INPUT_REF>.<PROGRAM>.pdf`: the same letter as PDF, never in Git
  - `lor.submit.<INPUT_REF>.md`: the plan of `/lor.03.submit --only_plan`
- `lor_signed/` holds the earlier signed letters: a new letter copies their layout
- The skills run `git add` and never commit: you review and commit
- Do not commit a PDF, or a file that holds a private portal link

## Safety Rules

- See `# Privacy` of `<PROMPTS>/lor.rules.md`
- Never click a button that submits a letter, and there is no `--no_confirm`

## Resources

- Rules of the skills: `<PROMPTS>/lor.rules.md`
- Skills: `<PROMPTS>/.claude/skills/lor.01.create_tracker/SKILL.md`,
  `<PROMPTS>/.claude/skills/lor.02.write/SKILL.md`,
  `<PROMPTS>/.claude/skills/lor.03.submit/SKILL.md`
- PDF script: `<PROMPTS>/.claude/skills/lor.03.submit/build_letter_pdf.py`
- Templates: `<PROMPTS>/.claude/templates/lor.tracker.template.csv`,
  `<PROMPTS>/.claude/templates/lor.notes.template.md`,
  `<PROMPTS>/.claude/templates/lor.template.typ`
- Process for the students:
  [`recommendation_letters.how_to_guide.md`](/research_policies/recommendation_letters.how_to_guide.md)
