# How to Write and Process Emails

## Write

- Make the email as simple as possible: 3 lines
```
Great to meet you
I want to talk to you about \<this\>. It's important for you because of \<...\>
Here is my link
Thank you\!
```

- Focus on the call to action
- Quantify the benefit
- Reuse the standard answers
- Write a message to a VC in this order:
  1. Follow-up to the intro
  2. Current situation
  3. Product impact and first market
  4. Long-term moat
  5. Attachments

## Follow-up After a Conversation

- When you send an email after a meeting or a call, use this format
- [ ] Format the draft with this Claude prompt
```
Format my draft as a follow-up email, with these parts in this order:
- Greeting, then thanks and why the conversation helped
- `Key Takeaways`: one line per point, as `<Topic>: <takeaway>`
- `Next Steps on Our Side`: what we will do
- `Next Steps from Your Side`: what we ask of them
- Short thanks and sign-off
Use only the facts in my draft. If a part has no content, ask me.

Draft:
<draft or meeting notes>
```

- Example
```
Hi <Name>,

Thank you for taking the time to talk with us on Friday. It was really helpful to hear how instructors work with teams and where teams get stuck.

**Key Takeaways**
- Finding people: Teams do all of the finding themselves, mostly on LinkedIn, while
  instructors focus on bias, value proposition and customer segment.
- Volume: Getting about 20 interviews means reaching out to many times that number of
  people, which is where teams struggle most.
- Automated outreach: Your question about whether people notice automated outreach
  and decline is a fair one. We don't have results yet.

**Next Steps on Our Side**
- We've reached out to <Contact> and will talk with them about their customer
  discovery process.
- We'll onboard any April teams you connect us with before the program starts.

**Next Steps from Your Side**
- Introductions to a few April cohort teams who are interested in trying <Product>.
- Introductions to past I-Corps teams who would be willing to talk with us about
  their experience, like <Contact>.

Thanks again for your help, and happy holidays!

Best regards,
<Your name>
```

## Send

- [ ] CC the team before you send, unless permitted otherwise
- [ ] Check the addresses, the salutation, and the Google Drive permissions
- [ ] After you send, add the Asana task (see the tab
      _"How to manage an Asana task"_)
- In a reply to an intro, thank the introducer and move them to Bcc
- For outreach to your own network:
  - Set a goal for each intro
  - Get a team review of the text

## Process an Email

- [ ] File or update the Asana task
- [ ] Create the follow-up tasks
- [ ] Send the Asana task link to the team only (e.g., "Filed: \<link\>"). Do not
      send it to external people
- [ ] For a new contact or link, write in the task what it gives (e.g., funding,
      network) and whom to contact

## Sources

- [`all.send_emails_to_external_people.how_to_guide.md`](https://github.com/gpsaggese/helpers/blob/master/docs/work_organization/all.send_emails_to_external_people.how_to_guide.md):
  how to get a draft reviewed before you send it
- [`email.rules.md`](https://github.com/gpsaggese/helpers/blob/master/.claude/skills/email.rules.md): email rules for agents
- [`email.prepare_draft`](https://github.com/gpsaggese/helpers/blob/master/.claude/skills/email.prepare_draft/SKILL.md): skill that
  prepares a draft
- [`all.team_collaboration.how_to_guide.md`](https://github.com/gpsaggese/helpers/blob/master/docs/work_organization/all.team_collaboration.how_to_guide.md#acknowledge-a-request-with-a-link):
  how to acknowledge a request with a link
- [`all.organize_email.how_to_guide.md`](https://github.com/gpsaggese/helpers/blob/master/docs/onboarding/all.organize_email.how_to_guide.md):
  how to organize and filter email
- [`asana.rules.md`](https://github.com/gpsaggese/helpers/blob/master/.claude/skills/asana.rules.md): how agents draft the ack email
