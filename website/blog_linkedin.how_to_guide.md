# How to Post a Blog on LinkedIn

- Use this to promote a published blog on LinkedIn
- We post in our [LinkedIn group](https://www.linkedin.com/groups/42828606/),
  and then share the blog from our own profiles
- Each LinkedIn post is a short version of the blog, with links to the website
  and to the Substack post
  - The website stays the source of truth: the LinkedIn post only points to it
- The goal is to measure engagement (readers, impressions, clicks) and grow it
  toward targets, e.g., 1,000 and then 2,000 readers (see GP in #817)
- Related docs:
  - [`blog_publishing.how_to_guide.md`](blog_publishing.how_to_guide.md): the
    end-to-end flow for a blog; this doc details the LinkedIn part of its step 8
  - [`blog_to_substack.how_to_guide.md`](blog_to_substack.how_to_guide.md): the
    Substack post that the LinkedIn post links to
  - Issue [#817](https://github.com/gpsaggese/gpsaggese.github.io/issues/817):
    the weekly audience report
  - Issue [#877](https://github.com/gpsaggese/gpsaggese.github.io/issues/877):
    milestones (LinkedIn outreach is Milestone 3)
  - Issue [#936](https://github.com/gpsaggese/gpsaggese.github.io/issues/936):
    how this process is being worked out

# Overview

| Step | What                   | Who            | When                          |
| :--- | :--------------------- | :------------- | :---------------------------- |
| 1    | Check the blog is live | LinkedIn owner | Before drafting               |
| 2    | Write the post         | LinkedIn owner | Before the review             |
| 3    | Review the post        | GP             | Before posting                |
| 4    | Post it in the group   | LinkedIn owner | Same day as the Substack post |
| 5    | Share it               | Authors, team  | Same day                      |
| 6    | Track the numbers      | LinkedIn owner | Weekly, for the report        |

# 1. Check the Blog Is Live

- The LinkedIn post links to the blog, so make sure the blog is online first
  - The blog on https://gpsaggese.github.io/blog/ (deployed when the
    publish PR is merged)
  - The Substack post (see
    [`blog_to_substack.how_to_guide.md`](blog_to_substack.how_to_guide.md))
- Open both links and check that they load

# 2. Write the Post

- Use this template
  ```text
  <Hook: 1-2 lines with the problem or the most surprising result>

  <1 sentence on what the blog covers>

  - <Key point 1>
  - <Key point 2>
  - <Key point 3>

  Read it on the website: <website URL>?utm_source=linkedin&utm_medium=group
  Or on Substack: <Substack URL>

  #<Hashtag1> #<Hashtag2> #<Hashtag3>
  ```
- **Hook**: LinkedIn shows only the first lines before "see more", so put the
  most interesting point there
- **Key points**: 3-5 points; use only facts and numbers that are in the blog
- **Links**: always link both the website and Substack
  - Tag the website link with the channel where you post it, see
    [Tag the Links](#tag-the-links)
- **Image**: the blog's main figure or diagram, if any
- **Hashtags**: based on the blog's `categories:`
- **Tone**: the same as the blog, no clickbait
- **Length**: LinkedIn allows up to 3,000 characters; aim for much less

## Tag the Links

- The tags at the end of the website link tell Google Analytics where a reader
  comes from; without them all the LinkedIn clicks look the same
- `utm_source` is always `linkedin`, `utm_medium` is the channel, and
  `utm_campaign` is the group, only for the groups of other people

| Where you post         | What to add to the website link                                      |
| :--------------------- | :------------------------------------------------------------------- |
| Our LinkedIn group     | `?utm_source=linkedin&utm_medium=group`                              |
| Your own profile       | `?utm_source=linkedin&utm_medium=profile`                            |
| Another LinkedIn group | `?utm_source=linkedin&utm_medium=other_group&utm_campaign=<group>`   |

- `<group>` is a short name in lowercase with dashes, e.g., `python-dev` for the
  Python Developers Community
  - Always use the same name for the same group
  - The names used so far are `python-dev`, `enterprise-ai`, and `ds-genai-ml`
- Use one link per place: do not copy the link from the group post to your profile
- Before posting, open the tagged link and check that the page loads
- The tags work only on the website, since our Google Analytics does not see
  Substack

# 3. Review the Post

- Post the draft as a comment in the blog's issue before posting
- Tag GP for review, and apply his comments

# 4. Post It

- Post in the [LinkedIn group](https://www.linkedin.com/groups/42828606/) on
  the same day as the weekly Substack post
- Attach the image, and check that both links work in the published post
- Link the LinkedIn post in the blog's issue

# 5. Share It

- On the same day, the blog's authors and the team share the blog from their
  own profiles
  - Write a short post with 1-2 lines of your own take and the website link
    (with `utm_medium=profile`)
- React to and comment on the group post, and reply to comments in the first
  hours

# 6. Track the Numbers

- Every week, add the numbers to the LinkedIn tab of the
  [weekly report](https://docs.google.com/spreadsheets/d/19n2gV8IZ3JnFicclOnglCl9qvzNA6o4S7hGWpeTNV50/edit?usp=sharing)
  - Reactions, comments, and reposts on the group post, and impressions if
    LinkedIn shows them
  - Clicks from LinkedIn to the website, from Google Analytics: one row per
    channel (`group`, `profile`, `other_group`)
- Add one row per post in the `LinkedIn posts` tab, and a new row, not an update,
  each time you read the numbers again, so we see how a post grows
- [`blog_stats.how_to_guide.md`](blog_stats.how_to_guide.md) explains each column

# Run an Experiment

- An experiment is a change in how we post, tried for a few weeks to see if it
  brings more readers, e.g., posting in other groups
- What lives where:
  - This guide: the process, i.e., how we post and how we run an experiment
  - The research gdoc: the logic, the log, and the results of each experiment
  - GitHub: one sub-issue of
    [#974](https://github.com/gpsaggese/gpsaggese.github.io/issues/974) for each
    type of experiment, with the tasks and a link to the gdoc
- Before starting, write in the gdoc:
  - The question, e.g., "Do posts in other groups bring readers to the blog?"
  - What we change, and what we compare it with: the baseline is the post in our
    group
  - The number that decides, e.g., Google Analytics sessions per post, and when we
    stop, e.g., after 3 weekly posts
- While it runs:
  - Change one thing at a time
  - Give each channel its own tag, see [Tag the Links](#tag-the-links)
  - Add each post to the `LinkedIn posts` tab
- How to read the numbers:
  - Impressions tell how many times a post was shown, clicks tell if people came
    to the blog: decide on the clicks
  - Compare posts of the same age, since the numbers keep growing after a post
    goes up
  - With a few clicks per post, a small difference is noise: run more posts
    before deciding
- When it ends:
  - Write the result in the gdoc, also if it did not work
  - If it helps, add it to the steps above, and close the sub-issue

# Checklist

- Copy this into the blog's issue
  ```markdown
  ## LinkedIn

  - [ ] Blog live on the website and on Substack
  - [ ] Post drafted from the template, as a comment in this issue
  - [ ] Reviewed by GP
  - [ ] Posted in the LinkedIn group on the publication day: <LinkedIn link>
  - [ ] Shared by the authors and the team from their own profiles
  - [ ] Team reacted to and commented on the group post
  - [ ] Numbers added to the LinkedIn tab of the weekly report
  ```
