# How to Compute the Weekly Blog Stats

- Every Monday we record how many people read and follow the blog, and post the
  highlights on the team issue
- The numbers go in the
  [Blog_stats](https://docs.google.com/spreadsheets/d/19n2gV8IZ3JnFicclOnglCl9qvzNA6o4S7hGWpeTNV50/edit)
  gsheet: one tab per channel, one row per week, newest row at the bottom
- Related docs and issues:
  - [`blog_publishing.how_to_guide.md`](blog_publishing.how_to_guide.md): the
    end-to-end flow of a blog
  - [`blog_linkedin.how_to_guide.md`](blog_linkedin.how_to_guide.md): the
    LinkedIn posts that the `LinkedIn` tab measures
  - Issue [#817](https://github.com/gpsaggese/gpsaggese.github.io/issues/817):
    the weekly report (highlights are posted there)
  - Issue [#974](https://github.com/gpsaggese/gpsaggese.github.io/issues/974):
    the UTM tags used on LinkedIn links

# Overview

| Tab                | Source                                   | Who                  | Time   |
| :----------------- | :--------------------------------------- | :------------------- | :----- |
| `Substack`         | Substack dashboard of `gpsresearch`      | Report owner         | 5 min  |
| `Website and Blog` | Google Analytics of `gpsaggese.github.io` | Report owner         | 10 min |
| `LinkedIn`         | Google Analytics + LinkedIn group posts  | Report owner + Linu  | 15 min |

- The report date is the Monday of the report, e.g., `12/7/2026`
- The window is the **last 30 days up to yesterday** (e.g., `Nov 7, 2026 - Dec 6,
  2026`), so two reports a week apart overlap by 23 days
  - Compare a row with the row of the previous week, not with the sum of rows

# Access Needed

| What                 | Level needed                     | Who gives it |
| :------------------- | :------------------------------- | :----------- |
| Substack `gpsresearch` | **Admin** (Stats and Subscribers are Admin-only) | GP |
| Google Analytics property `gpsaggese_github` (`G-4QREMZZGV6`) | **Viewer** or more | GP |
| `Blog_stats` gsheet  | **Editor**                       | GP or any editor |
| LinkedIn post analytics | The **author of the post** (only the author sees "View analytics") | Each author |

# 1. Substack Tab

- Columns: `Report Date | Total Subscribers | Last 30 Days | Views | Articles |
  Notes`
- **Total Subscribers**
  - Dashboard → Audience → Subscribers
  - Copy the number at the top, e.g., "508 subscribers"
- **Last 30 Days** and **Views**
  - Dashboard → Analytics → Stats → Traffic
  - Copy the "30d views" number, and write the last 30 days up to yesterday as
    the range
  - The date picker on that page starts on an older date: it only drives the
    "Traffic by source" table, not the 30d number. Set it to the same 30 days
    before copying the sources
  - Views include email opens, so a week with an emailed post jumps
- **Articles**
  - Dashboard → Publish → Posts → Published: count the posts
- **Notes**
  - Change in subscribers vs last week and why (import, organic signups,
    unsubscribes)
  - The top sources from "Traffic by source" (email opens, direct, LinkedIn,
    Google, GitHub)
  - For the last emailed post: open the post in Stats → Posts and copy
    delivered, open rate, and clicks

# 2. Website and Blog Tab

- Columns: `Report Date | Last 30 Days | Website Users | Website Views | Blog
  Users | Blog Views | Total Number of Articles | Notes`
- In Google Analytics, set the date range to the last 30 days up to yesterday
  (Custom → pick the two dates)
- **Website Users** and **Website Views**
  - Reports → Pages and screens (under Engagement)
  - Copy the "Active users" and "Views" of the **Total** row
- **Blog Users** and **Blog Views**
  - In the same report, type `/blog/` in the search box above the table and
    press Enter
  - Copy the "Active users" and "Views" of the new **Total** row
  - The blog users are fewer than the sum of the rows, since one person can
    read several posts
- **Total Number of Articles**
  - The posts live on https://gpsaggese.github.io/blog/
  - From the repo root, `./website/find_published_blogs.sh | wc -l` gives the
    same number if the website was deployed from the current `master`; if not,
    count the posts on the live page
- **Notes**
  - The top 4-5 posts with their users (from the `/blog/` table)
  - The traffic sources: Reports → Traffic acquisition (under Acquisition), change
    the first column to "Session source / medium", copy the sessions of the top
    rows (e.g., `(direct) / (none)`, `linkedin / group`, `google / organic`)
  - Anything that explains a change, e.g., "new post published", "no deploy
    since Nov 26"
  - If one country or one day has a sudden spike, it's likely bot traffic:
    say so in the notes

# 3. LinkedIn Tab

- Columns: `Report Date | Channel | Posts | Members / Followers | Impressions |
  Reactions | Comments | Reposts | Website users from LinkedIn (GA) | Notes`
- One row per channel, as in #974:
  - `group`: posts in our LinkedIn group
  - `profile`: shares from our own profiles
  - `other_group`: posts in other groups
- **Website users from LinkedIn (GA)**
  - Reports → Traffic acquisition (under Acquisition), "Session source / medium",
    same 30-day range
  - Type `linkedin` in the search box
  - `linkedin / group` → `group` row, `linkedin / profile` → `profile` row,
    `linkedin / other_group` → `other_group` row (0 if missing)
  - `linkedin.com / referral` are links shared without the UTM tags: put the
    number in the notes of the `other_group` row
- **Posts, Members / Followers, Impressions, Reactions, Comments, Reposts**
  (Linu)
  - LinkedIn has no API for group analytics, so this part stays manual
  - The author of each post opens "View analytics" on it and reads
    impressions, reactions, comments, and reposts
  - These are **lifetime** numbers of the post, not numbers inside the 30-day
    window: a post keeps adding to them after the week it was published
  - Add them up per channel and type the totals in the row, and say in the notes
    which posts are counted
  - Members: the member count shown on the group page
- The `LinkedIn posts` tab keeps one row per post, to compare the posts with each
  other: `Date read | Post | Link | Impressions | Reactions | Comments | Reposts |
  Notes`

# 4. Post the Highlights

- When the three tabs are done, comment on #817 with 4-6 bullets
  - Lead with what changed vs last week, then why
  - Tag GP, and tag Linu if the LinkedIn numbers are still missing
- Template:

```text
Weekly report, <Report Date> (numbers in the Blog_stats sheet). Highlights:
- Substack: <N> subscribers (<+/-N> vs last week), <N> views in 30 days
  (<N> are email opens)
- Last email: <post>, <N> delivered, <N>% open rate, <N> clicks
- Website: <N> users, <N> views; blog: <N> users, <N> views (<+/-N> users)
- Top posts: <post> <N> users, <post> <N>, <post> <N>
- LinkedIn: <N> sessions from the group, <N> untagged
- Next: <what is planned for the coming week>
```

# Tips

- In the gsheet, a cell that starts with `+` or `=` becomes a formula; start
  notes with a word
- Keep the same window rule every week, otherwise the rows can't be compared
  - The LinkedIn post numbers are the exception: they are lifetime totals
