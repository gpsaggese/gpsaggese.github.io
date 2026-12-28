# Git-Native Merge of Google Docs and Markdown

## Specs

- **Complete Specs:**: 50%

## Core Idea

- **Problem**: authors keep text in Markdown under Git, while reviewers work in
  Google Docs
  - The loop is manual: convert, clean up, compare by eye (see
    `helpers_root/docs/documentation_meta/all.gdocs.how_to_guide.md`)
  - Reviewer identity, comments, and accept / reject decisions do not reach Git
- **Insight**: do not convert the whole Doc back to Markdown
  - A Doc and a Markdown file express different things, so a full export can
    rewrite text that nobody edited
  - At publish time, keep a snapshot and a source map from Doc ranges to Markdown
    ranges
  - Later, extract only the reviewer edits in Doc space and lift each one into the
    Markdown source
  - Git then runs a token-level three-way merge
- **Symmetric review**: each side reviews in its native UI
  - A reviewer suggestion in Docs becomes a commit in Git
  - An author change in Git becomes a suggestion in Docs
- **Why now**: the Google Docs API made comments and suggestions generally
  available on 2026-09-30
  - Read comment threads and their anchors, create comment threads
  - Write edits as suggestions (`writeControl.writeMode=SUGGEST`)
  - Accept, reject, or delete suggestions
- **Hypothesis**: lifting edits through a source map gives fewer spurious diff lines
  and fewer false conflicts than export-then-diff, without more silent wrong merges

## Formalization

- **Notation**:
  - $M$: Markdown source, $D$: Google Doc
  - $get(M) = (D, \sigma)$: render, where $\sigma$ maps Doc ranges to Markdown
    ranges
  - $S_k = (M_k, D_k, \sigma_k)$: snapshot at sync $k$
  - $\delta_D = diff(D_k, D')$: edits made in the Doc since the snapshot
  - $put(M_k, \sigma_k, \delta_D) = (M_D, R)$: lift the edits into Markdown, where
    $R$ holds the edits that cannot be lifted
- **Merge**:
  $$
  M_{new} = merge3(base=M_k, ours=M', theirs=M_D)
  $$
- **Laws the tool must satisfy**:
  - _No-op_: $put(M, \sigma, \emptyset)$ returns $M$ byte for byte
  - _Round trip_: for supported constructs, rendering the lifted Markdown equals
    applying $\delta_D$ to the rendered Doc
  - _No loss_: each Doc edit and comment ends in $M_{new}$, in a conflict, in the
    comment file, or in $R$
- **Sync algorithm**:
  ```text
  publish(M):
      D = render(M)
      sigma = align(M, D)
      save_snapshot(M, D, sigma, revision_id)

  pull(doc):
      D_new = read(doc, suggestions, comments)
      for s in direct_edits(D_new) + suggestions(D_new):
          patch = lift(s, snapshot)
          if text(render(patch)) == text(apply(s, snapshot.D)):
              commit(patch, branch="gdoc/review", author=author(s))
          else:
              residual_report.add(s)
      write_comment_file(comments(D_new))

  push(M_new):
      for hunk in diff(snapshot.M, M_new):
          send(hunk, write_mode="SUGGEST", revision=snapshot.revision_id)
  ```
- **Mapping between the two systems**:

  | Google Docs              | Git                                                |
  | :----------------------- | :------------------------------------------------- |
  | Published version        | Base commit plus snapshot in `.gdsync/`            |
  | Suggestion thread        | One commit on a review branch, authored by reviewer |
  | Accept / reject          | Cherry-pick / drop, then mirrored through the API  |
  | Comment thread           | Entry in `<doc>.comments.yaml` with quoted anchor  |
  | Direct edit              | Commit marked as unreviewed                        |
  | New author commit        | Suggestion in the Doc                              |

- **Metrics**:
  - **Spurious diff ratio**:
    $$
    \rho = \frac{\text{changed lines not caused by any real edit}}
                {\text{all changed lines}}
    $$
  - **Edit recall and precision**: reviewer edits that arrive correctly in Markdown
  - **False conflict rate**: conflicts reported for edits that do not overlap
  - **Silent wrong merge rate**: wrong output with no warning (the key safety metric)
  - **Anchor survival rate**: comments still on the correct text after both sides
    edit

## Key Examples

- The examples below are illustrative
- **Rewrapped paragraph**: the author rewraps a paragraph at 85 characters and a
  reviewer suggests one new word
  - A line-based merge conflicts on the whole paragraph
  - A token-level merge on the Markdown syntax tree applies both changes
- **Constructs a Doc cannot hold well**: YAML front matter, `// TODO(gp)` comments,
  `graphviz` blocks, LaTeX math
  - Lifting only the edited ranges keeps these bytes untouched
- **Conflicting reviewers**: two reviewers suggest different rewrites of one
  sentence
  - The tool creates two commits that conflict, and the author selects one
  - The decision goes back to the Doc as one accept and one reject
- **Orphaned comment**: the author deletes a paragraph that has an open comment
  - The tool must report the comment as orphaned and never drop it
- **Edit that cannot be lifted**: a reviewer asks for a change inside a rendered
  diagram image
  - No Markdown range matches, so the request goes to $R$ as a task for the author

## Questions

1. How much does a round trip with the native converters change a real Markdown
   file from this repo?
2. Can lifting stay correct when an edit crosses structure boundaries (e.g., partly
   bold text, two merged list items, a split paragraph)?
3. How do we detect a moved block, so that its comments move with it instead of
   being orphaned?
4. Can an LLM handle hard lifts safely with a propose-and-verify loop?
   - The LLM proposes a Markdown patch
   - The tool accepts the patch only if the rendered text equals the expected Doc
     text
   - Which errors pass this check (e.g., broken links, lost formatting)?
// TODO(gp): Check where native `.md` editing stores comments and suggestions: the
// announcement and the help page that were read do not say.
5. Does native `.md` editing in Google Docs (announced 2026-10) make the tool
   unnecessary?
   - Kill criterion: it keeps untouched bytes, and it exposes comments and
     suggestions with their authors to scripts
6. How should the tool attribute direct edits that bypass suggestion mode?

## Research Topics

- **Bidirectional transformations**: model `render` and `lift` as a lens
  - Foster et al. define lenses for tree data
  - Bohannon et al. address ordered data, where reordering can misalign chunks
- **Merge granularity**: ablate line, sentence, token, and syntax-tree merging
  - Khanna et al. analyze the behavior of `diff3`
  - Lindholm presents a three-way merge for XML documents modeled as ordered trees
- **Comment anchoring**: quote plus context, Doc anchor ranges, fuzzy matching
  - Brush et al. study what users expect when annotated text changes
- **CRDT alternative**: Litt et al. (Peritext) merge concurrent rich-text edits
  - Study if a CRDT helps when one side is only visible through snapshots
- **Source map construction**: write a renderer that records $\sigma$, or align
  tokens after a standard import
// TODO(gp): Check the two README claims against the code, and search for newer
// tools that use the 2026-09-30 API features.
- **Related tools** (from their README files, read 2026-12):
  - [`gdoc-sync`](https://github.com/MattHandzel/gdoc-sync): two-way body sync with
    line-based three-way merge; states that suggested edits are not seen
  - [`md-gdoc`](https://github.com/MattFisher/md-gdoc): block-level push that keeps
    anchors on untouched text; comments are read only; no content merge
  - **Gap to confirm**: neither README describes suggestions as reviewable Git
    commits, or Git changes as Doc suggestions
- **In-repo building blocks**:
  - `helpers_root/dev_scripts_helpers/google/gws_download_doc.py`: exports a Doc to
    Markdown and other formats
  - `helpers_root/helpers/hgoogle_drive_api.py`: Google credentials and Drive access
- **Data sources**:
  - Markdown files in this repo and `helpers_root/docs/`, with scripted reviewer
    and author edits that give exact ground truth
  - A few real review sessions on course documents, with reviewer consent

## Next steps

- [ ] Look for related research (what has already been done)
- [ ] Finalize the implementation plan
- [ ] GP to review / approve the plan
- [ ] Hack a quick end-to-end prototype (e.g., in 1-2 days) to show that you
      understood the problem and can make progress
- [ ] Break the problem down in phases and milestones
- [ ] Execute one step at the time

## Implementation plan

- Proposed command line interface (name `gdsync` is a placeholder):
  ```bash
  > gdsync publish doc.md --to_url <GDOC_URL>
  > gdsync pull doc.md
  > gdsync status doc.md
  > gdsync push doc.md
  ```

// TODO(gp): Check that suggestion author and time are available from the head post
// of the suggestion thread: this comes from the schema and was not tested.
- Milestone 0: feasibility spike (1-2 days)
  - Import 10 Markdown files from this repo into Docs, export them, and classify
    the differences
  - Create suggestions by hand and through the API, then read back their ranges,
    authors, and timestamps
  - Test native `.md` editing against the kill criterion
  - This is the result: a table of losses and a go / no-go decision

- Milestone 1: pull only
  - Build the snapshot and the source map with token alignment after a standard
    import
  - Turn each suggestion into one commit, and comments into a YAML file
  - This is the result: a reviewer round reaches Git with attribution and no manual
    cleanup

- Milestone 2: three-way merge
  - Merge on the Markdown syntax tree with token granularity inside blocks
  - Report conflicts and the residual set $R$
  - This is the result: author and reviewer can edit at the same time

- Milestone 3: push
  - Send Git changes as Doc suggestions, guarded by the revision ID
  - Mirror accept / reject decisions and comment replies
  - This is the result: a full two-way loop where open comment anchors survive

- Milestone 4: evaluation
  - Compare against export-then-`git merge-file` and against `gdoc-sync`
  - Ablate merge granularity and the LLM propose-and-verify step
  - This is the result: the metrics of the Formalization section on the benchmark,
    and a draft paper or blog post

## Existing code

- [`sync_gdoc.py`](/helpers_root/dev_scripts_helpers/google/sync_gdoc.py):
  compares local Markdown files with the tabs of a Google Doc
- [`to_gdoc.py`](/helpers_root/dev_scripts_helpers/google/to_gdoc.py):
  loads Markdown to a Google Doc tab
- [`from_gdoc.py`](/helpers_root/dev_scripts_helpers/google/from_gdoc.py):
  downloads a Google Doc as Markdown

## References

- Sanjeev Khanna, Keshav Kunal, and Benjamin C. Pierce, _A Formal Investigation of
  Diff3_. (2007)
- J. Nathan Foster et al., _Combinators for Bidirectional Tree Transformations_.
  (2007)
- Aaron Bohannon et al., _Boomerang: Resourceful Lenses for String Data_. (2008)
- Tancred Lindholm, _A Three-way Merge for XML Documents_. (2004)
- A. J. Bernheim Brush et al., _Robust Annotation Positioning in Digital
  Documents_. (2001)
- Geoffrey Litt et al., _Peritext: A CRDT for Collaborative Rich Text Editing_.
  (2022)
- Google, _[Google Docs API release notes](https://developers.google.com/workspace/docs/release-notes)_.
  (2026)
- Google, _[Work with suggestions](https://developers.google.com/workspace/docs/api/how-tos/suggestions)_.
  (2026)
- Google, _[Preview, edit, and collaborate on Markdown files natively in Google
  Docs and Drive](https://developers.googleblog.com/en/preview-edit-and-collaborate-on-markdown-md-files-natively-in-google-docs-and-drive/)_.
  (2026)
