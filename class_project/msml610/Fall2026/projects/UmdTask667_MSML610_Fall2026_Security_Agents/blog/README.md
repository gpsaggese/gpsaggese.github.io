# Blog: Comparing AI Security Agents

Self-contained blog post for the research project. It summarizes the paper in
`../paper/`, as the project instructions ask for a research project (not a
tutorial).

| File                                 | Description                             |
| :----------------------------------- | :-------------------------------------- |
| `Comparing_AI_Security_Agents.md`    | The post (`draft: true`)                |
| `Comparing_AI_Security_Agents.figs/` | Its five figures, linked relatively     |
| `tools/make_blog_figures.py`         | Builds `fig5` from `../paper/data/`     |
| `authors_to_add.yml`                 | Entries for `website/docs/.authors.yml` |

## Figures

- `fig1` to `fig4` are copies of `../paper/figures/` (`headline`, `recall_vs_fpr`,
  `graph_effect`, `owasp_recall`); refresh them after the paper's figures change
- `fig5` is built by `tools/make_blog_figures.py`, which needs `../paper/data/`

## Move into the final PR

- Copy this dir into the project dir, next to `paper/`
- To publish on the site, copy the `.md` and the `.figs/` dir together into
  `website/docs/blog/posts/`, and add `authors_to_add.yml` to
  `website/docs/.authors.yml`
- Set `draft: false` when the paper is final

## Check before submitting

- The three student handles are taken from the course ideas list; confirm them
- The two GitHub links at the end of the post assume the project dir path
  `class_project/msml610/Fall2026/projects/UmdTask667_MSML610_Fall2026_Security_Agents/`
  in `gpsaggese/gpsaggese.github.io`
- Numbers come from the paper; update the post if the paper changes
- Format with `prettier --tab-width 4 Comparing_AI_Security_Agents.md -w`
  (already run)
