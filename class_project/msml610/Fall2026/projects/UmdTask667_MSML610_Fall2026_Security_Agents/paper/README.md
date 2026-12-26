# Paper: Comparing AI Security Analysis Agents

LaTeX paper in the format of the course template (`papers/template/` of
`umd_classes`). The dir is self-contained: copy it anywhere and it builds.

## Layout

| Path                      | Description                                              |
| :------------------------ | :------------------------------------------------------- |
| `paper.tex`               | The paper (template structure, `amsart`)                 |
| `style.tex`               | Copy of the template `style.tex`, with a local `\input`  |
| `latex_abbrevs.sty`       | Copy of the course helpers' LaTeX macros                 |
| `references.bib`          | Bibliography; arXiv entries checked against the arXiv API |
| `data/`                   | Snapshot of the results the paper uses                   |
| `figures/make_figures.py` | Builds `figures/*.png` and `tables/*.tex` from `data/`   |
| `figures/`, `tables/`     | Generated; committed so the build needs no Python        |
| `tools/export_data.py`    | Refreshes `data/` from the repo (the only link to it)    |
| `Makefile`                | `make` builds `paper.pdf`                                |

## Build

```bash
> make            # paper.pdf
> make figures    # only if data/ changed
```

- Uses a local `pdflatex` and `bibtex` if installed, otherwise Docker with
  `mfisherman/texlive-full:2024`, the image of the course runner
  (`run_latex.py`); no course repo or helpers are needed
- The first Docker build pulls the image (several GB)
- `make figures` needs `pandas`, `numpy`, `matplotlib`

## Refresh the numbers

After new runs in the project dir:

```bash
> python3 paper/tools/export_data.py   # copies results into paper/data/
> make -C paper figures && make -C paper
```

Every number in the text is typed by hand from `tables/*.tex` and
`data/*.csv`: recheck the prose after a refresh.

## Move into the course repo

Copy this dir to
`class_project/msml610/Fall2026/projects/<branch_name>/paper/`. No edit is
needed. To share the template style instead of the local copy, replace
`\input{style.tex}` with `\input{papers/template/style.tex}` in `paper.tex`.

## Open before submission

- Labels are a first-pass draft: the paper says so
