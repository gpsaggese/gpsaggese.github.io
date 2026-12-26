# ADRQA research paper

**Title:** Decision-Aware Knowledge Management for Software Development Teams: A Case Study of Repository Question Answering

The manuscript is in [`paper.tex`](paper.tex); `style.tex` is a self-contained subset of the local course's AMS article template. It uses standard LaTeX packages, with six vector figures under [`figures/`](figures/). The [compiled PDF](paper.pdf) contains the revised manuscript and six figures. Recompile if you edit the source.

## Generate the PDF

In a TeX Live or MiKTeX environment with standard packages installed, run from this directory:

```sh
latexmk -pdf paper.tex
```

Alternatively:

```sh
pdflatex paper.tex
pdflatex paper.tex
```

In Overleaf, create a blank project, upload `paper.tex`, `style.tex`, and
the entire `figures/` folder (keep its relative path), set `paper.tex` as
the main document, and compile with pdfLaTeX. The second compilation resolves
the contents, citations and cross-references. The bibliography is embedded
in the source, so no separate `.bib` file is required.

## Figures

| Figure file | Contents |
| :--- | :--- |
| [`experiment_design.pdf`](figures/experiment_design.pdf) | Development vs. held-out design, final 30-ADR corpus |
| [`pipeline.pdf`](figures/pipeline.pdf) | Offline and online workflow |
| [`decision_graph_excerpt.pdf`](figures/decision_graph_excerpt.pdf) | Selected real ADR/file relationships |
| [`development_metrics.pdf`](figures/development_metrics.pdf) | Development grades and reference evidence recall |
| [`heldout_comparison.pdf`](figures/heldout_comparison.pdf) | Development/held-out comparison and paired outcomes |
| [`agreement_matrix.pdf`](figures/agreement_matrix.pdf) | Human rating matrix, raw agreement and chance-corrected agreement |

All figures are vector PDFs. To regenerate them from the project root with
Matplotlib and NumPy installed and the offline graph built:

```bash
python paper/figures/generate_figures.py
```

The evaluation plots are computed directly from the archived grade files and
scores; the graph excerpt is checked against the generated graph. The
already-generated figure PDFs are included for compilation without Python.

## Submission review

- Check team names, course, title, and any required identifiers against the final submission metadata.
- The two human grade files, combined grade sheet and the team's correction of the previous grader labels are documented in [the annotation archive](../eval/heldout/ANNOTATION.md).
- The completed 30-ADR corpus, graphs and index measurements are archived in [`../eval/corpus_summary.json`](../eval/corpus_summary.json).
- The held-out question preregistration file is included as [`../heldout_questions.json`](../heldout_questions.json). The evaluator reads it from the project root and saves new runs separately from the archive.
- Refer to `../docker/README.md` for the seed, build instructions, recorded question replay, and live-mode requirements.
- The screened answer metrics use the historical threshold of 0.50; the current 0.30 default has not undergone a full fresh evaluation.

The source follows the available local `amsart` course template. The remote course-specific paper-drafting instructions could not be retrieved in the drafting environment; verify any additional formatting requirements against the official course materials. The compiled PDF is included with the LaTeX source; recompile after any subsequent source edits.
