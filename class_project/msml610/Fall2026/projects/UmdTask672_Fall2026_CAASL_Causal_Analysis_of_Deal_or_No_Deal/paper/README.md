# Beyond Expected Value

The manuscript retains all three authors and the saved experimental results. No new models were fitted. The evidence directory contains the aggregate outputs used in the paper.

## Build and template integration

The supplied `paper.rules.md` and template entry point were reviewed. The actual shared `papers/template/style.tex`, `Makefile`, and Noesis source files were not supplied. The included PDF therefore uses a standalone AMS article preview style, not the official shared style. The preview can be rebuilt with `make preview` in this directory. For final integration, use the shared style from the repository root, prefix chapter and figure paths with the actual repository-relative paper directory, and replace the preview Makefile with the required relative symlink to the shared Makefile. Do not copy or modify the shared style. The official build command is `make -C <PAPER_DIR> RUN_LATEX_ACTIONS="--skip_action open_pdf"`.

All three literature references were checked against publisher records. The data provenance was checked against the supplied source README. The flagged broadcast record has not been independently verified. Matching remains exploratory and does not identify a causal effect.
