# Build `paper.tex` into `paper.pdf`. Works from any location of this dir: it
# does not need the course repo or its helpers.
#
# It uses a local `pdflatex` + `bibtex` if present, otherwise Docker with the
# same TeX Live image that the course runner (`run_latex.py`) uses.
#
# > make            # build paper.pdf
# > make figures    # regenerate figures/*.png and tables/*.tex from data/
# > make clean

IMAGE := mfisherman/texlive-full:2024
TEX := pdflatex -interaction=nonstopmode -halt-on-error paper
BUILD := $(TEX) && bibtex paper && $(TEX) && $(TEX)
DEPS := $(wildcard *.tex tables/*.tex) style.tex latex_abbrevs.sty references.bib $(wildcard figures/*.png)

.PHONY: all figures clean

all: paper.pdf

paper.pdf: $(DEPS)
ifneq ($(shell which pdflatex 2>/dev/null),)
	$(BUILD)
else ifneq ($(shell which docker 2>/dev/null),)
	docker run --rm --user $$(id -u):$$(id -g) -v "$(CURDIR)":/work -w /work $(IMAGE) sh -c "$(BUILD)"
else
	@echo "ERROR: need a local pdflatex or Docker" >&2; exit 1
endif

figures:
	python3 figures/make_figures.py

clean:
	rm -f paper.pdf paper.aux paper.log paper.out paper.toc paper.bbl paper.blg
