CHAPTERS := $(wildcard [0-9][0-9]_*.tex)
RENDERED := $(addprefix build/,$(CHAPTERS))

.PHONY: all
all: build/paper.pdf

build/%.tex: %.tex render_figures.awk | build
	awk -f render_figures.awk $< > $@

build/paper.pdf: paper.tex style.tex reference.tex $(RENDERED)
	cd .. && tectonic --untrusted --outdir paper/build - < paper/paper.tex
	mv build/texput.pdf $@

build:
	mkdir -p build
