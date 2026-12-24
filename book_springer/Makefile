# Run `make help` in this dir, or `make -C book_springer help` from the root.

GIT_ROOT := $(shell git rev-parse --show-toplevel)
MK_DIR = $(GIT_ROOT)/class_scripts/makefiles

include $(MK_DIR)/base.mk
include $(MK_DIR)/lectures.mk
include $(MK_DIR)/tutorials.mk

# The chapters of this book are LaTeX.
MODE = springer_latex

##@ LaTeX book
.PHONY: book book_watch lint_book

book:  ## Build book/book.pdf
	$(RUN) run_latex.py -i $(CLASS)/book/book.tex --num_passes 3

book_watch:  ## Rebuild book/book.pdf on every save
	$(RUN) run_latex.py -i $(CLASS)/book/book.tex --daemon

lint_book:  ## Lint all the .tex files of the book (edits them)
	$(RUN) for file in $(CLASS)/book/*.tex; do \
		lint_text.py -i $$file --use_dockerized_prettier || exit 1; \
	done
