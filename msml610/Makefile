# Run `make help` in this dir, or `make -C msml610 help` from the root.

GIT_ROOT := $(shell git rev-parse --show-toplevel)
MK_DIR = $(GIT_ROOT)/class_scripts/makefiles

include $(MK_DIR)/base.mk
include $(MK_DIR)/lectures.mk
include $(MK_DIR)/typst_book.mk
include $(MK_DIR)/tutorials.mk
include $(MK_DIR)/jupyter_book.mk

##@ MSML610
.PHONY: release sync_figs test

# Lint chapters 01 and 02, then publish chapters 01.2 to the end of 02.
release: GLOB = 0[12]
release: LECTURES = 01.2:02*
release: lint_chapters release_chapters  ## Publish chapters 01.2 to 02.x

sync_figs:  ## Copy the tutorial PNGs to the lecture figures and `git add`
	$(RUN) find $(CLASS)/tutorials/figures -maxdepth 1 -name '*.png' \
		-exec cp -f {} $(CLASS)/lectures_source/figures/ \;
	$(RUN) git add $(CLASS)/lectures_source/figures

test:  ## Run the tests of the course
	$(RUN) pytest $(CLASS)/test
