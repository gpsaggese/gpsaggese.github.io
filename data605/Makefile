# Run `make help` in this dir, or `make -C data605 help` from the root.

GIT_ROOT := $(shell git rev-parse --show-toplevel)
MK_DIR = $(GIT_ROOT)/class_scripts/makefiles

include $(MK_DIR)/base.mk
include $(MK_DIR)/lectures.mk
include $(MK_DIR)/tutorials.mk
include $(MK_DIR)/jupyter_book.mk

##@ DATA605
.PHONY: test

test:  ## Run the tests of the course
	$(RUN) pytest $(CLASS)/test
