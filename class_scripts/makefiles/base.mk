# Targets shared by all the course and book Makefiles.
#
# Include it from `<dir>/Makefile`:
#   GIT_ROOT := $(shell git rev-parse --show-toplevel)
#   include $(GIT_ROOT)/class_scripts/makefiles/base.mk
#
# The class scripts resolve paths from the root of the repo, so every recipe
# starts with `$(RUN)`.

# The course / book dir is the dir of the `Makefile` that includes this file.
CLASS := $(notdir $(patsubst %/,%,$(dir $(abspath $(firstword $(MAKEFILE_LIST))))))

RUN = cd $(GIT_ROOT) &&

# Fail if the variable `$(1)` is empty, showing `$(2)` as an example value.
require = @test -n "$($(1))" || \
	{ echo "ERROR: set $(1), e.g., make $@ $(1)=$(2)"; exit 1; }

.DEFAULT_GOAL := help

##@ General
.PHONY: help lint_md

help:  ## Show the targets
	@awk 'BEGIN {FS = ":.*## "} \
		/^##@/ {printf "\n%s\n", substr($$0, 5)} \
		/^[a-zA-Z0-9_]+:.*## / {printf "  %-24s %s\n", $$1, $$2}' \
		$(MAKEFILE_LIST)

lint_md:  ## Lint the top-level markdown files of this dir (edits them)
	$(RUN) files=$$(ls $(CLASS)/*.md) && lint_text.py --files "$$files"
