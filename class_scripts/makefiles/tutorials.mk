# Targets for a dir whose `tutorials/` (or `tutorials/*/`) have a
# `docker_build.sh`.

# Dirs with a Docker project, relative to the root of the repo.
DOCKER_DIRS = $(patsubst $(GIT_ROOT)/%/docker_build.sh,%,$(wildcard \
	$(GIT_ROOT)/$(CLASS)/tutorials/docker_build.sh \
	$(GIT_ROOT)/$(CLASS)/tutorials/*/docker_build.sh))

##@ Tutorials
.PHONY: docker_build_all check_containers test_tutorials

# A failed build does not stop the others.
docker_build_all:  ## Build all the tutorial images (ARGS=--no-cache)
	@succeeded=""; failed=""; \
	for dir in $(DOCKER_DIRS); do \
		echo "##### Building '$$dir' #####"; \
		if (cd $(GIT_ROOT)/$$dir && ./docker_build.sh $(ARGS)); then \
			succeeded="$$succeeded $$dir"; \
		else \
			echo "ERROR: build failed for '$$dir'"; \
			failed="$$failed $$dir"; \
		fi; \
	done; \
	echo; echo "##### Summary #####"; \
	echo "Succeeded:$${succeeded:- none}"; \
	echo "Failed:$${failed:- none}"; \
	test -z "$$failed"

# Check both Apple `container` and Docker.
check_containers:  ## Show which tutorial images are built and running
	@format="%-55s %-45s %-12s %-12s %-12s %-12s\n"; \
	printf "$$format" TUTORIAL IMAGE APPLE_BUILT APPLE_RUN DOCKER_BUILT \
		DOCKER_RUN; \
	for dir in $(DOCKER_DIRS); do \
		image=$$(. $(GIT_ROOT)/$$dir/docker_name.sh; echo $$FULL_IMAGE_NAME); \
		apple_built=no; apple_run=no; docker_built=no; docker_run=no; \
		container image list --format json 2>/dev/null | \
			grep -q "\"$$image\"" && apple_built=yes; \
		container list --all --format json 2>/dev/null | \
			grep -q "\"$$image\"" && apple_run=yes; \
		docker images --format '{{.Repository}}' 2>/dev/null | \
			grep -qx "$$image" && docker_built=yes; \
		docker ps -a --filter "ancestor=$$image" --format '{{.ID}}' \
			2>/dev/null | grep -q . && docker_run=yes; \
		printf "$$format" "$$dir" "$$image" $$apple_built $$apple_run \
			$$docker_built $$docker_run; \
	done

test_tutorials:  ## Run the tutorial tests
	$(RUN) pytest $(CLASS)/tutorials
