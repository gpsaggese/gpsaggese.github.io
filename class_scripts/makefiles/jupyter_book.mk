# Targets for a dir with a Jupyter Book in `jupyter_book/`.

# The venv is shared by all the Jupyter Books.
JB_VENV ?= $(HOME)/src/venv/client_venv.jupyter_book2
JB_DIR = $(GIT_ROOT)/$(CLASS)/jupyter_book
JB_RUN = cd $(JB_DIR) && . $(JB_VENV)/bin/activate &&

##@ Jupyter Book
.PHONY: jupyter_book_venv jupyter_book jupyter_book_serve publish_jupyter_book \
	deploy_jupyter_book

jupyter_book_venv:  ## Create the venv to build the book
	python3 -m venv $(JB_VENV)
	$(JB_VENV)/bin/pip install -r $(JB_DIR)/requirements.txt

jupyter_book:  ## Build the static HTML
	$(JB_RUN) jupyter-book build --html

jupyter_book_serve:  ## Serve the book on localhost with live reload
	$(JB_RUN) jupyter-book start

publish_jupyter_book:  ## Build and copy the book into website/docs/
	$(RUN) website/publish_jupyter_books.sh --books $(CLASS)

deploy_jupyter_book:  ## Same, then DEPLOY the public website
	$(RUN) website/publish_jupyter_books.sh --books $(CLASS) --deploy
