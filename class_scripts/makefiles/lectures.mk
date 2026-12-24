# Targets for a dir with lecture sources in `lectures_source/Lesson*.smd`.
#
# Variables:
# - `LID`: one lesson, e.g., `LID=01.1`
# - `GLOB`: glob of the lesson number prefix, e.g., `GLOB='0[12]'`
# - `LECTURES`: `for_loop_lessons.py` selection, e.g., `LECTURES='01*:02*'` or
#   `LECTURES=01.1-03.2`
# - `MODE`, `MODEL`: format and LLM used to generate a book chapter

GLOB ?= *
MODE ?= typst_aima
MODEL ?= openrouter/anthropic/claude-opus-4.6

SRC_DIR = $(CLASS)/lectures_source
# An empty match makes `ls` fail, which stops the recipe.
LIST_SLIDES = files=$$(ls $(SRC_DIR)/Lesson$(GLOB)*.smd)
LECTURES_ARG = $(if $(LECTURES),--lectures "$(LECTURES)")
FOR_LOOP = $(RUN) for_loop_lessons.py --class $(CLASS)
SKIP_OPEN = --notes_to_pdf_args="--skip_action open_pdf"

##@ Slides of one lecture (LID=01.1)
.PHONY: slides slides_watch release_slides lint_slides

slides:  ## Build the PDF into lectures_pdf.tmp/
	$(call require,LID,01.1)
	$(RUN) gen_slides.py -i $(CLASS)/$(LID)

slides_watch:  ## Rebuild the PDF on every save
	$(call require,LID,01.1)
	$(RUN) gen_slides.py -i $(CLASS)/$(LID) --daemon

release_slides:  ## Build the PDF and publish it to lectures_pdf/
	$(call require,LID,01.1)
	$(RUN) gen_slides.py -i $(CLASS)/$(LID) --action release

lint_slides:  ## Lint the source (edits it)
	$(call require,LID,01.1)
	$(RUN) files=$$(ls $(SRC_DIR)/Lesson$(LID)*.smd) && \
		lint_text.py --files "$$files"

##@ Slides of many lectures (GLOB='0[12]' to select, default all)
.PHONY: slides_all release_slides_all

slides_all:  ## Build the PDFs into lectures_pdf.tmp/
	$(RUN) $(LIST_SLIDES) && \
		gen_slides.py --files "$$files" $(SKIP_OPEN) --no_abort_on_error

release_slides_all:  ## Build and PUBLISH the PDFs, even unreleased lectures
	$(RUN) $(LIST_SLIDES) && \
		gen_slides.py --files "$$files" --action release $(SKIP_OPEN) \
		--no_abort_on_error

##@ Generated material (LID=01.1 or LECTURES='01*:02*')
.PHONY: gen_chapter commentary commentary_all commentary_pdf quizzes recap \
	video_script toc class_links

gen_chapter:  ## Generate a book chapter with an LLM (overwrites it)
	$(call require,LID,01.1)
	$(RUN) gen_book_chapter.py -i $(CLASS)/$(LID) --mode $(MODE) \
		--llm_backend hllm_cli_exec --model $(MODEL) --no_incremental

commentary:  ## Generate the slide commentary of one lecture with an LLM
	$(call require,LID,01.1)
	$(RUN) gen_lecture_commentary.py $(CLASS)/$(LID) --image_type jpg

commentary_all:  ## Generate the slide commentary of many lectures
	$(FOR_LOOP) $(LECTURES_ARG) --action generate_lecture_commentary

commentary_pdf:  ## Merge the commentary PDFs into one tmp.*.pdf
	$(RUN) concatenate_pdfs.py \
		--input_files "$(CLASS)/lectures_commentary/Lesson*.pdf" \
		--output_file $(CLASS)/tmp.$(CLASS).commentary.pdf

quizzes:  ## Generate the multiple choice quizzes
	$(FOR_LOOP) $(LECTURES_ARG) --action generate_class_quizzes

recap:  ## Generate the recap questions
	$(FOR_LOOP) $(LECTURES_ARG) --action generate_class_recap

video_script:  ## Generate the video scripts
	$(FOR_LOOP) $(LECTURES_ARG) --action generate_script

toc:  ## Write all_tocs.md from the headers of all the lectures
	$(FOR_LOOP) --action generate_toc

class_links:  ## Write the links page under website/docs/class_links/
	$(RUN) publish_class_links.py --dir $(CLASS) \
		--out_file website/docs/class_links/$(CLASS).links.html \
		--do_not_fail_on_warnings --use_master

##@ Statistics
.PHONY: count_slides count_words count_pages

count_slides:  ## Count slides, headers, and words per lecture
	$(RUN) count_lecture_slides.py $(CLASS)

count_words:  ## Count words
	$(RUN) count_words.py $(CLASS)

count_pages:  ## Count the pages of the published slide PDFs
	$(RUN) count_pdf_pages.py --dir $(CLASS)/lectures_pdf
