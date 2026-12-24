# Targets for a dir with Typst book chapters in `book/*.typ`.
# Include it after `lectures.mk`, which defines `gen_chapter`.

##@ Typst book chapters (LID=01.1)
.PHONY: chapter chapter_watch release_chapter release_chapters chapters_all \
	lint_chapters book_pdf

chapter:  ## Build one chapter PDF into book.tmp/
	$(call require,LID,01.1)
	$(RUN) render_book_chapter.py -i $(CLASS)/$(LID)

chapter_watch:  ## Rebuild one chapter on every save
	$(call require,LID,01.1)
	$(RUN) render_book_chapter.py -i $(CLASS)/$(LID) --daemon

release_chapter:  ## Build one chapter PDF and publish it to book/
	$(call require,LID,01.1)
	$(RUN) render_book_chapter.py -i $(CLASS)/$(LID) --action release

release_chapters:  ## Publish the chapters in LECTURES='01.2:02*'
	$(call require,LECTURES,'01.2:02*')
	$(FOR_LOOP) $(LECTURES_ARG) --action release_book_chapters_pdf

chapters_all:  ## Compile and compress all the chapters into book/
	$(RUN) files=$$(ls $(CLASS)/book/*.typ) && \
		run_typst.py --files "$$files" --skip_action open_pdf \
		--action compress_pdf

lint_chapters:  ## Lint the chapters in GLOB (edits them)
	$(RUN) files=$$(ls $(CLASS)/book/Lesson$(GLOB)*.typ) && \
		lint_text.py --files "$$files"

book_pdf:  ## Merge the chapter PDFs into one tmp.*.pdf
	$(RUN) concatenate_pdfs.py \
		--input_files "$(CLASS)/book/Lesson*.pdf" \
		--output_file $(CLASS)/tmp.$(CLASS).book.pdf
