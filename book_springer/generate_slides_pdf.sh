#!/bin/bash -xe
# """
# Generate and release the PDF of all the book_springer lecture slides.
# """

# Build every `Lesson*.smd` and copy the PDFs to `book_springer/lectures_pdf/`.
gen_slides.py \
  --files "$(ls book_springer/lectures_source/Lesson*.smd | xargs)" \
  --action release \
  --notes_to_pdf_args="--skip_action open_pdf" \
  --no_abort_on_error

# Alternative: build and release the PDFs with the lesson loop.
# for_loop_lessons.py --class book_springer \
#   --action generate_slides_pdf --action release_slides_pdf
