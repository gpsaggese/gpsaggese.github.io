- Edit book
  ```
  > vi book_springer/lectures_source/Lesson02.1*.smd book_springer/book/Lesson02.1*.tex
  ```

- Run `invoke -r book_springer --list` to list all the tasks

- Each step below shows the `invoke` command and the command that it runs
  - Run both from the root of the repo

- Render one set of slides, rebuilding on every save
  ```bash
  > invoke -r book_springer slides_watch --lid 02.1

  > gen_slides.py -i book_springer/02.1 --daemon
  ```

- Render and publish all the slides
  ```bash
  > invoke -r book_springer release_slides_all

  > gen_slides.py \
      --files "$(ls book_springer/lectures_source/Lesson*.smd)" \
      --action release \
      --notes_to_pdf_args="--skip_action open_pdf" \
      --no_abort_on_error
  ```

- Render the entire book
  ```bash
  > invoke -r book_springer book

  > run_latex.py -i book_springer/book/book.tex --num_passes 3
  ```

- Render the entire book, rebuilding on every save
  ```bash
  > invoke -r book_springer book_watch

  > run_latex.py -i book_springer/book/book.tex --daemon
  ```

//  > class_scripts/create_book_toc_from_slides.py --max_level 2
