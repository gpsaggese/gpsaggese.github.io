# Notebook Skills

- Applied `notebook.fix_logging` and `notebook.format_md_cells` to the 2 notebooks
  - `fix_logging` changed only `gensim.example.ipynb`: the utils import moved
- Checked the other `notebook.*` skills, without applying them
  - Nothing to change for `split_header_cells` and `delete_dead_code`
  - `fix_packages`: `scipy` is not listed, but `gensim` installs it
  - `split_cells`, `refactor_to_utils`, `create_api_intro`: small gaps, left as is
  - The rest create new notebooks or widgets, or rename shared functions
