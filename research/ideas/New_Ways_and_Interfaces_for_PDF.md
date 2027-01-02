# New Ways and Interfaces for PDF

## Core Idea

- Progressive disclosure (abstract -> content)
- Convert into bullet points
- Highlight a chunk and get a summary
- Cross reference
- Format everything in the same way
  - Pros
  - Cons
- Extract best ideas
- Articles

## Existing code

- [`convert_pdf_to_md.py`](/helpers_root/dev_scripts_helpers/documentation/convert_pdf_to_md.py):
  extracts the text and images of a PDF
- [`summarize_md.py`](/helpers_root/dev_scripts_helpers/documentation/summarize_md.py):
  summarizes each section with an LLM
- [`download_academic_paper_to_md.py`](/helpers_root/dev_scripts_helpers/download/download_academic_paper_to_md.py):
  downloads papers as Markdown
