# Semantic Kernel Housing Price Analyzer

A Microsoft Semantic Kernel agent answers questions about the
[UCI Real Estate Valuation](https://archive.ics.uci.edu/dataset/477/real+estate+valuation+data+set)
dataset. The language model chooses among six plugin functions, and Python
and scikit-learn do all the analysis. MSML610 Fall 2026, issue #668, group 15:
Tejarsha Chappidi and Muazuddin Syed.

## Quick Start

- Prerequisites: Docker. Live agent answers also need a Groq API key or a
  local Ollama server; the notebooks run offline without them
- From the root of the repository, build the image and start JupyterLab:
  ```bash
  > cd class_project/msml610/Fall2026/projects/UmdTask668_MSML610_Fall2026_SemanticKernel_Housing_Price_Analyzer
  > ./docker_build.sh
  > ./docker_jupyter.sh
  ```
- Optional, for live answers: run `cp .env.example .env`, then set
  `HOUSING_LLM_PROVIDER=groq` and `GROQ_API_KEY`, or run `ollama pull qwen3:4b`
  and `ollama serve` on the host. `.env` is ignored by Git
- Work through the notebooks in order:
  1. [`UmdTask668_MSML610_Fall2026_SemanticKernel_Housing_Price_Analyzer.API.ipynb`](UmdTask668_MSML610_Fall2026_SemanticKernel_Housing_Price_Analyzer.API.ipynb):
     the Semantic Kernel API (kernel, plugins, automatic function calling,
     execution traces) on synthetic data
  2. [`UmdTask668_MSML610_Fall2026_SemanticKernel_Housing_Price_Analyzer.example.ipynb`](UmdTask668_MSML610_Fall2026_SemanticKernel_Housing_Price_Analyzer.example.ipynb):
     the full analysis of the UCI data and the agent's answers, checked
     against Python. Set `RUN_LIVE = True` for live answers
- To run the tests or ask the agent from the command line, see
  [Running the Project](TECHNICAL_GUIDE.md#running-the-project) and
  [Testing](TECHNICAL_GUIDE.md#testing)
- Docker details: [project template README](../../../../project_template/docker_scripts.README.md)
- More: [TECHNICAL_GUIDE.md](TECHNICAL_GUIDE.md) (architecture, functions,
  tests) and [REPORT.md](REPORT.md) (methodology, results, limitations)
