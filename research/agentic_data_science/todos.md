# BACKLOG

### [ ] Create alternative benchmarks
- Perturbe the data sets against overfitting
  - Change numbers in the data sets, but same structure (this checks if models are
    overfitting 
  - Generate datasets with similar concept / structure
    - Verify them by hand

- Add more benchmarks from Kaggle
  - We can do MSML610 and DATA605 projects

### [ ] Are the models overfitting to the existing datasets?
- See how the models do when they run on "perturbed" datasets
  - Do the performance get worse?

### [ ] Make the bake_off a separate project / paper
- Move the project to `research/data_science_harness`?
- The bake-off is a "benchmark harness" which makes it easy to add / run tests
- Info about the benchmark
  - docs, download, stars, arxiv paper
  - How many tests, etc

### [ ] Study effect of harness / model / benchmark
- We want to separate the 3 dimensions
  - effect of the "harness"
  - model
  - benchmark
- Run the same tests for different models (and reasoning levels)
- Is the ranking consistent across the 3 dimensions?
- Is the ranking stable within stat significance (see other MSML610 papers about
  benchmark ranking)

### [ ] Ideas for our DS agent
- Can / should we build on top of the existing agents?
- How to fine tune the prompt to improve data science reasoning?
  - See Tukey project
- Add tools and DS recipe to guide the DS agents towars best practice
- Add hypothesis counting to control overfitting
- Use auto research loop on prompt
  - Use the benchmark harness to "fine tune" the prompt
  - Compare the prompt tuning to finetuning the model weights

### [ ] SOTA of EDA agents
- Automate generating a report from EDA
- It was done by a student but it was a mess. Extract the good stuff

### [ ] Write paper on research/agentic_data_science/

- Look at project class
  - RL_for_auto_EDA.md — build Claude-Code-equivalent agent for data
    science: drop it on unknown dataset, it runs EDA loop, forms hypotheses,
    tests with stats tools, converges on correct model. RL used to train it.
    Note: PR #527 already added a prototype for this (RL auto-EDA harness),
    status draft, 15% specs.
  - Benchmarking_Data_Science_Agents.md — comparative study of benchmarks
    (SWE-bench, GAIA, MLE-Bench) measuring agent perf on data analysis, ML
    engineering, multi-step reasoning.
  - Comparison_of_Data_Science_Agents.md — survey of data science
    agents, spans AutoML tools (AutoGluon, PyCaret) to notebook assistants
    (Jupyter AI) to multi-agent frameworks (AutoGen, CrewAI). Covers auto EDA,
    feature engineering, algo selection, hyperparameter tuning. Status: in
    progress.

Tangential: MDL_Extensions_with_Research_Process.md uses AutoML pipeline
search cost as example for MDL complexity measure. Not core auto-EDA/ML topic,
skip unless you want theory link.

# DONE
