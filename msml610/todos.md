# BACKLOG

### [ ] Move the Syllabi to markdown in the repo

Also check which of these files need to be moved / converted

https://drive.google.com/drive/folders/1USdEuRVsy-NUCJgJZrU3rCv4DUTttECd

### [ ] fix nbconvert test stuck in umd_classes

pytest msml610/tutorials/L05_statistical_learning/test/test_docker_all.py::Test_docker::test1 -s --dbg

Add a way to see the output and then maybe switch to papermill?

### [ ] Improve docker_jupyter.sh

Modify docker_jupyter.sh
to open the directory that it's

http://localhost:8888/lab/workspaces/auto-n/tree/git_root/msml610/tutorials/L05_statistical_learning

### [ ] Finish MCTS slides and tutorials in msml610

In class_project/project_template/Dockerfile there should be a venv all in the same
place for all the containers (ideally /opt/...)

- Finish slides for the book msml610/lectures/Lesson09.8-MonteCarlo_Tree_Search.pdf
- Use the MCTS code as example (e.g., Connect4 or Connect10) of the slides
  - Create notebook to show various analysis aligned to the slides
- Create a tutorial for other packages that implement mcts directly
- Write blog for MCTS (for example)

- Implement AlphaZero / AlphaGo / muZero
- Same treatment (slides, examples, blog)

- Apply AlphaZero approach to some discrete examples (bin packing, TSP, ...)
- Read papers from SOTA analysis
- Implement a few examples, compare to SOTA
- Paper on the results

### [ ] Use def sign
- Use eq.delta in all the .typ slides and \def.eq in all smd slides
- Do this transform as you go

### [ ] Convert png images into diagrams
/figure.create_tikz or create_svg

Unclear which one is best

### [ ] Create Book Chapter for L04*

- Run msml610/prompt.pipeline.review_slides_and_create_chapter.md

### [ ] Slides for Search Alogs
- Create slides for minimax, alpha-beta, a*
- Same style of msml610/lectures_source/Lesson09.8-MonteCarlo_Tree_Search.smd
- Use prompt `book_proposals/prompt.slides.create_from_topics.md`
- Create notebooks
- Move code from research/Implement_MonteCarlo_Tree_Search_and_Alpha_Zero/ to msml610
- Reorg the notebooks

### [ ] Create Slides about Probabilistic Programming
- Gaussian processes for continuous uncertainty: kernels, posterior inference,
  and extrapolation
- Variational inference for scalable Bayesian modeling: ELBO, amortized
  inference, and gradient estimation
- Normalizing flows: flexible density estimation for complex posterior
  approximation
- Probabilistic programming: specifying generative models in Pyro, NumPyro, and
  Stan
- Calibration and uncertainty quantification: coverage guarantees and conformal
  prediction
- Neural posterior estimation: learning to invert simulators and likelihood-free
  inference

### [ ] Create Slides Advanced Topics for Time Series Predictions

- Self-Supervised and Representation Learning for Time Series
  - Contrastive learning (e.g., TS-TCC, SimCLR adaptations)
  - Predictive coding models (e.g., CPC)
  - Applications: few-shot forecasting, anomaly detection

- Hierarchical Bayesian Forecasting
  - Multi-level time series models
  - Shrinkage across groups
  - Handling partial pooling across different but related series

- Reinforcement Learning for Time Series Decision Making
  - Forecasting coupled with decision making
  - Inventory control, dynamic pricing
  - Predict-then-Optimize pipelines

- Transformers and Attention Mechanisms for Time Series
  - Temporal Fusion Transformer (TFT)
  - Informer, Autoformer, FEDformer
  - Handling long-term dependencies better than RNNs

- Energy-Based Models and Diffusion Models for Forecasting
  - Energy-based forecasting models
  - Diffusion probabilistic models adapted for sequences

- Time Series Generative Models
  - GANs for time series (e.g., TimeGAN)
  - Variational Autoencoders (VAEs) for synthetic data generation
  - Applications: simulation, data augmentation

- Long-Horizon Forecasting Challenges
  - Distribution shift over long horizons
  - Degradation of model accuracy
  - Specialized architectures: recurrent decoders, multi-resolution forecasting

- Uncertainty Quantification and Calibration
  - Prediction intervals
  - Coverage probability and reliability diagrams
  - Post-hoc calibration (e.g., temperature scaling)

### [ ] Rename lecture slide source files to .smd with L-prefix naming

* Repo: umd_classes + helpers

* Problem
- Lecture slide sources live as `.smd` under `lectures_source/`
  - E.g., `msml610/lectures_source/Lesson01.1-AI_and_Machine_Learning.txt`
- Naming is inconsistent and too long
- The new style is:
  - `Lesson` -> `L`
  - Keep `XY.Z` numbering
  - Words lowercase-with-underscores
- The goal is to have a name pattern like:
  `L01.1-AI_and_machine_learning.smd`

* Solution

- [ ] PR1: Update the

- Write a script (or extend `coding.rename` skill flow) that renames all
  `lectures_source/*.txt` files to the new `L<XY>.<Z>-<name>.smd` pattern
- Update every reference to the old filenames (slide-gen scripts, `gen_slides.py`,
  `notes_to_pdf.py`, test fixtures, docs) via `git.move`/`git.update_references`
  conventions
- Run affected unit tests (`msml610/test`, `data605/test`) to confirm nothing
  broke

- [ ] PR2: Port frontmatter
- Port each file's frontmatter to the style expected by the Latex/Typst
  pipeline (see `notes_to_pdf.py` frontmatter handling)

- Examples
  - `msml610/lectures_source/Lesson01.1-Intro.txt` ->
    `msml610/lectures_source/L01.1-intro.smd`

### [ ] Consider merging L02.1 and L02.2

### [ ] Fix the format of book_map.md

- `msml610/book_map.md` is a progress tracker, with no Summary or Detailed TOC
  - [ ] Convert it per `book_map.rules.md`, or rename it (e.g., `progress.md`)
  - [ ] Reconcile its two deck lists

### [ ] Fix spilled slides and wrong greedy claim in Lesson09.3

- **Type**: bug
- **Importance**: medium
- **Fix complexity**: low
- **Ready**: yes
- **Description**:
  - Builds broke on images never committed (fixed). Lesson09.3 still spills 12 slides
    and says greedy is worse than fixed-`$\epsilon$`: simulation shows the reverse
- **Solution**:
  - Say both have linear regret. Run `/slides.fix_rendered_pdf` on the `.smd` file
  - Verify with `notes_to_pdf.py`: every slide after the cover has a title

# DONE
