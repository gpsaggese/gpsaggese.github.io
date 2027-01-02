# Research Ideas

- This directory contains research project idea documents for data science,
  machine learning, and AI engineering topics.

- Each file describes a potential research project, study, or tutorial with
  motivation, methodology, and expected outcomes

## Sources of Ideas
- Follow up to current research directions
- Improve / redo research ideas that were started but not done well
- Chapters of books

## Workflows

- The `/research_idea.*` skills in `.claude/skills/` automate the life cycle of an
  idea, following `.claude/skills/research_idea.rules.md` and the template
  `.claude/templates/research_idea.template.md`

- Capture new ideas:
  - `/research_idea.add <FILE>|<TEXT>`: split a raw dump of idea fragments, from a
    file or a text description, into titled ideas and, after approval, create one
    `<Idea_Name>.md` per idea
  - `/research_idea.brainstorm`: propose 5 new ideas in the spirit of the existing
    ones, saved to `research_idea.brainstorm.md` to pick from
  - `/bookmark.add`: attach links (e.g., papers, blogs) as TODOs to the related idea

- Refine ideas:
  - `/research_idea.format <FILE>`: rewrite an idea file to follow the template,
    without inventing content
  - `/research_idea.check_redundant`: find overlapping ideas and, after
    confirmation, merge them into the file with the most complete specs

- Track ideas:
  - `/research_idea.update_readme`: refresh the table below from the new idea
    files and the ones changed since the last commit of this README, sorted by
    `Priority`, then `Status`, then project name
  - Change the status by editing the `Status` column of the table below

- Turn an idea into a paper:
  - `/research_idea.write_draft_paper <IDEA_FILE>`: write a conference paper draft
    in `papers/<Paper_Name>/` from the template in `papers/template/`

- A typical flow is:
  1. Create ideas with `/research_idea.add` or `/research_idea.brainstorm`
  2. Format each idea with `/research_idea.format`
  3. Merge duplicates with `/research_idea.check_redundant`
  4. Update the tracking table with `/research_idea.update_readme`
  5. Write a paper draft with `/research_idea.write_draft_paper`

- E.g.:
  ```text
  claude> /research_idea.add tmp.ideas.md
  claude> /research_idea.format research/ideas/Lean.md
  claude> /research_idea.update_readme
  ```

## Description of Files

- Each file `research/ideas/<Idea_Name>.md` describes one idea
- The table below tracks the ideas, with the same columns as the tables in
  `tutorials/README.md`:
  - `Project name`: the name of the idea file, without `.md`
  - `Link`: the link to the idea file
  - `Priority`: `high` for the ideas that GP marks as most interesting and relevant
    to the current research, empty otherwise
  - `Status`: the status of the idea, which lives only in this column
    - `01.draft`: early-stage idea, whose specs a human still needs to review
    - `02.ready`: the specs are reviewed and people can start working on it
    - `03.in_progress`: actively being worked on
    - `04.done`: project is completed
  - `Authors`: the GitHub users of the people working on the idea
  - `GitHub Issue`: the GitHub issue used to do the work
  - `Session`: when the work was done (e.g., `MSML610_Fall2026`), taken from the
    `Result` dir
  - `Result`: the link to the dir with the result of the work
- A row with `Authors`, `GitHub Issue`, `Session`, or `Result` set is in
  `03.in_progress` or `04.done`
- A row in `04.done` has `GitHub Issue`, `Session`, and `Result` set; `TODO` marks
  a value still to find

| Project name | Link | Priority | Status | Authors | GitHub Issue | Session | Result |
| :----------- | :--- | :------- | :----- | :------ | :----------- | :------ | :----- |
| Language_Mixing_LLM_and_Code | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Language_Mixing_LLM_and_Code.md) | high | 01.draft |  |  |  |  |
| Unit_Testing_LLM_Skills | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Unit_Testing_LLM_Skills.md) | high | 01.draft |  |  |  |  |
| Analysis_of_Apple_Containers | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Analysis_of_Apple_Containers.md) |  | 01.draft |  |  |  |  |
| Benchmarking_Backtest_Overfitting_Tests | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Benchmarking_Backtest_Overfitting_Tests.md) |  | 01.draft |  |  |  |  |
| Blog_Cross_Posting_and_Engagement_System | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Blog_Cross_Posting_and_Engagement_System.md) |  | 01.draft |  |  |  |  |
| Causal_Analysis_of_GPs_law | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Causal_Analysis_of_GPs_law.md) |  | 01.draft |  |  |  |  |
| Causal_Analysis_of_Hedge_Fund_Performance | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Causal_Analysis_of_Hedge_Fund_Performance.md) |  | 01.draft |  |  |  |  |
| Closed_Form_Formula_Discovery | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Closed_Form_Formula_Discovery.md) |  | 01.draft |  |  |  |  |
| Code_Visualization | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Code_Visualization.md) |  | 01.draft |  |  |  |  |
| Codebase_autocleanup | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Codebase_autocleanup.md) |  | 01.draft |  |  |  |  |
| Codebase_automerge | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Codebase_automerge.md) |  | 01.draft |  |  |  |  |
| Complete_blogs | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Complete_blogs.md) |  | 01.draft |  |  |  |  |
| Compression_as_Proxy_for_Understanding | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Compression_as_Proxy_for_Understanding.md) |  | 01.draft |  |  |  |  |
| Compute_Test_Transitive_Closure | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Compute_Test_Transitive_Closure.md) |  | 01.draft |  |  |  |  |
| Create_a_Small_Large_Language_Model_for_Kids_Book | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Create_a_Small_Large_Language_Model_for_Kids_Book.md) |  | 01.draft |  |  |  |  |
| Create_a_Small_Large_Language_Model_for_Python | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Create_a_Small_Large_Language_Model_for_Python.md) |  | 01.draft |  |  |  |  |
| Create_a_tutorial_about_Sampling | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Create_a_tutorial_about_Sampling.md) |  | 01.draft |  |  |  |  |
| Create_Chrome_Extension_To_Extract_Your_Data | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Create_Chrome_Extension_To_Extract_Your_Data.md) |  | 01.draft |  |  |  |  |
| Create_MCP_to_extract_text | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Create_MCP_to_extract_text.md) |  | 01.draft |  |  |  |  |
| Create_Prediction_Market_on_blockchain | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Create_Prediction_Market_on_blockchain.md) |  | 01.draft |  |  |  |  |
| Create_script_to_apply_prompt_in_chunks | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Create_script_to_apply_prompt_in_chunks.md) |  | 01.draft |  |  |  |  |
| Cursor_for_writing_terminal | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Cursor_for_writing_terminal.md) |  | 01.draft |  |  |  |  |
| Datasets_for_Training_and_Distilling_LLMs | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Datasets_for_Training_and_Distilling_LLMs.md) |  | 01.draft |  |  |  |  |
| Detecting_and_Humanizing_LLM_Text | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Detecting_and_Humanizing_LLM_Text.md) |  | 01.draft |  |  |  |  |
| Differentiable_Embeddings_for_Math_and_Code | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Differentiable_Embeddings_for_Math_and_Code.md) |  | 01.draft |  |  |  |  |
| Differentiable_Gumbel_Softmax | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Differentiable_Gumbel_Softmax.md) |  | 01.draft |  |  |  |  |
| Differentiable_Problems_Taxonomy | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Differentiable_Problems_Taxonomy.md) |  | 01.draft |  |  |  |  |
| Differentiable_REINFORCE | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Differentiable_REINFORCE.md) |  | 01.draft |  |  |  |  |
| Differentiable_Relaxation | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Differentiable_Relaxation.md) |  | 01.draft |  |  |  |  |
| Differentiable_Reparameterization | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Differentiable_Reparameterization.md) |  | 01.draft |  |  |  |  |
| Differentiable_Sinkhorn | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Differentiable_Sinkhorn.md) |  | 01.draft |  |  |  |  |
| Differentiable_Straight_Through_Estimator | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Differentiable_Straight_Through_Estimator.md) |  | 01.draft |  |  |  |  |
| Differentiable_Surrogate_Losses | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Differentiable_Surrogate_Losses.md) |  | 01.draft |  |  |  |  |
| Distribution_of_Complexity_Across_Exponential_Complexity_Problems | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Distribution_of_Complexity_Across_Exponential_Complexity_Problems.md) |  | 01.draft |  |  |  |  |
| Document_and_improve_Blockchain_Python_workflow | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Document_and_improve_Blockchain_Python_workflow.md) |  | 01.draft |  |  |  |  |
| Document_MCP | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Document_MCP.md) |  | 01.draft |  |  |  |  |
| Explainability_via_Distillation_into_an_Interpretable_Form | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Explainability_via_Distillation_into_an_Interpretable_Form.md) |  | 01.draft |  |  |  |  |
| Forgetting_Mechanisms | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Forgetting_Mechanisms.md) |  | 01.draft |  |  |  |  |
| Fouriered_Learning | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Fouriered_Learning.md) |  | 01.draft |  |  |  |  |
| Hierarchical_Planning_with_Uncertainty | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Hierarchical_Planning_with_Uncertainty.md) |  | 01.draft |  |  |  |  |
| Hierarchical_Training | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Hierarchical_Training.md) |  | 01.draft |  |  |  |  |
| Homomorphic_Style_Encryption_of_Neural_Network_Weights | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Homomorphic_Style_Encryption_of_Neural_Network_Weights.md) |  | 01.draft |  |  |  |  |
| How_alpha_evolve | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/How_alpha_evolve.md) |  | 01.draft |  |  |  |  |
| How_to_improve_over_Google_Nest | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/How_to_improve_over_Google_Nest.md) |  | 01.draft |  |  |  |  |
| Hybrid_Memory_Scalable_Retrieval_and_Reasoning | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Hybrid_Memory_Scalable_Retrieval_and_Reasoning.md) |  | 01.draft |  |  |  |  |
| Improve_dockerized_executables | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Improve_dockerized_executables.md) |  | 01.draft |  |  |  |  |
| Intelligence_Market | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Intelligence_Market.md) |  | 01.draft |  |  |  |  |
| Intelligence_Server | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Intelligence_Server.md) |  | 01.draft |  |  |  |  |
| Knowledge_Base_Construction_from_Papers_and_Hacker_News_for_LLMs | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Knowledge_Base_Construction_from_Papers_and_Hacker_News_for_LLMs.md) |  | 01.draft |  |  |  |  |
| Kolmogorov_Complexity_Over_Time | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Kolmogorov_Complexity_Over_Time.md) |  | 01.draft |  |  |  |  |
| Lean | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Lean.md) |  | 01.draft |  |  |  |  |
| Learned_Confidence_Scoring_for_Model_Reasoning | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Learned_Confidence_Scoring_for_Model_Reasoning.md) |  | 01.draft |  |  |  |  |
| Learned_Image_and_Video_Compression_via_Adaptive_Regions | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Learned_Image_and_Video_Compression_via_Adaptive_Regions.md) |  | 01.draft |  |  |  |  |
| Learned_Optimal_Embedding_Encoding_for_a_Corpus | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Learned_Optimal_Embedding_Encoding_for_a_Corpus.md) |  | 01.draft |  |  |  |  |
| Learned_Optimizers | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Learned_Optimizers.md) |  | 01.draft |  |  |  |  |
| Learning_Rate_Scheduling_Architecture_Comparison | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Learning_Rate_Scheduling_Architecture_Comparison.md) |  | 01.draft |  |  |  |  |
| Learning_Verifiers_for_Open_Ended_Reasoning | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Learning_Verifiers_for_Open_Ended_Reasoning.md) |  | 01.draft |  |  |  |  |
| LLM_Collaborative_Editor | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/LLM_Collaborative_Editor.md) |  | 01.draft |  |  |  |  |
| LLM_for_Symbolic_Regression | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/LLM_for_Symbolic_Regression.md) |  | 01.draft |  |  |  |  |
| LLM_Reasoning_Failures_Scale | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/LLM_Reasoning_Failures_Scale.md) |  | 01.draft |  |  |  |  |
| Math_Primitives_for_Neural_Networks | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Math_Primitives_for_Neural_Networks.md) |  | 01.draft |  |  |  |  |
| MDL_Extensions_with_Research_Process | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/MDL_Extensions_with_Research_Process.md) |  | 01.draft |  |  |  |  |
| Measuring_Quality_of_Skills_and_Prompts | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Measuring_Quality_of_Skills_and_Prompts.md) |  | 01.draft |  |  |  |  |
| Merge_Google_Docs_and_Markdown | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Merge_Google_Docs_and_Markdown.md) |  | 01.draft |  |  |  |  |
| Minimizing_N_Dimensional_Functions_with_NN | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Minimizing_N_Dimensional_Functions_with_NN.md) |  | 01.draft |  |  |  |  |
| Noesis_Hybrid_Auction_Latency | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Noesis_Hybrid_Auction_Latency.md) |  | 01.draft |  |  |  |  |
| Noesis_Reputation_Detection_Bound | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Noesis_Reputation_Detection_Bound.md) |  | 01.draft |  |  |  |  |
| Noesis_Task_Unit_Definition | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Noesis_Task_Unit_Definition.md) |  | 01.draft |  |  |  |  |
| Number_Representations_that_Speed_Up_Gradient_Descent | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Number_Representations_that_Speed_Up_Gradient_Descent.md) |  | 01.draft |  |  |  |  |
| Optimal_Quantization_for_Training_Neural_Networks | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Optimal_Quantization_for_Training_Neural_Networks.md) |  | 01.draft |  |  |  |  |
| Optimal_training_holdout_split | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Optimal_training_holdout_split.md) |  | 01.draft |  |  |  |  |
| Packing_Multiple_Integers_per_Word_for_SIMD | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Packing_Multiple_Integers_per_Word_for_SIMD.md) |  | 01.draft |  |  |  |  |
| Predicting_Sports_Outcomes_from_Player_Level_Features | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Predicting_Sports_Outcomes_from_Player_Level_Features.md) |  | 01.draft |  |  |  |  |
| Pricing_model_for_Art | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Pricing_model_for_Art.md) |  | 01.draft |  |  |  |  |
| Progressive_Growing_of_Network_Resolution_and_Structure | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Progressive_Growing_of_Network_Resolution_and_Structure.md) |  | 01.draft |  |  |  |  |
| Prompt_fine_tuning | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Prompt_fine_tuning.md) |  | 01.draft |  |  |  |  |
| Ranking_under_uncertainty | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Ranking_under_uncertainty.md) |  | 01.draft |  |  |  |  |
| Removing_and_Externalizing_Factual_Knowledge_from_Neural_Networks | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Removing_and_Externalizing_Factual_Knowledge_from_Neural_Networks.md) |  | 01.draft |  |  |  |  |
| Robust_Reasoning_Under_Distribution_Shift | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Robust_Reasoning_Under_Distribution_Shift.md) |  | 01.draft |  |  |  |  |
| Solve_TSP_with_LLM | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Solve_TSP_with_LLM.md) |  | 01.draft |  |  |  |  |
| Solving_Differential_Equations_with_NN | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Solving_Differential_Equations_with_NN.md) |  | 01.draft |  |  |  |  |
| Spurious_Correlations_in_Long_Economic_Time_Series | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Spurious_Correlations_in_Long_Economic_Time_Series.md) |  | 01.draft |  |  |  |  |
| Streaming_Algorithms_Accuracy_Memory_Tradeoff | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Streaming_Algorithms_Accuracy_Memory_Tradeoff.md) |  | 01.draft |  |  |  |  |
| Structural_breaks | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Structural_breaks.md) |  | 01.draft |  |  |  |  |
| Survey_of_LLM_Quantization_Techniques | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Survey_of_LLM_Quantization_Techniques.md) |  | 01.draft |  |  |  |  |
| Survey_of_Open_Problems_Across_ML_Causal_AI_and_Finance | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Survey_of_Open_Problems_Across_ML_Causal_AI_and_Finance.md) |  | 01.draft |  |  |  |  |
| Symbolic_regression | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Symbolic_regression.md) |  | 01.draft |  |  |  |  |
| Text_to_Sign_Language_Video | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Text_to_Sign_Language_Video.md) |  | 01.draft |  |  |  |  |
| Time_as_a_Feature_in_Learning_Theory | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Time_as_a_Feature_in_Learning_Theory.md) |  | 01.draft |  |  |  |  |
| Tool_Agnostic_Few_Shot_Learning | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Tool_Agnostic_Few_Shot_Learning.md) |  | 01.draft |  |  |  |  |
| Track_Agents_in_Tmux | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Track_Agents_in_Tmux.md) |  | 01.draft |  |  |  |  |
| Train_LLM_on_simple_language | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Train_LLM_on_simple_language.md) |  | 01.draft |  |  |  |  |
| Tutorial_claude_agent_sdk | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Tutorial_claude_agent_sdk.md) |  | 01.draft |  |  |  |  |
| Use_agents_for_unit_test_coverage | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Use_agents_for_unit_test_coverage.md) |  | 01.draft |  |  |  |  |
| Use_agents_to_update_repo_doc | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Use_agents_to_update_repo_doc.md) |  | 01.draft |  |  |  |  |
| Validity_of_LLM_Agents_as_Human_Simulacra | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Validity_of_LLM_Agents_as_Human_Simulacra.md) |  | 01.draft |  |  |  |  |
| VC_Dimension_Dependent_Classifiers | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/VC_Dimension_Dependent_Classifiers.md) |  | 01.draft |  |  |  |  |
| VC_Dimension_of_Causal_Networks | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/VC_Dimension_of_Causal_Networks.md) |  | 01.draft |  |  |  |  |
| Visualizing_Model_Weights_and_Gradients_to_Find_Compressible_Parts | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Visualizing_Model_Weights_and_Gradients_to_Find_Compressible_Parts.md) |  | 01.draft |  |  |  |  |
| Wealth_Redistribution_Policy_in_an_AI_Driven_Abundance_Economy | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Wealth_Redistribution_Policy_in_an_AI_Driven_Abundance_Economy.md) |  | 01.draft |  |  |  |  |
| AI_Architecture_Decision_Support | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/AI_Architecture_Decision_Support.md) |  | 02.ready |  |  |  |  |
| AI_Semantic_Testing_Analysis | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/AI_Semantic_Testing_Analysis.md) |  | 02.ready |  |  |  |  |
| Comparison_of_Debugging_Agents | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Comparison_of_Debugging_Agents.md) |  | 02.ready |  |  |  |  |
| Comparison_of_Testing_Agents | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Comparison_of_Testing_Agents.md) |  | 02.ready |  |  |  |  |
| Agentic_Analysis_of_Committee_vs_Authority | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Agentic_Analysis_of_Committee_vs_Authority.md) |  | 03.in_progress | Euphonia1 | [#655](https://github.com/gpsaggese/gpsaggese.github.io/issues/655) |  |  |
| AI_Knowledge_Management_Development | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/AI_Knowledge_Management_Development.md) |  | 03.in_progress | gowthamsenthil, c-surendra-kumar, saurabh1712 | [#745](https://github.com/gpsaggese/gpsaggese.github.io/issues/745) | MSML610_Fall2026 | [Result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask745_MSML610_Fall2026_AI_Knowledge_Management_Development) |
| AI_Technical_Debt_Management | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/AI_Technical_Debt_Management.md) |  | 03.in_progress |  | [#409](https://github.com/gpsaggese/gpsaggese.github.io/issues/409) |  |  |
| Analysis_of_Venture_Capital_Predictive_Power | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Analysis_of_Venture_Capital_Predictive_Power.md) |  | 03.in_progress |  | [#385](https://github.com/gpsaggese/gpsaggese.github.io/issues/385) |  |  |
| Backtesting_Complexity | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Backtesting_Complexity.md) |  | 03.in_progress | Ghostbrush | [#1088](https://github.com/gpsaggese/gpsaggese.github.io/issues/1088) |  |  |
| Benchmarking_Data_Science_Agents | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Benchmarking_Data_Science_Agents.md) |  | 03.in_progress | RushilJoshi07 | [#444](https://github.com/gpsaggese/gpsaggese.github.io/issues/444) | DATA605_Spring2026<br>DATA605_Spring2026 | [Result 1](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2026/projects/UmdTask444_DATA605_Spring2026_Benchmarking_Data_Science_Agents)<br>[Result 2](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2026/projects/UmdTask447_DATA605_Spring2026_Benchmarking_Data_Science_Agents) |
| Build_A_Conversational_Diagram_Designer | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Build_A_Conversational_Diagram_Designer.md) |  | 03.in_progress | Niveda-227 | [#540](https://github.com/gpsaggese/gpsaggese.github.io/issues/540) | DATA605_Spring2026 | [Result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2026/projects/UmdTask440_DATA605_Spring2026_Build_A_Conversational_Diagram_Designer) |
| Build_an_LLM_Arena | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Build_an_LLM_Arena.md) |  | 03.in_progress | AmeyHengle |  |  |  |
| Causal_Analysis_of_Age_and_Startup_Success | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Causal_Analysis_of_Age_and_Startup_Success.md) |  | 03.in_progress | Under-the-stars | [#542](https://github.com/gpsaggese/gpsaggese.github.io/issues/542) |  |  |
| Causal_analysis_of_deal_or_no_deal | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Causal_analysis_of_deal_or_no_deal.md) |  | 03.in_progress |  | [#672](https://github.com/gpsaggese/gpsaggese.github.io/issues/672) | MSML610_Fall2026 | [Result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask672_Fall2026_CAASL_Causal_Analysis_of_Deal_or_No_Deal) |
| Causal_Analysis_of_Financial_Tradability | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Causal_Analysis_of_Financial_Tradability.md) |  | 03.in_progress | oladri-renuka, sankeerth-billa, srimlika | [#733](https://github.com/gpsaggese/gpsaggese.github.io/issues/733) | MSML610_Fall2026 | [Result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask733_MSML610_Fall2026_Causal_Analysis_of_Financial_Tradability) |
| Causal_Analysis_Planning_vs_execution | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Causal_Analysis_Planning_vs_execution.md) |  | 03.in_progress |  | [#418](https://github.com/gpsaggese/gpsaggese.github.io/issues/418) |  |  |
| Comparison_of_Coding_Agents | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Comparison_of_Coding_Agents.md) |  | 03.in_progress |  |  |  |  |
| Comparison_of_Data_Science_Agents | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Comparison_of_Data_Science_Agents.md) |  | 03.in_progress | rkommare, aditik168 | [#850](https://github.com/gpsaggese/gpsaggese.github.io/issues/850) | DATA605_Spring2026<br>MSML610_Fall2026 | [Result 1](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2026/projects/UmdTask403_DATA605_Spring2026_Comparison_of_Data_Science_Agents)<br>[Result 2](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents) |
| Comparison_of_Documentation_Agents | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Comparison_of_Documentation_Agents.md) |  | 03.in_progress | rahulcs6104 | [#854](https://github.com/gpsaggese/gpsaggese.github.io/issues/854) |  |  |
| Comparison_of_Refactoring_Agents | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Comparison_of_Refactoring_Agents.md) |  | 03.in_progress |  | [#426](https://github.com/gpsaggese/gpsaggese.github.io/issues/426) |  |  |
| Comparison_of_Security_Analysis_Agents | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Comparison_of_Security_Analysis_Agents.md) |  | 03.in_progress | aaditManiar, dakshigoel22, gbulusu12 | [#667](https://github.com/gpsaggese/gpsaggese.github.io/issues/667) | MSML610_Fall2026 | [Result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask667_MSML610_Fall2026_Security_Agents) |
| Create_a_Small_Large_Language_Model_for_Logic | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Create_a_Small_Large_Language_Model_for_Logic.md) |  | 03.in_progress | GokuHashira | [#767](https://github.com/gpsaggese/gpsaggese.github.io/issues/767) |  |  |
| Create_LLM_Benchmark_for_thoroughness | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Create_LLM_Benchmark_for_thoroughness.md) |  | 03.in_progress | saihariG | [#784](https://github.com/gpsaggese/gpsaggese.github.io/issues/784) |  |  |
| Distribution_Shift_in_Time_Series_Forecasting | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Distribution_Shift_in_Time_Series_Forecasting.md) |  | 03.in_progress | Aditirk0810-collab, atharvaa45, farcypeer46 | [#758](https://github.com/gpsaggese/gpsaggese.github.io/issues/758) |  |  |
| Faster_Autoregressive_Generation_via_Word_Stem_Chunks_and_Diffusion | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Faster_Autoregressive_Generation_via_Word_Stem_Chunks_and_Diffusion.md) |  | 03.in_progress | vyomya | [#658](https://github.com/gpsaggese/gpsaggese.github.io/issues/658) | MSML610_Fall2026 | [Result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask658_MSML610_Fall2026_Diffusion_Autoregressive_Image_Refinement) |
| How_to_measure_LLM_compliance | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/How_to_measure_LLM_compliance.md) |  | 03.in_progress | evankennedy5237 | [#882](https://github.com/gpsaggese/gpsaggese.github.io/issues/882) |  |  |
| Implement_MonteCarlo_Tree_Search_and_Alpha_Zero | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Implement_MonteCarlo_Tree_Search_and_Alpha_Zero.md) |  | 03.in_progress | Eyepatch0, gpsaggese | [#507](https://github.com/gpsaggese/gpsaggese.github.io/issues/507) |  |  |
| Measure_ability_to_predict_events | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Measure_ability_to_predict_events.md) |  | 03.in_progress | cmcdaniel2 | [#653](https://github.com/gpsaggese/gpsaggese.github.io/issues/653) |  |  |
| RL_for_auto_EDA | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/RL_for_auto_EDA.md) |  | 03.in_progress | Delvitron1019, Rayhanpatel, Kytamnh, gpsaggese | [#506](https://github.com/gpsaggese/gpsaggese.github.io/issues/506), [#628](https://github.com/gpsaggese/gpsaggese.github.io/issues/628) | MSML610_Fall2026 | [Result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask628_MSML610_Fall2026_Tukey_RL_agent_for_automated_EDA) |
| RL_for_pickleball | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/RL_for_pickleball.md) |  | 03.in_progress | aahanrembersu07, gpsaggese | [#590](https://github.com/gpsaggese/gpsaggese.github.io/issues/590) |  |  |
| Skill_vs_Luck_in_Agent_Benchmarks | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Skill_vs_Luck_in_Agent_Benchmarks.md) |  | 03.in_progress | prathambharati, Shraddhac-14 | [#716](https://github.com/gpsaggese/gpsaggese.github.io/issues/716) | MSML610_Fall2026 | [Result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask716_MSML610_Fall2026_Skill_vs_Luck_in_Agent_Benchmarks) |
| Test_Time_Search_Overfitting | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Test_Time_Search_Overfitting.md) |  | 03.in_progress | sahilm97 | [#949](https://github.com/gpsaggese/gpsaggese.github.io/issues/949) |  |  |
| Train_Financial_Sentinment_Analysis_Using_Prices | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Train_Financial_Sentinment_Analysis_Using_Prices.md) |  | 03.in_progress | ypeng12 | [#861](https://github.com/gpsaggese/gpsaggese.github.io/issues/861) | MSML610_Fall2026 | [Result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask861_MSML610_Fall2026_Train_Financial_Sentinment_Analysis_Using_Prices) |
| Benchmarking_in_Agentic_Reasoning_for_Data_Science | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Benchmarking_in_Agentic_Reasoning_for_Data_Science.md) |  | 04.done | Under-the-stars | [#435](https://github.com/gpsaggese/gpsaggese.github.io/issues/435) | DATA605_Spring2026 | [Result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2026/projects/UmdTask435_DATA605_Spring2026_Benchmarking_in_Agentic_Reasoning_for_Data_Science) |
| Causal_Analysis_of_Success_in_Modern_Society | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Causal_Analysis_of_Success_in_Modern_Society.md) |  | 04.done |  | [#200](https://github.com/gpsaggese/gpsaggese.github.io/issues/200), [#339](https://github.com/gpsaggese/gpsaggese.github.io/issues/339) | MSML610_Fall2025 | [Result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2025/projects/UmdTask200_Fall2025_A_Causal_Analysis_of_Success_in_Modern_Society) |
| Counterfactual_Attribution_of_Agent_Failures | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Counterfactual_Attribution_of_Agent_Failures.md) |  | 04.done | aahanrembersu07, linuteresa, SriRammSS | [#677](https://github.com/gpsaggese/gpsaggese.github.io/issues/677) | MSML610_Fall2026 | [Result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask677_MSML610_Fall2026_Counterfactual_Attribution_of_Agent_Failures) |
| Implement_Avellaneda_model | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Implement_Avellaneda_model.md) |  | 04.done |  | TODO | DATA605_Spring2023 | [Result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2023/ml_projects/SorrIssue3_Implement_Avellaneda_model) |
| Implement_sandbox_for_Alpha_Vantage | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Implement_sandbox_for_Alpha_Vantage.md) |  | 04.done |  | TODO | DATA605_Spring2023 | [Result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2023/ml_projects/Issue24_Team5_Implement_sandbox_for_Alpha_Vantage) |
| Implement_sandbox_for_Bitquery_and_Uniswap | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Implement_sandbox_for_Bitquery_and_Uniswap.md) |  | 04.done |  | TODO | DATA605_Spring2023 | [Result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2023/ml_projects/Issue25_Team6_Implement_sandbox_for_Bitquery_and_Uniswap) |
| Implement_sandbox_for_Blockchain | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Implement_sandbox_for_Blockchain.md) |  | 04.done |  | TODO | DATA605_Spring2023<br>DATA605_Spring2023 | [Result 1](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2023/ml_projects/Issue23_Team4_Implement_sandbox_for_Blockchain)<br>[Result 2](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2023/ml_projects/Issue23_Team4_Implement_sandbox_for_Blockchain_2) |
| Implement_sandbox_for_Chainlink | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Implement_sandbox_for_Chainlink.md) |  | 04.done |  | TODO | DATA605_Spring2023 | [Result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2023/ml_projects/Issue26_Team7_Implement_sandbox_for_Chainlink) |
| Implement_sandbox_for_coingecko | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Implement_sandbox_for_coingecko.md) |  | 04.done |  | TODO | DATA605_Spring2023 | [Result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2023/ml_projects/Issue29_Team10_Implement_sandbox_for_coingecko) |
| Implement_sandbox_for_Coinmarketcap | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Implement_sandbox_for_Coinmarketcap.md) |  | 04.done |  | TODO | DATA605_Spring2023 | [Result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2023/ml_projects/Issue22_Team3_Implement_sandbox_for_Coinmarketcap) |
| Implement_sandbox_for_GitHub | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Implement_sandbox_for_GitHub.md) |  | 04.done |  | TODO | DATA605_Spring2023 | [Result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2023/ml_projects/SorrIssue21_Team2_Implement_sandbox_for_GitHub_2) |
| Implement_sandbox_for_Google_Trends | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Implement_sandbox_for_Google_Trends.md) |  | 04.done |  | TODO | DATA605_Spring2023 | [Result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2023/ml_projects/SorrIssue14_Team1_Implement_sandbox_for_Google_Trends) |
| Implement_sandbox_for_Kaiko | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Implement_sandbox_for_Kaiko.md) |  | 04.done |  | TODO | DATA605_Spring2023 | [Result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2023/ml_projects/Issue28_Team9_Implement_sandbox_for_Kaiko) |
| Implement_sandbox_for_Yahoo_Finance | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Implement_sandbox_for_Yahoo_Finance.md) |  | 04.done |  | TODO | DATA605_Spring2023 | [Result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2023/ml_projects/Issue27_Team8_Implement_sandbox_for_Yahoo_Finance) |
| Mean_Variance_Optimization_with_NN | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Mean_Variance_Optimization_with_NN.md) |  | 04.done | bcai1-stack | [#760](https://github.com/gpsaggese/gpsaggese.github.io/issues/760) | MSML610_Fall2026 | [Result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask760_MSML610_Fall2026_Mean_Variance_Optimization_with_NN_1) |
| Predict_bid_ask_with_order_book_data | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Predict_bid_ask_with_order_book_data.md) |  | 04.done |  | TODO | DATA605_Spring2023 | [Result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2023/ml_projects/SorrIssue4_Predict_bid_ask_movements_with_order_book_data) |
| Predict_Intraday_Trading_Volume | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Predict_Intraday_Trading_Volume.md) |  | 04.done |  | TODO | DATA605_Spring2023 | [Result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2023/ml_projects/SorrIssue8_Predict_Intraday_Trading_Volume) |
| Predict_large_asset_movements_with_NLP | [link](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Predict_large_asset_movements_with_NLP.md) |  | 04.done |  | TODO | DATA605_Spring2023 | [Result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2023/ml_projects/SorrIssue1_Predict_large_asset_movements_with_NLP) |

# Note
- If an idea you are interested in is in `01.draft`, before starting the work, ask
  GP to review its specs and move it to `02.ready`, so that there is clarity on
  what's the goal
