# Research Ideas

- This directory contains research project idea documents for data science,
  machine learning, and AI engineering topics.

- Each file describes a potential research project, study, or tutorial with
  motivation, methodology, and expected outcomes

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
    `Priority`, then `Specs Reviewed`, then file name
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
- The status of an idea lives only in the `Status` column of the table below:
  - `draft`: early-stage, incomplete ideas
  - `ready`: the specs are complete and people can start working on it
  - `in progress`: actively being worked on
  - `done`: project is completed
- `Priority`: `high` for the ideas that GP marks as most interesting and relevant to
  the current research, empty otherwise
- `Specs Reviewed`: `yes` if a human has reviewed the specs and the work can start,
  `no` otherwise

| File | Links | Status | Priority | Assignee | Specs Reviewed | GitHub Issue |
| :--- | :---- | :----- | :------- | :------- | :------------- | :----------- |
| `Build_A_Conversational_Diagram_Designer.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Build_A_Conversational_Diagram_Designer.md), [Spring2026 result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2026/projects/UmdTask440_DATA605_Spring2026_Build_A_Conversational_Diagram_Designer) | in progress |  | Niveda-227 | yes | [#540](https://github.com/gpsaggese/gpsaggese.github.io/issues/540) |
| `Causal_Analysis_of_Success_in_Modern_Society.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Causal_Analysis_of_Success_in_Modern_Society.md) | done |  | - | yes | [#339](https://github.com/gpsaggese/gpsaggese.github.io/issues/339) |
| `Comparison_of_Coding_Agents.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Comparison_of_Coding_Agents.md) | in progress |  | - | yes | - |
| `Comparison_of_Data_Science_Agents.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Comparison_of_Data_Science_Agents.md), [Spring2026 result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2026/projects/UmdTask403_DATA605_Spring2026_Comparison_of_Data_Science_Agents), [Fall2026 result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask850_MSML610_Fall2026_Comparison_of_Data_Science_Agents) | in progress |  | rkommare, aditik168 | yes | [#850](https://github.com/gpsaggese/gpsaggese.github.io/issues/850) |
| `Implement_MonteCarlo_Tree_Search_and_Alpha_Zero.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Implement_MonteCarlo_Tree_Search_and_Alpha_Zero.md) | in progress |  | Eyepatch0, gpsaggese | yes | [#507](https://github.com/gpsaggese/gpsaggese.github.io/issues/507) |
| `RL_for_auto_EDA.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/RL_for_auto_EDA.md), [result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask628_MSML610_Fall2026_Tukey_RL_agent_for_automated_EDA) | in progress |  | Delvitron1019, Rayhanpatel, Kytamnh, gpsaggese | yes | [#506](https://github.com/gpsaggese/gpsaggese.github.io/issues/506), [#628](https://github.com/gpsaggese/gpsaggese.github.io/issues/628) |
| `RL_for_pickleball.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/RL_for_pickleball.md) | in progress |  | aahanrembersu07, gpsaggese | yes | [#590](https://github.com/gpsaggese/gpsaggese.github.io/issues/590) |
| `Agentic_Analysis_of_Committee_vs_Authority.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Agentic_Analysis_of_Committee_vs_Authority.md) | in progress |  | Euphonia1 | no | [#655](https://github.com/gpsaggese/gpsaggese.github.io/issues/655) |
| `AI_Architecture_Decision_Support.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/AI_Architecture_Decision_Support.md) | ready |  | - | no | - |
| `AI_Knowledge_Management_Development.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/AI_Knowledge_Management_Development.md), [result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask745_MSML610_Fall2026_AI_Knowledge_Management_Development) | in progress |  | gowthamsenthil, c-surendra-kumar, saurabh1712 | no | [#745](https://github.com/gpsaggese/gpsaggese.github.io/issues/745) |
| `AI_Semantic_Testing_Analysis.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/AI_Semantic_Testing_Analysis.md) | ready |  | - | no | - |
| `AI_Technical_Debt_Management.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/AI_Technical_Debt_Management.md) | draft |  | - | no | [#409](https://github.com/gpsaggese/gpsaggese.github.io/issues/409) |
| `Analysis_of_Apple_Containers.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Analysis_of_Apple_Containers.md) | draft |  | - | no | - |
| `Analysis_of_Venture_Capital_Predictive_Power.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Analysis_of_Venture_Capital_Predictive_Power.md) | draft |  | - | no | [#385](https://github.com/gpsaggese/gpsaggese.github.io/issues/385) |
| `Backtesting_Complexity.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Backtesting_Complexity.md) | in progress |  | Ghostbrush | no | [#1088](https://github.com/gpsaggese/gpsaggese.github.io/issues/1088) |
| `Benchmarking_Data_Science_Agents.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Benchmarking_Data_Science_Agents.md), [Spring2026 result 1](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2026/projects/UmdTask444_DATA605_Spring2026_Benchmarking_Data_Science_Agents), [Spring2026 result 2](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2026/projects/UmdTask447_DATA605_Spring2026_Benchmarking_Data_Science_Agents) | in progress |  | RushilJoshi07 | no | [#444](https://github.com/gpsaggese/gpsaggese.github.io/issues/444) |
| `Benchmarking_in_Agentic_Reasoning_for_Data_Science.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Benchmarking_in_Agentic_Reasoning_for_Data_Science.md), [result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2026/projects/UmdTask435_DATA605_Spring2026_Benchmarking_in_Agentic_Reasoning_for_Data_Science) | done |  | Under-the-stars | no | [#435](https://github.com/gpsaggese/gpsaggese.github.io/issues/435) |
| `Blog_Cross_Posting_and_Engagement_System.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Blog_Cross_Posting_and_Engagement_System.md) | draft |  | - | no | - |
| `Build_an_LLM_Arena.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Build_an_LLM_Arena.md) | in progress |  | AmeyHengle | no | - |
| `Causal_Analysis_of_Age_and_Startup_Success.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Causal_Analysis_of_Age_and_Startup_Success.md) | draft |  | Under-the-stars | no | [#542](https://github.com/gpsaggese/gpsaggese.github.io/issues/542) |
| `Causal_analysis_of_deal_or_no_deal.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Causal_analysis_of_deal_or_no_deal.md), [result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask672_Fall2026_CAASL_Causal_Analysis_of_Deal_or_No_Deal) | draft |  | - | no | [#672](https://github.com/gpsaggese/gpsaggese.github.io/issues/672) |
| `Causal_Analysis_of_Financial_Tradability.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Causal_Analysis_of_Financial_Tradability.md), [result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask733_MSML610_Fall2026_Causal_Analysis_of_Financial_Tradability) | in progress |  | oladri-renuka, sankeerth-billa, srimlika | no | [#733](https://github.com/gpsaggese/gpsaggese.github.io/issues/733) |
| `Causal_Analysis_of_GPs_law.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Causal_Analysis_of_GPs_law.md) | draft |  | - | no | - |
| `Causal_Analysis_of_Hedge_Fund_Performance.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Causal_Analysis_of_Hedge_Fund_Performance.md) | draft |  | - | no | - |
| `Causal_Analysis_Planning_vs_execution.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Causal_Analysis_Planning_vs_execution.md) | draft |  | - | no | [#418](https://github.com/gpsaggese/gpsaggese.github.io/issues/418) |
| `Closed_Form_Formula_Discovery.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Closed_Form_Formula_Discovery.md) | draft |  | - | no | - |
| `Code_Visualization.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Code_Visualization.md) | draft |  | - | no | - |
| `Codebase_autocleanup.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Codebase_autocleanup.md) | draft |  | - | no | - |
| `Codebase_automerge.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Codebase_automerge.md) | draft |  | - | no | - |
| `Comparison_of_Debugging_Agents.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Comparison_of_Debugging_Agents.md) | ready |  | - | no | - |
| `Comparison_of_Documentation_Agents.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Comparison_of_Documentation_Agents.md) | in progress |  | rahulcs6104 | no | [#854](https://github.com/gpsaggese/gpsaggese.github.io/issues/854) |
| `Comparison_of_Refactoring_Agents.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Comparison_of_Refactoring_Agents.md) | draft |  | - | no | [#426](https://github.com/gpsaggese/gpsaggese.github.io/issues/426) |
| `Comparison_of_Security_Analysis_Agents.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Comparison_of_Security_Analysis_Agents.md), [result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask667_MSML610_Fall2026_Security_Agents) | in progress |  | aaditManiar, dakshigoel22, gbulusu12 | no | [#667](https://github.com/gpsaggese/gpsaggese.github.io/issues/667) |
| `Comparison_of_Testing_Agents.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Comparison_of_Testing_Agents.md) | ready |  | - | no | - |
| `Complete_blogs.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Complete_blogs.md) | draft |  | - | no | - |
| `Compression_as_Proxy_for_Understanding.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Compression_as_Proxy_for_Understanding.md) | draft |  | - | no | - |
| `Compute_Test_Transitive_Closure.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Compute_Test_Transitive_Closure.md) | draft |  | - | no | - |
| `Counterfactual_Attribution_of_Agent_Failures.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Counterfactual_Attribution_of_Agent_Failures.md), [result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask677_MSML610_Fall2026_Counterfactual_Attribution_of_Agent_Failures) | done |  | aahanrembersu07, linuteresa, SriRammSS | no | [#677](https://github.com/gpsaggese/gpsaggese.github.io/issues/677) |
| `Create_a_Small_Large_Language_Model_for_Kids_Book.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Create_a_Small_Large_Language_Model_for_Kids_Book.md) | draft |  | - | no | - |
| `Create_a_Small_Large_Language_Model_for_Logic.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Create_a_Small_Large_Language_Model_for_Logic.md) | in progress |  | GokuHashira | no | [#767](https://github.com/gpsaggese/gpsaggese.github.io/issues/767) |
| `Create_a_Small_Large_Language_Model_for_Python.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Create_a_Small_Large_Language_Model_for_Python.md) | draft |  | - | no | - |
| `Create_a_tutorial_about_Sampling.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Create_a_tutorial_about_Sampling.md) | draft |  | - | no | - |
| `Create_Chrome_Extension_To_Extract_Your_Data.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Create_Chrome_Extension_To_Extract_Your_Data.md) | draft |  | - | no | - |
| `Create_LLM_Benchmark_for_thoroughness.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Create_LLM_Benchmark_for_thoroughness.md) | in progress |  | saihariG | no | [#784](https://github.com/gpsaggese/gpsaggese.github.io/issues/784) |
| `Create_MCP_to_extract_text.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Create_MCP_to_extract_text.md) | draft |  | - | no | - |
| `Create_Prediction_Market_on_blockchain.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Create_Prediction_Market_on_blockchain.md) | draft |  | - | no | - |
| `Create_script_to_apply_prompt_in_chunks.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Create_script_to_apply_prompt_in_chunks.md) | draft |  | - | no | - |
| `Cursor_for_writing_terminal.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Cursor_for_writing_terminal.md) | draft |  | - | no | - |
| `Datasets_for_Training_and_Distilling_LLMs.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Datasets_for_Training_and_Distilling_LLMs.md) | draft |  | - | no | - |
| `Detecting_and_Humanizing_LLM_Text.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Detecting_and_Humanizing_LLM_Text.md) | draft |  | - | no | - |
| `Differentiable_Embeddings_for_Math_and_Code.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Differentiable_Embeddings_for_Math_and_Code.md) | draft |  | - | no | - |
| `Differentiable_Gumbel_Softmax.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Differentiable_Gumbel_Softmax.md) | draft |  | - | no | - |
| `Differentiable_Problems_Taxonomy.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Differentiable_Problems_Taxonomy.md) | draft |  | - | no | - |
| `Differentiable_REINFORCE.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Differentiable_REINFORCE.md) | draft |  | - | no | - |
| `Differentiable_Relaxation.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Differentiable_Relaxation.md) | draft |  | - | no | - |
| `Differentiable_Reparameterization.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Differentiable_Reparameterization.md) | draft |  | - | no | - |
| `Differentiable_Sinkhorn.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Differentiable_Sinkhorn.md) | draft |  | - | no | - |
| `Differentiable_Straight_Through_Estimator.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Differentiable_Straight_Through_Estimator.md) | draft |  | - | no | - |
| `Differentiable_Surrogate_Losses.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Differentiable_Surrogate_Losses.md) | draft |  | - | no | - |
| `Distribution_of_Complexity_Across_Exponential_Complexity_Problems.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Distribution_of_Complexity_Across_Exponential_Complexity_Problems.md) | draft |  | - | no | - |
| `Distribution_Shift_in_Time_Series_Forecasting.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Distribution_Shift_in_Time_Series_Forecasting.md) | in progress |  | Aditirk0810-collab, atharvaa45, farcypeer46 | no | [#758](https://github.com/gpsaggese/gpsaggese.github.io/issues/758) |
| `Document_and_improve_Blockchain_Python_workflow.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Document_and_improve_Blockchain_Python_workflow.md) | draft |  | - | no | - |
| `Document_MCP.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Document_MCP.md) | draft |  | - | no | - |
| `Explainability_via_Distillation_into_an_Interpretable_Form.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Explainability_via_Distillation_into_an_Interpretable_Form.md) | draft |  | - | no | - |
| `Faster_Autoregressive_Generation_via_Word_Stem_Chunks_and_Diffusion.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Faster_Autoregressive_Generation_via_Word_Stem_Chunks_and_Diffusion.md), [result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask658_MSML610_Fall2026_Diffusion_Autoregressive_Image_Refinement) | in progress |  | vyomya | no | [#658](https://github.com/gpsaggese/gpsaggese.github.io/issues/658) |
| `Forgetting_Mechanisms.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Forgetting_Mechanisms.md) | draft |  | - | no | - |
| `Fouriered_Learning.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Fouriered_Learning.md) | draft |  | - | no | - |
| `Hierarchical_Planning_with_Uncertainty.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Hierarchical_Planning_with_Uncertainty.md) | draft |  | - | no | - |
| `Hierarchical_Training.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Hierarchical_Training.md) | draft |  | - | no | - |
| `Homomorphic_Style_Encryption_of_Neural_Network_Weights.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Homomorphic_Style_Encryption_of_Neural_Network_Weights.md) | draft |  | - | no | - |
| `How_alpha_evolve.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/How_alpha_evolve.md) | draft |  | - | no | - |
| `How_to_improve_over_Google_Nest.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/How_to_improve_over_Google_Nest.md) | draft |  | - | no | - |
| `How_to_measure_LLM_compliance.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/How_to_measure_LLM_compliance.md) | in progress |  | evankennedy5237 | no | [#882](https://github.com/gpsaggese/gpsaggese.github.io/issues/882) |
| `Hybrid_Memory_Scalable_Retrieval_and_Reasoning.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Hybrid_Memory_Scalable_Retrieval_and_Reasoning.md) | draft |  | - | no | - |
| `Implement_Avellaneda_model.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Implement_Avellaneda_model.md), [result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2023/ml_projects/SorrIssue3_Implement_Avellaneda_model) | done |  | - | no | - |
| `Implement_sandbox_for_Alpha_Vantage.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Implement_sandbox_for_Alpha_Vantage.md), [result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2023/ml_projects/Issue24_Team5_Implement_sandbox_for_Alpha_Vantage) | done |  | - | no | - |
| `Implement_sandbox_for_Bitquery_and_Uniswap.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Implement_sandbox_for_Bitquery_and_Uniswap.md), [result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2023/ml_projects/Issue25_Team6_Implement_sandbox_for_Bitquery_and_Uniswap) | done |  | - | no | - |
| `Implement_sandbox_for_Blockchain.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Implement_sandbox_for_Blockchain.md), [result 1](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2023/ml_projects/Issue23_Team4_Implement_sandbox_for_Blockchain), [result 2](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2023/ml_projects/Issue23_Team4_Implement_sandbox_for_Blockchain_2) | done |  | - | no | - |
| `Implement_sandbox_for_Chainlink.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Implement_sandbox_for_Chainlink.md), [result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2023/ml_projects/Issue26_Team7_Implement_sandbox_for_Chainlink) | done |  | - | no | - |
| `Implement_sandbox_for_coingecko.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Implement_sandbox_for_coingecko.md), [result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2023/ml_projects/Issue29_Team10_Implement_sandbox_for_coingecko) | done |  | - | no | - |
| `Implement_sandbox_for_Coinmarketcap.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Implement_sandbox_for_Coinmarketcap.md), [result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2023/ml_projects/Issue22_Team3_Implement_sandbox_for_Coinmarketcap) | done |  | - | no | - |
| `Implement_sandbox_for_GitHub.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Implement_sandbox_for_GitHub.md), [result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2023/ml_projects/SorrIssue21_Team2_Implement_sandbox_for_GitHub_2) | done |  | - | no | - |
| `Implement_sandbox_for_Google_Trends.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Implement_sandbox_for_Google_Trends.md), [result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2023/ml_projects/SorrIssue14_Team1_Implement_sandbox_for_Google_Trends) | done |  | - | no | - |
| `Implement_sandbox_for_Kaiko.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Implement_sandbox_for_Kaiko.md), [result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2023/ml_projects/Issue28_Team9_Implement_sandbox_for_Kaiko) | done |  | - | no | - |
| `Implement_sandbox_for_Yahoo_Finance.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Implement_sandbox_for_Yahoo_Finance.md), [result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2023/ml_projects/Issue27_Team8_Implement_sandbox_for_Yahoo_Finance) | done |  | - | no | - |
| `Improve_dockerized_executables.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Improve_dockerized_executables.md) | draft |  | - | no | - |
| `Intelligence_Market.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Intelligence_Market.md) | draft |  | - | no | - |
| `Intelligence_Server.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Intelligence_Server.md) | draft |  | - | no | - |
| `Knowledge_Base_Construction_from_Papers_and_Hacker_News_for_LLMs.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Knowledge_Base_Construction_from_Papers_and_Hacker_News_for_LLMs.md) | draft |  | - | no | - |
| `Kolmogorov_Complexity_Over_Time.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Kolmogorov_Complexity_Over_Time.md) | draft |  | - | no | - |
| `Language_Mixing_LLM_and_Code.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Language_Mixing_LLM_and_Code.md) | draft |  | - | no | - |
| `Lean.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Lean.md) | draft |  | - | no | - |
| `Learned_Confidence_Scoring_for_Model_Reasoning.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Learned_Confidence_Scoring_for_Model_Reasoning.md) | draft |  | - | no | - |
| `Learned_Image_and_Video_Compression_via_Adaptive_Regions.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Learned_Image_and_Video_Compression_via_Adaptive_Regions.md) | draft |  | - | no | - |
| `Learned_Optimal_Embedding_Encoding_for_a_Corpus.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Learned_Optimal_Embedding_Encoding_for_a_Corpus.md) | draft |  | - | no | - |
| `Learned_Optimizers.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Learned_Optimizers.md) | draft |  | - | no | - |
| `Learning_Rate_Scheduling_Architecture_Comparison.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Learning_Rate_Scheduling_Architecture_Comparison.md) | draft |  | - | no | - |
| `Learning_Verifiers_for_Open_Ended_Reasoning.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Learning_Verifiers_for_Open_Ended_Reasoning.md) | draft |  | - | no | - |
| `LLM_Collaborative_Editor.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/LLM_Collaborative_Editor.md) | draft |  | - | no | - |
| `LLM_for_Symbolic_Regression.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/LLM_for_Symbolic_Regression.md) | draft |  | - | no | - |
| `LLM_Reasoning_Failures_Scale.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/LLM_Reasoning_Failures_Scale.md) | draft |  | - | no | - |
| `Math_Primitives_for_Neural_Networks.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Math_Primitives_for_Neural_Networks.md) | draft |  | - | no | - |
| `MDL_Extensions_with_Research_Process.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/MDL_Extensions_with_Research_Process.md) | draft |  | - | no | - |
| `Mean_Variance_Optimization_with_NN.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Mean_Variance_Optimization_with_NN.md), [result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask760_MSML610_Fall2026_Mean_Variance_Optimization_with_NN_1) | done |  | bcai1-stack | no | [#760](https://github.com/gpsaggese/gpsaggese.github.io/issues/760) |
| `Measure_ability_to_predict_events.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Measure_ability_to_predict_events.md) | in progress |  | cmcdaniel2 | no | [#653](https://github.com/gpsaggese/gpsaggese.github.io/issues/653) |
| `Measuring_Quality_of_Skills_and_Prompts.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Measuring_Quality_of_Skills_and_Prompts.md) | draft |  | - | no | - |
| `Merge_Google_Docs_and_Markdown.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Merge_Google_Docs_and_Markdown.md) | draft |  | - | no | - |
| `Minimizing_N_Dimensional_Functions_with_NN.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Minimizing_N_Dimensional_Functions_with_NN.md) | draft |  | - | no | - |
| `Noesis_Hybrid_Auction_Latency.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Noesis_Hybrid_Auction_Latency.md) | draft |  | - | no | - |
| `Noesis_Reputation_Detection_Bound.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Noesis_Reputation_Detection_Bound.md) | draft |  | - | no | - |
| `Noesis_Task_Unit_Definition.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Noesis_Task_Unit_Definition.md) | draft |  | - | no | - |
| `Number_Representations_that_Speed_Up_Gradient_Descent.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Number_Representations_that_Speed_Up_Gradient_Descent.md) | draft |  | - | no | - |
| `Optimal_Quantization_for_Training_Neural_Networks.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Optimal_Quantization_for_Training_Neural_Networks.md) | draft |  | - | no | - |
| `Optimal_training_holdout_split.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Optimal_training_holdout_split.md) | draft |  | - | no | - |
| `Packing_Multiple_Integers_per_Word_for_SIMD.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Packing_Multiple_Integers_per_Word_for_SIMD.md) | draft |  | - | no | - |
| `Predict_bid_ask_with_order_book_data.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Predict_bid_ask_with_order_book_data.md), [result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2023/ml_projects/SorrIssue4_Predict_bid_ask_movements_with_order_book_data) | done |  | - | no | - |
| `Predict_Intraday_Trading_Volume.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Predict_Intraday_Trading_Volume.md), [result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2023/ml_projects/SorrIssue8_Predict_Intraday_Trading_Volume) | done |  | - | no | - |
| `Predict_large_asset_movements_with_NLP.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Predict_large_asset_movements_with_NLP.md), [result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/data605/Spring2023/ml_projects/SorrIssue1_Predict_large_asset_movements_with_NLP) | done |  | - | no | - |
| `Predicting_Sports_Outcomes_from_Player_Level_Features.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Predicting_Sports_Outcomes_from_Player_Level_Features.md) | draft |  | - | no | - |
| `Pricing_model_for_Art.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Pricing_model_for_Art.md) | draft |  | - | no | - |
| `Progressive_Growing_of_Network_Resolution_and_Structure.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Progressive_Growing_of_Network_Resolution_and_Structure.md) | draft |  | - | no | - |
| `Prompt_fine_tuning.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Prompt_fine_tuning.md) | draft |  | - | no | - |
| `Ranking_under_uncertainty.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Ranking_under_uncertainty.md) | draft |  | - | no | - |
| `Removing_and_Externalizing_Factual_Knowledge_from_Neural_Networks.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Removing_and_Externalizing_Factual_Knowledge_from_Neural_Networks.md) | draft |  | - | no | - |
| `Robust_Reasoning_Under_Distribution_Shift.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Robust_Reasoning_Under_Distribution_Shift.md) | draft |  | - | no | - |
| `Skill_vs_Luck_in_Agent_Benchmarks.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Skill_vs_Luck_in_Agent_Benchmarks.md), [result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask716_MSML610_Fall2026_Skill_vs_Luck_in_Agent_Benchmarks) | in progress |  | prathambharati, Shraddhac-14 | no | [#716](https://github.com/gpsaggese/gpsaggese.github.io/issues/716) |
| `Solve_TSP_with_LLM.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Solve_TSP_with_LLM.md) | draft |  | - | no | - |
| `Solving_Differential_Equations_with_NN.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Solving_Differential_Equations_with_NN.md) | draft |  | - | no | - |
| `Spurious_Correlations_in_Long_Economic_Time_Series.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Spurious_Correlations_in_Long_Economic_Time_Series.md) | draft |  | - | no | - |
| `Streaming_Algorithms_Accuracy_Memory_Tradeoff.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Streaming_Algorithms_Accuracy_Memory_Tradeoff.md) | draft |  | - | no | - |
| `Structural_breaks.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Structural_breaks.md) | draft |  | - | no | - |
| `Survey_of_LLM_Quantization_Techniques.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Survey_of_LLM_Quantization_Techniques.md) | draft |  | - | no | - |
| `Survey_of_Open_Problems_Across_ML_Causal_AI_and_Finance.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Survey_of_Open_Problems_Across_ML_Causal_AI_and_Finance.md) | draft |  | - | no | - |
| `Symbolic_regression.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Symbolic_regression.md) | draft |  | - | no | - |
| `Test_Time_Search_Overfitting.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Test_Time_Search_Overfitting.md) | in progress |  | sahilm97 | no | [#949](https://github.com/gpsaggese/gpsaggese.github.io/issues/949) |
| `Text_to_Sign_Language_Video.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Text_to_Sign_Language_Video.md) | draft |  | - | no | - |
| `Time_as_a_Feature_in_Learning_Theory.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Time_as_a_Feature_in_Learning_Theory.md) | draft |  | - | no | - |
| `Tool_Agnostic_Few_Shot_Learning.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Tool_Agnostic_Few_Shot_Learning.md) | draft |  | - | no | - |
| `Track_Agents_in_Tmux.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Track_Agents_in_Tmux.md) | draft |  | - | no | - |
| `Train_Financial_Sentinment_Analysis_Using_Prices.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Train_Financial_Sentinment_Analysis_Using_Prices.md), [result](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/class_project/msml610/Fall2026/projects/UmdTask861_MSML610_Fall2026_Train_Financial_Sentinment_Analysis_Using_Prices) | in progress |  | ypeng12 | no | [#861](https://github.com/gpsaggese/gpsaggese.github.io/issues/861) |
| `Train_LLM_on_simple_language.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Train_LLM_on_simple_language.md) | draft |  | - | no | - |
| `Tutorial_claude_agent_sdk.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Tutorial_claude_agent_sdk.md) | draft |  | - | no | - |
| `Unit_Testing_LLM_Skills.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Unit_Testing_LLM_Skills.md) | draft |  | - | no | - |
| `Use_agents_for_unit_test_coverage.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Use_agents_for_unit_test_coverage.md) | draft |  | - | no | - |
| `Use_agents_to_update_repo_doc.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Use_agents_to_update_repo_doc.md) | draft |  | - | no | - |
| `Validity_of_LLM_Agents_as_Human_Simulacra.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Validity_of_LLM_Agents_as_Human_Simulacra.md) | draft |  | - | no | - |
| `VC_Dimension_Dependent_Classifiers.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/VC_Dimension_Dependent_Classifiers.md) | draft |  | - | no | - |
| `VC_Dimension_of_Causal_Networks.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/VC_Dimension_of_Causal_Networks.md) | draft |  | - | no | - |
| `Visualizing_Model_Weights_and_Gradients_to_Find_Compressible_Parts.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Visualizing_Model_Weights_and_Gradients_to_Find_Compressible_Parts.md) | draft |  | - | no | - |
| `Wealth_Redistribution_Policy_in_an_AI_Driven_Abundance_Economy.md` | [proposal](https://github.com/gpsaggese/gpsaggese.github.io/tree/master/research/ideas/Wealth_Redistribution_Policy_in_an_AI_Driven_Abundance_Economy.md) | draft |  | - | no | - |

# Note
- If the specs of an idea you are interested in are not reviewed (`Specs Reviewed`
  is `no`), before starting the work, ask GP to review them so that there is
  clarity on what's the goal
