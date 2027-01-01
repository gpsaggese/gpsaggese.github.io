# Reference material

- The google doc with the projects is
  - MSML610: /Users/saggese/src/notes1/umd_classes/class_project.completion.msml610.Fall2026.md
  - DATA605: /Users/saggese/src/notes1/umd_classes/class_project.completion.data605.Fall2026.md

- Dir with the papers: /Users/saggese/Documents/Research_papers 

- Research team allocation
  - https://docs.google.com/spreadsheets/d/1y4s6LOGb-YkKeq24TfEBouAbQJ_XsuJ4HMWagC11WNw/edit?gid=0#gid=0

# AI_Fintech Common Tasks

// TODO(ai_gp): For each issue find an **assignee**: find the best assignee based on
// the project they work on and whether they are available or not

// TODO(ai_gp2): 
// - Improve specs
// - Add **where to save**: find the best place to save the code

### [ ] Build interface for time series data
- Goal: we want to make it easy to run analysis on timeseries data coming from
  different sources
  - Financial data
    - Chinese stock
    - US stocks
    - Digital currency
    - Macro data
  - Sensor data
- Specs
  - Download data from a source
  - Save data on S3 / Gdrive
  - Serve the data from a signature
- Ideally connect / make it compatible to *Flow

### [ ] Build return time series
- Given a data source (e.g., Macro, crypto, stocks, ...)
- Compute:
  - Intraday lags (with desired intervals)
  - Open-to-close
  - Overnight returns
- Extract large events or continuous stream

### [ ] Compute characteristics of time series
- Given a time series served from object above, compute characteristics of data,
  e.g.,
  - Kurtosis
  - Serial dependency
  - Gaussian vs t-student fit
  - Clustered volatility
  - Jumps

### [ ] Generate residualized time series from cross-section

### [ ] Generate Data sets with Given Characteristics
- Generate random data from a signature
  - Signature from "Compute Characteristics of time series"
  - Number of samples
  - Time scale
  - Seed
  - Shocks 
  - External features
  - Seasonality

### [ ] Generate data from causal process
- **Assigned**: Tukey

### [ ] Generate data from residualized process

### [ ] Build interface for prompt eval
- Similar to harness to DS bake off

### [ ] Build Auto-research Loop
- Split data in training / test set
- Given data -> split in training / test set
- How to minimize overfitting
- Estimate prob of overfitting by counting hypothesis
- Use auto research to find formula / process
- Verify OOS
- See https://github.com/karpathy/autoresearch

# Current Research Papers

## Template

### <GitHub Issue Number>: <Title>
- **Authors (next steps)**:
  - <Student> (DATA699 | RA | ...)
  - <Student> (...)
- **PDF link**:
  - GitHub: ...
  - Local disk: ...
- **Blog link**: 
- **Topic**: AI_Fintech | Auto_DataScience | Skill_vs_Luck | AgentEval | AI_Sw_Eng
- **Improvements**
  - ...
  - ...

// Organize the papers ### XYZ in research/existing_project_improvements.md in the
// two sections `# Reviewed Projects` and `# To Review`, using the tags
// - AI_Fintech
// - Auto_DataScience
// - Skill_vs_Luck    
// - AgentEval   
// - AI_Sw_Eng
// from https://docs.google.com/spreadsheets/d/1y4s6LOGb-YkKeq24TfEBouAbQJ_XsuJ4HMWagC11WNw/edit?gid=900313561#gid=900313561

# Reviewed Projects

## AI_Fintech

### 1088: How High Can a Sharpe Ratio Get by Chance? Strategy Search and Backtest Overfitting in Simulations and Chinese A-Share Markets
- **Authors (next steps)**:
  - Chenhongshu (Alfie) Yu (Research team)
- **PDF link**: /Users/saggese/Documents/Research_papers/Read/1088_Backtesting_Complexity.pdf
- **Topic**: AI_Fintech, Skill_vs_Luck
- **Improvements**
  - Get data with a standard interface
  - Compute characteristics of data (e.g., kurtosis, serial dep, gauss vs tstudent,
    clustered variance)
  - Residualize
  - Generate random data from a signature (samples seed tutu shocks … external
    features seasonality), causal process
  - Large dict of time series
  - Compute max SR by chance
  - Do auto research agent
    - given training set gen model
    - How to minimize overfitting
    - Estimate prob of overfitting by counting hypothesis
    - Use auto research to find formula / process
    - Verify oos

### 733: Which Horizon Can You Trade? Predicting Bitcoin and Ethereum from 5 Minutes to 1 Day after Costs
- **Authors (next steps)**:
  - Renuka Oladri (Research team [invited]; DATA699 suggested)
  - Sankeerth Billa (Keep working [stated by Renuka for the team, 2026-11-10])
  - Srimlika Nomula (Keep working [stated by Renuka for the team, 2026-11-10])
- **PDF link**: /Users/saggese/Documents/Research_papers/Read/733_Causal_Analysis_of_Financial_Tradability.pdf
- **Topic**: AI_Fintech
- **Improvements**
  - Good work and understanding of financial concepts
- **Next step**: Send email to continue work and write a paper
  - Compute tradability analysis

### 861: Do Price-Based Sentiment Labels Learn the Future or the Reaction? Evidence from US Stock News
- **Authors (next steps)**:
  - Yuliang Peng (Research team / internship referral [asked 2026-10-05])
- **PDF link**: /Users/saggese/Documents/Research_papers/Read/861_Train_Financial_Sentinment_Analysis_Using_Prices.pdf
- **Topic**: AI_Fintech
- **Improvements**
  - Predict residual per stock
  - Different asset class
    - macro
    - Crypto
    - Stocks
  - Different time scales
    - every 5 mins
    - Open to close
    - Overnight
  - Only large events vs continuous

### 760: Neural Networks for Mean-Variance Portfolio Optimization in Nine U.S. Sector ETFs
- **Authors (next steps)**:
  - Bingyu Cai (Not stated)
- **PDF link**: /Users/saggese/Documents/Research_papers/Read/760_Mean_Variance_Optimization_with_NN_1.pdf
- **Topic**: AI_Fintech
- **Improvements**
  - Can a nn approximate the solution of a convex optimization with non linear
    constraints
  - Assume that the matrix and the constraints have a certain form
  - Generate a lot of problems, with solution and some “intermediate solution” and
    guide the nn
  - Is the total time and computation needed better than just solving?
- **Next step**: Send email to continue work and write a paper?

### 1028: Benchmarking Data Science Agents on Financial Time Series Tasks
- **Authors (next steps)**:
  - Rushil Joshi (DATA699 Spring 2027; GP asked for another signed form)
- **PDF link**: /Users/saggese/Documents/Research_papers/Read/1028_Financial_Time_Series_Agents.pdf
- **Topic**: AI_Fintech, Auto_DataScience, AgentEval
- **Improvements**
  - Good sota for agents
  - Merge with others and add to Dev benchmark
  - Synthetic data sets for financial tasks

### 791: Financial News Sentiment Classification Using NLTK and Machine Learning
- **Authors (next steps)**:
  - Dharshan Senthilkumar (Not stated)
- **PDF link**: /Users/saggese/Documents/Research_papers/Read/791_NLTK_Sentiment_Analysis_of_Financial_News.pdf
- **Topic**: AI_Fintech
- **Improvements**
  - Old school approach

## Auto_DataScience

### 628: Tukey: A Reinforcement Learning Agent for Automated Exploratory Data Analysis with Verifiable Rewards
- **Authors (next steps)**:
  - Rayhan Patel (DATA699; keep working on Tukey until May 2027 and publish)
  - Ronak Vimal (Not stated)
  - Sai Katupilla (Not stated)
- **PDF link**: /Users/saggese/Documents/Research_papers/Read/628_Tukey_RL_agent_for_automated_EDA.pdf
- **Topic**: Auto_DataScience
- **Improvements**
  - Create paper with benchmarks (both synthetic and real)
  - Especially macroecon, finance, physical formula ones
  - ADIA
  - Benchmark different standard techniques
  - Different metrics
  - State of the art of causal discovery using LLM
  - Create notebooks to explain some of the phenomena reported in literature
  - Explain the algo better
  - Beat the benchmark
  - Generalize the algo kernel to any DS search (DS agent) with a learning loop
  - Improve
  - Can you reconstruct a formula? Like symbolic regression for noisy relationship

### 850: Can Data Science Agents Notice Bad Data? A Comparison of AutoML Tools and LLM Agents on Tabular Prediction with Injected Data Errors
- **Authors (next steps)**:
  - Aditi Karanjkar (Not stated)
  - Rithvik Kommareddy (Not stated)
- **PDF link**: /Users/saggese/Documents/Research_papers/Read/850_Comparison_of_Data_Science_Agents.pdf
- **Topic**: Auto_DataScience, AgentEval
- **Improvements**
  - Some interesting sota
  - Unclear problem and solution

### 758: Robustness of Forecasting Models to Different Distribution Shifts: Damage, Recovery, and Detectability
- **Authors (next steps)**:
  - Salman Farcy (Not stated)
  - Aditi Katale (Not stated)
  - Atharva Honrao (Not stated)
- **PDF link**: /Users/saggese/Documents/Research_papers/Read/758_Distribution_Shift_in_Time_Series_Forecasting.pdf
- **Topic**: Auto_DataScience
- **Improvements**
  - Good benchmark synthetic and data
  - Can be evolved in academic paper
  - Connect benchmark and add more data
  - Test different models and how they adapt

## Skill_vs_Luck

### 716: Skill vs Luck in Agent Benchmarks: How Much of a Leaderboard Gap Is Real?
- **Authors (next steps)**:
  - Pratham Bharati (Not stated)
  - Shraddha Chandrashekar (Not stated)
- **PDF link**: /Users/saggese/Documents/Research_papers/Read/716_Skill_vs_Luck_in_Agent_Benchmarks.pdf
- **Topic**: Skill_vs_Luck, AgentEval
- **Improvements**
  - Create a simple way to run the benchmark
  - I would generalize into any “agent” not only LLMs and use LLms as case study
  - Like a general methodology for correcting benchmark ranking
  - Connections to stat learning (pick the best)
  - ADIA competition?
  - Perturbing the benchmark with variants
  - Using test set as true OOS
  - Get better models through openrouter (how expensive?)

### 672: Beyond Expected Value: Understanding Contestant Behavior in Deal or No Deal
- **Authors (next steps)**:
  - Stuti Patel (Research team [CAASL])
  - Riya Puri (Research team [CAASL])
- **PDF link**: /Users/saggese/Documents/Research_papers/Read/672_CAASL_Causal_Analysis_of_Deal_or_No_Deal.pdf
- **Topic**: Skill_vs_Luck
- **Improvements**
  - Get more data
  - Create optimal algo
    - look for what is remaining computing multiple trajectory
    - Use rl
    - Learn on all random shows and compare to human on real show
  - How optimal is human behavior
    - random
    - Optimal
  - Fit model of optimal human behavior
    - risk attitude
    - Close call
    - Highest prize available and lowest
    - Remaining EV
- **Next step**: Send email to continue work and write a paper

## AgentEval

### 934: Do Agent Benchmarks Agree? A Meta-Analysis of Published SWE-bench, GAIA, MLE-bench and DSBench Results, with a Free-Tier GAIA Audit
- **Authors (next steps)**:
  - Rahul Chithra Shiva (Research team [agentic data science])
  - Yaswanth Kottana (Research team [stated by Rahul for the team, 2026-10-17])
  - Anantha Aksshaj Erigisetty (Research team [stated by Rahul for the team, 2026-10-17])
- **PDF link**: /Users/saggese/Documents/Research_papers/Read/934_Benchmarking_Data_Science_Agents.pdf
- **Topic**: AgentEval
- **Improvements**
  - Title of the file is wrong

### 882: Measuring LLM Compliance as Rule Lists Grow: A Reproducible Workflow and a Claude Haiku 5.5 Case Study
- **Authors (next steps)**:
  - Evan Kennedy (Not stated)
- **PDF link**: /Users/saggese/Documents/Research_papers/Read/882_How_to_measure_LLM_compliance.pdf
- **Topic**: AgentEval
- **Improvements**
  - Same as thoroughness?
  - Seems well done

### 784: Benchmark for LLM Thoroughness on Multi-Site Tasks
- **Authors (next steps)**:
  - Sai Hari Krishnan Gopikrishnan (Not stated)
  - Mohan Varadaraju Priya (Not stated)
  - Yash Gudivada (Not stated)
- **PDF link**: /Users/saggese/Documents/Research_papers/Read/784_Benchmark_for_LLM_thoroughness.pdf
- **Topic**: AgentEval
- **Improvements**
  - Create benchmarks
    - Extend what they have as a synthetic benchmark
    - Use lints from pylint on code from //helpers
    - Use markdown and cclint
  - Prompt improvement
    - asking to be thorough
    - Verify xyz
    - Auto research “find best prompt”
    - Amount of rules
    - System prompt vs conversation vs one shot
    - How to enforce no scripting
    - Does the style of the prompt matter? E.g., caveman vs adt
    - One shot vs zero shot
  - Measure cost, time, tokens
    - See Dev's work on benchmarking
  - Analyze the results by looking at:
    - Different length
    - Distribution of position of mistakes
  - Analyze harness vs model vs benchmark
    - See Dev's work on benchmarking
  - Turn this into a framework for applying N prompts to k docs
    - Extend cc_lint.py
- **Suggestions**
  - Create benchmarks
    - Name the axis along which the synthetic benchmark grows
      - E.g., rules that need more and more context:
        - One line: bare `except:` (done)
        - One function: docstrings (done)
        - Whole file: unused functions
      - Splitting the document helps on the first two, and is expected to fail on
        the third
    - Lints on `//helpers`
      - Say if the violations are natural or injected
      - Keep injection, add Pylint or Ruff as a checker in
        [`checker_lib.py`](/class_project/msml610/Fall2026/projects/UmdTask784_MSML610_Fall2026_Benchmark_for_LLM_thoroughness/checker_lib.py),
        and list the message codes
      - Public code can be in the training data, so the model might still recognize
        the original code
    - Separate the two parts of "markdown and cclint"
      - Markdown: a second domain, only for rules that a script can check
      - `cc_lint.py`: a harness to evaluate
  - Prompt improvement
    - Baseline to beat (PR #1290 draft: Claude Haiku 5.5, bare `except:`, 40k lines,
      100 violations)
      - One call: recall 0.816, 0 of 10 answers complete, $0.40
      - Pieces of 4,000 lines: recall 0.998, 8 of 10 answers complete, $0.10
    - Add a check like "Verify xyz"
    - Test verification also as a separate call
      - Asking for a self-report in the same call dropped recall to 0.503
    - Auto research: to limit overfitting, fix before the search:
      - Search space
      - Budget
      - Metric
      - Held-out documents and rules
    - Amount of rules: vary the number of rules, keeping the total number of
      violations fixed
      - This links to #882
    - "One shot" means two things in this list: rename the prompt setups to
      - Rule in the system prompt
      - Rule in the same turn as the document
      - Rule in an earlier turn
    - Scripting matters only for agents
      - `grep` solves bare `except:`, so measure both with and without tools
    - Define "adt" in "caveman vs adt"
  - Measure cost, time, tokens
    - Cost and tokens are in the paper
    - Time is logged as `latency_s` but not reported
    - Link Dev's work, likely
      [`bakeoff/`](/research/agentic_data_science/bakeoff/)
  - Analyze the results
    - Recall against length and position of the misses are done
    - New question: why does the model lose the end of the document?
      - Keep the late violations fixed and vary how many violations come before them
      - If the recall on the late violations changes, the earlier findings interfere
  - Analyze harness vs model vs benchmark
    - Define one grid on the same documents:
      - Harness: raw API, Claude Code, `cc_lint.py`
      - Model
      - Rule
    - The models are partly done, the harnesses are not
    - Agents that edit files also need fix mode, which is not run on long documents
  - Framework for N prompts x k docs
    - Choose one goal
      - Evaluation runner: start from
        [`run_lib.py`](/class_project/msml610/Fall2026/projects/UmdTask784_MSML610_Fall2026_Benchmark_for_LLM_thoroughness/run_lib.py)
      - Thorough linter: extend
        [`cc_lint.py`](/helpers_root/linters2/cc_lint.py), which splits the rules
        but not the documents
    - Link the
      [chunked prompts idea](/research/ideas/Create_script_to_apply_prompt_in_chunks.md)

### 655: Committee or Authority? When Machine Learning Agents Should Delegate to Subprocesses
- **Authors (next steps)**:
  - Alex Jing (Not stated)
- **PDF link**: /Users/saggese/Documents/Research_papers/Read/655_Agentic_Analysis_of_Committee_vs_Authority.pdf
- **Topic**: AgentEval
- **Improvements**
  - Reproduce state of the art as notebook using the framework of paper
  - Separate adversarial from other case
  - Study topology from cost, latency, robustness POV
  - Add variance and stat significance
  - Use agents of different intelligence
  - Several papers
    - Part of Noesis as a way to do answer fusion
    - Bayesian
- **Next step**: Send email to continue work and write a paper

### 677: Counterfactual Attribution of Language-Agent Failures: A Replay-Based Feasibility Study in Chess and Sokoban
- **Authors (next steps)**:
  - Linu Anil Teresa (DATA699 Spring 2027 [backtest overfitting tests], Blog)
  - Sri Ramm Sekar Sasirekha (Not stated)
  - Aahan Rembersu (DATA699 Spring 2027 [racket sports])
- **PDF link**: /Users/saggese/Documents/Research_papers/Read/677_Counterfactual_Attribution_of_Agent_Failures.pdf
- **Topic**: AgentEval
- **Improvements**
  - Interesting problem and sota

### 778: How Small Can a Language Model Be and Still Reason? Training Math and Logic Models from 1M to 1.3B Parameters
- **Authors (next steps)**:
  - Gokulakannan Sakthivel (Blog post; waiting on GP for how to proceed)
  - Basil Varghese (Not stated)
- **PDF link**: /Users/saggese/Documents/Research_papers/Read/778_Create_a_Small_Language_Model_for_Logic.pdf
- **Topic**: AgentEval
- **Improvements**
  - Very good
  - Experts at training from scratch NN
  - Give them some of the NN problems

## AI_Sw_Eng

### 745: Decision-Aware Knowledge Management for Software Development Teams: A Case Study of Repository Question Answering
- **Authors (next steps)**:
  - Gowtham S (Not stated)
  - Surendra Kumar Chandrasekaran (Not stated)
  - Saurabh Gujar (Not stated)
- **PDF link**: /Users/saggese/Documents/Research_papers/Read/745_AI_Knowledge_Management_Development.pdf
- **Topic**: AI_Sw_Eng
- **Improvements**
  - State of the art of documenting SW projects
  - Extend to creating a graphical representation of code and link it to the
    decisions
  - How to navigate a large code base generated by agents to understand what it does
    and how it got to where it is?

# To Review

## AI_Fintech

### 853: GeoEnergy: Adaptive Gated Fusion of Frozen CLIP Embeddings for Multi-Horizon Energy Price Forecasting
- **Authors (next steps)**:
  - Shashank Ashoka (Publish [meeting in January 2027])
- **PDF link**: /Users/saggese/Documents/Research_papers/853_CLIP-ViT-Large-Patch14_Oil_and_Gas_Price_Prediction_From_News_Headlines.pdf
- **Topic**: AI_Fintech
- **Improvements**
  - TBD

### 1043: Oil Supply News Shocks and U.S. Airline Stock Returns: A DoWhy Case Study
- **Authors (next steps)**:
  - Haneesh Kilaru (Not stated)
  - Anuj Kittur (Not stated)
  - Manish Patil (Not stated)
- **PDF link**: /Users/saggese/Documents/Research_papers/1043_DoWhy_Project3.pdf
- **Topic**: AI_Fintech
- **Improvements**
  - TBD

### 925: Forecasting the Magnitude of Post-Earnings Stock Reactions
- **Authors (next steps)**:
  - Mason Lam (Not stated)
- **PDF link**: /Users/saggese/Documents/Research_papers/925_SEC_Earnings_Pipeline.pdf
- **Topic**: AI_Fintech
- **Improvements**
  - TBD

### 1039: Text Classification with Snorkel Labeling Functions and Models
- **Authors (next steps)**:
  - Izzy Yizar (Not stated)
- **PDF link**: /Users/saggese/Documents/Research_papers/1039_DATA605_Snorkel_Project.pdf
- **Topic**: AI_Fintech
- **Improvements**
  - TBD

### 598: Learn Nevergrad in 60 Minutes: Cost-Aware Multi-Objective Portfolios
- **Authors (next steps)**:
  - Jacob Keller (Not stated)
- **PDF link**: None (blog only)
- **Blog link**: [`in_60_mins.Nevergrad.md`](/class_project/msml610/Fall2026/projects/UmdTask598_MSML610_Fall2026_Nevergrad/in_60_mins.Nevergrad.md)
- **Topic**: AI_Fintech
- **Improvements**
  - TBD

### 656: MLlib in 60 Minutes: 13F Stock Recommendations
- **Authors (next steps)**:
  - Sawyer Byrd (Not stated)
- **PDF link**: None (blog only)
- **Blog link**: [`mllib.blog.md`](/class_project/msml610/Fall2026/projects/UmdTask656_MSML610_Fall2026_MLlib_Stock_Recommendations_for_Institutional_Investors/mllib.blog.md)
- **Topic**: AI_Fintech
- **Improvements**
  - TBD

### 657: Tracing and Evaluating Hawkish-Dovish Models for FOMC Text
- **Authors (next steps)**:
  - Mitali Purwar (DATA699 Spring 2027 [auto-research])
  - Rachel Bubeck (Not stated)
- **PDF link**: None (blog only)
- **Blog link**: [`in_60_mins.Weave.md`](/class_project/msml610/Fall2026/projects/UmdTask657_MSML610_Fall2026_WB_Weave_Project1/in_60_mins.Weave.md)
- **Topic**: AI_Fintech
- **Improvements**
  - TBD

### 686: RLlib in 60 Minutes: Optimal Trade Execution
- **Authors (next steps)**:
  - Simran Kharbanda (Research team [Noesis, AI Sw Eng book])
- **PDF link**: None (blog only)
- **Blog link**: [`rllib.blog.md`](/class_project/msml610/Fall2026/projects/UmdTask686_MSML610_Fall2026_RLlib/rllib.blog.md)
- **Topic**: AI_Fintech
- **Improvements**
  - TBD

### 751: Pandas vs Polars on Crypto Trade Data
- **Authors (next steps)**:
  - Dharmesh Sharma (Not stated)
- **PDF link**: None (blog only)
- **Blog link**: [`in_60_mins.Polars.md`](/class_project/msml610/Fall2026/projects/UmdTask751_MSML610_Fall2026_Polars_Pandas_vs_Polars_Benchmark_on_Crypto_Trade_Data/in_60_mins.Polars.md)
- **Topic**: AI_Fintech
- **Improvements**
  - TBD

### 757: DPO for Cautious Financial Investment Answers
- **Authors (next steps)**:
  - Akhil Kambhatla (Research team [invited])
  - Gaurav Prakash (Not stated)
  - Hemanth Thulasiraman (Not stated)
- **PDF link**: None (blog only)
- **Blog link**: [Medium](https://medium.com/@gauravprakash2104/60a803cd18b3)
- **Topic**: AI_Fintech
- **Improvements**
  - TBD

### 775: MLflow in 60 Minutes: Forecasting S&P 500 Volatility
- **Authors (next steps)**:
  - Aashish Vinod Arulbabu (Not stated)
- **PDF link**: None (blog only)
- **Blog link**: [`in_60_mins.MLflow.md`](/class_project/msml610/Fall2026/projects/UmdTask775_MSML610_Fall2026_MLflow/in_60_mins.MLflow.md)
- **Topic**: AI_Fintech
- **Improvements**
  - TBD

### 782: Gensim in 60 Minutes: Financial News Sentiment Classification
- **Authors (next steps)**:
  - Gurusri Vaibhav Krishna Chowdary Devarapalli (Not stated)
- **PDF link**: None (blog only)
- **Blog link**: [`in_60_mins.Gensim.md`](/class_project/msml610/Fall2026/projects/UmdTask782_MSML610_Fall2026_Gensim_Project1/in_60_mins.Gensim.md)
- **Topic**: AI_Fintech
- **Improvements**
  - TBD

### 802: FRED Macro Briefing Crew
- **Authors (next steps)**:
  - Anoushka Anand (Not stated)
  - Prathamesh Uravane (Research team [joined; needs reply])
  - Saranya Roy (Research team [proposal pending])
- **PDF link**: None (blog only)
- **Blog link**: [`in_60_mins.CrewAI.md`](/class_project/msml610/Fall2026/projects/UmdTask802_MSML610_Fall2026_CrewAI/in_60_mins.CrewAI.md)
- **Topic**: AI_Fintech
- **Improvements**
  - TBD

### 851: Kats in 60 Minutes: Tesla Stock Price Forecasting
- **Authors (next steps)**:
  - Madhur Maheshwari (Not stated)
- **PDF link**: None (blog only)
- **Blog link**: [`README.md`](/class_project/msml610/Fall2026/projects/UmdTask851_MSML610_Fall2026_Kats_Stock_Price_Forecasting/README.md)
- **Topic**: AI_Fintech
- **Improvements**
  - TBD

### 1185: Learn trl in 60 Minutes: Financial News Sentiment with a Verifiable Reward
- **Authors (next steps)**:
  - William Peng (Not stated)
- **PDF link**: None (blog only)
- **Blog link**: [`blog.trl_in_60_mins.md`](/class_project/msml610/Fall2026/projects/UmdTask1185_MSML610_Fall2026_trl_Project1/blog.trl_in_60_mins.md)
- **Topic**: AI_Fintech
- **Improvements**
  - TBD

## Auto_DataScience

### 668: Semantic Kernel Housing Price Analyzer
- **Authors (next steps)**:
  - Tejarsha Chappidi (Not stated)
  - Muazuddin Syed (Not stated)
- **PDF link**: None (blog only)
- **Blog link**: [`in_60_mins.SemanticKernel.md`](/class_project/msml610/Fall2026/projects/UmdTask668_MSML610_Fall2026_SemanticKernel_Housing_Price_Analyzer/in_60_mins.SemanticKernel.md)
- **Topic**: Auto_DataScience
- **Improvements**
  - TBD

### 1102: AutoGluon Tutorial: Predicting NYC Airbnb Prices
- **Authors (next steps)**:
  - Gabriel Bekele (Not stated)
- **PDF link**: None (blog only)
- **Blog link**: [`in_60_mins.AutoGluon_Airbnb.md`](/class_project/msml610/Fall2026/projects/UmdTask1102_MSML610_Fall2026_AutoGluon_Project1/in_60_mins.AutoGluon_Airbnb.md)
- **Topic**: Auto_DataScience
- **Improvements**
  - TBD

## Skill_vs_Luck

### 949: Verifier Co-Fooling under Test-Time Search
- **Authors (next steps)**:
  - Sahil Mariwala (Not stated)
- **PDF link**: /Users/saggese/Documents/Research_papers/949_Test_Time_Search_Overfitting.pdf
- **Topic**: Skill_vs_Luck
- **Improvements**
  - TBD

## AgentEval

### 658: LEDGE: Separating Critic and Editor Failures in Text-to-Image Self-Correction
- **Authors (next steps)**:
  - Vyom Agarwal (RA)
  - Mokshda Gangrade (Not stated)
- **PDF link**: /Users/saggese/Documents/Research_papers/658_Diffusion_Autoregressive_Image_Refinement.pdf
- **Topic**: AgentEval
- **Improvements**
  - TBD

### 992: Evaluating LLM Decoding Strategies through Pairwise Comparisons
- **Authors (next steps)**:
  - Amey Hengle (Not stated; project sync on 2027-01-05)
  - Priyanka Sadam (Not stated)
- **PDF link**: /Users/saggese/Documents/Research_papers/992_Build_an_LLM_Arena.pdf
- **Topic**: AgentEval
- **Improvements**
  - TBD

### 667: Comparing AI Security Analysis Agents on a Labelled Python Vulnerability Benchmark
- **Authors (next steps)**:
  - Dakshi Goel (Not stated)
  - Gautam Bulusu (Not stated)
  - Aadit Maniar (Research team [applied through the form; needs follow-up])
- **PDF link**: /Users/saggese/Documents/Research_papers/667_Security_Agents.pdf
- **Topic**: AgentEval
- **Improvements**
  - TBD
