# Reference material

- The google doc with the projects is
  - MSML610: umd_classes/class_project.completion.msml610.Fall2026.md
  - DATA605: umd_classes/class_project.completion.data605.Fall2026.md

- Dir with the papers is /Users/saggese/Documents/Research_papers 

- Team info
  - https://docs.google.com/spreadsheets/d/1y4s6LOGb-YkKeq24TfEBouAbQJ_XsuJ4HMWagC11WNw/edit?gid=0#gid=0

# Finance-related tasks

### [ ] Create an interface for time series data
- We want to create a 

- Create benchmarks with single interface so it’s easier to do union
- Benchmark for DS tasks, for time series, for prompt eval


# Current Research Papers

## Template

### <GitHub Issue Number>: <Title>
- **Authors**: <Students>
- **Next steps for Authors**: DATA699 | RAs | ...
- **PDF link**:

- **Improvements**
  - ...
  - ...

## Project info

### 677: Counterfactual Attribution of Language-Agent Failures: A Replay-Based Feasibility Study in Chess and Sokoban
- PDF link: /Users/saggese/Documents/Research_papers/677_Counterfactual_Attribution_of_Agent_Failures.pdf

### 658: LEDGE: Separating Critic and Editor Failures in Text-to-Image Self-Correction
- PDF link: /Users/saggese/Documents/Research_papers/658_Diffusion_Autoregressive_Image_Refinement.pdf

### 733: Which Horizon Can You Trade? Predicting Bitcoin and Ethereum from 5 Minutes to 1 Day after Costs
- PDF link: /Users/saggese/Documents/Research_papers/733_Causal_Analysis_of_Financial_Tradability.pdf

### 778: How Small Can a Language Model Be and Still Reason? Training Math and Logic Models from 1M to 1.3B Parameters
- PDF link: /Users/saggese/Documents/Research_papers/778_Create_a_Small_Language_Model_for_Logic.pdf

### 1028: Benchmarking Data Science Agents on Financial Time Series Tasks
- PDF link: /Users/saggese/Documents/Research_papers/1028_Financial_Time_Series_Agents.pdf

### 850: Can Data Science Agents Notice Bad Data? A Comparison of AutoML Tools and LLM Agents on Tabular Prediction with Injected Data Errors
- PDF link: /Users/saggese/Documents/Research_papers/850_Comparison_of_Data_Science_Agents.pdf

### 791: Financial News Sentiment Classification Using NLTK and Machine Learning
- PDF link: /Users/saggese/Documents/Research_papers/791_NLTK_Sentiment_Analysis_of_Financial_News.pdf

### 853: GeoEnergy: Adaptive Gated Fusion of Frozen CLIP Embeddings for Multi-Horizon Energy Price Forecasting
- PDF link: /Users/saggese/Documents/Research_papers/853_CLIP-ViT-Large-Patch14_Oil_and_Gas_Price_Prediction_From_News_Headlines.pdf

### 992: Evaluating LLM Decoding Strategies through Pairwise Comparisons
- PDF link: /Users/saggese/Documents/Research_papers/992_Build_an_LLM_Arena.pdf

### 758: Robustness of Forecasting Models to Different Distribution Shifts: Damage, Recovery, and Detectability
- PDF link: /Users/saggese/Documents/Research_papers/758_Distribution_Shift_in_Time_Series_Forecasting.pdf

### 949: Verifier Co-Fooling under Test-Time Search
- PDF link: /Users/saggese/Documents/Research_papers/949_Test_Time_Search_Overfitting.pdf

### 1088: How High Can a Sharpe Ratio Get by Chance? Strategy Search and Backtest Overfitting in Simulations and Chinese A-Share Markets
- PDF link: /Users/saggese/Documents/Research_papers/1088_Backtesting_Complexity.pdf

Get data with a standard interface
Compute characteristics of data (eg kurtosis, serial dep, gauss vs tstudent cluster var
Residualize
Generate random data from a signature (samples seed tutu shocks … external features seasonality), causal process
Large dict of time series
Compute max SR by chance
Do auto research agent
- given training set gen model
- How to minimize overfitting
- Estimate prob of overfitting by counting hypothesis
- Use auto research to find formula / process
- Verify oos

### 667: Comparing AI Security Analysis Agents on a Labelled Python Vulnerability Benchmark
- PDF link: /Users/saggese/Documents/Research_papers/667_Security_Agents.pdf

### 1043: Oil Supply News Shocks and U.S. Airline Stock Returns: A DoWhy Case Study
- PDF link: /Users/saggese/Documents/Research_papers/1043_DoWhy_Project3.pdf

### 925: Forecasting the Magnitude of Post-Earnings Stock Reactions
- PDF link: /Users/saggese/Documents/Research_papers/925_SEC_Earnings_Pipeline.pdf

### 1039: Text Classification with Snorkel Labeling Functions and Models
- PDF link: /Users/saggese/Documents/Research_papers/1039_DATA605_Snorkel_Project.pdf

### 934: Do Agent Benchmarks Agree? A Meta-Analysis of Published SWE-bench, GAIA, MLE-bench and DSBench Results, with a Free-Tier GAIA Audit
- PDF link: /Users/saggese/Documents/Research_papers/Read/934_Benchmarking_Data_Science_Agents.pdf

- Title of the file is wrong

### 882: Measuring LLM Compliance as Rule Lists Grow: A Reproducible Workflow and a Claude Haiku 5.5 Case Study
- PDF link: /Users/saggese/Documents/Research_papers/Read/882_How_to_measure_LLM_compliance.pdf

Same as thoroughness?
Seems well done

### 861: Do Price-Based Sentiment Labels Learn the Future or the Reaction? Evidence from US Stock News
- PDF link: /Users/saggese/Documents/Research_papers/Read/861_Train_Financial_Sentinment_Analysis_Using_Prices.pdf

Predict residual per stock
Different asset class
- macro
- Crypto
- Stocks

Different time scales
- every 5 mins
- Open to close 
- Overnight 

Only large events vs continuous

### 784: Benchmark for LLM Thoroughness on Multi-Site Tasks
- PDF link: /Users/saggese/Documents/Research_papers/Read/784_Benchmark_for_LLM_thoroughness.pdf

Benchmark
Synthetic
Use lints from pylint on code helpers
Markdown and cclint 

Prompt improvement 
asking to be thorough 
Verify xyz
Auto research “find best prompt”
Amount of rules
System prompt vs conversation vs one shot
How to enforce no scripting
Does the style of the prompt matter? E.g., caveman vs adt

Measure cost, time, tokens
Different length
Distribution of mistakes
Mulitiple models
One shot vs zero shot

Make it a framework for applying N prompts to k docs

### 760: Neural Networks for Mean-Variance Portfolio Optimization in Nine U.S. Sector ETFs
- PDF link: /Users/saggese/Documents/Research_papers/Read/760_Mean_Variance_Optimization_with_NN_1.pdf

Can a nn approximate the solution of a convex optimization with non linear constraints

Assume that the matrix and the constraints have a certain form

Generate a lot of problems, with solution and some “intermediate solution” and guide the nn

Is the total time and computation needed better than just solving 

### 745: Decision-Aware Knowledge Management for Software Development Teams: A Case Study of Repository Question Answering
- PDF link: /Users/saggese/Documents/Research_papers/Read/745_AI_Knowledge_Management_Development.pdf

State of the art of documenting sw projects
Extend to creating a graphical representation of code and link it to the decisions
How to navigate a large code base generated by agents to understand what it does and how it got to where it is?

### 716: Skill vs Luck in Agent Benchmarks: How Much of a Leaderboard Gap Is Real?
- PDF link: /Users/saggese/Documents/Research_papers/Read/716_Skill_vs_Luck_in_Agent_Benchmarks.pdf

Create a simple way to run the benchmark

I would generalize into any “agent” not only LLMs and use LLms as case study
Like a general methodology for correcting benchmark ranking
Connections to stat learning (pick the best)
ADIA competition?
Perturbing the benchmark with variants
Using test set as true OOS

Get better models through openrouter (how expensive?)

### 628: Tukey: A Reinforcement Learning Agent for Automated Exploratory Data Analysis with Verifiable Rewards
- PDF link: /Users/saggese/Documents/Research_papers/Read/628_Tukey_RL_agent_for_automated_EDA.pdf

Create paper with benchmarks (both synthetic and real)
Especially macroecon, finance, physical formula ones
ADIA 
Benchmark different standard techniques
Different metrics
State of the art of causal discovery using LLM

Create notebooks to explain some of the phenomena reported in literature

Explain the algo better
Beat the benchmark
Generalize the algo kernel to any DS search (DS agent) with a learning loop
Improve 
Can you reconstruct a formula? Like symbolic regression for noisy relationship

### 672: Beyond Expected Value: Understanding Contestant Behavior in Deal or No Deal
- PDF link: /Users/saggese/Documents/Research_papers/Read/672_CAASL_Causal_Analysis_of_Deal_or_No_Deal.pdf

Get more data
Create optimal algo
- look for what is remaining computing multiple trajectory
- Use rl
- Learn on all random shows and compare to human on real show
How optimal is human behavior
- random
- Optimal
Fit model of optimal human behavior
- risk attitude
- Close call
- Highest prize available and lowest
- Remaining EV

### 655: Committee or Authority? When Machine Learning Agents Should Delegate to Subprocesses
- PDF link: /Users/saggese/Documents/Research_papers/Read/655_Agentic_Analysis_of_Committee_vs_Authority.pdf

- Reproduce state of the art as notebook using the framework of paper
- Separate adversarial from other case
- Study topology from cost, latency, robustness POV
- Add variance and stat significance
- Use agents of different intelligence

- Several papers
  - Part of Noesis as a way to do answer fusion
  - Bayesian 
