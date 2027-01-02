# Literature Notes

- **Goal**: one short note for each paper that we cite, compared with our paper
- **Our results**: those of the paper on the branch of #1058. "Our Sec." in a note is
  a section of that paper
- **Keys**: the citation keys of
  [`references.bib`](/papers/Optimal_strategy_for_racket_sports/references.bib) on
  the same branch
- **Names**: a note is called `<standard name>.notes.md`, and a PDF
  `<standard name>.pdf`. The standard name has the year and the title of
  `references.bib`
- **PDFs**: never in the repo, which is public. Use the links below

- How to read the comparison:
  - _Agrees_: both papers make the claim
  - _Disagrees_: says if it is a real disagreement or only a different question
  - _What we can learn_: a number, a method, or an experiment that we could use
  - _To do_: the paper has no note yet. Cross et al. and Wei et al. are behind a
    paywall, and we found no free PDF

# What We Learned

- **Our tennis middle depends on the rule of the first bounce**: [VON
  CRAMM](/papers/Optimal_strategy_for_racket_sports/literature/2020.Kovalchik_et_al.Space_Time_VON_CRAMM_Evaluating_Decision_Making_in_Tennis_with_Variational_generatiON_of_Complete_Resolution_Arcs_via_Mixture_Modeling.notes.md)
  and
  [SportsNGEN](/papers/Optimal_strategy_for_racket_sports/literature/2024.Thorpe_et_al.SportsNGEN_Sustained_Generation_of_Realistic_Multi_player_Sports_Gameplay.notes.md)
  point to the sides, and so does our check with the second bounce. [Chan et
  al.](/papers/Optimal_strategy_for_racket_sports/literature/2022.Chan_et_al.A_Markov_Process_Approach_to_Untangling_Intention_Versus_Execution_in_Tennis.notes.md)
  also find the middle best, but because of the error. Our returns win almost always,
  while only 9% of real shots are winners ([Fernando et
  al.](/papers/Optimal_strategy_for_racket_sports/literature/2020.Fernando_et_al.Memory_Augmented_Deep_Generative_Models_for_Forecasting_the_Next_Shot_Location_in_Tennis.notes.md)).
  Next step: make the second bounce the main model
- **Our error may be too small in depth in tennis**: [Delgado-Garcia et
  al.](/papers/Optimal_strategy_for_racket_sports/literature/2019.Delgado_Garcia_et_al.Probabilistic_Structure_of_Errors_in_Forehand_and_Backhand_Groundstrokes_of_Advanced_Tennis_Players.notes.md)
  give about twice our default in both directions, so a depth error of 1.9 to 2.3 m
  where we assume 1.0 m. But the serves of [Sandholtz et
  al.](/papers/Optimal_strategy_for_racket_sports/literature/2026.Sandholtz_et_al.Stated_Realized_and_Optimal_Aiming_Strategies_for_the_Tennis_Serve_Experimental_Evidence_from_Collegiate_Athletes.notes.md)
  and the width of [Sudo et
  al.](/papers/Optimal_strategy_for_racket_sports/literature/2024.Sudo_et_al.Mechanisms_of_Speed_Accuracy_Trade_Off_in_Tennis_Topspin_Forehand_of_College_Players.notes.md)
  are close to ours. The depth error of Sudo et al. is 1.78 m at 28.9 m/s and grows
  fast with the speed: with the linear shape, our coefficient a is about 3.4 from our
  v_0 (2.6 from their slowest speed), and our sweep stops at 1. Next step: run both
  cases
- **Two papers support our main idea**: a larger error makes safer targets better
  ([Chan et
  al.](/papers/Optimal_strategy_for_racket_sports/literature/2022.Chan_et_al.A_Markov_Process_Approach_to_Untangling_Intention_Versus_Execution_in_Tennis.notes.md)),
  and with error the best aim is inside the line ([Sandholtz et
  al.](/papers/Optimal_strategy_for_racket_sports/literature/2026.Sandholtz_et_al.Stated_Realized_and_Optimal_Aiming_Strategies_for_the_Tennis_Serve_Experimental_Evidence_from_Collegiate_Athletes.notes.md))
- **Pickleball needs a net and air drag**: our best target is 2.3 m from the net.
  With a net and the drag of these papers, our default speed is about the fastest
  that can land there (our calculation, [Steyn et
  al.](/papers/Optimal_strategy_for_racket_sports/literature/2025.Steyn_et_al.Executing_a_Successful_Third_Shot_Drop_in_Pickleball.notes.md),
  [Emond et
  al.](/papers/Optimal_strategy_for_racket_sports/literature/2024.Emond_et_al.Pickleball_Flight_Dynamics.notes.md)).
  Next step: add both before we trust the short target
- **Our server is too simple**: real players are already moving when the ball is hit
  ([Filipcic et
  al.](/papers/Optimal_strategy_for_racket_sports/literature/2017.Filipcic_et_al.Differences_in_Movement_Speed_Before_and_After_a_Split_Step_Between_Professional_and_Junior_Tennis_Players.notes.md)),
  reaction times change from trial to trial ([Woods et
  al.](/papers/Optimal_strategy_for_racket_sports/literature/2015.Woods_et_al.Factors_Influencing_the_Latency_of_Simple_Reaction_Time.notes.md)),
  and professional men play close to an equilibrium, which a fixed server cannot do
  ([Walker and
  Wooders](/papers/Optimal_strategy_for_racket_sports/literature/2001.Walker_et_al.Minimax_Play_at_Wimbledon.notes.md),
  [Gauriot et
  al.](/papers/Optimal_strategy_for_racket_sports/literature/2023.Gauriot_et_al.Expertise_Gender_and_Equilibrium_Play.notes.md)).
  Next step: a server with an acceleration, and then one who learns

# Comparison

| Paper | Agrees | Disagrees | What we can learn |
| :--- | :--- | :--- | :--- |
| [Ding (2026), ShuttleArena](/papers/Optimal_strategy_for_racket_sports/literature/2026.Ding.ShuttleArena_Interpretable_Self_Play_in_Physics_Based_Badminton.notes.md) | No result that both claim. Weak support: shots without error land nearer the sidelines | Different question: rallies and recovery in badminton | Give the server an acceleration and a reach. Change the settings after training. Use many old opponents in self-play |
| [Sandholtz et al. (2026)](/papers/Optimal_strategy_for_racket_sports/literature/2026.Sandholtz_et_al.Stated_Realized_and_Optimal_Aiming_Strategies_for_the_Tennis_Serve_Experimental_Evidence_from_Collegiate_Athletes.notes.md) | With error, the best aim is inside the line: 0.5 to 1.3 m on average for serves | Different question: the serve, and serves at the body are left out | Fit our spread on their public data. Separate the aim from the center of the shots. Add a net |
| [Mohan (2025)](/papers/Optimal_strategy_for_racket_sports/literature/2025.Mohan.Learning_Tennis_Strategy_Through_Curriculum_Based_Dueling_Double_Deep_Q_Networks.notes.md) | No result that both claim. Its agent also prefers the safe return | Different question: types of shot, without a target | A high win rate does not show good play. Keep the check against the best answer computed without learning |
| [Steyn et al. (2025)](/papers/Optimal_strategy_for_racket_sports/literature/2025.Steyn_et_al.Executing_a_Successful_Third_Shot_Drop_in_Pickleball.notes.md) | No result that both claim | Different question: how to make one shot. But it shows a limit of our short pickleball targets | Add a net, and the measured drag of 0.30 |
| [Emond et al. (2024)](/papers/Optimal_strategy_for_racket_sports/literature/2024.Emond_et_al.Pickleball_Flight_Dynamics.notes.md) | No result that both claim | Different question: the wind, for drives to the baseline | Use a speed that falls during the flight. Solve for the launch speed that reaches a target |
| [Sudo et al. (2024)](/papers/Optimal_strategy_for_racket_sports/literature/2024.Sudo_et_al.Mechanisms_of_Speed_Accuracy_Trade_Off_in_Tennis_Topspin_Forehand_of_College_Players.notes.md) | In part: the fastest shot is not the best one when the error grows with the speed | Real, with two inputs: their data give a of about 3.4 from our v_0 with the linear shape (2.6 from their slowest speed), and a depth error of 1.78 m at 28.9 m/s where we assume 1.0 m at 25 m/s | Extend the sweep of a from 1 to 4. Put the error on the launch angle and speed |
| [Thorpe et al. (2024), SportsNGEN](/papers/Optimal_strategy_for_racket_sports/literature/2024.Thorpe_et_al.SportsNGEN_Sustained_Generation_of_Realistic_Multi_player_Sports_Gameplay.notes.md) | Only with our check with the second bounce: the best shot is to the side | With our tennis middle: corners win about 58%, the middle less than 50%. Mostly a different question, and one example | Score targets by the point won after a few more shots. Compare predicted and observed win rates |
| [Gauriot et al. (2023)](/papers/Optimal_strategy_for_racket_sports/literature/2023.Gauriot_et_al.Expertise_Gender_and_Equilibrium_Play.notes.md) | No result of ours | Different question: the direction of the serve | Men win about 65% of the points on the first serve, so calibrate our tennis values. Test that all targets in use win equally often |
| [Chan et al. (2022)](/papers/Optimal_strategy_for_racket_sports/literature/2022.Chan_et_al.A_Markov_Process_Approach_to_Untangling_Intention_Versus_Execution_in_Tennis.notes.md) | A larger error makes the best targets safer. For an average professional most best tennis targets are in the middle | Real, for very accurate tennis players: corners are best, not the middle | Choose our spread so that returns miss about 13.4% of the time, as the average player does in shots simulated by VON CRAMM. Find the error where the middle and the side are equal |
| [Ding et al. (2022)](/papers/Optimal_strategy_for_racket_sports/literature/2022.Ding_et_al.Deep_Reinforcement_Learning_in_a_Racket_Sport_for_Player_Evaluation_With_Technical_and_Tactical_Contexts.notes.md) | No result that both claim | Different question: the value of strokes already played, without a target | In a rally, value a shot by the change of the chance to win the point |
| [Kovalchik and Albert (2022)](/papers/Optimal_strategy_for_racket_sports/literature/2022.Kovalchik_et_al.A_Statistical_Model_of_Serve_Return_Impact_Patterns_in_Professional_Tennis.notes.md) | No result that both claim. It supports our contact point, 1 m behind the baseline | Different question: where the return is hit. The depth changes with the serve, and ours does not | Use 0.5 m for a wide serve and 1.5 m for a serve down the T. Add the second serve |
| [Fernando et al. (2020)](/papers/Optimal_strategy_for_racket_sports/literature/2020.Fernando_et_al.Memory_Augmented_Deep_Generative_Models_for_Forecasting_the_Next_Shot_Location_in_Tennis.notes.md) | No result that both claim | Different question: where players do hit, not where they should | Let the server guess the target with an error of about 1 m. Only 9% of the shots are winners |
| [Kovalchik et al. (2020), VON CRAMM](/papers/Optimal_strategy_for_racket_sports/literature/2020.Kovalchik_et_al.Space_Time_VON_CRAMM_Evaluating_Decision_Making_in_Tennis_with_Variational_generatiON_of_Complete_Resolution_Arcs_via_Mixture_Modeling.notes.md) | A shot is worth less against an opponent who covers more court | Points the other way from our tennis result, but for the landing point of rally shots and not the aim point of a return. The area near the sidelines is worth the most. Our check with the second bounce points the same way as theirs | Draw our map by landing point and compare it with their Fig. 6. Meet the ball when it is 1 m high after the bounce |
| [Delgado-Garcia et al. (2019)](/papers/Optimal_strategy_for_racket_sports/literature/2019.Delgado_Garcia_et_al.Probabilistic_Structure_of_Errors_in_Forehand_and_Backhand_Groundstrokes_of_Advanced_Tennis_Players.notes.md) | No result of ours. It supports a depth error of twice the width error | Real, with the size of our default error: theirs is about twice as large | Use twice our default error for tennis players of this level |
| [Filipcic et al. (2017)](/papers/Optimal_strategy_for_racket_sports/literature/2017.Filipcic_et_al.Differences_in_Movement_Speed_Before_and_After_a_Split_Step_Between_Professional_and_Junior_Tennis_Players.notes.md) | No result of ours. It gives the range of 0.55 to 1.9 m/s | Different question: how players move around the split-step | Let the server start at about 1.2 m/s and need time to reach the full speed |
| [Woods et al. (2015)](/papers/Optimal_strategy_for_racket_sports/literature/2015.Woods_et_al.Factors_Influencing_the_Latency_of_Simple_Reaction_Time.notes.md) | No result of ours. It supports our reaction time of 0.2 s: the corrected mean at ages 18 to 24 | Different question: pressing a button, without a choice | Make the reaction time random: 27 ms between people, 40 ms between trials |
| Cross et al. (2014) | To do: no free PDF found | To do | To do |
| Wei et al. (2013) | To do: no free PDF found | To do | To do |
| [Menayo et al. (2008)](/papers/Optimal_strategy_for_racket_sports/literature/2008.Menayo_et_al.The_Relationship_Between_the_Speed_of_the_Ball_and_Precision_in_the_Flat_Service_in_Development_Tennis_Players.notes.md) | No result of ours. It supports an error that grows with the speed | Different question: the serve, with a score by zone | Simulate their zones to get a second value of a |
| [Walker and Wooders (2001)](/papers/Optimal_strategy_for_racket_sports/literature/2001.Walker_et_al.Minimax_Play_at_Wimbledon.notes.md) | No result of ours | Different question: the direction of the serve. Serves to the center are left out | In self-play, check that all the targets in use win equally often, and in a random order |

# Names and Links

| Key | Standard name | Link |
| :--- | :--- | :--- |
| `ding2026shuttlearena` | `2026.Ding.ShuttleArena_Interpretable_Self_Play_in_Physics_Based_Badminton` | <https://arxiv.org/abs/2608.25246> |
| `sandholtz2026serve` | `2026.Sandholtz_et_al.Stated_Realized_and_Optimal_Aiming_Strategies_for_the_Tennis_Serve_Experimental_Evidence_from_Collegiate_Athletes` | <https://arxiv.org/abs/2607.28500> |
| `mohan2025tennis` | `2025.Mohan.Learning_Tennis_Strategy_Through_Curriculum_Based_Dueling_Double_Deep_Q_Networks` | <https://arxiv.org/abs/2512.22186> |
| `steyn2025thirdshot` | `2025.Steyn_et_al.Executing_a_Successful_Third_Shot_Drop_in_Pickleball` | <https://arxiv.org/abs/2501.00163> |
| `emond2024pickleball` | `2024.Emond_et_al.Pickleball_Flight_Dynamics` | <https://arxiv.org/abs/2409.19000> |
| `sudo2024speedaccuracy` | `2024.Sudo_et_al.Mechanisms_of_Speed_Accuracy_Trade_Off_in_Tennis_Topspin_Forehand_of_College_Players` | <https://doi.org/10.1080/14763141.2024.2381105> |
| `thorpe2024sportsngen` | `2024.Thorpe_et_al.SportsNGEN_Sustained_Generation_of_Realistic_Multi_player_Sports_Gameplay` | <https://arxiv.org/abs/2403.12977> |
| `gauriot2023expertise` | `2023.Gauriot_et_al.Expertise_Gender_and_Equilibrium_Play` | <https://doi.org/10.3982/QE1563> |
| `chan2022execution` | `2022.Chan_et_al.A_Markov_Process_Approach_to_Untangling_Intention_Versus_Execution_in_Tennis` | <https://arxiv.org/abs/2110.01527> |
| `ding2022racket` | `2022.Ding_et_al.Deep_Reinforcement_Learning_in_a_Racket_Sport_for_Player_Evaluation_With_Technical_and_Tactical_Contexts` | <https://doi.org/10.1109/ACCESS.2022.3175314> |
| `kovalchik2022returns` | `2022.Kovalchik_et_al.A_Statistical_Model_of_Serve_Return_Impact_Patterns_in_Professional_Tennis` | <https://arxiv.org/abs/2202.00583> |
| `fernando2020nextshot` | `2020.Fernando_et_al.Memory_Augmented_Deep_Generative_Models_for_Forecasting_the_Next_Shot_Location_in_Tennis` | <https://arxiv.org/abs/1901.05123> |
| `kovalchik2020voncramm` | `2020.Kovalchik_et_al.Space_Time_VON_CRAMM_Evaluating_Decision_Making_in_Tennis_with_Variational_generatiON_of_Complete_Resolution_Arcs_via_Mixture_Modeling` | <https://arxiv.org/abs/2005.12853> |
| `delgadogarcia2019errors` | `2019.Delgado_Garcia_et_al.Probabilistic_Structure_of_Errors_in_Forehand_and_Backhand_Groundstrokes_of_Advanced_Tennis_Players` | <https://lirias.kuleuven.be/retrieve/afb68345-7917-4986-b597-d4dee8d4b7a3> |
| `filipcic2017splitstep` | `2017.Filipcic_et_al.Differences_in_Movement_Speed_Before_and_After_a_Split_Step_Between_Professional_and_Junior_Tennis_Players` | <https://pmc.ncbi.nlm.nih.gov/articles/PMC5304280/> |
| `woods2015reaction` | `2015.Woods_et_al.Factors_Influencing_the_Latency_of_Simple_Reaction_Time` | <https://pmc.ncbi.nlm.nih.gov/articles/PMC4374455/> |
| `cross2014drag` | `2014.Cross_et_al.Measurements_of_Drag_and_Lift_on_Tennis_Balls_in_Flight` | <https://doi.org/10.1007/s12283-013-0144-9> (no free PDF found) |
| `wei2013shotlocations` | `2013.Wei_et_al.Predicting_Shot_Locations_in_Tennis_Using_Spatiotemporal_Data` | <https://doi.org/10.1109/DICTA.2013.6691516> (no free PDF found) |
| `menayo2008serve` | `2008.Menayo_et_al.The_Relationship_Between_the_Speed_of_the_Ball_and_Precision_in_the_Flat_Service_in_Development_Tennis_Players` | <https://www.eurjhm.com/index.php/eurjhm/article/view/206> |
| `walker2001minimax` | `2001.Walker_et_al.Minimax_Play_at_Wimbledon` | <https://www.johnwooders.com/papers/Wimbledon.pdf> |

# Cited Without a Note

- **Tools and textbook**:
  - `schulman2017ppo`: the PPO algorithm (https://arxiv.org/abs/1707.06347)
  - `raffin2021sb3`: Stable-Baselines3 (https://jmlr.org/papers/v22/20-1364.html)
  - `towers2024gymnasium`: Gymnasium (https://arxiv.org/abs/2407.17032)
  - `lattimore2020bandit`: the book on bandit algorithms
    (https://tor-lattimore.com/downloads/book/book.pdf)
- **Rules**: `itf2024rules` (tennis) and `usap2025rulebook` (pickleball)
- **Records**: `guinness2012serve` and `guinness2025pickleball`, the fastest shots
