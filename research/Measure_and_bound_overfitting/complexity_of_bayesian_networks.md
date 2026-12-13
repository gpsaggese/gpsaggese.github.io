- This note describes the complexity of a Bayesian network (BN) with a prior on
  the parameters of each variable
- It supports the research idea in
  `research/ideas/Measure_and_bound_overfitting.md`
  - See `complexity_of_time_series_models.md` for the same analysis on AR, MA,
    ARMA, and ARIMA models
- Key idea:
  - A prior does not change the nominal complexity of a BN (i.e., the parameter
    count and the VC dimension)
  - A prior lowers the effective complexity
  - How much depends on how many samples each row of each conditional probability
    table (CPT) sees

# Notation

- The BN has $n$ variables and $N$ samples
- Variable $X_i$:
  - Has $r_i$ states
  - Has parents $\text{Pa}_i$ with $q_i = \prod_{j \in \text{Pa}_i} r_j$
    configurations
- $N_{ij}$ is the number of samples where the parents of $X_i$ are in
  configuration $j$
  - $N_{ijl}$ also has $X_i$ in state $l$
- Row $j$ of the CPT of $X_i$ has a Dirichlet prior with parameters $\alpha_{ijl}$
  - $\alpha_{ij} = \sum_l \alpha_{ijl}$ is the strength of the prior on that row

# Summary

| Measure                            | Uses the prior | Value                                                    |
| :--------------------------------- | :------------- | :------------------------------------------------------- |
| Parameter count                    | No             | $k = \sum_i q_i (r_i - 1)$                               |
| BIC / MDL                          | No             | $\log L(\hat{\theta}) - (k / 2) \log N$                  |
| Bayesian score (BD, BDeu)          | Yes            | Marginal likelihood; tends to BIC as $N$ grows           |
| Effective number of parameters     | Yes            | $\sum_{i,j} (r_i - 1) N_{ij} / (N_{ij} + \alpha_{ij})$   |
| PAC-Bayes                          | Yes            | Sum of Dirichlet KL divergences over CPT rows            |
| VC dimension (BN as a classifier)  | No             | At most the number of Markov-blanket indicator features  |
| Jacobian rank / RLCT (hidden vars) | No             | Below $k$                                                |

# Nominal Complexity

- This complexity ignores the prior
- **Free parameters**:
  $$
  k = \sum_i q_i (r_i - 1)
  $$
  - $q_i$ is a product over the parents, so $k$ grows exponentially with the
    number of parents of a node
  - E.g., a binary node with 3 binary parents has $2^3 = 8$ parameters
- **Linear-Gaussian BN**: $k = \sum_i (|\text{Pa}_i| + 2)$
  - One coefficient per parent, plus an intercept and a variance
- **BIC / MDL score**:
  $$
  \log L(\hat{\theta}) - \frac{k}{2} \log N
  $$
  - It decomposes over families (i.e., a node plus its parents)
  - If the structure is learned too, MDL adds the bits to encode the graph:
    about $\sum_i |\text{Pa}_i| \log_2 n$

# Bayesian Score

- With Dirichlet priors, the marginal likelihood has a closed form (BD and BDeu
  scores):
  $$
  P(D \mid G) = \prod_i \prod_j
    \frac{\Gamma(\alpha_{ij})}{\Gamma(\alpha_{ij} + N_{ij})}
    \prod_l \frac{\Gamma(\alpha_{ijl} + N_{ijl})}{\Gamma(\alpha_{ijl})}
  $$
- There is no explicit penalty
  - The Occam factor comes from integrating over $\theta$
- As $N \to \infty$ with $\alpha$ fixed:
  $$
  \log P(D \mid G) = \log L(\hat{\theta}) - \frac{k}{2} \log N + O(1)
  $$
  - This is BIC, so the prior only matters at finite $N$
- The strength of the prior steers structure learning:
  - BDeu sets $\alpha_{ijl} = \alpha / (q_i r_i)$, where $\alpha$ is the
    equivalent sample size
  - A small $\alpha$ favors sparse graphs
  - A large $\alpha$ favors dense graphs

# Effective Number of Parameters

- This is where the prior bites
- The posterior mean of each CPT row shrinks the MLE toward the prior mean:
  $$
  \hat{\theta}_{ijl}
    = \frac{N_{ijl} + \alpha_{ijl}}{N_{ij} + \alpha_{ij}}
    = w_{ij} \frac{N_{ijl}}{N_{ij}} + (1 - w_{ij}) \frac{\alpha_{ijl}}{\alpha_{ij}},
  \qquad
  w_{ij} = \frac{N_{ij}}{N_{ij} + \alpha_{ij}}
  $$
- So the effective number of parameters is approximately:
  $$
  k_{\text{eff}} \approx \sum_i \sum_j (r_i - 1) \frac{N_{ij}}{N_{ij} + \alpha_{ij}}
  $$
- How each row counts:
  - A row with $N_{ij} \gg \alpha_{ij}$ counts fully
  - A row with $N_{ij} \ll \alpha_{ij}$ counts about 0, since the prior dominates
- With many parents, most of the $q_i$ configurations are rare
  - So $k_{\text{eff}}$ stays near the number of configurations actually
    observed, even when $k$ explodes
- Limits:
  - As $\alpha \to 0$, you get the MLE: $r_i - 1$ for each observed row
  - As $\alpha \to \infty$, $k_{\text{eff}} \to 0$

# PAC-Bayes

- The prior enters the generalization bound directly
- The complexity term is:
  $$
  \text{KL}(\text{posterior} \,\|\, \text{prior})
    = \sum_{i,j} \text{KL}\left(
        \text{Dir}(\alpha_{ij\cdot} + N_{ij\cdot})
        \,\|\, \text{Dir}(\alpha_{ij\cdot})
      \right)
  $$
  - Each term has a closed form
- How each row contributes:
  - A row with no data contributes 0
  - A row with large $N_{ij}$ contributes about $\frac{r_i - 1}{2} \log N_{ij}$
  - Summed over rows, this gives a BIC-like total
- This is the most direct way to get a generalization bound that uses the prior

# VC Dimension

- This applies when the BN is used as a classifier for a class variable $C$
- The prior does not affect the VC dimension, since the prior does not restrict
  the class
- Only the Markov blanket of $C$ matters:
  - The log-odds of $C$ is a sum over the families of $C$ and of its children
  - This sum is linear in indicator features of the configurations of those
    families
  - So the VC dimension is at most the number of those features (Nakamura,
    Schmitt, Schmitt, and Simon, 2005)
- E.g., naive Bayes with $n$ binary features is a linear classifier
  - Its VC dimension is $n + 1$

# Hidden Variables

- With latent nodes, the model becomes singular and $k$ overcounts
- The effective dimension is the rank of the Jacobian of the map from the
  parameters to the distribution of the observed variables (Geiger, Heckerman,
  and Meek, 1996)
- E.g., naive Bayes with a hidden class:
  - BIC is wrong
  - Rusakov and Geiger (2005) give the corrected asymptotics
- In general, use Watanabe's RLCT $\lambda < k / 2$ in place of $k / 2$

# Computational Complexity

- **Parameter learning** with conjugate priors is counting: $O(N n)$
- **Exact inference** costs $O(n \, r^{w+1})$, where $w$ is the treewidth
  - It is NP-hard in general (Cooper, 1990)
- **Structure learning** is NP-hard (Chickering, 1996)
  - The number of possible DAGs grows super-exponentially in $n$

# References

- **Bayesian scores**:
  - Cooper and Herskovits (1992): K2 / BD score
  - Heckerman, Geiger, and Chickering (1995): BDe score and likelihood
    equivalence
  - Steck and Jaakkola (2002): effect of the equivalent sample size on sparsity
  - Silander, Kontkanen, and Myllymaki (2007): sensitivity of BDeu to $\alpha$
- **Capacity**:
  - Nakamura, Schmitt, Schmitt, and Simon (2005): inner product spaces and VC
    dimension of BN classifiers
  - Geiger, Heckerman, and Meek (1996): asymptotic model selection with hidden
    variables
  - Rusakov and Geiger (2005): asymptotic model selection for naive Bayes
  - Watanabe (2009): singular learning theory
- **Computational complexity**:
  - Cooper (1990): NP-hardness of exact inference
  - Chickering (1996): NP-hardness of structure learning
