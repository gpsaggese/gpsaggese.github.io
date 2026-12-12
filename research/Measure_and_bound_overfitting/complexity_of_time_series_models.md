- This note describes the complexity of AR, MA, ARMA, and ARIMA models using:
  - VC dimension and its real-valued analogs
  - Other measures from statistics, learning theory, information theory, and
    system theory
- It supports the research idea in
  `research/ideas/Measure_and_bound_overfitting.md`

# Models and Notation

- $B$ is the backshift operator: $B x_t = x_{t-1}$
- $\epsilon_t$ is white noise with variance $\sigma^2$
- Each model is used as a one-step forecaster $\hat{x}_t = f_\theta(x_{1:t-1})$

| Model                | Equation                                                         | Idea                                     |
| :------------------- | :--------------------------------------------------------------- | :--------------------------------------- |
| AR($p$)              | $x_t = c + \sum_{i=1}^p \phi_i x_{t-i} + \epsilon_t$             | Depends on past values                   |
| MA($q$)              | $x_t = \mu + \epsilon_t + \sum_{j=1}^q \theta_j \epsilon_{t-j}$ | Depends on past shocks                   |
| ARMA($p$, $q$)       | $\phi(B) x_t = \theta(B) \epsilon_t$                             | Combines AR and MA                       |
| ARIMA($p$, $d$, $q$) | $\phi(B) (1 - B)^d x_t = \theta(B) \epsilon_t$                   | ARMA on the series differenced $d$ times |

# Class vs Process Complexity

- Complexity measures come in two kinds:
  - **Class complexity**: how much a model family can fit
    - It drives overfitting
    - E.g., VC dimension, Rademacher complexity, AIC penalty
  - **Process complexity**: how rich the dynamics of a fitted model are
    - E.g., memory, state dimension, predictability

# VC Dimension

## From VC Dimension to Pseudo-Dimension

- VC dimension is defined only for binary classifiers
- For real-valued forecasts, use the **pseudo-dimension**
  - It is the VC dimension of the thresholded class
    $\{(z, r) \mapsto \mathbb{1}[f(z) > r]\}$
- Under this measure:
  - Each model is a linear predictor on past values
  - The capacity is roughly the number of free parameters, up to a log factor

| Model                | Predictor as a function of the past                              | Free parameters           | Pseudo-dimension                                  |
| :------------------- | :--------------------------------------------------------------- | :------------------------ | :------------------------------------------------ |
| AR($p$)              | Affine in the lag vector $z = (x_{t-1}, ..., x_{t-p})$           | $p + 1$                   | Exactly $p + 1$                                   |
| MA($q$)              | Linear in the whole past, with coefficients polynomial in $\theta$ | $q + 1$                 | $O((q + 1) \log T)$                               |
| ARMA($p$, $q$)       | Linear in the past, with transfer function $\theta(B) / \phi(B)$ | $p + q + 1$               | At least $p + 1$, at most $O((p + q + 1) \log T)$ |
| ARIMA($p$, $d$, $q$) | ARMA on $\nabla^d x$, plus a fixed known offset                  | $p + q + 1$ ($d$ fixed)   | Same as ARMA($p$, $q$)                            |

## AR(p)

- AR($p$) is linear regression on $p$ lagged features
- Affine functions on $\mathbb{R}^p$ form a vector space of dimension $p + 1$
  - So the pseudo-dimension is exactly $p + 1$
  - The thresholded class is the set of halfspaces in $\mathbb{R}^p$

## MA(q)

- The innovations are never observed, so they are computed recursively:
  $$
  \hat{\epsilon}_t = x_t - \hat{x}_t,
  \qquad
  \hat{x}_t = \mu + \sum_{j=1}^q \theta_j \hat{\epsilon}_{t-j}
  $$
- Unrolling the recursion (i.e., the AR($\infty$) inversion):
  - $\hat{x}_t$ is linear in $x_1, ..., x_{t-1}$
  - The coefficients are polynomials in $\theta$ of degree up to $T$
- Goldberg and Jerrum (1995) bound classes defined by polynomial sign conditions
  - The VC dimension is $O(k \log D)$ for $k$ parameters and degree $D$
  - Here this gives $O(q \log T)$
- The $\log T$ factor comes from the depth of the recursion
  - Under invertibility, the AR($\infty$) coefficients decay geometrically
  - Truncating the history at a fixed length removes the dependence on $T$

## ARMA(p, q)

- The same argument applies with $p + q + 1$ parameters
- Setting $\theta = 0$ recovers AR($p$), which gives the lower bound $p + 1$
- An ARMA model is well approximated by an AR($m$) with a modest $m$ (Anava et
  al., 2013)
  - So "ARMA is a long AR" is another way to describe its capacity

## ARIMA(p, d, q)

- With $d$ fixed, differencing is a fixed feature transform, not a learned
  parameter
- The one-step forecast is:
  $$
  \hat{x}_t = \hat{w}_t + \sum_{k=1}^d (-1)^{k+1} \binom{d}{k} x_{t-k}
  $$
  - $\hat{w}_t$ is the ARMA forecast of the differenced series $w = \nabla^d x$
- Adding the same known function $h(z)$ to every predictor leaves the
  pseudo-dimension unchanged
  - Shattering $(z_i, r_i)$ is the same as shattering $(z_i, r_i - h(z_i))$
- The one-step residuals are identical: $x_t - \hat{x}_t = w_t - \hat{w}_t$
- If $d$ is chosen from the data (e.g., by `auto_arima`), the selection costs
  about $\log(\text{number of candidate orders})$

## Caveats for Standard VC Bounds

- The data are not i.i.d., since lag vectors overlap
  - The fix is Yu's (1994) blocking argument for $\beta$-mixing processes
  - Split the $n$ points into $2\mu$ blocks of length $a$
  - The effective sample size is $\mu = n / (2a)$, not $n$
  - With probability at least $1 - \delta$:
    $$
    R(f) \le \hat{R}(f)
      + O\left(\sqrt{\frac{D \log \mu + \log(1 / \delta')}{\mu}}\right),
    \qquad
    \delta' = \delta - 2 (\mu - 1) \beta(a)
    $$
  - Stationary ARMA processes whose innovations have a density are
    geometrically $\beta$-mixing (Mokkadem, 1988)
    - So $a = O(\log n)$ and you lose only a log factor
- Unit-root series are not mixing
  - No such bound holds on the raw levels
  - So the bound for ARIMA is stated on the differenced series

## Link to AIC and BIC

- Choosing the order across the nested classes AR(1) $\subset$ AR(2) $\subset$
  ... is structural risk minimization
- The VC penalty $\sqrt{D \log \mu / \mu}$ grows with the parameter count $D$
  - AIC ($2k$) and BIC ($k \log n$) also grow with $k$
  - VC theory gives a distribution-free, finite-sample guarantee, but it is much
    looser

# Other Complexity Measures

## Parameter-Count Criteria

- These criteria penalize $k = p + q + 1$ (plus 1 if $\sigma^2$ is counted)
- They differ in how fast the penalty grows with $n$

| Criterion | Formula                                | Note                                                                     |
| :-------- | :------------------------------------- | :----------------------------------------------------------------------- |
| AIC       | $-2 \log L + 2k$                       | Targets one-step prediction error; not consistent, picks too high orders |
| AICc      | $\text{AIC} + 2k(k+1) / (n - k - 1)$   | Small-sample correction; default in R's `auto.arima`                     |
| BIC       | $-2 \log L + k \log n$                 | Approximates the marginal likelihood; selects the order consistently     |
| HQ        | $-2 \log L + 2k \log \log n$           | Slowest-growing penalty that stays consistent                            |
| FPE       | $\hat{\sigma}^2 (n + k) / (n - k)$     | Akaike (1969), designed for choosing the AR order                        |

## Effective Number of Parameters

- **Generalized degrees of freedom** (Ye, 1998), or Efron's covariance penalty:
  $$
  \text{df} = \sum_t \frac{\text{cov}(\hat{y}_t, y_t)}{\sigma^2}
  $$
  - AR($p$) fit by OLS: $\text{df} \approx p + 1$
  - Ridge or lasso AR: fewer than $p + 1$
  - Order search (e.g., `auto_arima`): more than the $k$ of the chosen model,
    since the search is part of the fit
- **TIC** replaces the $2k$ in AIC with $2 \, \text{tr}(J^{-1} K)$
  - It stays valid when the model is misspecified (e.g., heavy-tailed
    innovations)
- **Bayesian effective parameters**:
  - DIC uses $p_D$
  - WAIC uses $p_{\text{WAIC}}$
  - Leave-future-out CV (Burkner, Gabry, and Vehtari, 2020) replaces ordinary LOO
    for time series
- **Singular learning theory** (Watanabe): an over-specified ARMA is a singular
  model
  - Fitting ARMA($p+1$, $q+1$) to a true ARMA($p$, $q$):
    - A common factor $(1 - aB)$ cancels in $\phi$ and $\theta$ for every $a$
    - The parameters are not identifiable
    - The Fisher information is singular
  - The effective complexity is the RLCT $\lambda < k / 2$
    - BIC's $(k / 2) \log n$ overstates it
    - Use WBIC or WAIC instead
  - The same root cancellation makes ARMA maximum-likelihood fits numerically
    unstable

## Learning-Theory Capacity Beyond VC

- **Rademacher complexity** (norm-based)
  - For an AR with $\|\phi\|_1 \le B$ and $|x_t| \le M$:
    $$
    \mathfrak{R}_n \le B M \sqrt{\frac{2 \log(2p)}{n}}
    $$
  - It grows only logarithmically in $p$, so a high-order lasso AR is cheap in
    capacity
  - Mohri and Rostamizadeh (2009) extend it to $\beta$-mixing data
- **Covering numbers and metric entropy**:
  - $\log N(\varepsilon) \approx k \log(1 / \varepsilon)$ for a Lipschitz class
    with $k$ parameters
  - The related fat-shattering dimension at scale $\gamma$ is finite for
    invertible MA and ARMA, with no $\log T$ factor
- **PAC-Bayes**: the complexity is $\text{KL}(\text{posterior} \| \text{prior})$
  - It depends on the data
  - Alquier and Wintenberger (2012) cover weakly dependent series, including AR
- **Algorithmic stability**: a ridge-regularized AR is uniformly stable with
  constant $O(1 / (\lambda n))$
  - Mohri and Rostamizadeh (2010) give the version for mixing processes
- **Online and adversarial setting**:
  - Sequential Rademacher complexity (Rakhlin, Sridharan, and Tewari, 2015)
  - Regret against the best ARMA in hindsight (Anava et al., 2013)
  - Neither needs a mixing assumption

## Information-Theoretic Measures

- **MDL and stochastic complexity** (Rissanen): the parametric complexity is
  about:
  $$
  \frac{k}{2} \log \frac{n}{2\pi} + \log \int \sqrt{\det I(\theta)} \, d\theta
  $$
  - The second term is the Fisher-information volume of the parameter space
  - Two models with the same $k$ can differ in complexity
  - E.g., AR(1):
    - $I(\phi) = 1 / (1 - \phi^2)$
    - So the volume is $\int_{-1}^{1} d\phi / \sqrt{1 - \phi^2} = \pi$
    - The density blows up near $\pm 1$, so near-unit-root models cost more bits
- **Predictive information** (Bialek, Nemenman, and Tishby, 2001)
  - It is the mutual information between the past and the next $T$ points
  - It grows as $(k / 2) \log T$ for a family with $k$ parameters, which matches
    BIC and MDL
- **Excess entropy of a fitted Gaussian ARMA**:
  $$
  I(\text{past}; \text{future}) = -\frac{1}{2} \sum_i \log(1 - \rho_i^2)
  $$
  - $\rho_i$ are the canonical correlations between past and future (Akaike,
    1975)
  - It is finite for a stationary ARMA
  - It is infinite when there is a unit root

## System-Theoretic Measures

- These measures describe the complexity of the fitted dynamics
- **McMillan degree**: the minimal state dimension
  - It equals the rank of the Hankel matrix of the impulse response
  - It equals the number of nonzero canonical correlations between past and
    future
- **Hankel singular values** $s_1 \ge s_2 \ge ...$
  - The number of large ones is the effective order
  - Balanced truncation to order $r$ has $H_\infty$ error at most
    $2 \sum_{i > r} s_i$ (Glover, 1984)
- **Memory**, from the $\psi$-weights in $x_t = \sum_j \psi_j \epsilon_{t-j}$:
  - Spectral radius $\varrho$: the largest modulus of the inverse roots of $\phi$
  - Half-life: $\ln 0.5 / \ln \varrho$
  - Variance amplification: $\sum_j \psi_j^2 = \text{var}(x) / \sigma^2$
- **Spectral shape**: each complex pair of AR roots gives one spectral peak (a
  quasi-cycle)
  - The number of peaks is the number of oscillatory modes
- **Predictability ceiling** (Kolmogorov-Szego): the smallest possible one-step
  MSE is:
  $$
  \sigma^2_{\min}
    = \exp\left(\frac{1}{2\pi} \int_{-\pi}^{\pi} \log f(\lambda) \, d\lambda\right)
  $$
  - $f$ is the spectral density, normalized so that
    $\text{var}(x) = \frac{1}{2\pi} \int_{-\pi}^{\pi} f(\lambda) \, d\lambda$
  - So the maximum one-step $R^2$ is $1 - 1 / \sum_j \psi_j^2$

# Summary by Model

| Model                | $k$                     | State dim          | Memory                                         | Identifiability                                                     |
| :------------------- | :---------------------- | :----------------- | :--------------------------------------------- | :------------------------------------------------------------------ |
| AR($p$)              | $p + 1$                 | $p$                | Infinite, decays geometrically at rate $\varrho$ | Always identifiable                                               |
| MA($q$)              | $q + 1$                 | $q$                | Exactly $q$ lags                               | Up to $2^q$ root flips give the same autocovariance; invertibility picks one |
| ARMA($p$, $q$)       | $p + q + 1$             | $\max(p, q)$       | Infinite, decays geometrically                 | Fails when $\phi$ and $\theta$ share a factor                       |
| ARIMA($p$, $d$, $q$) | $p + q + 1$ ($d$ fixed) | $\max(p + d, q)$   | Permanent: shocks never decay                  | Same as the ARMA part, for fixed $d$                                |

# Which Measure to Use

- **To bound overfitting with a guarantee**: Rademacher complexity or PAC-Bayes,
  combined with a $\beta$-mixing argument
- **For practical order selection**: AICc or BIC, checked with rolling-origin CV
- **To describe a fitted model**: McMillan degree, Hankel singular values, and
  half-life

# References

- **VC-style bounds for time series**:
  - McDonald, Shalizi, and Schervish,
    [Generalization Error Bounds for Stationary Autoregressive Models](https://arxiv.org/abs/1103.0942):
    direct treatment of this question
  - Goldberg and Jerrum (1995): VC dimension of classes with polynomial
    parameterization
  - Yu (1994): blocking argument for $\beta$-mixing processes
  - Mokkadem (1988): mixing properties of ARMA processes
  - Kuznetsov and Mohri (2015): bounds for non-stationary time series
- **Other learning-theory measures**:
  - Mohri and Rostamizadeh (2009, 2010): Rademacher and stability bounds for
    mixing processes
  - Alquier and Wintenberger (2012): PAC-Bayes for weakly dependent time series
  - Rakhlin, Sridharan, and Tewari (2015): sequential complexities
  - Anava, Hazan, Mannor, and Shamir (COLT 2013): online learning for ARMA
- **Statistics and information theory**:
  - Akaike (1969, 1975): FPE and canonical correlations of time series
  - Ye (1998), Efron (2004): generalized degrees of freedom and covariance
    penalties
  - Burkner, Gabry, and Vehtari (2020): leave-future-out CV
  - Watanabe (2009): singular learning theory
  - Rissanen (1978, 1996): MDL and stochastic complexity
  - Bialek, Nemenman, and Tishby (2001): predictive information
- **System theory**:
  - Glover (1984): Hankel-norm approximation and balanced truncation bounds
- **Textbooks**:
  - Box and Jenkins, _Time Series Analysis: Forecasting and Control_
  - Hamilton, _Time Series Analysis_
  - Hyndman and Athanasopoulos, _Forecasting: Principles and Practice_
