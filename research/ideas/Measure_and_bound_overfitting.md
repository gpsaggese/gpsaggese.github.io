# Polynomials

## Model

- Consider the space of polynomials of degree $\le d$ defined in $[0, T]$
  - The complexity of a polynomial is its degree, regardless of the basis
  - Map the domain to $[-1, 1]$ with $u = 2x / T - 1$
    - Without noise, $T$ does not change the results: only the sampling density
      matters

- The generative model is:
  $$
  y_i = \sum_{k=0}^{d} c_k L_k(u_i) + \varepsilon_i,
  \qquad \varepsilon_i \sim \mathcal{N}(0, \sigma^2) \text{ i.i.d.}
  $$
  - $L_k$: orthonormal Legendre polynomial of degree $k$ on $[-1, 1]$
  - $c_k$: random coefficients
  - $\varepsilon_i$: noise term

- Coefficients have a prior distribution $c_k \sim \mathcal{N}(0, \tau_k^2)$
  - The decay of $\tau_k$ with $k$ sets the smoothness of the polynomial
    - E.g., $\tau_k^2 = \rho^k$ with $\rho < 1$
  - Define the prior in the orthonormal basis, not in the monomial basis
    - The degree does not depend on the basis, but the prior does
    - I.i.d. coefficients on $1, u, u^2, \ldots$ give a different distribution of
      functions than i.i.d. coefficients on $L_0, L_1, L_2, \ldots$
  - With an orthonormal basis, the Parseval relative error (see
    `## From Polynomials to Time Series`) applies directly to the coefficients

- Use orthogonal polynomials for numerical stability
  - They span the same space as the monomials of equal degree, so they change
    the conditioning of the fit, not the capacity
  - Orthogonality depends on the measure of the inputs:
    - Use Legendre polynomials for uniform inputs on $[-1, 1]$
    - Use Hermite polynomials only for Gaussian inputs on $\mathbb{R}$, which do
      not fit the bounded domain $[0, T]$

- Generate a random polynomial by sampling the coefficients $c_k$ from the prior

## How Many Points Identify a Polynomial?

- Sample the polynomial without noise at random distinct points
  $u_1, \ldots, u_n$

- If the degree $d$ is known: $n = d + 1$ distinct points are enough
  - The Vandermonde matrix on distinct points is invertible
  - So the interpolant of degree $\le d$ is unique

- If the degree $d$ is unknown:
  - In the worst case, no finite $n$ is enough
    - A polynomial of higher degree can pass through any $n$ points
  - With random points from a continuous distribution, $n = d + 2$ points identify
    the polynomial with probability 1
    - The interpolant of degree $\le n - 1$ has leading coefficient equal to the
      divided difference $f[u_1, \ldots, u_n]$
    - If $d \le n - 2$, then $f[u_1, \ldots, u_n] = 0$ and the interpolant is $f$
    - If $d \ge n - 1$, then $f[u_1, \ldots, u_n] \ne 0$ almost surely
  - Stopping rule: add points until the interpolant degree is $\le n - 2$

- With noise, no number of points certifies the degree
  - Pick the degree with model selection (e.g., AIC, BIC, cross-validation)

## Overfitting as a Function of the Fitted Degree

- Fit a polynomial of degree $k$ by least squares on $n$ noisy points
  - Assume a fixed design with orthonormal columns

- If $k \ge d$ (overfit), the in-sample excess risk is:
  $$
  \frac{\sigma^2 (k + 1)}{n}
  $$
  - Each extra coefficient adds $\sigma^2 / n$ of variance

- If $k < d$ (underfit), add the bias from the coefficients left out:
  $$
  \text{bias} = \sum_{j > k} c_j^2
  $$

- These two terms measure overfitting as a function of $k$, $d$, $n$, $\sigma^2$
- The out-of-sample error peaks at $k + 1 = n$, where the fit interpolates the
  noise
  - For $k + 1 > n$, the minimum-norm solution gives double descent

## Grid vs Random Sampling

- An equispaced grid gives an unstable fit for large $d$
  - Runge phenomenon: the interpolant oscillates near the end points
  - The Lebesgue constant grows like $2^d$
  - The condition number of the Vandermonde matrix grows exponentially in $d$
- Uniform random points need $n \sim d^2 \log d$ for a stable least-squares fit
  (Cohen, Davenport, Leviatan 2013)
- Points sampled from the Chebyshev (arcsine) density $1 / (\pi \sqrt{1 - u^2})$
  need only $n \sim d \log d$

## Optimal Sampling Points

- Define "maximal information" as the largest Fisher information
  $X^\top X / \sigma^2$, where $X$ is the design matrix
- The D-optimal design maximizes $\det(X^\top X)$
  - For degree $d$ on $[-1, 1]$, it puts equal weight $1 / (d + 1)$ on $d + 1$
    points: $\pm 1$ and the roots of $P_d'$
  - These are the Gauss-Lobatto-Legendre points (Guest 1958)
- By the Kiefer-Wolfowitz theorem, the D-optimal design is also G-optimal
  - G-optimal: it minimizes the largest prediction variance on $[-1, 1]$
- With the prior on the coefficients (Bayesian design), maximize instead:
  $$
  \log \det\left(I + \sigma^{-2} \Sigma X^\top X\right),
  \qquad \Sigma = \mathrm{diag}(\tau_0^2, \ldots, \tau_d^2)
  $$
  - This is twice the mutual information between the coefficients and the
    samples

## Extensions

- **Q**: How to extend to rational forms

## From Polynomials to Time Series

- AR, MA, ARMA models become rational functions of the backshift operator `B`
  (i.e., the Z-transform with `B = z^-1`)
  - MA(q): `x_t = theta(B) eps_t`, a polynomial of order `q`
  - AR(p): `phi(B) x_t = eps_t`, a transfer function `1 / phi(B)`
  - ARMA(p, q): a transfer function `theta(B) / phi(B)`
  - The lag orders `(p, q)` are a complexity axis separate from the degree of a
    polynomial regression

- How many samples to approximate a known vs unknown form
  - Approximate means a relative L2 error (i.e., energy) below x%
  - Expand the signal in an orthonormal basis $\{e_i\}$: $f = \sum_i c_i e_i$
  - Define the relative error, which by Parseval's theorem (valid only for an
    orthonormal basis) is computed on the coefficients:
    $$
    \text{err} = \frac{\|f - \hat{f}\|_2^2}{\|f\|_2^2}
      = \frac{\sum_i (c_i - \hat{c}_i)^2}{\sum_i c_i^2}
    $$
  - Use the L1 norm $\sum_i |c_i - \hat{c}_i|$ only if the sparsity of the
    coefficients matters
  - E.g., AR(1) $x_t = \phi x_{t-1} + \varepsilon_t$ is an MA($\infty$) with
    weights $\psi_k = \phi^k$
    - Truncating after $K$ lags leaves a relative energy error $\phi^{2K}$
    - An error below $x$ needs $K = \log x / (2 \log |\phi|)$ lags
    - In general, AR(p) weights decay like $|r|^{-k}$, where $r$ is the root of
      $\phi(B)$ closest to the unit circle

- Do the analysis on sinusoid space since the error is bound

- Assume no noise

- How many more samples do you need to 

# Time Series

- The goal is to create a theory of statistical learning and overfitting for time
  series
  - What is the capacity of classical models (e.g., ARMA, ARIMA, ...)
  - What is the optimal split of training / test set?
  - What is the effect of overfitting on probability of true discovery?
  - What is the number of effective samples when a time series has structure?

- Given a stationary signal
  - Create a library to generate random signals with certain characteristics (see
    slides)
    - E.g., AR, MA, ARIMA
  - There are random parameters and noise
    - The noise is i.i.d. Gaussian $\epsilon_t \sim \mathcal{N}(0, \sigma^2)$
    - The noise energy can be known or not
  - Random parameters have a certain distribution
    - It can be known or not

- **Q**: How to learn the models?
  - Box-Jenkins

- **Q:** Given a functional form what are the most powerful features?
  - E.g., the ones that require fewer samples to learn the model?

- Overfitting is measured as percentage change of loss from training to test set

- You have N points
  - K in training set and M points for test set

- **Q:** Given `N = K + M` points, what is the optimal split `K / N`?
  - Fix `N` and optimize `K / N`, since more data always helps and `N` has no
    optimum
  - A larger `K` improves the fit, a larger `M` reduces the variance of the test
    loss
  - **Q:** What objective should the split optimize?
    - E.g., the MSE between the test loss and the true risk of the fitted model
    - E.g., the probability that the test set selects the best model
  - Sweep `N` separately to get learning curves

# Known functional form
- Assume you know the functional form
  - Learn the signal from K points
  - Measure the overfitting on M points

- **Q:** In a certain sense you are still trying multiple hypothesis
  - How to quantify it?
    - What is the VC dimension of a known form

- There should be no dependency from the parameters of the model
  - Loop on parameters
  - Loop on seed from noise

- Sweep `N` and `K / N`

- What is the precision on training set, test set, and overfitting

- **Q:** How to measure the capacity of a "model"?
  - Ability to approximate a certain process

## Add cross-validation

# Unknown functional form

- Now one needs to try multiple hypothesis that are very different

# Consider different losses

- Predict sign, quantile, continuous value

- Create a loss, averaged over the samples, with residual $u = y - \hat{y}$
  - Binary (0-1) loss: $\mathbb{1}[\text{sign}(\hat{y}) \neq \text{sign}(y)]$
  - Quantile (pinball) loss: $\rho_\tau(u) = u \, (\tau - \mathbb{1}[u < 0])$
  - MSE: $u^2$
    - Report RMSE $= \sqrt{\text{MSE}}$ only as a unit, since it has the same
      minimizer
  - MAD: $|u|$

# Remove Assumption of Gaussianity

- Replace the Gaussian noise with Student-t noise with $\nu$ degrees of
  freedom (e.g., $\nu = 3$) to test heavy tails
- Compare the losses (MSE vs MAD) under each noise model

# TODOs

- [ ] Fix the claim that sinusoids have bounded capacity (L106)
  - TODO(gp): Think
  - **Problem**
    - Bounded output does not imply bounded capacity
    - `sign(sin(w t))` has one parameter but infinite VC dimension
    - Bounded loss only helps concentration (e.g., Hoeffding), not capacity
  - **Solution**
    - Restrict the frequency to a finite grid or a band-limited range
    - Use a fixed Fourier basis and measure complexity by number of harmonics
    - Separate the boundedness argument from the capacity argument

- [ ] Use a capacity measure that fits regression (L38)
  - TODO(gp): Create a notebook explaining these
  - **Problem**
    - VC dimension is defined only for binary classifiers
    - The models here are real-valued (regression, quantiles)
    - VC dimension is not the number of parameters in general
  - **Solution**
    - Use pseudo-dimension or fat-shattering dimension for real-valued models
    - Estimate empirical Rademacher complexity by fitting random-sign targets
    - Keep VC dimension only for the sign-prediction task

- [ ] Treat parameter independence as a hypothesis, not a requirement (L40)
  - TODO(gp): Think
  - **Problem**
    - Holds only for correctly specified linear models (OLS, AR via Akaike FPE)
    - Fails for nonlinear models, e.g., sinusoid frequency error depends on SNR
    - Fails under misspecification, where bias depends on the true parameters
  - **Solution**
    - Report overfitting as a function of the true parameters and the SNR
    - Use the OLS closed form `sigma^2 (1 +/- p / K)` as a sanity check
    - Test independence explicitly by looping over parameters and noise seeds

- [ ] Separate capacity from approximation power (L48-49)
  - TODO(gp): Think
  - **Problem**
    - "Ability to approximate a process" is approximation power
    - Capacity is the ability to fit arbitrary labels or noise
    - Mixing them hides the approximation vs estimation trade-off
  - **Solution**
    - Define approximation error as best-in-class loss on noise-free data
    - Define estimation error as excess loss of fitted vs best-in-class model
    - Report how each error scales with `K` and with model complexity

- [ ] Reconsider the no-noise assumption (L108)
  - TODO(gp): Think
  - **Problem**
    - With no noise and a known form, train and test loss are 0 once `K >= p`
    - The percentage overfitting measure becomes 0/0
    - Without noise the problem is sampling / interpolation, not overfitting
  - **Solution**
    - Use the no-noise case only to study approximation with an unknown form
    - Add noise at a controlled SNR when studying overfitting
    - Use an absolute gap, not a ratio, in the low-noise regime

- [ ] Use a more robust overfitting measure (L16)
  - TODO(gp): Think
  - **Problem**
    - The percentage change blows up when the training loss goes to 0
    - It mixes the irreducible noise floor into the measure
    - It is a random variable, but no confidence interval is planned
  - **Solution**
    - Use the absolute gap `test_loss - train_loss`
    - Use the excess risk `test_loss - sigma^2` when the noise level is known
    - Average over seeds and report mean and standard error

- [ ] Make the signal models consistent with stationarity (L5, L77, L106)
  - TODO(gp): Think
  - **Problem**
    - A polynomial in time is not stationary
    - A fixed sinusoid is wide-sense stationary only with a random phase
    - "Polynomial" can mean a polynomial in `t` or in lagged values
  - **Solution**
    - State whether polynomials are in `t` or in lagged values
    - Draw sinusoid phases uniformly at random to keep stationarity
    - Move polynomial trends to a separate non-stationary section

- [ ] Adapt i.i.d. learning-theory tools to time series (L1, L51)
  - TODO(gp): Think
  - **Problem**
    - Plain k-fold cross-validation leaks information under autocorrelation
    - VC-style bounds assume i.i.d. samples; effective sample size is `< N`
    - A chronological test set means extrapolation, e.g., polynomials in `t`
  - **Solution**
    - Use blocked, purged, or walk-forward cross-validation
    - Use generalization bounds for beta-mixing processes
    - Estimate the effective sample size from the autocorrelation function

## Existing code

- [`L05_02_02_overfitting_utils.py`](/msml610/tutorials/L05_statistical_learning/L05_02_02_overfitting_utils.py):
  fits models to target functions and computes the errors
- [`L05_02_01_bias_variance_utils.py`](/msml610/tutorials/L05_statistical_learning/L05_02_01_bias_variance_utils.py):
  bias-variance simulations
- [`L05_01_03_vc_dimension_utils.py`](/msml610/tutorials/L05_statistical_learning/L05_01_03_vc_dimension_utils.py):
  VC dimension examples
