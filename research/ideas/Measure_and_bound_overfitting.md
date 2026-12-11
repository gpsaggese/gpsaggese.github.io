- The goal is to create a theory of statistical learning and overfitting for time
  series
  - Capacity of models

- Given a stationary signal
  - Create a library to generate random signals with certain characteristics (see
    slides)
  - There are random parameters and noise

- Q: How to learn the models

- Q: Given a functional form what are the most powerful features?
  - E.g., the ones that require fewer samples?

- Overfitting is measured as percentage change of loss from training to test set

- You have N points
  - K in training set and M points for test set

- Q: Given `N = K + M` points, what is the optimal split `K / N`?
  - Fix `N` and optimize `K / N`, since more data always helps and `N` has no
    optimum
  - A larger `K` improves the fit, a larger `M` reduces the variance of the test
    loss
  - Q: What objective should the split optimize?
    - E.g., the MSE between the test loss and the true risk of the fitted model
    - E.g., the probability that the test set selects the best model
  - Sweep `N` separately to get learning curves

# Known functional form
- Assume you know the functional form
  - Learn the signal from K points
  - Measure the overfitting on M points

- Q: In a certain sense you are still trying multiple hypothesis
  - How to quantify it?
    - What is the VC dimension of a known form

- There should be no dependency from the parameters of the model
  - Loop on parameters
  - Loop on seed from noise

- Sweep `N` and `K / N`

- What is the precision on training set, test set, and overfitting

- Q: How to measure the capacity of a "model"?
  - Ability to approximate a certain process

## Add cross-validation

# Unknown functional form

- Now one needs to try multiple hypothesis that are very different

# Consider different losses

- Predict sign, quantile, continuous value

- Create a loss
  - Binary loss
  - Quantile
  - MRSE
  - MAD

# Remove Assumption of Gaussianity

# 

- Do the analysis in space of polynomials
  - The complexity of a polynomial is its degree, regardless of the basis
  - Use orthogonal polynomials for numerical stability
    - They span the same space as the monomials of equal degree, so they change
      the conditioning of the fit, not the capacity
    - Orthogonality depends on the measure of the inputs: use Hermite
      polynomials for Gaussian inputs and Legendre polynomials for uniform
      inputs on $[-1, 1]$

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

- Do the analysis on sinusoid space since the error is bound

- Assume no noise

- How many more samples do you need to 

# TODOs

- [x] Replace the Laplace transform with the Z-transform for AR / MA (L66)
  - TODO(ai_gp): Approved
  - **Problem**
    - Discrete-time AR / MA models use the Z-transform, not the Laplace one
    - Only MA is a polynomial; AR is `1/phi(z)` and ARMA is `theta(z)/phi(z)`
    - Lag-polynomial order differs from the degree in polynomial regression
  - **Solution**
    - Rewrite L66 using the Z-transform / backshift operator `B`
    - Treat ARMA as a rational transfer function with orders `(p, q)`
    - Keep lag order and regression degree as separate complexity axes
  - **Notes**:
    - Rewrote L66 as L66-72, with MA(q), AR(p), ARMA(p, q) in terms of `B`
    - Wrote the models with `B` and noted `B = z^-1`, since `B` is the usual
      time-series notation
    - Shifted the line refs of later TODOs by 6 lines (L72 -> L78, L74 -> L80,
      L69-70 -> L75-76), as approved by the user

- [ ] Fix the claim that sinusoids have bounded capacity (L99)
  - TODO(gp): Think
  - **Problem**
    - Bounded output does not imply bounded capacity
    - `sign(sin(w t))` has one parameter but infinite VC dimension
    - Bounded loss only helps concentration (e.g., Hoeffding), not capacity
  - **Solution**
    - Restrict the frequency to a finite grid or a band-limited range
    - Use a fixed Fourier basis and measure complexity by number of harmonics
    - Separate the boundedness argument from the capacity argument

- [ ] Use a capacity measure that fits regression (L37)
  - TODO(gp): Create a notebook explaining these
  - **Problem**
    - VC dimension is defined only for binary classifiers
    - The models here are real-valued (regression, quantiles)
    - VC dimension is not the number of parameters in general
  - **Solution**
    - Use pseudo-dimension or fat-shattering dimension for real-valued models
    - Estimate empirical Rademacher complexity by fitting random-sign targets
    - Keep VC dimension only for the sign-prediction task

- [ ] Treat parameter independence as a hypothesis, not a requirement (L39)
  - TODO(gp): Think
  - **Problem**
    - Holds only for correctly specified linear models (OLS, AR via Akaike FPE)
    - Fails for nonlinear models, e.g., sinusoid frequency error depends on SNR
    - Fails under misspecification, where bias depends on the true parameters
  - **Solution**
    - Report overfitting as a function of the true parameters and the SNR
    - Use the OLS closed form `sigma^2 (1 +/- p / K)` as a sanity check
    - Test independence explicitly by looping over parameters and noise seeds

- [ ] Separate capacity from approximation power (L47-48)
  - TODO(gp): Think
  - **Problem**
    - "Ability to approximate a process" is approximation power
    - Capacity is the ability to fit arbitrary labels or noise
    - Mixing them hides the approximation vs estimation trade-off
  - **Solution**
    - Define approximation error as best-in-class loss on noise-free data
    - Define estimation error as excess loss of fitted vs best-in-class model
    - Report how each error scales with `K` and with model complexity

- [ ] Reconsider the no-noise assumption (L101)
  - TODO(gp): Think
  - **Problem**
    - With no noise and a known form, train and test loss are 0 once `K >= p`
    - The percentage overfitting measure becomes 0/0
    - Without noise the problem is sampling / interpolation, not overfitting
  - **Solution**
    - Use the no-noise case only to study approximation with an unknown form
    - Add noise at a controlled SNR when studying overfitting
    - Use an absolute gap, not a ratio, in the low-noise regime

- [x] Ask for the optimal split, not the optimal `N` and `M` (L20)
  - TODO(ai_gp): Approved
  - **Problem**
    - `N = K + M`, so `N` and `M` are not independent choices
    - More data always helps, so `N` has no optimum
    - The objective to optimize is not stated
  - **Solution**
    - Fix `N` and optimize the ratio `K / N`
    - Trade off fit quality (grows with `K`) vs test variance (drops with `M`)
    - Sweep `N` separately to get learning curves
  - **Notes**:
    - Rewrote L20 as L20-28 with the fixed-`N`, optimize-`K / N` framing
    - Left the objective as an open question with two candidates (MSE of the
      risk estimate, model selection), as decided by the user
    - Changed L43 "Sweep N and K" to "Sweep `N` and `K / N`" for consistency
    - Shifted the line refs of the open TODOs after L20 by 8 lines

- [ ] Use a more robust overfitting measure (L15)
  - TODO(gp): Think
  - **Problem**
    - The percentage change blows up when the training loss goes to 0
    - It mixes the irreducible noise floor into the measure
    - It is a random variable, but no confidence interval is planned
  - **Solution**
    - Use the absolute gap `test_loss - train_loss`
    - Use the excess risk `test_loss - sigma^2` when the noise level is known
    - Average over seeds and report mean and standard error

- [ ] Make the signal models consistent with stationarity (L5, L70, L99)
  - TODO(gp): Think
  - **Problem**
    - A polynomial in time is not stationary
    - A fixed sinusoid is wide-sense stationary only with a random phase
    - "Polynomial" can mean a polynomial in `t` or in lagged values
  - **Solution**
    - State whether polynomials are in `t` or in lagged values
    - Draw sinusoid phases uniformly at random to keep stationarity
    - Move polynomial trends to a separate non-stationary section

- [ ] Adapt i.i.d. learning-theory tools to time series (L1, L50)
  - TODO(gp): Think
  - **Problem**
    - Plain k-fold cross-validation leaks information under autocorrelation
    - VC-style bounds assume i.i.d. samples; effective sample size is `< N`
    - A chronological test set means extrapolation, e.g., polynomials in `t`
  - **Solution**
    - Use blocked, purged, or walk-forward cross-validation
    - Use generalization bounds for beta-mixing processes
    - Estimate the effective sample size from the autocorrelation function

- [x] Pick one norm for the approximation error (L83-84)
  - TODO(ai_gp): Approved
  - **Problem**
    - Energy is the sum of squared coefficients (L2), not of absolute values
    - The sum of absolute values is the L1 norm, a different criterion
    - Parseval's theorem holds only for an orthonormal basis
  - **Solution**
    - Define the error as relative L2 energy in an orthonormal basis
    - Use L1 only if sparsity of the coefficients matters
    - Write the error formula explicitly in this file
  - **Notes**:
    - Rewrote L83-84 as L83-92 with the relative L2 error formula
    - Wrote the formula in LaTeX math, per `markdown.rules.md`
    - Shifted the line refs of the open TODOs after L84 by 8 lines

- [x] Clarify the role of orthogonal polynomials (L71)
  - TODO(ai_gp): Approved
  - **Problem**
    - Orthogonal polynomials span the same space as monomials of equal degree
    - They change the conditioning, not the capacity
    - Orthogonality depends on a measure that is not specified
  - **Solution**
    - State that orthogonal polynomials are used for numerical stability
    - Match the family to the input distribution (e.g., Hermite, Legendre)
    - Keep degree as the complexity measure regardless of the basis
  - **Notes**:
    - Rewrote L71-72 as L71-77, and fixed the typo "degrees" -> "degree"
    - Shifted the line refs of the open TODOs after L72 by 5 lines

- [ ] Fix the "MRSE" typo (L63)
  - TODO(ai_gp): Approved
  - **Problem**
    - "MRSE" is not a standard loss name
    - It likely means RMSE or MSE
    - RMSE and MSE have the same minimizer, so listing both is redundant
  - **Solution**
    - Replace "MRSE" with "MSE"
    - Mention RMSE only as a reporting unit
    - Add a one-line formula for each loss

- [ ] State the Gaussianity assumption before removing it (L66)
  - TODO(ai_gp): Approved
  - **Problem**
    - The file never states that the noise is Gaussian
    - "Remove Assumption of Gaussianity" has nothing to refer to
    - Results under Gaussian noise may not carry over to heavy-tailed data
  - **Solution**
    - Add "noise is i.i.d. Gaussian" to the setup section
    - Replace it later with Student-t noise to test heavy tails
    - Compare losses (MSE vs MAD) under each noise model
