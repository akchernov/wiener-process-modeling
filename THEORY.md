# First passage of Brownian moving increments

Let $W$ be standard Brownian motion, $L>0$ a fixed window, and $b$ a finite barrier. Define

$$X(t)=W(t+L)-W(t), \qquad \tau=\inf\{t\ge 0:X(t)>b\}.$$

The endpoints denote the left edges of the windows. In particular, $X(0)=W(L)$ and $\tau$ can have an atom at 0. Continuity and the absence of an atom of $X(0)$ at $b$ give $P(\tau=0)=P(X(0)>b)=\Phi(-b/\sqrt L)$.

## Covariance, scaling, and the waiting-time tail

For $0\le s\le L$, write the two increments as $A+B$ and $B+C$, where $B$ is the increment over the overlapping interval. Independent increments give $\operatorname{Cov}(X(t),X(t+s))=\operatorname{Var}(B)=L-s$. For $s\ge L$ the windows are disjoint, giving zero covariance and independence. Symmetry gives the formula for negative lags whenever both starting times are nonnegative. Joint Gaussianity and shift-invariance of the mean and covariance establish stationarity.

$W(Lu)/\sqrt L$ is standard Brownian motion in the scaled time $u$. Thus $\tau/L$ has a law indexed by the normalized barrier $c=b/\sqrt L$. For $q=\Phi(c)$, independently checking the windows starting at $0,L,\ldots,kL$ gives

$$P(\tau>kL)\ \le\ q^{k+1}.$$

The same upper bound applies to a grid with $L/h$ integral. For finite $b$, $q<1$, so the survival tail vanishes and all positive moments of the waiting time are finite. By contrast, for the distinct hitting time $T_b^W=\inf\{t\ge0:W(t)\ge b\}$ and $b>0$, the Brownian reflection principle gives $P(T_b^W>t)=2\Phi(b/\sqrt t)-1$. Its tail decays as $t^{-1/2}$ and its expectation is infinite.

## An exact benchmark at one window

Condition on the independent values $X(0)=x$ and $X(L)=y$. On $[0,L]$ the Brownian motions on the adjacent intervals are independently conditioned bridges. Their difference has linear interpolation from $x$ to $y$ plus a centered bridge of variance rate 2. For endpoints below $b$, reflection for a Brownian bridge gives the conditional no-hit probability

$$1-\exp\left(-\frac{(b-x)(b-y)}{L}\right).$$

An endpoint above $b$ makes the no-hit probability zero. Integrating over two independent normal endpoints with variance $L$ yields, with $c=b/\sqrt L$,

$$P(\tau\le L)=1-\Phi(c)^2+\phi(c)\left(c\Phi(c)+\phi(c)\right).$$

For example, after scaling to $L=1$, the integral of $\phi(y)\exp(-(c-x)(c-y))$ over $y\le c$ equals $\exp((x^2-c^2)/2)\Phi(x)$. The remaining normal integral equals $\phi(c)\int_{-\infty}^c\Phi(x)dx=\phi(c)(c\Phi(c)+\phi(c))$. In code, $1-\Phi(c)^2$ is evaluated as $\Phi(-c)(1+\Phi(c))$ for better accuracy at high barriers. For the normalized process and related formulas, see [Shepp, *First Passage Time for a Particular Gaussian Process*, 1971](https://faculty.wharton.upenn.edu/wp-content/uploads/2012/04/First-passage-time_.pdf).

## Observation on nested grids

The simulation draws $W((j+1)h)-W(jh)\sim\mathcal N(0,h)$ independently and includes all nodes through $T+L$. Both $L/h$ and $T/h$ are integral. If a coarse grid is a subset of a fine grid, then $\tau\le\tau_h\le\tau_H$ path by path. For a sequence of grids with mesh tending to zero, any strict exceedance has an open interval of nearby exceedances by continuity. This yields convergence of the grid hitting times for paths with finite $\tau$. The finite-horizon runs treat an unobserved grid hit as right-censored and use the known value $T$ for its contribution to the restricted mean.

The empirical CDF is the fraction of all paths that have hit by the deadline. Interval estimates are pointwise across independent paths. For nested grids, the hit-probability difference at a common deadline equals the fraction of paths that hit on the finer grid alone, which admits a path-level Wilson interval. Covariance estimates use the path average of $X(0)X(s)$ because the population means are known to be zero. Restricted-mean intervals use the sample variance of $\min(\tau_h,T)$ and a large-sample normal approximation.
