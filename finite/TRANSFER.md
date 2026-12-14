# Transfer to the frozen finite quadrature

The proof requires the polynomial certificates and finite_check.py. To recompute the remaining probability enclosures, run the following command from the directory containing both files.

~~~text
python -B implications.py finite_check.json
~~~

A run with no file argument performs only conditional calculations. The program verifies the two input hashes recorded in the finite certificate, the two reported error radii and the Euclidean norms of the per-gate bounds. It reads the polynomial certificates in the adjacent quadratic directory. A successful run of the underlying verifiers remains necessary. All probability conversions use rational enclosures of the standard Gaussian distribution.

## Why the same gate subsets work

Let $\delta=0.00025$ in the original whitened coordinates. For each side and every permitted parameter vector the finite quadrature mean and the polynomial mean at the same parameters differ by at most $\delta$ in Euclidean norm. The gain terms are identical. Every coordinate restriction is a contraction and every convex combination of such errors has norm at most $\delta$.

A finite quadrature rejection probability at a given mean is bounded below and above by $\Phi(\Phi^{-1}(p)\pm\delta)$, where $p$ is the probability at the corresponding polynomial mean. The simple Gaussian likelihood ratio gives this bound for every fixed test, including a randomized test. With $\varepsilon=10^{-5}$, $z_{\rm hi}=1.64485362695148$ and $a=z_{\rm hi}+\delta$, use the quadratic threshold $a+\varepsilon=1.64511362695148$. The comparison script rechecks the variance-penalty derivative inequalities at the shifted threshold. At the polynomial means, the size and power bounds are then $\Phi(-a)$ and $\Phi(d_0-a-2\varepsilon)$. The finite quadrature size is at most 0.05 and power at least $\Phi(d_0-z_{\rm hi}-2\varepsilon-2\delta)$. A feasible pair separated by at most $d$ in the polynomial model gives a finite quadrature pair at distance at most $d+2\delta$ by the triangle inequality.

The three minimal designs have the same guaranteed inequalities with their respective $d_0$. Even the smallest effective separation, $2.48725-0.00002-2\delta=2.48673$, exceeds the necessary 80 per cent separation of about 2.486475. Every forbidden set of omissions retains an upper bound from a pair with $d<2.48540$, giving a finite quadrature distance below 2.48590. Hence the original classification is exact for this finite quadrature experiment. The design containing $B$ plus gates 1 and 5 still has a lower bound greater than either of the two other minimal designs' upper bounds. The claim of optimality applies to budgets of at most 15 gates.

The same two radii transfer convex-hull upper bounds for single thresholds, since a convex combination of norm-bounded errors remains norm-bounded. For the fixed unnormalised linear score with norm at most $n=1.000000000001$ and polynomial null support at most 1.15871552, the finite quadrature threshold 2.803819146955 exceeds $1.15871552+n(z_{\rm hi}+\delta)$. Its lower power follows from the polynomial alternative support bound 2.85404860 and another norm allowance $n\delta$.

## Meaning of the remaining entries in implications.json

The early-gate fraction in the finite quadrature is bounded by dividing an upper bound on the first-six nominal distance, increased by $2\delta$, by a lower bound on the full nominal distance, decreased by $2\delta$, squaring and multiplying by 100. The exact arithmetic uses a square-root enclosure of the difference of the two nominal squared distances in the stored polynomial certificate. The early-gate gain is a lower bound in probability, obtained from the full quadratic lower bound minus the upper bound when the first six gates are omitted. For fixed conductivities the four-gate sum has norm 2, so the mean error allowance on that sum is $2\delta$. Its previous threshold 5.71 remains sufficient.

These conclusions concern the frozen finite quadrature with real arithmetic. They require the same noise law, aligned parameters, independent retained coordinates with original marginal errors and fixed gate choices. They do not bound the electromagnetic continuum solution, the hardware response or an arbitrary numerical implementation.
