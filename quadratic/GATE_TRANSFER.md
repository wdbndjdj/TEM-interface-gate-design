# Conditional transfer of all gate designs

## Scope and reproduction

The question is whether a test with worst-case power at least 0.80 exists
at size at most 0.05. Consider the fixed 2 m comparison in GATES.md. A gate
subset is chosen before observing data. Measurements are retained with
unchanged variance. The same full 20-dimensional observation produces every
subset by coordinate deletion.

Run the following from the directory of model.npz.

~~~sh
python -B gate_transfer.py
python -B gate_transfer.py --archive --delta 0.00030 0.00034
~~~

The first command repeats the frozen calculations in certificate.py,
gate_subset.py and linear_bounds.py. The second reads certificate.json,
gate_subset.json and linear_bounds.json as premises and runs only the
transfer checks. Both print JSON and leave the inputs unchanged. Python and
NumPy suffice. The optional --delta flag accepts one or more per-side
radii in [0,0.006] and rounds each upwards to 14 decimals. A false
certification flag means that the stated sufficient check did not pass.
A separate proof is needed to place any particular forward model within the
requested radius. Neither command checks a physical interpolation error.

## Which direction of approximation is needed?

Use one set of whitened coordinates in both experiments. Write \(P_i\) for
the frozen polynomial means in family \(i=0,1\), and \(M_i\) for the means
of the proposed target experiment. Both use Gaussian covariance \(I_{20}\).
The following two conditions apply for each \(i\).

1. To transfer the **lower bounds**, every \(m\in M_i\) must be within
   \(\delta\) of some \(p\in P_i\) in Euclidean norm.
2. To transfer a particular **upper bound**, each polynomial mean used in
   its feasible pair or finite convex combination must be within \(\delta\)
   of an admissible target mean in the same family.

A two-sided Hausdorff bound suffices, as does a uniform pointwise error
bound on a common parameter domain. Distances defined by an infimum may
also be used by continuity. The first condition alone allows a target
family to lose the difficult pair. The second alone allows it to gain
uncontrolled states. Gate deletion and orthogonal projection cannot
increase the Euclidean norm. For any quadratic lower bound the first
condition need only hold after projecting onto the rule's four rows.

## Transport of the two bounds

Let \(z=\Phi^{-1}(0.95)\), \(q=\Phi^{-1}(0.80)\),
\(\epsilon=10^{-5}\), and \(z_+=1.64485362695148\). Each quadratic
rule has a certified distance \(L=D-2\epsilon\) from the signed loss
inequalities in PROOF.md. The right column below is an upper bound \(U\)
on the distance of a pair in the polynomial experiment.

| Rule | Gates beyond the 13 compulsory gates | \(L\) | \(U\) |
| --- | --- | ---: | ---: |
| All 20 | all seven | 2.49693 | 2.496950315 |
| I | 1, 5 | 2.48863 | 2.488650328398 |
| II | 1, 2 | 2.48723 | 2.487252753260 |
| III | 2, 3, 5 | 2.48759 | 2.487616320515 |

For a rule on the corresponding design, raise its threshold to
\(z_++\epsilon+\delta\). The polynomial size is at most
\(\Phi(-z_+-\delta)\) and power is at least
\(\Phi(L-z_+-\delta)\). The derivative signs needed in PROOF.md
hold uniformly. The relevant density arguments are positive and at most
\(z_++0.006+1.5(0.012)\) and
\(2.49693-z+0.6(0.012)\), respectively. The script checks with rational
series that the densities times the variance multipliers exceed
\(\phi(1)/2\).

For a Gaussian mean displacement of norm at most \(\delta\), applying
the simple-pair Neyman–Pearson inequality to the rejection event and its
complement bounds the change of its probit by \(\delta\).
The target size is therefore at most 0.05. The feasible upper pair
moves apart by at most \(2\delta\) by the triangle inequality.
For the optimal worst-case power on this exact design we obtain

\[
 \Phi(L-z_+-2\delta)\ \le\ {\cal P}_M\ \le\
 \Phi(U-z+2\delta).
\]

The left side also holds for any superset by ignoring the added gates.
The upper bound need not hold on larger designs. To apply a transferred
subset rule to data, use the corresponding score in gate_statistic.py
and compare it to the raised threshold. Its unmodified reject function
uses the polynomial threshold. For all 20 gates use statistic.py with
delta0 set to the target null radius.

For a single half-space on all 20 gates, the unscaled coefficient vector
in linear_inputs/contrasts.csv has norm at most \(N=1.000000000001\).
Its null support is at most 1.15871552 and its alternative support at least
2.85404860. Raise the threshold \(t=2.803569146954\) to \(t+N\delta\).
Each support changes adversely by at most \(N\delta\). The remaining
positive margin divided by \(N\) gives a lower bound. Under condition 2
each of the two weighted polynomial centroids moves by at most \(\delta\).
Thus for the best single linear threshold the power interval is

\[
 \left[\Phi\left((2.85404860-t)/N-2\delta\right),\
       \Phi\left(1.6953336165464-z+2\delta\right)\right].
\]

## Classification and ranking

For every forbidden omission in GATES.md, one of the two polynomial
pairs has distance bounded by \(U_E=2.485387054533\). Any further
deletion reduces or preserves this distance. By condition 2 the same
omissions are impossible in the target whenever \(U_E+2\delta<z+q\).
The largest power bound over these exclusions is
\(\Phi(U_E+2\delta-z)\). Conversely all three minimal rules meet the
target whenever \(\min L-2\delta\ge z_++q\) by condition 1. The
minimum among I, II and III is attained by II. In particular,

* \(\delta\le0.00037756973780\) suffices for all three minimal designs.
* \(\delta<0.00054390299569\) suffices for all 17 exclusions.

Where both hold, the original 56 feasible subsets persist. The counts
for sizes 15 through 20 are 2, 10, 19, 17, 7 and 1. No smaller subset
works. These are sufficient radii for these particular bounds. An error
larger than the sufficient radius does not prove a change of classification.

To establish the unique best 15-gate design compare the lower bound for I
to the upper bound for II. With an exact normal quantile the condition is
\(4\delta<L_{\rm I}-U_{\rm II}\). Two factors of two enter because
we compare a lower bound that moves downwards to an upper bound that
moves upwards. The resulting strict cutoff is 0.00034431168500 using
the displayed constants. Allowing for \(z_+\) and a corresponding
lower bound \(z_-=1.64485362695147\) gives the safe condition
\(\delta<0.00034431168499\). No ranking of all 16-gate designs follows.

If separate radii \(\delta_0,\delta_1\le0.006\) are known, replace
\(2\delta\) in the displayed power bounds by \(\delta_0+\delta_1\).
For the numerical power intervals the mean of the two radii can then be
passed to --delta. **Use \(\delta_0\) for the threshold increment**
(or \(N\delta_0\) for the half-space). Printed thresholds from the
equal-radius command apply directly only when its input bounds the
null radius.

## Numerical checks

These are conditional intervals rounded outwards to eight decimal places.
The last row is an upper bound valid for each of the 1,048,520 excluded
subsets. It refers to the optimum over all tests.

| Quantity | \(\delta=0.00030\) | \(\delta=0.00034\) |
| --- | --- | --- |
| All 20, unrestricted | [0.80274760, 0.80308624] | [0.80272539, 0.80310843] |
| All 20, single half-space | [0.51989077, 0.52036911] | [0.51985889, 0.52040099] |
| I | [0.80043509, 0.80077612] | [0.80041272, 0.80079847] |
| II | [0.80004343, 0.80038554] | [0.80002103, 0.80040791] |
| III | [0.80014418, 0.80048719] | [0.80012180, 0.80050955] |
| Exclusions | 0.79986341 | 0.79988582 |

The two numerical cases use respective quadratic thresholds
1.64516362695148 and 1.64520362695148. Exact statements concern
real arithmetic on the supplied constants.
