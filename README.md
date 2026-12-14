# Data S1 · Time-gate selection for transient electromagnetic monitoring

**Which time gates distinguish interface motion from conductivity changes in transient electromagnetic monitoring?**  
Hanlin Wu · Jilin University · wuhl2325@mails.jlu.edu.cn

Can a change in a transient electromagnetic sounding be attributed to motion of a boundary rather than to conductivity, gain or timing? The reference experiment compares a fixed 60 m interface with a 2 m rise. The design requires at most 5% false alarms for every admissible stationary state and at least 80% power for every admissible rising state.

The experiments are synthetic. The Falster archive supplies the waveform, gate times, error scales, fitted backgrounds and a correlation proxy. The numerical columns have no verified date mapping or displacement labels here. These calculations **do not establish motion at Falster**.

## Find a result

- [Figure and table map](COLUMNS.md) · [Field-scale inputs](FIT.md) · [Quadratic probability proof](quadratic/PROOF.md) · [Gate selection](quadratic/GATES.md) · [Finite quadrature](finite/THEORY.md)
- [56 qualifying subsets](results/successful_designs.csv) out of 1,048,576 for model A under independent errors. Gate numbers are one-based. The two qualifying 15-gate designs omit 2, 3, 4, 9, 18 or 3, 4, 5, 9, 18. The former has the higher guarantee.
- [Four-model comparison](results/sweep/regimes.csv) and [noise comparison](results/sweep/noise_comparison.csv). Select `finite` rows for Table 4, not the polynomial experiment. [Figure 6](figures/fig6.pdf) illustrates the comparison.
- [File-order pairs](results/sweep/repeat_pairs.csv) · [Design correlation](results/sweep/design_correlation.csv) · [Sensitivity checks](results/sweep/correlation_sensitivity.csv). The empirical proxy uses 290 of 387 disjoint differences, with 10% shrinkage towards the identity.

| Model A: covariance at fixed marginal errors | All 20 gates: optimal power | Minimum for 80% | Omitted from best 15 |
|---|---:|---:|---|
| Independent | 80.27–80.30% | 15 | 2, 3, 4, 9, 18 |
| AR(1), lag-one correlation 0.5 | 63.94–63.99% | Not attainable | 1, 3, 4, 5, 18 |
| Falster proxy | 90.74–90.78% | 5 | 4, 6, 9, 13, 18 |

The five-gate example retains **5, 8, 11, 15 and 16**. The table compares designs optimised for each covariance, not one fixed rule transferred between noise models. Intervals are outward bounds, not confidence intervals. Models A/B/C/D use depths 60/30/90/60 m and rises 2/1/3/2 m. Removing gates 1–6 takes A and B below target but leaves C and D above it. The alternative 60 m fit in Figs 1 and 5 is **F** (legacy tag `B` or `fixed4_B` in the original fit files), not the 30 m sweep model B.

## Held-out calibration and uncertain depth · Figure 7 and Table 5

[Figure 7](figures/fig7.pdf) separates **test frequencies** in panels (a–b) from **continuous bounds** in panels (c–d). All results here concern a synthetic 2 m rise in Model A. See [COLUMNS.md](COLUMNS.md) for the row keys, units and mapping to Text S1.

### Eight prespecified states · Text S1, Section S9

[Scores and decisions](results/sweep/wave4_oos_calibrated.csv) · [States, cutoffs, counts and intervals](results/sweep/wave4_oos_summary.json) · [Benchmark code](sweep/wave4_calibrated_benchmark.py)

Each of five stationary and three rising states has 300 calibration trials and 300 independent test trials. Two gate sets and five scores share each observation pair: **24,000 calibration scores and 24,000 held-out scores**. Only stationary calibration scores set thresholds. S1 is the stationary member of the adverse full-gate pair in Table 2. The five-state cutoff is the maximum of five separately fitted 95th percentiles, not a pooled percentile.

Each entry below gives **maximum false alarms : minimum detections**, each out of 300 held-out trials per state. The two extrema are taken separately. All = gates 1–20; late = gates 7–20.

| Rule | Fixed, all | Fixed, late | S1, all | S1, late | Five, all | Five, late |
|---|---:|---:|---:|---:|---:|---:|
| Tight LCI | 297:19 | 299:3 | 207:0 | 250:0 | 11:0 | 13:0 |
| Moderate LCI | 86:279 | 92:251 | 43:243 | 59:220 | 13:165 | 11:88 |
| Independent Wald | 25:272 | 30:275 | 21:265 | 20:268 | 10:250 | 10:244 |
| Linear | 6:167 | 8:143 | 18:206 | 14:195 | 18:204 | 14:194 |
| Quadratic | 10:244 | 11:225 | 18:261 | 19:249 | 12:246 | 9:222 |

At the nominal Wald threshold, independent inversions exceeded the 5% target in the test sample. After five-state calibration their minimum detection counts slightly exceeded those of the recalibrated quadratic rule. On all gates the minima occurred at different rising states. Neither calibrated cutoff gives a continuous nuisance-box guarantee. The original, **fixed** quadratic threshold has that guarantee for the specified model.

### One rule per depth band · Text S1, Section S10

[Depth bands and frozen-rule curves](results/sweep/wave4_depth_robust.csv) · [Proof records, scores and pilot protocols](results/sweep/wave4_depth_robust_summary.json) · [Depth-design code](sweep/wave4_depth_robust_design.py)

A pooled rule fixes all coefficients and the threshold throughout 60 ± Δz₀ m. False alarms are bounded by 5% over the continuous band and nuisance box. The largest full-gate half-width compatible with 80% power lies between **0.0155276 and 0.0156038 m** under independence and **0.6361273 and 0.6362059 m** under the Falster proxy. At Δz₀ = 0.5 m the latter guarantees 82.76% power (rounded); deleting gates 1–6 costs 6.69 percentage points. At Δz₀ = 5 m neither full-gate power ceiling reaches 5.70%.

The unchanged 60 m rules are different tests. Their full-gate worst-case false alarm probabilities cross 6%, 10% and 20% at approximately 0.15, 0.58 and 1.27 m under independence and 0.14, 0.57 and 1.27 m under the proxy. Both breach 5% within 2 mm. First-epoch Fisher errors are local precision measures, not guaranteed depth bounds. Reusing that epoch to select and test a band needs the coverage and intersection safeguards in Section S10.

### Pointwise and sensitivity checks · Text S1, Section S8

- [Paired trials](results/sweep/inversion_benchmark.csv) and [summary](results/sweep/inversion_benchmark_summary.json). One PCG64 seed supplies 200 paired noise realisations reused across four states, two gate sets and three inversion methods: 4,800 converged fits of sounding pairs. For all gates / gates 7–20, false alarms at the adverse stationary state were 53.5% / 55.0% for tight time-lapse coupling and 3.5% / 4.0% for the quadratic rule. At the adverse 2 m rise the linear rule detected 70.5% / 58.5% and the quadratic rule 80.5% / 76.0%. The sampled pair does not measure worst-case power.
- [Early-noise multipliers](results/sweep/early_noise_inflation.csv), [turn-off duration and depth](results/sweep/ramp_and_z0_sensitivity.csv) and [bounds](results/sweep/early_robustness_summary.json). Under independence, a quadratic rule still guarantees 80% at a multiplier of 1.182281831234; the upper bound for any test is below 80% at 1.192863423866. With the Falster proxy, even the late gates suffice. The turn-off sweep changes the transmitter waveform at both epochs, not the subsurface transition width. Freezing the full 60 m rule violates the 5% size limit at all four other depths tested; at 55 m the lower bound on size rounds to 91.77%.
- [Undated contrasts](results/sweep/falster_diagnostic.csv) and [group summaries](results/sweep/falster_diagnostic_summary.json). The 3,361 rows represent 2,974 distinct file-order pairs of 775 columns. The 387 disjoint pairs reappear among the 774 offset-one contrasts. Do not pool the cohorts, infer elapsed time or interpret threshold counts as false alarm estimates or evidence of motion.

To validate the plotted inputs and render in memory, run `python -B sweep/plot_fig7.py --check`. To redraw the PDF from saved results alone, run `python -B sweep/plot_fig7.py`. Use `--output PATH.pdf` for a separate copy. Neither command invokes a forward solver or refits a rule.

## Verify the distribution

Extract the entire archive or use a fresh checkout. Run the commands from its root, in a new Python environment. The original calculations used 64-bit Python 3.12 on Windows; the release checks also passed on Python 3.13. The version pins in [requirements.txt](requirements.txt) cover the main workflow. [environment-windows.txt](environment-windows.txt) records the fuller environment. Calculations run offline after installation.

~~~sh
python -m pip install -r requirements.txt
python -B reproduce.py --check-only
~~~

This reads the distributed results and runs the original consistency checks and four-model sweep tests. Use the separate Figure 7 check above for the new comparison. It does not rebuild all proofs. To run the sweep checks separately:

~~~sh
python -B regime_sweep.py --check-only
python -B test_sweep.py -v
~~~

Before regenerating outputs, check the file hashes with `sha256sum -c SHA256SUMS.txt` or an equivalent utility. The manifest covers every file except itself. Byte checks require an unmodified extraction without automatic newline conversion.

## Reproduce or extend the calculations

Run these in a **working copy**. They can replace files in `results/` and `figures/`. For reproducible runs set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and NUMBA_NUM_THREADS to 1 and SOURCE_DATE_EPOCH to 0 before starting Python. Different solver or floating-point builds may change final digits or search paths.

| Command | Scope |
|---|---|
| `python -B reproduce.py --certificates` | Recheck the original stored certificates, gate subsets and finite-quadrature comparison. |
| `python -B regime_sweep.py --plot-only` | Redraw Fig. 6 from saved tables. |
| `python -B regime_sweep.py --proofs` | Recheck sweep rules using stored uniform forward bounds. |
| `python -B regime_sweep.py --full` | Rebuild the four-model sweep and replay the searches. |
| `python -B reproduce.py --full` | Original and four-model sweep workflows, including Figs 1–6. Figure 7 uses the separate commands below. This is substantially more expensive than checking the archive. |

The original forward solvers are in `code/`; `quadratic/` and `finite/` contain the reference proofs and frozen inputs. The additional calculations are in `sweep/`, with saved rule and search inputs under `sweep/inputs/`. The gate utility below is for **model A under independent errors**, not a selector for the correlated cases.

The supplementary calculations are not invoked by `reproduce.py --full`. Their outputs are already archived. **Redrawing Figure 7 needs only the two Wave 4 CSV/JSON pairs**, not the commands below. To regenerate all supplementary results from scratch, run the following expensive calculations in order in a disposable working copy. The two Wave 4 calculations use the historical inversion and sensitivity records as checks.

~~~sh
python -B sweep/inversion_compare.py --jobs 1
python -B sweep/early_robustness.py
python -B sweep/falster_diagnostic.py
python -B sweep/wave4_calibrated_benchmark.py
python -B sweep/wave4_depth_robust_design.py
python -B sweep/plot_fig7.py
~~~

The archived scripts also work from the parent project under `data_work/`. In an extracted Data S1 archive, omit that directory prefix.

### Optional higher-precision checks

The optional independent 192-bit checks use a separate dependency. Install python-flint version 0.9.0 and run the following from the archive root. Each prints JSON to standard output. Snapshots are supplied beside the scripts. These checks are separate from the main driver.

~~~sh
python -m pip install python-flint==0.9.0
python -B finite/arb_timing.py
python -B finite/arb_nodes.py
python -B finite/arb_pairs.py
python -B finite/arb_table.py
~~~

The last calculation uses the selected decimal parameters and weights in finite/table_inputs/ to check all ten primary rises, the smaller conductivity example and the gain exclusions. The archived table inputs are kept fixed during searches. See [the independent checks](finite/ARBITRARY_PRECISION.md). The 201-point Fourier sine filter from libdlf, and all data sources, are credited below.

## Trying a design

The NumPy program gates.py selects a test and reports a lower bound if the requested gate set is sufficient. Otherwise it gives a feasible counterexample and its upper bound. The first three calls use all gates, the better of the two 15-gate designs and an excluded design, respectively.

~~~sh
python -B gates.py
python -B gates.py --omit 2 3 4 9 18
python -B gates.py --omit 1 2 3 4 5 6
python -B gates.py --omit 2 3 4 9 18 --epochs results/synthetic_epochs_I.csv
python -B gates.py --model polynomial --epochs results/synthetic_epochs.csv
~~~

An optional comma-separated input has the columns gate,baseline,followup with one positive amplitude per epoch for each retained gate. The program matches rows by gate ID and forms the whitened log ratio using the stored weights. It assumes the prescribed model, independent epoch errors, unaltered per-gate variances and a fixed, preselected gate set. It does not calibrate those assumptions from the input. The two example files are noiseless synthetic responses for a 2 m rise. Their scores are about 3.85627 and 3.87000. A decision from one observation is not an estimate of the probability that an interface actually moved.

For a proper subset with additional gates the program uses the strongest of the three stored minimal rules available and ignores extra gates. It reports an optimum upper bound only when the set itself has a corresponding bound. All 20 gates use a separate rule. The default finite quadrature threshold is 1.64511362695148. The polynomial threshold is 1.64486362695148. The fixed-score stress tests in Fig. 5b use the latter. Scanning choices after seeing outcomes or reallocating acquisition time would require a new analysis.

## What is verified

1. **Polynomial model.** The exact binary64 values of C and v in quadratic/model.npz define the response before and including log gain. The first four axes index conductivity changes and the fifth timing. Gram–Schmidt in real arithmetic in row order defines projections from the binary64 seeds. For the 20-gate rule the lower power is 0.8029141477 and the upper limit for any test is 0.802919785. The linear restriction has a separate proof. [The ROC calculation](quadratic/ROC.md) and [known noise scaling](quadratic/SCALE.md) describe extensions.
2. **Finite quadrature.** The target is a specific real-arithmetic layered response with the numerical quadrature, spline and waveform constants in finite/quadrature.npz. The two maximum error bounds are below 0.00025 in the 20 whitened coordinates. [The transfer notes](finite/TRANSFER.md) give the enlarged threshold and the less restrictive two-sided intervals of Text S1, Table S4. [Direct state enclosures](finite/POINTS.md) supply tighter upper limits for Table 3. The combined all-test interval is [0.80277537, 0.80292068]. The single half-space interval is [0.51993061, 0.52013267]. The same 56 subsets succeed. The comparison presumes the arithmetic conditions stated in the numerical appendix.
3. **Other direct calculations.** The files under code/ include two numerical forward implementations, fitting, counterexamples and sensitivity experiments. The quadrature proof is not a uniform error bound relative to the limiting Maxwell integrals, a field installation or a changed background. A successful or failed pointwise test in a stress scenario does not validate the detector elsewhere.

See [OFFSET.md](OFFSET.md), [LINEAR.md](LINEAR.md), [TRANSITION.md](TRANSITION.md) and [ROBUSTNESS.md](ROBUSTNESS.md) for the direct calculations and parameter conventions. The exploratory linear threshold in results/contrasts.csv should not be used in place of the verified 2 m threshold in Text S1.

## Source credits and changes

Juan Carlos Zamora Luria and Anders Vest Christiansen (2025), [Long-term transient electromagnetic monitoring dataset, version 3](https://doi.org/10.6084/m9.figshare.30464183.v3), Figshare. [The DataCite metadata](https://api.datacite.org/dois/10.6084/m9.figshare.30464183.v3) identify [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [Scientific Data article](https://doi.org/10.1038/s41597-025-06386-7) describes the site. Four unmodified inputs are supplied in data/. The original tab-separated tables have 762 nonempty date labels and 775 positive numerical values per gate. The analysis keeps all numerical columns and does not assign dates. Derived medians, differences, models, tests and plots are new calculations. Their authorship and interpretation are separate from the original data providers.

Copyright 2012 Kerry Key, [201-point Fourier filter](https://doi.org/10.1190/geo2011-0237.1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), distributed via [libdlf 0.3.0](https://github.com/emsig/libdlf) by the emsig community. The quadrature file retains the sine coefficients and uses the filter base to form a reused frequency grid. The wire comparison uses the [401-point Hankel filter](https://doi.org/10.1190/1.3058434) supplied at runtime by libdlf. Credit for those inputs does not imply endorsement of the analysis.

## Citation, authorship and licence

Use [CITATION.cff](CITATION.cff) for the software citation. The [MIT License](LICENSE) applies to Hanlin Wu's original software and accompanying documentation. It does not relicense the third-party data, filter coefficients or dependencies credited above. Retain the original attribution and licence terms when reusing those materials.

During the preparation of this work the author used generative AI tools solely to improve the readability and language of the manuscript. After using these tools, the author reviewed and edited the content as needed and takes full responsibility for the content of the published article. The archived checks document numerical consistency; they are not evidence of field validation.
