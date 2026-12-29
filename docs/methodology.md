# Methodology

This document records how the experiments were designed, what was changed from the original proposal and why, and which controls guard against common failure modes. Numbers here are *design parameters*; results are in [experimental_results.md](experimental_results.md).

## 1. Changes to the original proposal

| Proposal | Change | Reason |
|---|---|---|
| Model C = linear compliance closing simulation | Kept as **B\*** (frictionless quasi-static closing). Model C adds guide friction (including the cantilevered-jaw "drawer" effect) and pin friction | Under the linear model the "detailed" simulation is a one-dimensional root find that an analyst can write down exactly. If C were B\*, nothing would be left to learn and the ML comparison would be circular. The added effects are textbook linkage losses, documented with hypothetical coefficients, and they vanish exactly when the coefficients are zero (tested). |
| Reference simulator as the expensive step | The scarce resource is the **number of reference evaluations** | C costs about 17 µs per design. Pretending otherwise would be dishonest. Reference evaluations stand in for prototypes or expensive simulations; data-efficiency curves are the relevant comparison. |
| Corrected analytical baseline B | Kept, plus **B\*** (exact frictionless closing) and **calibrated B\*** (3 least-squares coefficients) | Learning has to beat the strongest cheap baseline, not the weakest. A 3-coefficient calibration is what a practising engineer would fit to a handful of tests. |
| Models predict payload | Models predict **grip force N**; payload = 2μN/(g+a) | μ only rescales the output, so learning it adds nothing and hides the mechanics. |
| Fixed operating conditions | Training data **vary** W ∈ [36, 44] mm, τ ∈ [0.12, 0.28] N·m, k ∈ [6, 24] N/mm (log-uniform) | Otherwise Experiment E (changed conditions) would test an input the models have never seen varying. |
| Sobol / LHS sampling | **I.i.d. uniform** sampling with rejection | The central experiment studies the maximum of n i.i.d. candidates. Low-discrepancy structure is destroyed by rejection (about 52 % of the box is inadmissible) and would make nested budgets non-exchangeable. |
| Robust ML target | q05 of payload; baselines include the **delta method** and **small-sample Monte Carlo** | A surrogate is only worth its training cost if it beats cheap estimators at equal evaluation cost. |

## 2. Data

* **Admissible design**: the linkage assembles over the whole travel, closes monotonically, opens at least 2 mm wider than the object at θ₀, and touches it before θ_max. About 47.5 % of the box is admissible. Rejections are recorded by reason in `artifacts/metrics/dataset_manifest.json`.
* **Training set**: 100,000 admissible designs with mixed operating conditions (seed S+1).
* **Test sets** (20,000 each, independent seeds): i.i.d.; r > 26 mm (B); r > 24 mm and L < 60 mm (C); k ∈ [24, 48] N/mm (E1); τ ∈ [0.28, 0.36] N·m (E2); same inputs as i.i.d. but labels from a reference with μ_g = μ_p = 0.25 (E3, hidden change).
* **Column groups** (`wof.features`): RAW inputs, PHYS closed-form contact features, BSTAR frictionless-closing outputs, LABEL, DIAG. No feature function accepts the loss model, so features cannot depend on the physics that defines the labels (tested). The test also verifies that labels *do* change when friction changes.

## 3. Models

| Name | Inputs | Target |
|---|---|---|
| GBDT (raw) | 7 raw inputs | N |
| GBDT (physics) | raw + 17 physics features | N |
| NN (raw) | 7 raw inputs | N |
| NN (physics features) | raw + physics | N |
| NN residual on B\* | raw + physics + B\* outputs | N − N_B\* |
| NN residual on B (ablation) | raw + physics | N − N_B |
| Calibrated B\* | B\* outputs | N ≈ N_B\*(a + b/\|J_end\| + c\|tan φ_end\|) |

"Physics features" is **feature engineering**. None of these models is a physics-informed neural network (PINN): no loss term enforces a differential equation or conservation law.

**Training protocol.** For a training size n, n reference evaluations are available in total. 20 % of them are held out for early stopping, and the test sets are never touched. Subsets are nested within a seed (the first n of a seed-specific permutation). Preprocessing statistics are fitted on the training part only. A column that is constant in training is left unscaled; this guards against a failure found during development (see §6). All outputs, learned or analytical, are clipped to [0, N_cap].

**Hyperparameters** were chosen once, by validation MSE at n = 10,000, from 12 configurations (3 architectures × 2 activations × 2 learning rates) for the two direct NNs. The same configuration is used for every NN variant (`artifacts/metrics/hparam_sweep.csv`). The chosen network is 128-128-64-32 with SiLU activations, AdamW at learning rate 3·10⁻³, weight decay 10⁻⁴, batch 256, plateau learning-rate decay, and early stopping with patience 15 evaluations of 200 steps. GBDTs choose their number of trees on the same validation split.

## 4. Central optimization experiment

* 100 **test pools** of 100,000 admissible designs at the default operating point, with seeds disjoint from every training and validation seed. 20 further **validation pools** are used only to tune λ for ensemble lower-confidence-bound selection.
* Budgets 10, 100, 1,000, 10,000 and 100,000 are **nested prefixes** of each pool. Every method sees identical candidates (tested).
* Each method selects the argmax of its own prediction, with ties broken by pool order (random). Ties matter at large budgets, because predictions are clipped at the force cap; the results quantify this for A and B\*. The pick is scored by C. Because C is cheap, the **exact best design in every pool** is known, so regret is exact, not an estimate.
* Learned models are evaluated at n = 1,000, 10,000 and 100,000 training examples, each as 3 seeds and as their mean (ensemble). The LCB variant selects argmax(μ − λσ) over the 3 seeds.
* **Replicates are pools.** CIs are percentile bootstraps over pools. Method comparisons are paired on identical pools, with the effect size d_z = mean difference / SD of differences. Seeds of trained models are a separate source of variation, reported separately, never multiplied into the replicate count.
* A secondary sweep repeats the analytical comparison for k ∈ {6, 12, 24, 48, 120} N/mm (40 pools × 10,000).

## 5. Robustness experiment

* Monte Carlo convergence: 12 designs spanning the upper half of nominal performance, up to 16,384 realizations each, with bootstrap SE of q05 versus n.
* Training labels: 12,000 nominal designs × 256 realizations. Test labels: 3,000 designs × 2,048 realizations, which limits label noise in the evaluation. The noise of 256-sample labels is quantified by re-estimating the test designs with 256 samples.
* Robust selection: 20 pools × 2,000 candidates with budgets 20, 200 and 2,000. Every method's pick plus the top 20 by 256-sample MC are re-evaluated with 8,192 independent realizations. "Best observed" is the best of those, **not** a verified pool optimum.

## 6. Development log: failures and corrections

* **Wrong test expectations** (three, all in the first test run). A miscomputed payload constant (1.63945 instead of 1.63977 kg) and two example geometries that were not actually invalid. The code was right; the tests were corrected after recomputing by hand.
* **Near-constant feature scaling.** With 1,000 training samples, the B\* "cap-limited" indicator was always 0 (0.1 % prevalence). Its standard deviation was about 10⁻⁸, so a test design with the indicator set produced z-scores of 10⁸ and predictions of 0 N for 30 N designs. Fixed at the source (unit scale for constant columns), with a regression test.
* **Delta method at zero tolerance.** A zero-width band gave 0/0. Fixed: quantities without uncertainty contribute no variance.
* **Early stopping in GBDT at n = 1,000** picked only 31 trees. This was investigated and is genuine overfitting (validation MSE rises from 2.31 to 2.99), not a bug.
* **CPU oversubscription.** The first full optimization run used 7 worker processes, each also starting its own multi-threaded OpenMP/BLAS pool, which pushed the load average to about 58 on 8 cores. It was stopped and rerun with one thread per worker (`threadpoolctl`). The results do not depend on thread count; only the run time did.
* **Identity check reported a deviation of 391.** The diagnostic compared N_A/N_B with exp(−log_R), but the `log_R` *feature* is clipped to [−10, 10] for learning, so for tiny R it is not 1/R. The check now uses R = N_travel/N_torque directly and a relative deviation: 2.2 × 10⁻¹⁶. The models were never affected.
* **Unrepresentative robustness preset.** The app's "nominal vs robust optimum" example was first taken from pool 0. That is one of 3 of 20 pools where the 256-sample Monte Carlo pick was itself unlucky, so the "robust" design looked worse. The preset now comes from the pool whose difference is closest to the median over pools (+0.08 kg).
* **Report and figure bugs found by inspection.** A substring filter ("n=10000" also matching "n=100000") duplicated rows in the paired-comparison table. Plot legends were attached to the confidence bands instead of the lines. End labels overlapped. Literal "|" characters in headers broke Markdown tables. All are fixed. The quick configuration used to overwrite the full report; it now writes `artifacts/quick/experimental_results.md`.
* **Claims that did not survive the final check.** Every number and explanation in the prose was recomputed from the result files. The results were unaffected, but the text was wrong in several places. "A learned surrogate is not cheaper than the reference" charged every model for the B\* simulation and quoted timings from a loaded machine; costs are now measured on their own (`unit_costs.csv`). GBDT on raw inputs, by far the weakest learned model, was left out of the summary and of the LCB table. B\*'s plateau was explained without noticing the ties at the force cap (`cap_ties.csv`).

## 7. What would invalidate the conclusions

* If C's friction model were unrealistic, the *size* of the B\*–C gap would change. The A-versus-reference failure would not, because it is driven by pad compression, which no friction model removes.
* Uniform random candidate pools are a weak optimizer. Stronger optimizers (gradient-based, evolutionary) search the model's optimum more directly and would exploit model errors at least as hard.
* All conclusions about learned models assume reference labels are noise-free. Physical tests would add measurement noise, which hurts the data-hungry models most.
