# When Optimization Fails

**A computational study of how harder optimization of an imperfect model of an offset slider-crank gripper amplifies that model's error, and of whether physics-guided learning fixes it.**

![Two designs: the one model A prefers and the one the reference model prefers](artifacts/figures/two_designs.png)

> Everything here is a **simulation**. All parameter values are hypothetical computational assumptions. "Reference model" means a more detailed quasi-static simulator, not a measurement of a real gripper. None of the conclusions has been validated on hardware.

## Key findings

All numbers are means over 100 independent pools of 100,000 candidate designs, evaluated with the reference simulator. Full tables with confidence intervals and paired tests are in [docs/experimental_results.md](docs/experimental_results.md).

![Reference payload of the selected design vs search budget](artifacts/figures/budget_vs_performance.png)

| Selected by | budget 10 | budget 1,000 | budget 100,000 | its own prediction at 100,000 |
|---|---|---|---|---|
| **A** ideal model | 0.65 kg | 0.22 kg | **0.11 kg** | 1.64 kg |
| **B** corrected | 0.73 kg | 1.09 kg | 1.03 kg | 1.21 kg |
| **B\*** frictionless closing | 0.73 kg | 1.18 kg | 1.24 kg | 1.64 kg |
| Residual NN on B\* (10k training points) | 0.73 kg | 1.28 kg | 1.55 kg | 1.52 kg |
| *best design in the pool* | 0.73 kg | 1.29 kg | 1.62 kg | |
| *a random design* | 0.48 kg | 0.48 kg | 0.48 kg | |

1. **The harder you optimize the ideal model, the worse the design you get.** A's pick drops from 0.65 kg to 0.11 kg while A predicts 1.64 kg. From budget 1,000 on, A's pick is worse than a random design. All of A's picks at the largest budget are travel-limited designs, which make up only 3.8 % of the design space: the optimizer finds the rare designs where A is most wrong.
2. **Better physics helps, but each analytical model plateaus**: B at 64 % and B\* at 76 % of the best available design. B\* ignores friction, rates about 25 designs per pool at the force cap, and cannot tell them apart.
3. **The best learned surrogates recover 96–97 % of the best design with 10,000 training simulations** (raw-input NN, residual networks). The physics-feature NN and GBDT reach only 84–88 % at that size, and 96–98 % with 100,000. A GBDT on raw inputs stays far behind (49 % and 66 %). With 1,000 simulations, a plain neural network on raw inputs is exploited just like A (0.22 kg). Physics-guided models are not: a three-coefficient calibration of B\* reaches 1.54 kg and a residual network 1.43 kg.
4. **Average test accuracy does not rank models by decision quality.** At equal data, the calibrated B\* has three times the error of a physics-feature network but a third of its regret.
5. **The nominal optimum is fragile.** Under manufacturing tolerances and uncertain friction, stiffness and torque, the best nominal design has a 5th-percentile payload of 0.67 kg. Robust selection reaches 0.75 kg ([figure](artifacts/figures/robust_selection.png)).
6. **What does not work.** A lower-confidence-bound penalty rescues badly exploited models only partly (raw NN with 1,000 examples: 0.22 → 0.70 kg), does little for the others, and once made things clearly worse (raw GBDT with 100,000 examples: 1.06 → 0.94 kg). A 15-evaluation delta-method robustness estimate is accurate on average, yet selects no better than ignoring uncertainty at all. And no model, physics-guided or not, can learn friction that differs from its training data (test error ≥ 0.65 N).

![Prediction accuracy vs decision quality](artifacts/figures/accuracy_vs_decisions.png)

## Motivation

Engineers routinely pick designs by maximizing a cheap model. A model that is only slightly wrong on average can still be badly wrong at its optimum. This happens because the optimizer seeks out exactly the designs where the model's error is most favourable: the *optimizer's curse* (Smith & Winkler, 2006), also called Goodhart's law (Manheim & Garrabrant, 2018), or reward-model over-optimization in ML (Gao, Schulman & Hilton, 2023). The more designs it screens, the more extreme the error it finds. This project measures that effect on a small but complete mechanical problem, where an expensive "truth" can be computed for every candidate and nothing has to be guessed.

## The mechanism

An electric motor turns a crank of radius *r* about O = (b, 0). A rod of length *L* connects the crank pin to a carriage that slides on the line y = h. The carriage carries the movable jaw; the fixed jaw is at x = 0. The crank sweeps θ from 40° to 155°, closing the gap G(θ) on an object of width W held between compliant pads of stiffness k.

$$G(\theta)=b+r\cos\theta-\sqrt{L^2-(h-r\sin\theta)^2},\qquad J=\frac{dG}{d\theta}=-\frac{r\sin(\theta-\varphi)}{\cos\varphi}$$

The design variables are (r, L, h, b) within r ∈ [14, 30], L ∈ [50, 85], h ∈ [−10, 10], b ∈ [85, 155] mm. The payload is m = 2μN/(g + a), with μ = 0.35, a = 3 m/s². Full derivations, including statics cross-checks, the closed-form contact angle and the friction model, are in [docs/mathematics.md](docs/mathematics.md).

## The models

| Model | Grip force N | What it ignores |
|---|---|---|
| **A** ideal | min(τ/\|J(θ_c)\|, N_cap) | that force only builds by compressing the pads, and how much travel is left to do so |
| **B** corrected | min(τ/\|J(θ_c)\|, k·δ_avail, N_cap) | that \|J\| changes during compression; friction |
| **B\*** frictionless closing | first of motor stall / force cap / end of travel on the continuous closing path | friction |
| **C** reference | B\* with guide friction (including the cantilever "drawer" effect) and pin friction | everything in [docs/mathematics.md §8](docs/mathematics.md#8-what-the-reference-model-does-not-include) |

Learned surrogates of C, all trained on the same reproducible data:

* **GBDT** on raw inputs or on physics features;
* **NN (raw)**: an MLP on the 7 raw inputs (r, L, h, b, W, τ, k);
* **NN (physics features)**: an MLP on the raw inputs plus 17 closed-form features such as J at contact, δ_avail and the A and B forces;
* **NN residual on B\***: an MLP that learns C − B\* from those features plus the outputs of the B\* simulation (an ablation learns C − B instead);
* **Calibrated B\***: three least-squares coefficients;
* 3-seed **ensembles** and an ensemble **lower confidence bound** (LCB), with λ tuned on validation pools.

## Methodology in one paragraph

Datasets are i.i.d. uniform samples from the design box, keeping only geometrically admissible designs (about 47.5 % of the box). In the central experiment each method screens nested prefixes of 100 independent test pools of 100,000 designs, with budgets from 10 to 100,000. It picks the design with the highest *predicted* force and is scored by the *reference* force of that pick. Confidence intervals are bootstraps over pools, and method comparisons are paired on the same pools. Hyperparameters and the LCB λ were tuned on separate validation data and validation pools, never on test pools. Robustness is evaluated by Monte Carlo over manufacturing tolerances and uncertain friction, pad stiffness and motor torque. Details: [docs/methodology.md](docs/methodology.md).

## Install

Python 3.11 or newer (developed and tested on 3.12).

```bash
uv venv --python 3.12 && uv pip install -e ".[dev]"
```

or with plain pip:

```bash
python -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"
```

## Launch the app

```bash
streamlit run app.py
```

Pages: **Overview**, **Mechanism Explorer** (sliders, animation, the four models side by side), **Optimization Experiment** (aggregate results plus a live pool you can re-run), **Robustness Explorer** (Monte Carlo of two designs under tolerances you set), and **Research Results** (every table and figure). The aggregate views read the precomputed results in `artifacts/`. The live-pool section of the Optimization Experiment page draws a fresh pool, loads the trained network ensembles from `artifacts/models/`, and refits the fast GBDT and calibrated models on the fly. If `data/generated/` is missing, it regenerates the training data from the seed first, which takes a few seconds.

| Mechanism Explorer | Optimization Experiment | Robustness Explorer |
|---|---|---|
| ![Mechanism Explorer](docs/images/app_mechanism.jpg) | ![Optimization Experiment](docs/images/app_optimization.jpg) | ![Robustness Explorer](docs/images/app_robustness.jpg) |

## Reproduce

Quick end-to-end check, a few minutes on a laptop:

```bash
python experiments/reproduce_results.py --config configs/quick.yaml
```

The full study, the one that produced every number in this README (about 70 minutes on an 8-core Apple M3 laptop: training ≈ 10, optimization ≈ 39, robustness ≈ 19):

```bash
python experiments/reproduce_results.py --config configs/full.yaml
```

The steps are generate datasets → train models → optimization budget → robustness → diagnostics → figures → report. Resume any step with `--from <script>.py`. Every random draw derives from the config seed, so a rerun reproduces the datasets and the pools exactly. Neural-network weights may differ in the last digits across platforms or library versions.

Tests:

```bash
pytest -q
```

## Repository layout

```
src/wof/          simulator (kinematics, mechanics, analytical, reference), sampling, features,
                  surrogates, evaluation, optimization, uncertainty, plotting
experiments/      one script per experiment + reproduce_results.py + report.py
configs/          quick.yaml, full.yaml
pages/, app.py    Streamlit app
tests/            unit, oracle, property and app tests
docs/             mathematics.md, methodology.md, experimental_results.md
artifacts/        metrics (csv/json), figures, trained MLP ensembles used by the app
data/             README + a small example sample; generated data is written to data/generated/
```

## Limitations

* **No hardware.** The reference model C is a more detailed simulation (quasi-static closing with Coulomb guide and pin friction), not a measurement. Link elasticity, backlash, motor dynamics, contact geometry and control are not modelled. Real errors could be larger, different in kind, or both.
* **All parameter values are hypothetical** and chosen to be plausible for a small hobby-servo gripper. They are not taken from a product.
* **Four design variables and random-search pools.** A gradient-based or evolutionary optimizer in a larger design space would probably exploit model errors more aggressively. This study does not test that.
* **One operating point** (W = 40 mm, τ = 0.20 N·m, μ = 0.35, k = 12 N/mm) for the central experiment, plus a stiffness sweep and shifted-environment tests.
* **Speed is not the point here.** The reference costs only about 17 µs per design, so scoring a whole pool takes less time than fitting one network. Once trained, networks without B\* cost about a tenth of that, models built on B\* more than half, and GBDT ensembles more than the reference itself. The project is a controlled laboratory where the truth is cheap enough to score every pick. The training-size axis is meant for the realistic case where each reference evaluation costs minutes to days.
* Some observations are coincidences of this parameter set, such as B being nearly optimal for stiff pads, or frictionless B\* making robust picks. The results document flags them as such.

## Future work

* Replace C with a measured gripper, or at least a multibody/FE model with compliance, and repeat the central experiment.
* Use a real optimizer (CMA-ES, Bayesian optimization) instead of random pools, and add design variables.
* Active learning: spend reference evaluations where the optimizer is about to look, not uniformly.
* Learn friction from a few labelled designs in the deployment environment (the E3 failure).

## References

* J. E. Smith and R. L. Winkler, "The optimizer's curse: skepticism and postdecision surprise in decision analysis," *Management Science* 52(3), 2006.
* D. Manheim and S. Garrabrant, "Categorizing variants of Goodhart's law," arXiv:1803.04585, 2018.
* L. Gao, J. Schulman and J. Hilton, "Scaling laws for reward model overoptimization," ICML 2023.
* B. Trabucco, A. Kumar, X. Geng and S. Levine, "Conservative objective models for effective offline model-based optimization," ICML 2021; and "Design-Bench: benchmarks for data-driven offline model-based optimization," ICML 2022.
* B. Lakshminarayanan, A. Pritzel and C. Blundell, "Simple and scalable predictive uncertainty estimation using deep ensembles," NeurIPS 2017.
* G. E. Karniadakis et al., "Physics-informed machine learning," *Nature Reviews Physics* 3, 2021.
* J. Willard, X. Jia, S. Xu, M. Steinbach and V. Kumar, "Integrating scientific knowledge with machine learning for engineering and environmental systems," *ACM Computing Surveys* 55(4), 2022.
* A. Zeng et al., "TossingBot: learning to throw arbitrary objects with residual physics," *IEEE Transactions on Robotics* 36(4), 2020.
* J. Mahler et al., "Dex-Net 1.0: a cloud-based network of 3D objects for robust grasp planning using a multi-armed bandit model with correlated rewards," ICRA 2016.
* A. I. J. Forrester, A. Sóbester and A. J. Keane, *Engineering Design via Surrogate Modelling*, Wiley, 2008.
* H.-G. Beyer and B. Sendhoff, "Robust optimization – a comprehensive survey," *Computer Methods in Applied Mechanics and Engineering* 196, 2007.
* K. M. Lynch and F. C. Park, *Modern Robotics: Mechanics, Planning, and Control*, Cambridge University Press, 2017.
* R. L. Norton, *Design of Machinery*, McGraw-Hill.
* R. Nurizada and A. Purwar, "Discrete autoregressive transformer for generative mechanism synthesis," arXiv:2606.17409, 2026 (related work on learned mechanism synthesis; not used here).

## License

MIT. See [LICENSE](LICENSE).
