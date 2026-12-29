# Mathematics of the gripper models

All lengths are in millimetres, forces in newtons, torques in N·mm internally (user-facing values are N·m and are multiplied by 1000), angles in radians, masses in kilograms. Every parameter value in this project is a **hypothetical computational assumption**, not a measurement.

## 1. Geometry and assembly branch

```
          y
          ^              P = (b + r cosθ, r sinθ)   crank pin
          |             /\
 fixed    |   object   /  \  r (crank)
 jaw  |   |  [======] /    \
 x=0  |---|----S-----/------O = (b, 0)  motor axis
          |   carriage on y = h     (rod S–P has length L)
```

* Fixed jaw face: the line x = 0.
* Motor axis: O = (b, 0). Crank pin: P = (b + r cos θ, r sin θ).
* The carriage (movable jaw) slides on the line y = h. Its pin S = (x_s, h) satisfies |P − S| = L.

Solving |P − S| = L for x_s gives two roots. The simulated **assembly branch** places the carriage on the fixed-jaw side of the crank pin (x_s < x_P), so the rod points from the carriage toward the crank:

$$G(\theta) = x_s = b + r\cos\theta - \sqrt{L^2-(h-r\sin\theta)^2}.$$

The movable jaw face coincides with x_s, so **G is the unloaded jaw separation**. The rod angle φ (from +x to S→P) satisfies

$$\sin\varphi = \frac{r\sin\theta-h}{L},\qquad \cos\varphi=\frac{\sqrt{L^2-(h-r\sin\theta)^2}}{L}>0.$$

`tests/test_kinematics.py` checks G against an independent circle–line intersection (a quadratic solved with `numpy.roots`) and checks that |P − S| = L to 10⁻⁹ mm.

## 2. Velocity ratio

$$J(\theta)=\frac{dG}{d\theta}=-r\sin\theta-\frac{r\cos\theta\,(h-r\sin\theta)}{\sqrt{L^2-(h-r\sin\theta)^2}}=-\frac{r\sin(\theta-\varphi)}{\cos\varphi}.$$

The second form follows by substituting sin φ and cos φ: −r sin θ + r cos θ tan φ = −r(sin θ cos φ − cos θ sin φ)/cos φ. It shows that J = 0 exactly when the crank is collinear with the rod (θ − φ = 0 or π), at the two **toggle (dead-centre)** angles:

* extended toggle, |OS| = L + r, gap minimal: θ_e = π − arcsin(h / (L + r));
* folded toggle, |OS| = L − r, gap maximal: θ_f = −arcsin(h / (L − r)).

The motor travel is θ ∈ [40°, 155°]. Over the whole search box (r ≤ 30, L ≥ 50, |h| ≤ 10), θ_e ≥ 171° and θ_f ≤ 30°. So **J < 0 throughout the travel**: the gripper closes monotonically and the classification "direction reversal" never occurs inside the box. It is still detected, and tested with a 200° travel. The square root is always real inside the box because |h − r sin θ| ≤ 40 < 50 ≤ L. The derivatives are checked against central differences (relative error below 10⁻⁶).

## 3. Contact angle in closed form

Contact occurs where G(θ_c) = W. Squaring b − W + r cos θ = √(L² − (h − r sin θ)²) gives a linear equation in cos θ and sin θ:

$$A\cos\theta + B\sin\theta = C,\quad A = 2rD,\; B=-2hr,\; C = L^2-D^2-r^2-h^2,\; D=b-W,$$

so θ = atan2(B, A) ± arccos(C / √(A² + B²)). The extraneous root introduced by squaring is rejected by requiring D + r cos θ ≥ 0 and θ ∈ [θ₀, θ_max]. The same formula gives the angle at which the pad force reaches the cap (target gap W − N_cap/k). It is tested against Brent's method to 10⁻⁹ rad.

## 4. Force transmission

**Frictionless (virtual work).** With grip force N on the carriage and no losses, τ dθ = N |dG|, so τ = N |J|. As an independent check, statics gives the same result. The rod is a two-force member with compression N / cos φ (carriage x-balance), and its moment about O is r·(N / cos φ)·sin(θ − φ) = N |J|. The test suite verifies this identity to 10⁻¹⁰.

**With losses (reference model C only).**

1. *Carriage guide.* The guide supports the carriage at two bearing points a distance l apart. They react the transverse rod force C_r |sin φ| and the moment N e of the pad force, applied at height e above the guide axis. The sum of the two reaction magnitudes is max(C_r |sin φ|, 2 N e / l), from |a + b| + |a − b| = 2 max(|a|, |b|). Coulomb friction μ_g opposes the closing motion:
   $$C_r\cos\varphi = N + \mu_g\max\!\left(C_r|\sin\varphi|,\ \tfrac{2Ne}{l}\right)\ \Rightarrow\ C_r=\max\!\left(\frac{N}{\cos\varphi-\mu_g|\sin\varphi|},\ \frac{N(1+2\mu_g e/l)}{\cos\varphi}\right).$$
   The second branch is the "drawer effect": a cantilevered jaw binds its own guide. If cos φ ≤ μ_g |sin φ| the carriage self-locks. That is impossible here because |φ| ≤ 53° and μ_g = 0.15, but it is detected.
2. *Pins.* Friction torque μ_p ρ C_r acts at each rod pin, multiplied by the relative rotation rate: |1 − φ′| at the crank pin and |φ′| at the carriage pin, with φ′ = dφ/dθ = r cos θ / (L cos φ).
3. *Power balance at unit crank speed* (dissipation is non-negative):
   $$\tau_{req}(\theta)=C_r\left(\cos\varphi\,|J| + \mu_p\rho\,(|1-\varphi'|+|\varphi'|)\right).$$
   The pin term uses C_r from the carriage balance, which ignores the small pin moments in that balance. This is first-order accurate in μ_p ρ / L ≈ 0.004. With μ_g = μ_p = 0 the formula reduces exactly to N |J|.

Default loss parameters (hypothetical): μ_g = 0.15, μ_p = 0.15, ρ = 1.5 mm, e = 12 mm, l = 30 mm.

## 5. Payload

Two parallel jaw faces press the object with equal normal force N (the fixed jaw reacts the movable one). Static friction μ at each face must support m(g + a) during an upward acceleration a:

$$2\mu N \ge m(g+a)\quad\Rightarrow\quad m_{max}=\frac{2\mu N}{g+a}.$$

This assumes a rigid, centred object with no tipping moment and equal friction at both faces. With g = 9.80665 m/s² and a = 3 m/s², N = 30 N and μ = 0.35 give 1.640 kg. Because μ only scales the result, every model in this project predicts N; payload is derived from it.

## 6. The models

| Model | Grip force | Ignores |
|---|---|---|
| **A** ideal | min(τ / \|J(θ_c)\|, N_cap) | that force builds only by compressing the pads, and the travel left to do so |
| **B** corrected | min(τ / \|J(θ_c)\|, k δ_avail, N_cap), with δ_avail = max(0, W − G(θ_max)) | that \|J\| changes during compression; friction |
| **B\*** frictionless closing | first event on the continuous path (below) with τ_req = N\|J\| | friction |
| **C** reference | first event with the loss model of §4 | see §8 |

**Closing simulation (B\* and C).** For θ ≥ θ_c the pads are compressed by δ(θ) = W − G(θ) and push back with N(θ) = k δ(θ). Closing stops at the *first* of:

* **torque**: τ_req(θ) = τ (the motor stalls);
* **cap**: k δ(θ) = N_cap (a force-limited controller stops), located in closed form (§3);
* **travel**: θ = θ_max.

Because τ_req(θ) = N(θ)·(lever) is a product of a rising force and a falling lever, it **need not be monotone**. The solver therefore does not search for "a root". It scans 257 grid points for the *first* sign change of τ_req − τ and refines that bracket with 60 bisection steps. A later root is unreachable, because the motor stalls at the first one. About 0.007 % of designs have a non-monotone torque requirement. Increasing the grid to 4097 points changes no force by more than 10⁻⁶ N (tested). A per-design scalar oracle (20,001-point scan plus `scipy.optimize.brentq`) reproduces both the force and the limiting condition for random designs, with and without friction.

**Why B\* can exceed B and A.** At contact δ = 0, so the force A attributes to the contact angle cannot exist there. While the pads compress, θ advances toward toggle and |J| falls. The stall force τ / |J(θ_stall)| is therefore *larger* than τ / |J(θ_c)|. Model B's torque term is consequently conservative for torque-limited designs, while its travel term removes A's large optimism.

## 7. The force ratio R

$$R = \frac{F_{travel}}{F_{motor}} = \frac{k\,\delta_{avail}\,|J(\theta_c)|}{\tau}.$$

Below the cap, N_A / N_B = 1 / R whenever R < 1, and N_A = N_B otherwise. **This is an identity of the two model definitions, not an empirical result.** The project verifies it numerically and then asks the non-trivial questions: how A's and B's errors *relative to the reference C* depend on R, whether R collapses data across stiffness and torque, and what explains the remaining error. Results are in [experimental_results.md](experimental_results.md#4-the-force-ratio-r).

## 8. What the reference model does not include

Model C is a more detailed *computation*, not physical ground truth. It assumes rigid links and frame, a linear pad law with an effective stiffness, no backlash, quasi-static motion (no inertia or impact), constant stall torque (no torque–speed curve or current limit), a rigid object that neither rotates nor slips during closing, Coulomb friction with fixed coefficients, and no wear or temperature effects.

## 9. Uncertainty model

Each perturbed quantity is drawn independently and uniformly within a symmetric band: r ± 0.15, L ± 0.20, h ± 0.20, b ± 0.25, W ± 1.0 mm; τ ± 10 %; k ± 20 %; μ uniform on [0.25, 0.45]. With no process data, the uniform distribution is the maximum-entropy choice for a quantity known only to lie in a band. Realizations that lose contact or cannot accept the object have zero payload and are kept.

The first-order (delta-method) estimate uses secant slopes across each band: σ² = Σ (∂m/∂x_i)² s_i² / 3, plus the friction term, and q05 ≈ m_nom − 1.645 σ. That costs 15 reference evaluations per design. It is exact when the response is linear. A test confirms this for friction-only uncertainty against 200,000 Monte Carlo samples. It fails near contact loss, where the response has a kink.
