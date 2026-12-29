# Data

Nothing in `data/generated/` is committed: every table is regenerated deterministically by

```bash
python experiments/generate_datasets.py --config configs/full.yaml
```

(about 10 seconds; roughly 60 MB of Parquet). Seeds, sizes, rejection rates and timings are recorded in
`artifacts/metrics/dataset_manifest.json`.

`data/examples/designs_sample.csv` is a 1,000-row sample of the training table for quick inspection. Column groups:

| group | columns | role |
|---|---|---|
| raw inputs | `r L h b` (mm), `W` (mm), `torque_Nm`, `k` (N/mm) | design variables and observable operating conditions |
| physics features | `theta_c`, `absJ_c`, `absJ_end`, `delta_avail`, `travel_after_contact`, `N_torque`, `N_travel`, `log_R`, `phi_c`, `dphi_c`, `phi_end`, `dphi_end`, `N_A`, `N_B`, `open_margin`, `r_over_L`, `h_over_L` | closed-form contact-point quantities (Models A/B) |
| B* features | `N_Bstar`, `Bstar_theta_end`, `Bstar_absJ_end`, `Bstar_torque`, `Bstar_travel`, `Bstar_cap` | frictionless quasi-static closing |
| label | `N_ref` (N) | reference simulator (Model C) grip force; never an input |
| diagnostics | `ref_status`, `ref_theta_end`, `ref_nonmonotone` | reference limiting condition etc.; never an input |

All values are simulated with hypothetical parameters; none are measurements.
