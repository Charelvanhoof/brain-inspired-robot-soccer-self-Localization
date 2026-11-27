Automated checks and their frozen reference data live in `regression_tests/`. From the project root, run `python -m unittest discover -s regression_tests -v`.

## Frozen regression baseline before the landmark refactor

Run the new numerical regression set and the existing convergence tests with:

```powershell
python -m unittest regression_tests.test_localization_regression regression_tests.test_convergence_symmetry -v
```

`regression_tests/localization_regression_baseline.json` records 16 deterministic scenarios from
`resolve-symmetry` commit `5402ded`, including the source hashes and explicit
40 Hz settings. It contains actual/belief generalized coordinates and saved
sensor observations, not just seeds. Stationary input frames use a repeat count;
moving cases store each observation frame separately. FOV is 110 degrees, with
noise, dropout, obstruction, slip and bias disabled.

Coverage includes Gated nearest and Unique ID, all seven landmark layouts and both recognition modes, landmark-only/motion-only/fused inference, stationary and
moving poses, a symmetric solution, no observations, one visible corner, and
an association rejected by the gate. Some cases deliberately do not converge
within their fixed 20/60/600-step budgets; the suite preserves these outcomes
rather than asserting that every scenario must succeed.

The tests replay saved inputs through the simulator adapter and the standalone
core (public stepping and low-level core unit tests). All cases, including perfect-recognition
Unique ID cases, also run through `step_core(request)`, checking that requests
are not mutated. Test adapters initialize core with the selected simulator profile records and
normalize historical input/output field names for comparison. The frozen measurements
and expected numeric results are not regenerated. Test-only adapters translate
old observation IDs/profile names and compare predictions only for points in
the selected profile; there is no legacy table in the application configuration.
Historical poster scenarios now select the renamed `+1 pose` profiles and
compare directly against their original frozen results, including 549-step
near-poster and 70-step far-poster convergence. All 16 scenarios retain their
original numerical reference, with prediction metadata projected onto the
selected profile's own map points. The baseline file is unchanged.
Two dedicated tests use `9 ambiguous +1 orientation far` to verify that the
orientation poster contributes neither state corrections nor free energy and
preserves the symmetric tracking solution. Pose-poster tests verify that pose
landmarks participate in tracking and displace that symmetric solution.

At steps 1, 5, 20, 100, 300 and the final step (when reached), compare generalized
coordinates, motion/landmark/total free energy, actual association decisions,
predicted observations, motion terms, and exported report rows. Numeric tolerance
is `rel_tol=1e-10`, `abs_tol=1e-9`; counts and labels must match exactly. A real
three-trial convergence report is also replayed against saved observations,
checking one correct, one symmetric and one failed case, step statistics and
failure details. This checks report data, not PDF layout or interactive rendering.
A separate perfect-recognition report checks two correct and one failed trial,
including the original 173/461-step convergence results and report statistics.

Ordinary test runs only read the baseline. To intentionally establish a new
reference after reviewing a behavior change, run:

```powershell
python -m regression_tests.test_localization_regression --capture-baseline
```

Do not regenerate it merely to make a failing regression pass. During the
planned landmark and file refactors, keep the current expected numeric results
and adapt only the input/output adapters when field names or interfaces change.
These are behavior-preservation tests, not an independent proof of the math.


## Landmark initialization boundary

Core has no built-in profiles. The simulator owns the catalog and supplies
`{"profile": "profile name", "landmarks": [...]}` to `init_landmarks`.
Interface tests check copied input data, explicit reloads, whole-map replacement,
invalid-input atomicity, standalone import, and initialization requirements.
Frozen observations, expected numerical results, and learning rates are unchanged.

Historical association labels (Unique ID, Unique direct, Gated nearest) remain
only in the frozen reference and its test adapters. Current core diagnostics use
direct or gated nearest; core has no selectable association mode. The adapters
translate diagnostic wording without changing association decisions or numbers.

## Learning-rate initialization boundary

Test adapters initialize all six rates through `init_learning_rates` using the
existing fixed regression settings. Interface tests cover copy isolation,
explicit reload, invalid-input atomicity, initialization requirements for every
inference mode, zero-rate behavior, and the correction controlled by each rate.
The simulator adapter is checked for reinitialization only when rates change.
Core has no hardcoded rate defaults or `CORE_SETTING_DEFAULTS` snapshot.
The learning-rate request also requires a string `profile` name. Tests verify
that changing this reference label changes diagnostics only, not inference.

## Distance-precision initialization boundary

Call `init_distance_precision_modifiers` with `enabled` and the four position/
angle reference-distance and minimum-factor settings before landmark or fused
inference. Tests cover copied inputs/outputs, explicit reload, invalid-input
atomicity, initialization before state mutation, independent position/bearing
weighting, and simulator initialization/reload only when settings change.
Frozen cases retain 600 cm reference distances and 0.15 minimum factors for
both components; the historical baseline file is unchanged.
