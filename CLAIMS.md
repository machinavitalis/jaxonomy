# Claims

**Internal document — not published.** Maps every claim made in a shippable surface
(`README.md`, `docs/**`, `examples/**`, `benchmarks/**`, root-level
`*.ipynb`) to the specific evidence that substantiates it. The full
list of shippable surfaces and the discipline that governs them lives
in `AGENTS/RULES.md` — this file is the evidence ledger that rule
relies on.

## The rule

Two layers of discipline govern shippable-surface claims:

- **New or modified claims** get a row here: point it at an evidence
  file, run the evidence, confirm green. A row with no green evidence
  means the claim comes down.
- **Pre-existing claims** not yet in the table are covered by the
  [adversarial-review pass in AGENTS/RULES.md](AGENTS/RULES.md) until a
  shippable-surface edit touches them — that edit is the moment to
  register the claim with a row. Backfill is opportunistic.

The pre-publication checklist below applies to *registered* claims.

This is the discipline that separates a real engineering project from a
vibe-coded one. Readers don't have to trust us; they can check.

This file is public, alongside its inverse `KNOWN_GAPS.md`: CLAIMS records
what we've proven and the evidence behind it; KNOWN_GAPS records what we
haven't proven yet. Both ship.

---

## Format

| ID | Claim (as written) | Where it appears | Evidence file | Status |
|---|---|---|---|---|
| C-NNN | [exact wording of the claim] | [path or URL] | [path to test/benchmark/log] | green / yellow / red |

**Status meaning:**

- **green** — evidence file exists, runs in CI, passes. Claim is
  publishable.
- **yellow** — evidence file exists but isn't yet in CI, or runs
  locally but not yet committed. Acceptable for short windows only.
- **red** — no evidence yet, evidence is failing, or claim drifted
  from what evidence shows. **Claim must come down within 24 hours.**

---

## Active claims

| ID | Claim (as written) | Where it appears | Evidence file | Status |
|---|---|---|---|---|
| C-002 | DPC training reduces the two-tank tracking loss ~1570x (59.97 → 0.038) and bottom-level tracking RMS 12.8x (1.271 m → 0.099 m), trained policy settles within 24 mm of a 0.6 m setpoint. | `docs/examples/dpc_two_tank_reference_tracking.ipynb` (training + result cells) | same notebook — executed outputs (cells run live, no checkpoint) | green |
| C-003 | `jax.grad` of a terminal cost flows through `simulate_closed_loop` and matches central finite differences to relative error ~5.9e-6. | `docs/examples/dpc_two_tank_reference_tracking.ipynb` (AD-vs-FD cell) | same notebook cell + `test/control/test_t_040_diagram.py::test_gradient_through_simulate_matches_fd` | green |
| C-004 | The trained DPC policy recovers the analytic steady-state command u* = (c2/kp)√r (0.461 vs 0.452 at r=0.6; 0.407 vs 0.369 at r=0.4). | `docs/examples/dpc_two_tank_reference_tracking.ipynb` (steady-state validation cell) | same notebook — executed outputs | green |
| C-005 | Exported FMUs pass the official `fmpy.validate_fmu` checker with zero findings; CI additionally runs INTO-CPS VDMCheck2 on every generated FMU. | `KNOWN_GAPS.md` (FMU support) | `test/library/test_t_026c_fmu_official_validation.py` (fmpy gate runs everywhere; VDMCheck2 via the `fmu-validators` CI job) | green |
| C-006 | Balanced truncation (`balred`) and minimal realization (`minreal`) match `python-control`'s implementations, and the reduced model respects the a priori H∞ error bound ‖G−Gᵣ‖∞ ≤ 2·Σ(truncated Hankel singular values). | `README.md` (Reduced-order modeling), `docs/scope/rom.md` | `test/library/test_rom_linear_mor.py` (control cross-validation + error-bound tests) | green |
| C-007 | POD–Galerkin reduces a linear method-of-lines heat equation and DEIM hyper-reduces a nonlinear (Fisher–KPP) model, with reduced-vs-full trajectory relative L2 error < 1e-2 (heat, r=5) and < 5e-2 (DEIM, r=m=8, n=60), evaluating the nonlinearity at only m points. | `README.md` (Reduced-order modeling), `docs/scope/rom.md` | `test/library/test_rom_pod.py` | green |
| C-008 | DMD, DMDc, and ERA recover the eigenvalues / (A,B) / impulse response of known linear systems from snapshots, and the DMD/Koopman predictor blocks simulate in `jaxonomy.simulate`; eDMD with a polynomial dictionary beats plain DMD on a nonlinear map. | `README.md` (Reduced-order modeling), `docs/scope/rom.md` | `test/library/test_rom_dmd.py`, `test/library/test_rom_koopman.py` | green |
| C-009 | Gaussian-process, polynomial-chaos, and RBF surrogate blocks fit and evaluate as differentiable Jaxonomy blocks: GP means match `scikit-learn`, PCE analytic mean/variance and Sobol indices match Monte-Carlo, and RBF interpolates its training data exactly. | `README.md` (Data-driven modeling) | `test/library/test_rom_surrogates.py` | green |
| C-010 | `multi_event_time_gradient` computes the saltation gradient dt_e/dp for every firing along a hybrid trajectory by propagating forward sensitivities through reset maps; per-firing values match central finite differences within 5% on a multi-bounce restitution problem (the correctly-zero first-bounce sensitivity is recovered exactly), with PyTree parameters and `jax.grad` composability. | `CHANGELOG.md` ([3.0.0] Added, `multi_event_time_gradient`) | `test/autodiff/test_t_125_followup_multi_event_saltation_bug.py` (plus `test_t_125_followup_multi_event.py`, `test_t_125_followup_multi_events_batched.py`) | green |
| C-011 | Reverse-mode BDF-DAE adjoint gradients w.r.t. acausal parameters that enter through an algebraic constraint (e.g. `Insulator.R`) match central finite differences within 5% on single-cell and two-cell thermal networks. | `CHANGELOG.md` ([3.0.0] Fixed, T-113-followup-dae-adjoint-sign-bug) | `test/acausal/test_t_113_followup_dae_adjoint_sign_bug.py` | green |
| C-012 | `implicit_solver(solver, residual)` makes a `lax.while_loop`-based iterative solve reverse-mode differentiable via the implicit function theorem: the wrapped scalar/vector/PyTree solvers match analytic gradients, jit and vmap, and `jax.grad` through `simulate` with a wrapped solver matches finite differences (the unwrapped solver demonstrably fails to reverse-differentiate). | `CHANGELOG.md` ([3.1.0] Added, T-131) | `test/optimization/test_t_131_implicit_solver.py` | green |
| C-013 | `declare_continuous_state(project=fn)` keeps a quaternion on the unit sphere where the unprojected state drifts, applies after every step under fixed-step `rk4` and at major-step boundaries under adaptive solvers, is differentiable, and composes with `substeps=`. | `CHANGELOG.md` ([3.1.0] Added, T-132) | `test/simulation/test_t_132_state_projection.py` | green |
| C-014 | `declare_continuous_state(substeps=N)` stabilizes a stiff block that blows up single-rate under fixed-step `rk4`, supports multiple fast groups, and is jit-, vmap-, and reverse-AD-compatible with gradients matching finite differences. | `CHANGELOG.md` ([3.1.0] Added, T-133) | `test/simulation/test_t_133_multirate_substepping.py` | green |
| C-015 | `SimulatorOptions(dae_initial_projection=True)` recovers state resets on compiled acausal DAEs that otherwise NaN on the first implicit step; `AcausalSystem.continuous_state_layout()` names each state row (differential vs algebraic); `project_constraints` gradients are FD-verified in both the default value-only and the implicit (IFT, `lax.custom_root`) modes and warn on non-convergence; the BDF-DAE backward sweep zeroes the algebraic rows of the initial-state cotangent so reset-then-integrate gradients match finite differences on the differential rows. | `CHANGELOG.md` ([3.1.0] Added + Fixed, DAE projection / algebraic initial states) | `test/simulation/test_dae_initial_projection.py`, `test/simulation/test_dae_projection_gradients.py` | green |
| C-016 | `JaxonomyDiagramSlave` FMU export honors exported diagram input ports as real FMI inputs, primes outputs during `exitInitializationMode` (no 0.0 placeholders before the first `doStep`), applies `EXPOSE_INITIAL_STATES` FMI parameters at initialization, registers each variable under the FMI type its signal dtype implies (`Boolean` / `Integer` / `Real`, non-Real pinned to `discrete` variability per FMI 2.0 §2.2.7), and the default-on cached-kernel `REUSE_SIMULATOR` path matches a fresh `simulate` bit-identically. | `CHANGELOG.md` ([3.1.0] Added, FMU export; [3.4.0] Fixed, FMI variable types) | `test/library/test_fmu_slave.py`, `test/library/test_fmu_export_binary.py` | green |
| C-017 | When the BDF corrector/step loop goes non-finite, the solver emits a `UserWarning` with the failure time, collapsed step size, and offending state rows (negative time = reverse-time adjoint solve); healthy runs stay silent, and forward results are bit-identical with and without the autodiff path. | `CHANGELOG.md` ([3.1.0] Added, BDF non-finite abort diagnostic) | `test/simulation/test_bdf_nonfinite_diagnostics.py` | green |
| C-018 | A declared weak (non-fixed) acausal state IC that the consistent-initialization solve overrides by a materially different value emits a `UserWarning` naming the symbol, the declared value, the value actually used, and the `ic_fixed=True` remedy. | `CHANGELOG.md` ([3.1.0] Fixed, acausal IC warnings) | `test/acausal/test_acausal_ic_warnings_and_opentank.py` | green |
| C-019 | Recording-buffer overflow degrades to uniform decimation — `results.time` starts at t0 and spans the whole trajectory at reduced resolution with memory bounded by `buffer_length` — and warns once ("recorded at reduced resolution"), including on the `simulate_batch` kernel/vmap paths. | `CHANGELOG.md` ([3.1.0] Changed, T-138) | `test/simulation/test_t_138_overflow_decimation.py`, `test/simulation/test_buffer_overflow_warning.py` | green |
| C-020 | A NEUROMANCER-trained DPC policy exported through ONNX (`ONNXJax` + `ZeroOrderHold`) runs in a Jaxonomy closed loop with max state deviation 3.84e-08 vs the reference over 400 closed-loop steps, and a jit+vmap 512-sample parameter-robustness sweep evaluates in ~7 ms steady-state. | `docs/examples/pinn_across_stacks_part_1_policy_export.ipynb` | same notebook — executed outputs | green |
| C-021 | A physics-structured neural flow correction inside a compiled acausal DAE (2 differential + 18 algebraic states) trains end-to-end through the implicit BDF solve, recovering the injected fault with 1.43% mean relative error and 0.996 correlation; AD matches central finite differences to ~5e-5 relative. | `docs/examples/pinn_across_stacks_part_2_neural_dae.ipynb` | same notebook — executed outputs (offline cross-check: `docs/examples/media/pinn_across_stacks_part_2_publication_offline.py`) | green |
| C-022 | The same plant exported as an FMI 2.0 co-simulation FMU (`fmpy.validate_fmu`: zero findings) and driven in lockstep by the PyTorch policy matches the in-process simulation to max deviation 1.783e-08 m over the horizon. | `docs/examples/pinn_across_stacks_part_3_fmi_cosim.ipynb` | same notebook — executed outputs | green |
| C-023 | Influence-graph path attribution reproduces the end-to-end sensitivity of the assembled model: on the DC-motor loop, `attribute("speed:xc", "load_torque:out:out_0")` returns -1/J and agrees with central differences taken through the whole diagram to ~9e-12 relative. | `docs/examples/influence_graph_model_slicing.py` (section 2), `CHANGELOG.md` ([3.2.0] Added, influence graph) | `test/analysis/test_influence_example.py::test_attribution_matches_finite_differences`, `test/analysis/test_influence.py::TestPathAttribution` | green |
| C-024 | A `tau`-scaled path product equals that path's transfer magnitude at ω = 1/`tau`: for a chain of algebraic gains and *k* integrators it matches `(∏ gains)/ω**k` exactly across four decades of `tau`. | `jaxonomy/analysis/influence.py` module docstring, `docs/examples/influence_graph_model_slicing.py` (section 3) | `test/analysis/test_influence.py::TestPathAttribution::test_path_product_is_the_gain_at_one_over_tau` | green |
| C-025 | A quantitative influence slice is strictly smaller than the boolean one: on the 19-block DC-motor loop the boolean slice returns all 19 blocks and the 1% slice returns 18, dropping exactly the negligible stiction term; with the driver saturated the 1% slice returns 13 of 19, and `probe=0.9` recovers the six upstream control blocks whose local derivative is zero. | `docs/examples/influence_graph_model_slicing.py` (sections 3, 5), `CHANGELOG.md` ([3.2.0] Added, influence graph) | `test/analysis/test_influence_example.py::test_quantitative_slice_drops_exactly_the_stiction_term`, `::test_probe_recovers_the_blocks_a_saturated_derivative_writes_off` | green |
| C-026 | Trajectory-resolved weights capture an edge that only conducts during part of a run: the saturated driver's edge profile is 0 at the first snapshots and non-zero once the loop leaves the rail, and `reduce="max"` keeps the whole control path in the 1% slice. | `docs/examples/influence_graph_model_slicing.py` (section 6), `CHANGELOG.md` ([3.2.0] Added, influence graph) | `test/analysis/test_influence_example.py::test_trajectory_profile_shows_the_driver_leaving_the_rail`, `test/analysis/test_influence.py::TestTrajectoryMode` | green |
| C-027 | Influence-graph traversal is sound where a running-product cutoff is not: on a chain whose partial product dips to ~1e-4 at a cancelling junction before being amplified back, the contributor carrying 100% of the end-to-end influence is retained by a 1% slice, and a node in a feedback loop scores 1.0 against itself rather than the loop gain to the depth bound. | `jaxonomy/analysis/influence.py` (`_reach` docstring) | `test/analysis/test_influence.py::TestTraversalSoundness` | green |
| C-028 | Model-exchange FMU import (`ModelicaFMUME`) integrates an FMI 2.0 / 3.0 ME FMU with jaxonomy's own solver: Dahlquist matches the analytic `exp(-t)` to 1.5e-7, VanDerPol holds its limit cycle, and BouncingBall's event indicator drives zero-crossing localization plus the FMU's event iteration so the ball never falls through the floor. Against OpenModelica 1.27.0's own solution for one plant on its output grid, model exchange reaches 5.4e-8 m where co-simulation at `dt=0.01` reaches 4.0e-2 m. | `CHANGELOG.md` ([3.3.0] Added, model-exchange import), `README.md` | `test/library/test_fmu_me_import.py` (CI job `fmu-interop`, both FMI versions) | green |
| C-029 | An exported FMU runs under a master with no Python interpreter of its own: `fmusim` (Modelica Association reference simulator) validates it, instantiates it, and steps it, once the wrapper is built by `scripts/build_pythonfmu_wrapper.sh`. With the wrapper pythonfmu ships, the same FMU fails at `dlopen` with `undefined symbol: _Py_NoneStruct` while every static validator still reports it clean. | `CHANGELOG.md` ([3.3.0] Added, wrapper diagnostics), `KNOWN_GAPS.md` (FMU support) | `test/library/test_fmu_fmusim_master.py` (CI job `fmu-interop`) | green |
| C-030 | With `enable_persistent_jit_cache()` every compiled program is stored, small models included, and a later process that builds the same model with other parameter and initial values adds no entries. Within one process `simulate` reuses the compiled kernel for the same system object, also after a parameter change through the context, and runs a `Diagram.with_parameters` copy on the kernel of its original without compiling or adding a cache entry. `jax.grad` through `simulate` compiles on the first call only, bare or wrapped in `jax.jit`. | `docs/jit_cache.md`, `KNOWN_GAPS.md` (a diagram copy per sweep value costs a copy and a context), `docs/agents.md` (usage tips), `benchmarks/README.md` | `test/simulation/test_persistent_jit_cache.py`; timings from `benchmarks/jit_cache.py` (measured 2026-10, JAX 0.9.2, arm64 CPU) | green |
| C-031 | The optimized simulation core is &#215;2.88 faster than release 3.4.1 on the geometric mean over 180 (scenario, workload) pairs (Apple M4 Pro, CPU, JAX 0.9.2): &#215;1.31 for one run, &#215;1.6 to &#215;1.7 for repeated runs, &#215;7.4 and &#215;37 for parameter sweeps through the context and through diagram copies, &#215;2.3 for the first result in a second process with the opt-in disk cache. The 27 changes the optimization loop kept compound to &#215;2.88 as measured step by step; 25 of them replicated above the acceptance bar. | `docs/perf_loop.md`, `CHANGELOG.md` ([3.5.0] Changed), `benchmarks/README.md` | `benchmarks/perf_loop/end_to_end.json` and `accepted_changes.json` (recorded measured runs, 2026-10); `test/docs/test_perf_loop_data.py` checks that the quoted numbers and figures follow from them; the loop and its scenario grid are not in the repository, `benchmarks/jit_cache.py` reproduces the follow-up-run effects | green |
| C-032 | The provenance system fingerprint is a `blake2b-256:<hex>` handle over the canonical bytes of a JSON document of block types and parameter values (dtype, shape, values or a digest for large arrays), with no `repr()` in the hashed bytes; a parameter value change moves it; manifests written before it load as `fingerprint_algorithm="sha256-repr"` and that form is recomputable; the byte form passes the 48 shared canonical-bytes vectors. | `CHANGELOG.md` (Unreleased), `KNOWN_GAPS.md` (Provenance fingerprint) | `test/simulation/test_provenance_canonical_fingerprint.py`, `test/simulation/test_canonical_hash_vectors.py` | green |
| C-033 | `load_model_strict` loads a model document without running anything from it: parameter values are literals only, an init script, a code-carrying kind (`core.CustomLeafSystem`, `core.PythonScript`), a file-backed kind or a `file_path` / `class_name` / inline-source field is refused with an error naming the node, and `eval` / `exec` are never called. Every example document under `test/app` that uses literal parameters loads with the same block parameters as `load_model`. | `CHANGELOG.md` (Unreleased, Added), `KNOWN_GAPS.md` (JSON model documents) | `test/serialization/test_strict_loader.py` (refusals, corpus and exporter-output loads, static scan for `eval(`/`exec(`, builtins guard) | green |
| C-034 | Exporting a diagram is deterministic: two exports of one diagram and of two builds of the same diagram are byte-identical, `load -> save -> load` is stable, existing `ui_id`s are kept, and 137 of the 145 registered block kinds round-trip through export and load with their class and parameter values (where the optional packages the file-backed kinds need are installed; the share the test prints counts a kind whose package is missing as unverified), the rest being listed with a reason each. | `CHANGELOG.md` (Unreleased, Changed), `KNOWN_GAPS.md` (JSON model documents) | `test/serialization/test_deterministic_export.py`, `test/serialization/test_registry_conformance.py` (prints the round-trip share) | green |
| C-035 | A `StateMachine` block exports as a `core.StateMachine` node plus its states, transitions, guards and actions under `state_machines`: a builder-made machine (agnostic and discrete time modes) and one loaded from a document export the same bytes through `load -> save -> load`, two builds export the same bytes, the reloaded machine simulates the same trajectory, and the strict loader loads the document (C-039). | `CHANGELOG.md` (Unreleased, Added), `KNOWN_GAPS.md` (JSON model documents) | `test/serialization/test_v010_round_trip.py` (`test_round_trip_state_machine*`, `test_state_machine_without_a_definition_cannot_be_exported`), `test/serialization/test_registry_conformance.py` (`core.StateMachine`), `test/serialization/test_strict_state_machine.py::test_the_exported_document_survives_a_strict_load_byte_for_byte` | green |
| C-036 | A compiled acausal network exports as the `acausal.*` component nodes and links it was built from, with each component's constructor arguments as parameters: the document reaches a byte-identical fixed point in one `load -> save -> load`, the network the permissive and the strict loader compile from it simulates the RC circuit and the mass-spring-damper to the same trajectory, a value replaced with `with_parameters` after compilation is exported, and 49 acausal kinds round-trip through nine documents under `test/app/Acausal` and twelve networks built in the test. | `CHANGELOG.md` (Unreleased, Added), `KNOWN_GAPS.md` (JSON model documents) | `test/serialization/test_v010_round_trip.py` (`test_round_trip_acausal_*`, `test_acausal_parameter_replaced_after_compilation_is_exported`, `test_acausal_component_without_a_kind_cannot_be_exported`), `test/serialization/test_registry_conformance.py` (`acausal.*`), `test/serialization/test_strict_loader.py::test_exported_document_loads_strictly` | green |
| C-037 | `simulate(..., seed=N)` makes the run a function of the model and `N`: a random block built without a seed starts from a seed derived from `N` and the block's id (the first eight bytes of the BLAKE3 digest of their canonical JSON, masked to 63 bits, pinned by five literal vectors), so the same `N` gives bit-identical outputs and another `N` different noise, for `RandomNumber`, `WhiteNoise`, `UniformRandomNumber`, `PRBS`, `BandLimitedNoise` and `RandomSource`, flattened or nested, and in a diagram exported and strictly loaded back. A block seeded by its author keeps its seed. `require_seed=True` raises `UnseededRandomBlockError` naming the blocks when no seed is given and one would draw from `numpy.random`. | `CHANGELOG.md` (Unreleased, Added), `KNOWN_GAPS.md` (Job-level seeding), `test/determinism/POLICY.md` | `test/simulation/test_job_seed.py`, `test/determinism/test_determinism_coverage.py::test_job_seed_reaches_unseeded_blocks_bit_exact`, `test/determinism/test_negative_controls.py::test_negative_job_seed_changes_output` | green |
| C-038 | The MCP `list_blocks` tool returns the block kinds a model document's `type` takes (`core.Gain`, `acausal.electrical.Resistor`, ...), exactly the kinds `load_model_strict` accepts and acausal blocks included, and names only tools that exist. `Ros2Publisher` and `Ros2Subscriber` export their message type as `package/msg/Type`, their fields on the ports and their period as `dt`, and `core.StackMux` / `core.StackDemux` round-trip. | `CHANGELOG.md` (Unreleased), `docs/mcp.md` | `test/mcp/test_mcp_tools.py`, `test/serialization/test_ros2_export.py`, `test/serialization/test_registry_conformance.py` | green |
| C-039 | `load_model_strict` loads a `core.StateMachine` whose guards and actions fit a literal-only grammar (comparisons of the machine's input and output names with numbers, `+ - * /`, `and` / `or` / `not`, `output = expression` actions and entry actions), compiled from a checked `ast` tree without `eval` or `exec`: a thermostat machine simulates the same trajectory, bit for bit, as the permissive load in agnostic time, in discrete time and with `accelerate_with_jax`, and switches at its closed-form times; each accepted form evaluates as Python does; a call, an attribute, a name the machine does not declare, assignment to an input or a local, augmented assignment, `**`, a comparison chain or an oversized source raises `StrictLoadError` naming the block, state, transition and text, and runs nothing; the exported document survives a strict load byte for byte. | `CHANGELOG.md` (Unreleased, Added), `KNOWN_GAPS.md` (JSON model documents), `AGENTS/DECISIONS.md` (DEC-035) | `test/serialization/test_strict_state_machine.py`, `test/serialization/test_strict_loader.py` (static scan for `eval(`/`exec(`, builtins guard) | green |
| C-040 | `ResultsMode.fixed_interval` records at `t0 + k * dt`, exact on integer nanoseconds and identical across solver tolerances, from the solver's continuous extension without capping its steps: on a mass-spring-damper at `rtol=1e-10` every row is within 1e-8 m and 1e-8 m/s of the closed form (Dopri5 on the causal diagram, BDF on the acausal one with a mass matrix); a bouncing ball (Dopri5, BDF) matches its piecewise closed form to 1e-8 with no row interpolated across an impact; and the solver takes the same number of steps, to the same final state bit for bit, as in auto mode. | `CHANGELOG.md` ([Unreleased] Added), `SKILL.md` (Results options) | `test/simulation/test_fixed_interval_results.py` | green |
| C-041 | Hierarchical states through `add_state(parent=...)`: a transition into a composite state descends to its initial child, and one that crosses a composite's boundary runs its entry or exit actions. | `KNOWN_GAPS.md` (State machines) | `test/framework/test_hierarchical_sm_simulation.py` (simulated end to end), `test/framework/test_hierarchical_sm.py`, `test/framework/test_hsm_during_descent.py` | green |
| C-042 | A `simulate` run that does not give a trustworthy answer up to its horizon ends with one `EarlyStopWarning` (a `UserWarning`) and `SimulationResults.early_stop` naming the reason, the time reached against the horizon and the blocks involved: a solver that cannot advance (x' = -1/x stops at t = 0.5 instead of hanging), a non-finite state with the first non-finite signal upstream, a major-step budget run out, with the zero-crossing events that consumed it, and a chattering switch frozen or dropped. | `CHANGELOG.md` ([Unreleased] Added, early-stop report; Changed, Dopri5 stops), `KNOWN_GAPS.md` (Early-stop report) | `test/simulation/test_early_stop_report.py` | green |
| C-043 | The provenance manifest records the job seed passed to `simulate` and a handle over each random block's initial state; `config_hash` changes with them, and a stochastic run replayed from its manifest alone matches bit for bit on the same machine. | `CHANGELOG.md` ([Unreleased] Added, the manifest records the job seed) | `test/simulation/test_provenance_seed.py` | green |
| C-044 | `linearize` passes a `ZeroOrderHold` or `TransportDelay` with gain 1 and reports its delay, or with `pade_order=n` models it as a Padé approximant (order 1 matches -2 atan(ωτ/2) phase to 1e-9 with unit DC gain), and names every other discrete or discontinuous block it holds in one warning. | `CHANGELOG.md` ([Unreleased] Added, Changed), `KNOWN_GAPS.md` (Linearization) | `test/library/test_linear_analysis_on_diagrams.py` | green |
| C-045 | `ode_solver_method="auto"` picks BDF for a stiff model (the Robertson problem over 100 s: under 1,000 samples, where Dopri5 takes about 104,000 steps) and keeps Dopri5 for a model that is not stiff, with results identical to an explicit `dopri5` run. | `CHANGELOG.md` ([Unreleased] Changed), `KNOWN_GAPS.md` (Solver selection) | `test/simulation/test_auto_solver_stiffness.py` | green |
| C-046 | `AlgebraicLoopError` lists exactly the ports of each algebraic loop, in order, from a canonical port back to it, with the same message under every hash seed. | `CHANGELOG.md` ([Unreleased] Added, `AlgebraicLoopError.loops`) | `test/framework/test_algebraic_loop_report.py` | green |
| C-047 | A reverse-mode gradient through `simulate` matches a central finite difference whatever the number of adjoint checkpoints: a stiff proportional loop (pole near -200 rad/s, over 1 s) within 1e-3 relative with Dopri5 and BDF at the default 16, the same gradient with 4, 16 and 512 checkpoints within 1e-4, and a 200-time-constant nonlinear decay within 1e-6 at 16 and 64; `tune_parameters` recovers a decay rate over 160 s at default options. | `CHANGELOG.md` ([Unreleased] Changed, `max_checkpoints`), `SimulatorOptions.max_checkpoints` | `test/autodiff/test_adjoint_default_checkpoints.py`, `test/autodiff/test_adjoint_checkpoint_spacing.py`, `test/optimization/test_tune_parameters_long_horizon.py` | green |
| C-048 | `loop_margins` matches python-control's `stability_margins` (gain margin, both crossover frequencies and 1/Ms to 1e-7 relative, phase margin to 1e-6 degrees) on continuous and discrete loops, and `step_metrics` matches `step_info` to one sample in rise and settling time and to 1e-9 relative in overshoot. | `CHANGELOG.md` ([Unreleased] Added), `SKILL.md` | `test/library/test_loop_margins.py`, `test/library/test_step_metrics.py` (python-control 0.10) | green |

*Pre-existing claims are covered by the adversarial-review pass in
`AGENTS/RULES.md`; rows get added here as shippable-surface edits
backfill them.*

Backfill backlog — high-value claims to register first:

- Differentiability claims in `README.md` → tests under `test/autodiff/`
- Solver correctness claims → `test/integrators/` and `validation/`
- Acausal compiler claims → `test/acausal/`
- Cross-tool agreement with `python-control` → tests guarded by
  `pytest.importorskip("control")`
- Block library count ("150+ library blocks" in `README.md`) → audit
  `jaxonomy/library/` against `jaxonomy.library.__all__`. Live count
  is 151 LeafSystem/Diagram subclasses — keep the
  README number conservative relative to the live count.

---

## Pre-publication checklist (for *registered* claims)

Before a shippable-surface change ships, for the subset of claims that
have rows here:

1. Every new claim added by the change has a row in this file.
2. Every existing *registered* claim the change touches has been
   re-verified (evidence re-run green).
3. No row is in red status.
4. Yellow rows have a written plan to reach green within a defined
   window.
5. The corresponding `KNOWN_GAPS.md` entries are updated for anything
   no longer claimed.

If any of the above fails on a registered row, the surface does not
ship. Un-registered pre-existing claims fall back to the
adversarial-review pass in `AGENTS/RULES.md`.

---

## Why this file exists

Two reasons:

1. **Self-discipline.** The failure mode is that claims drift from
   reality without anyone noticing. This file is the forcing function.
   If a row can't be filled, the claim can't be made.

2. **External readiness.** When the conversation gets serious with a
   downstream consumer, an evaluator, or a partner, the question "how
   do you know that's true?" will be asked. This file is the answer
   and the artifact that demonstrates the engineering discipline
   behind it.
