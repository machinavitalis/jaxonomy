# Known Gaps

This file documents what Jaxonomy does **not** yet do, or does only
partially. It is intentionally public. We'd rather tell you what's
missing than have you discover it during a deployment.

If you hit something not listed here, please open an issue —
undocumented gaps are bugs in this file.

This document is the inverse of `CLAIMS.md`: that file lists what we
claim works (with evidence); this file lists what we don't yet claim.

---

## Format

Each entry has the same shape:

- **Area**: the part of the system affected
- **Status**: `not yet implemented` / `partial` / `experimental` /
  `known limitation`
- **What works**: the part that does work, if any
- **What doesn't**: the specific limitation
- **Workaround**: what to do in the meantime, if anything

---

## Currently known gaps

### Influence graph — state granularity is per state group, not per component

- **Area**: `jaxonomy.analysis.influence_graph`
- **Status**: known limitation
- **What works**: one node per leaf continuous-state group (`xc`) and
  discrete-state group (`xd`), with exact Jacobian blocks on every edge;
  path products are exact for scalar signals and scalar states
  (`test/analysis/test_influence.py`)
- **What doesn't**: a block with a multi-component state (a 3-state
  `BatteryCell`, a 12-state rigid body) collapses to one node, and the
  scalar edge weight is the induced ∞-norm of the Jacobian block — a
  conservative upper bound. So "which *component* of this state drives
  the output" cannot be answered from the node scores, and a slice
  through a vector state over-approximates. The same applies to vector
  ports.
- **Workaround**: the full Jacobian block is retained on the edge, so
  `graph.graph.edges[src, dst]["relative"]` (or `["jacobian"]` for raw
  partials) gives the per-component answer; split the block into
  scalar-state blocks if the graph itself must resolve components

### Influence graph — trajectory mode costs one simulation per snapshot

- **Area**: `influence_graph(..., at="trajectory", n_snapshots=k)`
- **Status**: known limitation
- **What works**: building at a single operating point is linear in block
  count — measured 0.4 s at 129 blocks, 0.9 s at 629, 3.8 s at 2504 —
  and every query (`slice`, `attribute`, `bottlenecks`,
  `influence_subgraph`) then runs in well under a second at all three
  sizes
- **What doesn't**: recorded signals do not pin down every stateful
  leaf's state, so trajectory mode re-derives the operating points by
  advancing the context, costing `k + 1` `simulate` calls. `simulate`
  has a fixed per-call setup cost that scales with block count and
  dominates the integration — a 1 µs span costs the same as a 4 s one
  (3.38 s vs 3.40 s at 629 blocks) — so the snapshots, not the
  Jacobians, set the price: ~11 minutes for `n_snapshots=6` at 2504
  blocks.
- **Workaround**: use the operating-point mode on large models, or
  lower `n_snapshots`; the per-edge profile is the only thing lost

### Influence graph — path search is bounded, not exhaustive

- **Area**: `InfluenceGraph.slice` / `.attribute` / `.dominant_paths`
- **Status**: known limitation
- **What works**: scores are best *simple*-path products, verified
  against exhaustive enumeration on random graphs, and pruned only by an
  admissible bound — so a contributor whose partial product dips below
  the threshold and recovers is still found. Regions behind an edge with
  no local gradient are resolved by reachability rather than path
  enumeration, so a comparator or quantizer upstream does not make the
  search exponential
  (`test/analysis/test_influence.py::TestTraversalSoundness`)
- **What doesn't**: enumerating simple paths is exponential in the worst
  case, so the search carries a `max_depth` (default 32) and an
  expansion budget. On a densely-connected model both can bite: paths
  longer than `max_depth` are never seen, and if the budget is exhausted
  the scores are lower bounds. Scores *inside* an unmeasurable region
  are placeholders, not rankings — the nodes are retained and flagged,
  but their numbers should not be compared against measured ones.
- **Workaround**: the result says so — `InfluenceSlice.truncated` is set
  and `report()` prints a note. Raise the threshold, lower `max_depth`,
  or focus on a smaller neighbourhood with
  `analysis.influence_subgraph`

### Influence graph — one `tau` per graph on a stiff model

- **Area**: `influence_graph(..., tau=...)`
- **Status**: known limitation
- **What works**: `tau` scales continuous-state-rate edges, and a path
  crossing *k* integrators reads exactly as that path's transfer
  magnitude at ω = 1/`tau`
  (`test/analysis/test_influence.py::TestPathAttribution::test_path_product_is_the_gain_at_one_over_tau`)
- **What doesn't**: a single `tau` applies to every state in the model.
  On a stiff model (a 2 ms electrical loop inside a 4 s mechanical one)
  no single value reads as a percentage for both, so an absolute
  threshold means different things on the fast and slow paths, and node
  scores at different integrator depths from the target are being
  compared through different-order transfers.
- **Workaround**: run the analysis at several `tau` values — it is a
  frequency sweep, and the picture changing *is* the information (see
  `docs/examples/influence_graph_model_slicing.py` section 3); use
  `InfluenceGraph.relative_threshold()` to scale the cutoff to the
  strongest contributor instead of to an absolute number

### Multirate substepping and declared state projection — fixed-step scope

- **Area**: `declare_continuous_state(substeps=N)` and
  `declare_continuous_state(project=fn)` under adaptive solvers
- **Status**: known limitation
- **What works**: under fixed-step `ode_solver_method="rk4"`, `substeps=N`
  advances a stiff block with N inner RK4 steps per outer step and
  `project=fn` retracts the state after every step; both are jit-,
  vmap-, and reverse-AD-compatible and compose
  (`test/simulation/test_t_133_multirate_substepping.py`,
  `test/simulation/test_t_132_state_projection.py`)
- **What doesn't**: adaptive solvers ignore the `substeps=` declaration
  entirely, and apply `project=` only at major-step boundaries, so a
  projected quantity can drift within a major step
- **Workaround**: use `rk4` for blocks that need per-step projection or
  substepping; under adaptive solvers, tighten `max_minor_step_size` to
  bound intra-step drift

### Performance — per-call host work on short Dopri5 runs

- **Area**: `simulate` with Dopri5 on small models, called many times
- **Status**: known limitation
- **What works**: the step loop does the same work per step as before the
  early-stop report: its compiled step body matches that version's
  operation for operation, and a 100-state model runs within a few percent
  of it
- **What doesn't**: a 30-state model's warm call (about 3 ms) reads about
  6 % slower than before the early-stop report, measured with other
  processes loading the machine. The difference is host-side and per
  call: the split of the call into compile, run and record times (which
  waits for the kernel before recording), the post-run checks (the
  early-stop diagnosis and the chattering-switch check), and the windowed
  step loop's work once per window
- **Workaround**: none needed for correctness; a model run many times can be
  batched with `simulate_batch`

### Performance — the step loop on one thread, where its arrays are small

- **Area**: `simulate` on the CPU backend
- **Status**: known limitation
- **What works**: on the JAX backend the step loop records into a stage of
  a few rows, so on a small model the loop that runs every step touches
  only small arrays and XLA's CPU runtime runs it on the calling thread
- **What doesn't**: XLA's CPU runtime may split a loop body that touches a
  large array over its intra-op thread pool; once the body's work is not
  done when the runtime checks, the loop continues asynchronously and every
  iteration moves between threads, which does several times the work of
  the step, and whether it happens varies from process to process. The
  step loop still touches large arrays when a recorded signal is wide (more
  than about 20 values a row), with fixed-interval results, per-signal buffers or
  the solver's states on the record, in a batch, with autodiff, and when
  the model's own state or Jacobian is large
- **Workaround**: where one run per process matters more than parallel work
  inside a kernel, start the process with `PJRT_NPROC=1`, which sizes the
  CPU client's thread pool to one thread (read when JAX creates its CPU
  client); it does not change the answer

### Discontinuities — what a step sees at an edge

- **Area**: `simulate` with a zero crossing or a timed event where the
  right-hand side jumps
- **Status**: partial
- **What works**: the state at a crossing marked as a jump (an event with
  no reset that only stops the solver, `ZeroCrossingEvent.marks_jump`) is
  stepped to; on an ODE the step that ends at a timed event reads the
  right-hand side before it; Dopri5 takes its first stage again after a
  discrete update, and BDF starts its history again after one that moves
  the right-hand side; `Step` and `Pulse` read an edge at its event as
  reached (`test/simulation/test_state_at_a_located_switch.py`,
  `test/simulation/test_held_state_at_an_enable_edge.py`,
  `test/simulation/test_bdf_restarts_after_a_discrete_update.py`)
- **What doesn't**: a model with a mass matrix reads the right-hand side
  at the event, as nothing solves its algebraic variables again after the
  update (`dae_reproject_after_events` does), so its last step before an
  input's edge takes the value after it; so does a run with
  `enable_autodiff`, whose gradient integrates the solver's own right-hand
  side; under `enable_autodiff`, or with a mass matrix, BDF keeps its
  history across a discrete update, so its error control meets the
  tolerance only by taking smaller steps and can end above it; `Sawtooth`
  reads its edge with two ulps of slack, so a sample time rounded further
  below an edge reads the value before it; a guard on the state whose
  crossing changes the right-hand side is
  located on the crossing step's dense output, so its time is as accurate
  as that output; an event declared without a reset at a kink compiles the
  extra steps unless it says `continuous=True`; a right-hand side that
  switches with the state where no event marks the switch (a brake torque
  `T * sign(omega)` on a locked wheel) keeps BDF's Newton iteration from
  settling, so its steps fall to nanoseconds and the run crawls where
  Dopri5 chatters through at microseconds; `ode_solver_method="auto"`
  keeps Dopri5 where the model's periodic updates already hold each step
  where an explicit step is stable, but a stiff model with no such update
  gets BDF from the spread of its eigenvalues, and nothing ends its run
- **Workaround**: on a sampled-data model under BDF with autodiff or a mass
  matrix, a tighter `rtol` or a `max_minor_step_size` at the sample period;
  for a switch in the right-hand side, `ode_solver_method="dopri5"`, a zero
  crossing at the switch, or a smooth switch (`tanh`)

### Performance — a diagram copy per sweep value costs a copy and a context

- **Area**: `Diagram.with_parameters({...})` in a Python loop
- **Status**: known limitation
- **What works**: sweeps that change the value through the context
  (`context.with_parameter`, or `with_parameter` on a block's
  subcontext) reuse the compiled kernel: measured 0.3 ms per value on a
  6-block PID loop and 3 ms on a 159-block diagram, with no compilation.
  A `with_parameters` copy runs on the kernel of the diagram it was
  copied from, also without compilation. Explicitly traced sweeps using
  `jax.vmap` or `simulate_batch` work too.
- **What doesn't**: the Python-loop pattern
  `for v in v_grid: simulate(diag.with_parameters({"block.p": v}), ...)`
  deep-copies the diagram and creates a context for every value, which
  grows with the model. Measured (2026-10, jax 0.9.2, arm64 CPU,
  `benchmarks/jit_cache.py`): 2.6 ms per value on the PID loop and 44 ms
  on the 159-block diagram. A copy is traced and compiled on its own when
  the new value changes how a block is configured, or when the kernel
  calls back into Python.
- **Workaround**: change the value through the context, or use
  `simulate_batch`.

### PID tuning on the plant — a bounded search, a phase margin checked

- **Area**: `AutoTuner(step=...)`, `AutoTuner.search`, `phase_margin=`
- **Status**: known limitation
- **What works**: the design minimises a step's error on the plant itself
  (limits and anti-windup included), and a design whose step or linear
  loop misses a target fails; the search runs every gain set on a
  logarithmic grid that meets the linear constraints on the plant, and
  refines the three fastest by Nelder-Mead
  (`test/optimization/test_autotuner_on_the_plant.py`)
- **What doesn't**: the search is a grid and a local refinement, not a
  proof: a feasible design faster than its best can sit between grid
  points. The phase margin is checked on each design, not imposed in the
  solve, which keeps only the peaks `Ms` and `Mt`; a phase margin alone
  admits loops with a large sensitivity peak and a small gain margin,
  which `check` reports against the robustness floor (Ms <= 2, 6 dB) and
  `tune` warns about. A suggested notch has one form (zeros on the mode,
  poles damped 0.7) at one mode, the one nearest the sensitivity peak; its
  coefficients are not tuned
- **Workaround**: raise `points` or narrow `bounds` around the best
  design; ask for `Ms` as well as `phase_margin` for a robust loop

### Algebraic loops solved implicitly — scope

- **Area**: `ImplicitLoopSolve`, `DiagramBuilder.build(implicit_loops=...)`
- **Status**: partial
- **What works**: a loop of direct feedthrough closed by a diagram, scalar
  or array signals, solved by Newton's method at every evaluation, its
  answer matching the restructured model to the solve's tolerance and its
  gradient through the implicit function theorem
  (`test/framework/test_algebraic_loop_fixes.py`)
- **What doesn't**: each evaluation starts from zero, with no warm start,
  so a loop with several solutions settles on the one Newton reaches from
  zero, or gives NaN; the loop is torn at its first input port, not at the
  best-conditioned one; JAX backend only; a model document does not carry
  the option, and a loop inside a child diagram is solved only when that
  diagram asks for it
- **Workaround**: set `implicit_loops` on the loaded diagram (or the child)
  before creating its context; restructure or add a delay where the solve
  does not converge

### Chart structure and component unit checks — structural only

- **Area**: `StateMachine.check_structure`, `ComponentBase.check_units`
- **Status**: known limitation
- **What works**: a chart's unreachable and dead-end states, from its
  transition graph (`test/library/test_chart_structure.py`); a custom
  acausal component's equations, term by term, from declared and port units
  (`test/acausal/test_component_unit_balance.py`)
- **What doesn't**: the chart check reads the transition graph, not the
  guards, so a transition whose guard can never hold still counts as a way
  in or out; the unit check compares dimensions, not scales (millimetres
  against metres balance), and skips a term with a symbol of no known unit
- **Workaround**: declare `units=` on every parameter of a component so no
  term is skipped; read the coverage of a run (`chart_coverage`) for the
  transitions that never fire

### Linearization — sampled-data at one rate

- **Area**: `jaxonomy.linearize` on diagrams with discrete-time blocks
- **Status**: partial
- **What works**: with `sample_time=dt`, a discrete-time model at that
  rate: each single-rate sampled block on the path at `dt` (a
  `PIDDiscrete`, a discrete filter, a `ZeroOrderHold`) carried by its own
  update, its output held between ticks, and the continuous part
  discretized by zero-order hold; a loop opened at a sampled controller
  reads `D(z) G(z)` exactly (`test/library/test_linearize_at_a_sample_time.py`).
  In continuous time, `ZeroOrderHold` and `TransportDelay` pass with gain 1
  and their delays reported in `LinearizedSystem.delays` (a `TransportDelay`
  in series on the path, on no inner loop, also as `LinearizedSystem.delay`,
  which `loop_margins` and `frequency_response` apply), or modelled as
  Padé approximants with `pade_order=n`
  (`test/library/test_linear_analysis_on_diagrams.py`)
- **What doesn't**: a multirate linearization: with `sample_time`, a
  sampled block on the path at another rate is refused (no rate
  conversion is made), and the only method is the zero-order hold. A
  sampled block whose output follows its input between ticks, a
  `Quantizer` and a `Relay` are held at their operating-point output and
  named in a warning. In continuous time a single-rate discrete block
  enters only through its Tustin equivalent (`discrete_blocks="tustin"`),
  which leaves out the held output's half-sample delay
- **Workaround**: linearize at each rate the loop runs at, or replace a
  block at another rate with one at the loop's rate for the analysis
### Solver selection — `auto` decides once, at the start

- **Area**: `SimulatorOptions(ode_solver_method="auto")` in `simulate`
- **Status**: known limitation
- **What works**: BDF for a mass matrix or a model whose Jacobian
  eigenvalues at the initial state, or a short way along its initial
  direction of motion, spread over three decades or more, unless its
  smallest update period is a step at which Dopri5 is stable for every
  decaying mode, which BDF would not lengthen; Dopri5 otherwise
  (`test/simulation/test_auto_solver_stiffness.py`)
- **What doesn't**: no switching during a run, so a model that becomes
  stiff later keeps Dopri5; above 200 continuous states the estimate is
  skipped and Dopri5 is used. `simulate_batch` decides once for all its
  members, from member 0; a `Simulator` built by hand keeps the
  mass-matrix rule; a step cap set in the options
  (`max_major_step_length`, `max_minor_step_size`) is not weighed, only
  the model's own update periods
- **Workaround**: set `ode_solver_method="bdf"` for a model known to be
  stiff

### Early-stop report — not under an outer transformation

- **Area**: `EarlyStopWarning` / `SimulationResults.early_stop`
- **Status**: known limitation
- **What works**: a `simulate` call reports a solver that cannot advance,
  a state that goes non-finite, a major-step budget that runs out, and
  a chattering switch left frozen or dropped, steps accepted at
  `min_minor_step_size` above tolerance, and a window where the steps
  collapsed (`test/simulation/test_early_stop_report.py`,
  `test/simulation/test_step_collapse_report.py`)
- **What doesn't**: inside an outer `jax.jit`, `jax.vmap` or `jax.grad`
  the run's facts are traced values, so no report is made; a recording
  decimated because its buffer filled can put the first non-finite row
  up to one stride after the reported time; neither do
  the vectorized paths of `simulate_batch` (its per-element loop, which
  calls `simulate`, does)
- **Workaround**: check `results.context.time` against the horizon and
  the final state for finite values in the traced code

### FMU support

- **Area**: Functional Mock-up Interface
- **Status**: partial
- **What works**: FMI 2.0 / 3.0 co-simulation import including
  mixed-type and array I/O; pythonfmu-based FMU export with
  auto-exposed `Constant` block inputs via `build_fmu` (see
  `AGENTS/DECISIONS.md` DEC-031, DEC-032). Exported FMUs pass the
  official `fmpy.validate_fmu` checker with zero findings (T-026c —
  `build_fmu` post-processes pythonfmu's XML to add the
  FMI-2.0-required `InitialUnknowns`), and CI additionally runs the
  strict INTO-CPS VDMCheck2 static checker on every generated FMU
  (`test/library/test_t_026c_fmu_official_validation.py`). Exported
  diagram input ports are honored as real FMI inputs, outputs are
  primed during `exitInitializationMode`, declared continuous states
  can be exposed as FMI initialization parameters
  (`EXPOSE_INITIAL_STATES`), and the default-on cached-kernel
  `doStep` path is bit-identical to a fresh `simulate`
  (`test/library/test_fmu_slave.py`,
  `test/library/test_fmu_export_binary.py`). An imported FMU with no
  binary for the host but with C sources is compiled on load, and one
  with neither is refused naming the platforms it ships
  (`test/library/test_fmu_import_host_binary.py`); its first step fires
  at t = 0, as an FMI master's does
  (`test/library/test_fmu_import_first_step.py`).
- **What doesn't**: no model-exchange import; no FMI 3
  scheduledExecution; validator coverage is FMI 2.0 export only
  (imports are exercised by round-trip tests, not the static checkers).
  A build from sources compiles the files the model description
  declares, with the system C compiler, and not on Windows; C++, FMI 3.0
  and OpenModelica source FMUs are untested
- **Exported FMUs are tool-coupled**: the slave runs as Python, so the
  importing side needs a Python environment with jaxonomy importable.
  There is no self-contained binary export.
- **The bundled wrapper limits where an export can run.** `build_fmu`
  compiles nothing; it bundles the pre-built wrapper from the installed
  pythonfmu wheel, and that wrapper is x86-64 and links no libpython.
  So a stock install produces FMUs that load only on x86-64 (the
  pythonfmu 0.7.0 wheel ships no `darwin64` wrapper, so on a stock Mac
  an export cannot load, nor can a pythonfmu FMU exported elsewhere),
  and only under a Python FMI master (FMPy, jaxonomy) — a C/C++ master fails at
  `dlopen` with `undefined symbol: _Py_NoneStruct`. Neither shows up as
  a validator finding, because `fmpy.validate_fmu` and VDMCheck read
  `modelDescription.xml` and never load the binary.
  `scripts/build_pythonfmu_wrapper.sh` builds a host wrapper that fixes
  the ISA, links libpython, promotes it to global scope (so numpy's C
  extensions resolve under an `RTLD_LOCAL` master), and skips the
  `Py_Finalize` that otherwise segfaults on `fmi2Terminate` /
  `fmi2FreeInstance`. With it, a pure-C master runs an exported FMU on
  both x86-64 and aarch64 Linux. `wrapper_diagnostics()` reports which
  wrapper is installed, and `build_fmu` warns when it would produce an
  FMU that cannot load. With a host wrapper installed, a pythonfmu FMU
  exported on another OS loads too, given that wrapper.
- **OpenModelica cannot import our FMUs, for its own reasons**:
  `importFMU` in OpenModelica 1.27.0 accepts FMI 2.0 model exchange
  only and rejects every co-simulation FMU, including ones OpenModelica
  itself exported. Our export is co-simulation only, so that pairing
  needs ME export (not implemented) rather than a fix on this side.

### Nonlinear MPC — bounds at the nodes

- **Area**: `DirectTranscriptionNMPC`, `HermiteSimpsonNMPC`, `DirectShootingNMPC`
- **Status**: known limitation
- **What works**: the three blocks start from their initial guesses and
  warm-start from the previous plan shifted one step; the two
  transcriptions leave the measured first node unbounded;
  `DirectTranscriptionNMPC` names the block, the time and the Ipopt status
  when a solve fails (`test/library/test_nmpc.py`).
- **What doesn't**: state bounds hold at the transcription nodes only, so
  the plant can pass a bound between samples (on the planar quadrotor with
  a 0.35 rad tilt bound and 0.1 s nodes, the tilt reached 0.352 rad between
  them).
- **Workaround**: tighten the state bounds by the margin the plant needs
  between samples.

### State machines

- **Area**: state-machine modelling
- **Status**: partial
- **What works**: Mealy-semantics state machines via
  `StateMachineBuilder` with deterministic-by-transition-order
  semantics (DEC-026); guards, resets, transitions; hierarchical states
  through `add_state(parent=...)`: a transition into a composite state
  descends to its initial child, and one that crosses a composite's
  boundary runs its entry or exit actions; in zero-crossing time a
  state's exits are tested when it is entered, as in Stateflow, and the
  chart passes through several states in one instant, at most
  `MAX_TRANSITIONS_PER_INSTANT` (1000) transitions, a loop that never
  settles raising an error that names its states
  (`test/library/test_state_machine_guards_on_entry.py`)
  (`test/framework/test_hierarchical_sm_simulation.py`,
  `test/framework/test_hierarchical_sm.py`)
- **What works, chart form** (`StateMachine.from_chart`,
  `docs/state_charts.md`): regions active together and updated in a
  stated order, states inside states with memory of the last child,
  junctions with a bounded loop whose traced size does not follow its
  paths or its bound, local and output events, events that run the
  chart again at once (`"broadcast": true`), actions on an event (`on`),
  the updates and seconds a state has been active, inner transitions to
  a state's own edge or its holder's, a wake on an
  edge of an input (sampled or located in time), at every major step,
  or on its guards, an update at the start time, several transitions per
  update, declared data (integer types
  that saturate or wrap, vectors with element assignment, internal data
  that is no port), math functions, numbered active-state outputs, and
  guards and actions in execution order; in the model document and
  through both loaders (`test/library/test_state_chart.py`,
  `test/serialization/test_state_chart_round_trip.py`)
- **What doesn't**: in the flat form, orthogonal (parallel) regions,
  history states and events; a periodic flat chart
  (`time_mode="discrete"`) takes one transition per update, first at
  `t = dt`; a float written to an integer output is refused in the run,
  not when the machine is built; each entry action of the initial state
  runs alone, and one that reads what another assigned is refused with
  a message that blames an input; a zero-crossing chart's chain is
  traced as a 1000-step loop for every event when the run is
  differentiated; a loop that never settles is raised from the run's
  record (by `simulate`, `simulate_batch`, `FastRestartSimulator`,
  `simulate_distributed` and the optimization runners) only once the
  run ends. In the chart form: `"wake": "step"` updates at the run's
  major steps, not at each of the ODE solver's own accepted steps, so its
  result depends on the step sequence; a broadcast event is not sent
  from an exit or a transition action, runs no `during` action, and
  nests to `broadcast_depth` (default 2) with one copy of the chart's
  test traced per send and depth; a junction loop's bound is in the
  document, not an input, and a search that backs up more than
  `4 * junction_visits * junctions + 4` moves is held; a loop of more
  than 8 moves runs its full count when the run is differentiated; no
  `on` action in a chart woken by its guards; history remembers the
  last child only; no transition between two regions
  of one parallel state; no fixed-point, enumerated or structured data,
  and integer arithmetic saturates or wraps on assignment, not at each
  operation; every guard and action is evaluated in every update with
  the ones not taken masked out; no coverage recording, `check_structure` or
  `exit_transitions`; `StateMachineBuilder` builds flat machines only;
  no chart was checked against an independent implementation. No
  messages between machines in either form (they communicate through
  signals; an output event wired to another chart's trigger is a call)

### Coverage — scope

- **Area**: `chart_coverage`, `StateMachineBuilder.build(record_coverage=True)`,
  `uq.scenario_coverage`
- **Status**: partial
- **What works**: states entered, transitions taken and each exit
  guard's true and false outcomes over any number of runs (a batch
  counts each member), on both time modes and backends, with waivers
  that carry their reasons (`test/diagnostics/test_chart_coverage.py`,
  `test/library/test_state_machine_coverage.py`); the share of a regular
  grid's cells over a box that hold a sample
  (`test/uq/test_scenario_coverage.py`)
- **What doesn't**: decision outcomes are read at the recorded samples,
  so a state passed through within one instant shows none of its
  guards; there is no MC/DC or per-condition outcome; the recording
  option is not written to a model document, so a reloaded chart records
  no coverage; scenario coverage is grid occupancy only
- **Workaround**: record on a grid at least as fine as the chart's
  shortest dwell

### Expression block — one formula, a fixed grammar

- **Area**: `jaxonomy.library.Expression`
- **Status**: partial
- **What works**: one formula over the block's inputs and named
  parameters: numbers, names, `+ - * / **`, comparisons, `and` / `or` /
  `not`, a conditional expression and 17 math functions, parsed with `ast`
  and evaluated by walking the checked tree, never compiled or run; a
  vector input element by element; `jit`, `vmap` and `grad`; a zero-crossing
  event at each comparison when the output is read between samples, the
  switching instant located to 1e-9; anything outside the grammar refused
  when the block is built, naming the node and its column; both loaders
  (`test/library/test_expression.py`,
  `test/serialization/test_expression_kind.py`)
- **What doesn't**: one output, and no state: no statements, local
  variables, loops, indexing, time `t` or persistent values (a
  `CustomJaxBlock` or a `StateMachine` holds those, and the strict loader
  refuses the first); no units on the formula's values (the output port
  carries none); both branches of a conditional are computed, so a branch
  that is not finite where it is not selected makes the gradient NaN
  there; `==` and `!=` are exact, without a `Comparator`'s tolerance; the
  kinks of `abs`, `min` and `max` are not events, and a number read as true
  or false is located by the residual's sign change, as `!=` is
- **Workaround**: a `Comparator` with `atol` / `rtol` for a toleranced
  equality; `TruthTable` for a table written as rows

### JSON model documents — what does not round-trip or load strictly

- **Area**: `jaxonomy.dashboard.serialization` (`to_model_json.convert`,
  `from_model_json.load_model`, `from_model_json.load_model_strict`)
- **Status**: partial
- **What works**: the exporter and the loader share one block-kind
  registry, and 161 of the 167 registered kinds round-trip through
  export and load with their class and parameter values
  (`test/serialization/test_registry_conformance.py` lists the rest with
  a reason each); a `StateMachine` block exports with its states,
  transitions, guards and actions, and a compiled acausal network as the
  component nodes and links it was built from; exporting is
  deterministic; the strict loader accepts 158 kinds (a `StateMachine` whose guards and
  actions fit the literal-only grammar among them, and a `core.SINDy`
  that holds its coefficients) and refuses the 14
  that run code or open files named by the document
  (`block_interface.STRICT_EXCLUDED`), and builds kinds its caller
  supplies in code (`kinds=`) from literal parameters; an acausal component
  written as data (`acausal.Component`) loads on both paths, its equations
  read by a literal-only grammar (DEC-036), and a `core.Expression` node
  loads on both paths, its formula read by the block's own grammar
- **What doesn't**:
  - an `acausal.Component` has acausal ports only (no causal input or
    output ports, no fluid ports); its equations name only its own
    parameters, variables and port variables (no time `t`) and call only
    `abs`, `exp`, `log`, `sin`, `sqrt` and `tanh` (no `cos`, conditionals
    or lookup tables); its parameter values are literals and cannot name
    model parameters; the grammar bounds an equation's length, nesting and
    exponents, but compiling one from an untrusted document is not
    time-bounded (SymPy's expansion and solve), so a service should set its
    own time limit
  - a group that exports a port straight from a block ahead of one
    exported through an `IOPort` block reloads with those two ports in
    swapped order (the exporter writes the `IOPort`'s node first)
  - an acausal component class with no JSON kind cannot be exported:
    `convert` raises `AcausalExportError` for a network holding one
    (`fluid.*`, `planar.PlanarPendulum`, the battery-module cells,
    `electrical.ACVoltageSource`, `Diode`, `IdealSwitch`,
    `IdealTransformer`, `DCMotorSimple`, `hydraulic.MassflowSource`,
    `rotational.Clutch`, `GearRatio`, `LeadScrew`,
    `translational.HardStop`)
  - the document has no place for compiler options
    (`AcausalCompiler(scale=..., condition_number_threshold=...)`) or
    for a `NeuralDAEBlock` correction; a network carrying one is refused
  - a `StateMachine` assembled from compiled callables (no `definition`)
    cannot be exported; exported state and transition ids are derived
    from the node path, so a document's own ids and `uiprops` for them
    are not kept
  - a causal block parameter replaced with `with_parameters` after the
    diagram was built exports as the parameter's own name (`"gain"`)
    rather than its value; an acausal component's replaced value does
    export
  - six registered kinds do not round-trip, each with its reason in the
    conformance test: two legacy aliases (`core.CosineWave`,
    `acausal.electrical.BLDC`), the `core.CustomLeafSystem` fallback, a
    `ModelicaFMU` built with pythonfmu (one instance per process),
    `PyTwin` and `QuanserHAL`
  - an extended or unscented Kalman filter exports only when built with
    `for_continuous_plant` on a `Diagram` plant with constant `G`, `Q`
    and `R`; one built from Python functions raises `PlantExportError`,
    and a document naming a registered plant submodel loads permissively
    only
  - an `EnabledSubsystem` exports with a submodel `Diagram` whose blocks
    hold continuous state, or discrete state updated at one rate; zero
    crossings, and periodic updates at more than one rate, inside a
    submodel are refused, `TriggeredSubsystem` and
    `ZeroCrossingTriggeredSubsystem` take a stateless one, and a container
    built from a Python callable or with `state_dynamics` raises
    `ContainerExportError`. A stateful submodel is still declared
    feedthrough from every input.
    `FiniteHorizonLinearQuadraticRegulator`, built from a plant and cost
    callables, has no kind
  - the MCP tools (`validate_model`, `run_simulation`, ...) load
    documents with `load_model`, which runs code from the document;
    `list_blocks` lists the kinds `load_model_strict` accepts
  - `load_model_strict` refuses `core.ReferenceSubmodel` nodes
    (registered submodels come from the permissive path), init scripts,
    and any parameter that is not a literal, so a document whose block
    parameters refer to model parameters by name does not load strictly
  - the strict state machine grammar is narrower than the permissive
    loader's Python: no function calls (`abs`, `min`, `max`, `np.*`),
    `**`, `%`, `//`, conditional expressions, chained comparisons,
    local variables, and no names beyond the machine's own ports; an
    action is `output = expression` statements on one line, `x += 1` is
    refused (the permissive loader drops it without a word), and an
    entry action reads only names it has already assigned. A machine
    that uses one loads permissively only; the refusal names the state,
    transition and text
  - a `core.SINDy` node loads strictly only from the model it holds:
    its feature names must fit the feature grammar (pysindy's polynomial
    and Fourier libraries, alone or tensored, over identifier base
    names); a model fitted with custom basis functions or another pysindy
    library (PDE, weak, SINDy-PI) loads permissively, from its pretrained
    file or CSV only
  - the original parameter text is not kept on a loaded block: neither
    `SystemBase` nor `Parameter` has a display-only field for it
  - options that add ports or units are not written: `enable_output_integrator`
    on the PIDs, `enable_output_innovation`, `enable_output_state_covariance`
    and `enable_validity` on `KalmanFilter` (the extended and unscented
    filters built on a plant keep theirs), `record_coverage` on a chart,
    and a `Gain`'s `gain_units`
  - a `Decimator` or `FirstOrderHold` built directly, not through
    `RateTransition`, has no kind and exports as `core.CustomLeafSystem`
  - a `RuntimeAssurance` whose safe set is a barrier function `h` (a
    Python callable) has no document form and raises
    `RuntimeAssuranceExportError`; the box form is `core.RuntimeAssurance`
- **Workaround**: build acausal components the registry lacks from
  registered ones or write one as an `acausal.Component`, or keep that
  network in Python and the document for
  the rest; write a state machine's guards in the strict grammar or load
  it permissively; inline
  reference submodels as groups and write literal values before sending
  a document to the strict loader

### Job-level seeding

- **Area**: `simulate(..., seed=)`, `jaxonomy.simulation.seeding`
- **Status**: partial
- **What works**: one job seed reaches every random block built without a
  seed of its own (`RandomNumber`, `WhiteNoise`, `UniformRandomNumber`,
  `PRBS`, `BandLimitedNoise`, `RandomSource`); the same seed gives
  bit-identical outputs, a run without one warns
  (`UnseededRandomWarning`) and `require_seed=True` refuses a run that
  would draw from `numpy.random`; each manifest names every random block's seed
  and where it came from (`ProvenanceManifest.random_seeds`)
  (`test/simulation/test_job_seed.py`, `test/determinism/`,
  `test/simulation/test_batch_members.py`)
- **What doesn't**:
  - `simulate_distributed` and `Simulator.advance_to` take no `seed`;
    `seed_context(system, context, seed)` seeds a context for them.
    `simulate_distributed` and `FastRestartSimulator.run_batch` fold the
    vmap index into a `fold_in_batch_index` block's draws, so their
    members are not replayable by `simulate` and differ from
    `simulate_batch`'s
  - the initial weights of an `MLP` block built without `seed` or
    `file_name` are drawn from `numpy.random` when the block is built, so
    the job seed does not reach them and `require_seed` does not refuse
    them
  - a block seeded by its author keeps its seed whatever the job seed
    is, unless it was built with `fold_in_batch_index=True`, and
    `PRBSLFSR` (default seed 1) is always seeded
  - a block's id for the derivation is its model-document id where it has
    one, otherwise the id the exporter would write; a diagram built in
    Python with reference submodels draws other streams than its exported
    and reloaded copy, because the document names a submodel's blocks by
    the submodel's path
  - block seeds need `blake3`, which `requirements.in` does not install
    on Pyodide/WASM; a seeded run there fails on the missing module
    rather than derive another seed
  - on the vmap path, where a block multiplies matrices (an `LTISystem`,
    say), `simulate` on a member's values and seed can differ from its row
    in the last digits: XLA takes the batch's matrix-vector products as one
    matrix-matrix product, which sums in another order; a model of
    elementwise blocks gives its row bit for bit
    (`test/simulation/test_a_vectorised_member_run_alone.py`), and
    `BatchSimulationResults.replay(i)` gives the row bit for bit in either
    case, at the cost of one batch run and without a final context
  - with `devices=k`, a shard of one or two members can round differently
    from the same members on one device
  - randomness inside a `CustomPythonBlock` or a user `LeafSystem` that
    does not come from a block's key is outside the contract
- **Workaround**: pass `seed=` to the blocks the list above leaves out,
  or load the weights from a file

### Fixed-interval results — scope

- **Area**: `ResultsOptions(mode=ResultsMode.fixed_interval)`
- **Status**: partial
- **What works**: `simulate` on the JAX backend (Dopri5, BDF with or
  without a mass matrix, `rk4`) and the NumPy backend (scipy RK45), and
  `simulate_batch` on its loop, kernel and vmap paths
- **What doesn't**: `ResultsMode.discrete_steps_only` is not implemented
  and raises `NotImplementedError`; `simulate_distributed` ignores
  `results_options`. The interval and `t0` must be whole nanoseconds.
  Changes applied to the state only at the end of a major step (the opt-in
  DAE projections, declared state projections under Dopri5 / BDF, Zeno
  freezing) are not reflected in the rows inside that step, which come from
  the solver's unprojected interpolant. Under `rk4` the zero-crossing times
  are located with a linear interpolant, so rows after an event carry that
  location error (about 1e-5 m on a bouncing ball at a 1 ms step) even
  though rows between events use the cubic Hermite. A row within the
  clock's edge tolerance (two ticks) before a located crossing reads the
  state after it; under `enable_autodiff=True` the bisection keeps its
  fixed count, so a crossing in a step longer than about a second (2**40
  ticks at the default count) is located up to the bracket's width
  (picoseconds) past the instant the model means, and a row exactly there
  can read the state before it, as can one on the end of a chain of
  crossings each placed a tick late (a chart timing from a crossing that
  read a hair short of zero). A row reads each output in the order of the
  ports' dependency graph, so an output that reads an input in its
  callback while its `prerequisites_of_calc` leave that input out is
  computed beside its source, and its row can read the source's value from
  the evaluation before. An acausal system lists the inputs each output's
  expression names, and every library kind declares the inputs its outputs
  read: each kind the registry builds, every input driven by a moving
  source, gives the same output from a refreshed cache as from scratch, and
  an output that leaves an input out does not move with it
  (`test/framework/test_outputs_declare_the_inputs_they_read.py`; six kinds
  it cannot run, its ML predictors, ROS 2 bridges, `VideoSink` and
  `InfiniteHorizonKalmanFilter`, are listed there with how each declares
  them). A custom block's declaration is its author's to keep
- **Workaround**: for event-heavy `rk4` runs, use Dopri5 or BDF, or reduce
  `max_minor_step_size`; for a custom block, list the input's ticket among
  the output's `prerequisites_of_calc`

### Per-tick recording — scope

- **Area**: `SimulatorOptions(per_signal_timestamps=True,
  per_signal_timestamps_mode="ticks")`
- **Status**: partial
- **What works**: a signal of a port declared with a `period` is written
  once per tick, after its update, at the tick's time, whatever the
  solver step or the global buffer (`test/simulation/test_record_per_tick.py`)
- **What doesn't**: `simulate` on the JAX backend only (the NumPy backend
  falls back to the `"auto"` trim; `simulate_batch` and
  `simulate_distributed` ignore the per-signal options); other signals
  are recorded every step; a signal recorded every step keeps its first
  `buffer_length` rows (named in a `RecordingCutWarning`), and so does a
  ticked signal when the run's end time is traced; an unknown mode name
  behaves as `"auto"`
- **Workaround**: size `buffer_length` for the longest signal recorded every
  step (the warning gives the length)

### Units — scope

- **Area**: `propagate_diagram_units`, `SimulationResults.units`,
  `SystemBase.parameter_table()`
- **Status**: partial
- **What works**: units carried through `Adder`, `Gain`, `Product`,
  `Reciprocal`, the continuous and discrete integrators and derivatives
  and the pass-through blocks, across subsystem ports, from declared port
  units and `Parameter` units, in both directions
  (`test/units/test_units_on_results_and_parameters.py`)
- **What doesn't**: other blocks (LTI systems, PIDs, transfer functions,
  lookup tables, MuJoCo, custom blocks) pass no unit unless their ports
  declare one; a model document carries declared port and parameter units,
  a group's Inport and Outport theirs
  (`test/serialization/test_units_in_a_model_document.py`), a PID's and a
  transfer function's included (`test/simulation/test_diff_models_declared.py`),
  except the parameters of blocks whose document parameters are not their
  own (plants, rate transitions); an exported FMU's
  `modelDescription.xml`, written or built, carries its ports' units and
  its Constant inputs' (`test/library/test_fmu_export_units.py`), an imported FMU's ports carry
  none; acausal sensor outputs carry none; an undeclared `Gain`
  off a feedback loop is taken as a pure number; `BatchSimulationResults`
  has no units; units set by hand after a diagram's first `simulate` need
  an explicit `propagate_diagram_units` call
- **Workaround**: declare units on those blocks' ports or parameters

### Modelling rules — scope

- **Area**: `jaxonomy.diagnostics.check_rules`, `DEFAULT_RULES`
- **Status**: partial
- **What works**: eight built-in rules run together on a built diagram,
  each failure reported at the path at fault, with waivers and rules of
  one's own (`test/diagnostics/test_rules.py`)
- **What doesn't**: the `units` rule stops at its first mismatch;
  `types` and `shapes` cannot run past an algebraic loop or an open input
  (they are listed as not run); an error that names no type is classed
  as a shape error by its text; a chart's mode output is reported as a
  dead output unless waived
- **Workaround**: fix the reported unit or loop and run again

### Rate-transition check — scope

- **Area**: `DiagramBuilder(auto_insert_rate_transitions=True)`,
  `detect_rate_mismatches`, `SimulatorOptions(check_rate_transitions=...)`
- **Status**: partial
- **What works**: every discrete-rate crossing between a diagram's direct
  children, periods set in `initialize()` and crossings through memoryless
  blocks included, is reported and bridged, for every library block with a
  period (`test/framework/test_diagram_builder_rate_transitions.py`); a
  continuous signal a discrete block reads through memoryless blocks is
  reported with the block that samples it, and a `ZeroOrderHold` that
  reads a continuous signal is its sampler where it is read at its own rate
  (`test/simulation/test_rate_crossing_behind_a_feedthrough_block.py`)
- **What doesn't**: a crossing at a sub-diagram boundary is not seen; a
  discrete block wired straight into a continuous one fails the strict
  check even when every discrete crossing is bridged; auto-insertion
  bridges discrete crossings only, so a continuous signal sampled by a
  discrete block is reported, not bridged; auto-inserted bridges are
  zero-order holds, never `hold="foh"`; a source's output read by a
  discrete block (`Sine`, `Step`, `Ramp`) is not reported, by design: a
  controller sampling its reference is the intended pattern, and the check
  is for a state or a signal computed from one
  (`test/simulation/test_rate_crossing_of_a_source.py`)
- **Workaround**: place a `RateTransition` by hand at a sub-diagram
  boundary or where a first-order hold is wanted, and a `ZeroOrderHold`
  where a discrete block reads a continuous signal

### Validation scoring — scope

- **Area**: `jaxonomy.optimization.free_run`, `whiteness_test`,
  `validation_report`
- **Status**: known limitation
- **What works**: fit percentage per channel, a free run from an initial
  state fitted to the start of a record (the continuous state, at the
  record's own stamps if they are irregular, or the discrete state of a
  model that has no continuous one, on uniform samples), and
  the residual autocorrelation and Ljung–Box test, per channel and
  family-wise over the channels, and a tare over a stated window
  (`test/optimization/test_validation_scoring.py`,
  `test/optimization/test_discrete_fit_validation.py`,
  `test/optimization/test_windowed_tare.py`)
- **What doesn't**: `free_run` needs a uniform time grid on a model with
  discrete state only (a continuous-time one runs at irregular stamps),
  and on a model with both kinds of state it estimates the continuous
  state only; `whiteness_test` does not test the cross-correlation of
  residuals and input; none of it is differentiable
- **Workaround**: for a discrete-time linear model on an irregular
  record, run its `discrete_to_continuous` equivalent at the stamps, or
  `resample` the record onto a uniform grid

### PX4 ULog reader

- **Area**: `jaxonomy.library.read_ulog`
- **Status**: known limitation
- **What works**: well-formed logs and, with `allow_truncated=True`,
  truncated ones; multi-instance topics, nested and array fields,
  parameters and their defaults, logged strings, dropouts and appended
  data, built byte by byte from the format specification
  (`test/library/test_ulog.py`)
- **What doesn't**: no real flight log is in the tests; a corrupt message
  inside a log is not skipped by searching for the next sync message, so
  the read stops with `ULogError`; the whole log is read into memory; the
  format gives units only for timestamps, so a field's unit is reported
  only when the signal map states it (`read_ulog(..., units=)`)
- **Workaround**: cut a log at the corrupt message with
  `allow_truncated=True`

### `Diagram.with_parameters` — blocks it cannot copy

- **Area**: `Diagram.with_parameters` and the copies `simulate_batch`
  replay recipes use
- **Status**: known limitation
- **What works**: every other registered block kind
  (`test/framework/test_with_parameters_copies.py`)
- **What doesn't**: a diagram holding a `VideoSource` (its OpenCV
  capture) cannot be copied
- **Workaround**: build the diagram again with the new value

### Sliding mode — one switch at a time

- **Area**: `SimulatorOptions.sliding_mode`
- **Status**: partial
- **What works**: a relay-type switch with no hysteresis and no reset map
  slides with Filippov's motion under Dopri5 and BDF and is released when
  its vector fields stop pointing at the surface; by default, once it is
  found chattering in a `simulate` run, which is then run again
  (`test/simulation/test_sliding_mode.py`)
- **What doesn't**: the default does not slide in `simulate_batch` or under
  an outer `jit` or `vmap`, where the run's report is not available (those
  keep the switching unless `sliding_mode=True`), and a run that chattered
  costs a second run; several switches sliding at once are blended each on
  its own, which is exact only when they act on separate states; switches
  with reset maps or hysteresis, `enable_autodiff`, the NumPy backend and
  `enable_tracing=False` are not supported; the switch's recorded output
  keeps its held mode's value (the duty is on `results.sliding`); BDF holds
  the surface only to its tolerance; an input kink with no event (a `Ramp`
  start) leaves the state a few tolerances off the surface
- **Workaround**: add hysteresis to the switch for the cases above

### Step-collapse report — windows of steps

- **Area**: `EarlyStop.collapse`, `step_size_profile`
- **Status**: known limitation
- **What works**: a collapse over at least 1000 accepted steps is reported
  with its window, limiting state, block and likely cause
  (`test/simulation/test_step_collapse_report.py`)
- **What doesn't**: a shorter collapse is not reported; steps are counted
  in windows of 50, so the reported start may be up to one window (under
  1/20 of the major step) early; steps limited by stability above 1e-6 of
  the major step (the Robertson problem on Dopri5) are slow but not
  reported; the cause is judged at one snapshot, with the run's
  final discrete state and modes, and the Jacobian only up to 200 states;
  under BDF the limiting state comes from a Dopri5 trial step
- **Workaround**: `step_size_profile(system, context, t_span)` shows every
  step

### Studies — bounded by their budget and their model

- **Area**: `record_trajectory`, `tune_parameters(residual_fn=,
  requirements=)`, `pass_rate`, `margin_table`, `pareto_front`,
  `worst_case_search`, `bake_off`
- **Status**: partial
- **What works**: a fit's Gauss-Newton covariance equals ordinary least
  squares on a linear model and its 95 % intervals hold the truth in 89
  or more of 100 seeded repeats on a first-order system and a
  mass-spring-damper (a correct interval falls below 89 less than 1 % of
  the time), with standard errors within 20 % of the repeats' spread
  (`test/optimization/test_tune_parameters_intervals.py`); a pass rate's
  bounds equal the exact binomial interval to 1e-9
  (`test/uq/test_pass_rate.py`); a margin table equals hand-computed
  margins exactly (`test/uq/test_margin_table.py`); a traced front lies
  on an analytic one within 1e-3
  (`test/optimization/test_pareto_front.py`); the worst-case search
  finds a known worst corner within 1 % of its margin and a known worst
  disturbance (`test/optimization/test_worst_case_search.py`); a
  bake-off's rows equal separate runs
  (`test/simulation/test_bake_off.py`)
- **What doesn't**: intervals are Wald intervals from the linearization
  at the optimum, so a parameter at its bound or a strongly nonlinear
  model can under-cover; no profile-likelihood interval; intervals need
  `residual_fn`. The worst-case search climbs from a few starts and
  returns the worst point it saw: a "no violation" is a statement about
  its budget, not a proof. `pareto_front` steps one SLSQP solve per
  level from the previous point, so a non-convex or disconnected front
  can lose points, and its design variables must be dynamic parameters
  reachable by dot path. `record_trajectory` makes every grid interval a
  major step and bounds each interval's major steps
  (`max_major_steps_per_interval`); under `jit` or `grad` an interval
  that runs out of steps is reported only on `Trajectory.shortfall`. A
  `bake_off` needs every design to carry the scenario parameters at the
  same dot paths
- **Workaround**: profile a doubtful parameter by refitting with it
  fixed on a grid; add starts (`n_starts`, `n_refine`) where the metric
  has several peaks

### Disturbance models and campaigns — scope

- **Area**: `DiscreteGust`, `DrydenTurbulence`, `VonKarmanTurbulence`,
  `Sensor`, `allan_terms`, `uq.campaign`
- **Status**: partial
- **What works**: the MIL-F-8785C discrete gust and Dryden turbulence,
  exact at their sample time and seeded by the job seed
  (`test/library/test_gust_turbulence.py`); von Kármán turbulence through
  rational filters, stepped and seeded the same way
  (`test/library/test_von_karman_turbulence.py`); a sensor from its datasheet
  noise figures, quantisation, latency and dropout, whose output matches
  the Allan deviation its figures predict (`test/library/test_sensor.py`);
  N, B and K read back from a sensor's Allan deviation, N and K within
  10 % and B within 15 % on a 20 000 s record
  (`test/library/test_allan_terms.py`);
  a campaign that maps pass and fail over a box and brackets the
  boundary (`test/uq/test_campaign.py`)
- **What doesn't**: the von Kármán form is a rational approximation: 19 %
  (`u`) and 10 % (`v`, `w`) low in spectrum at `w L / V = 30`, falling as
  `w^-2` beyond rather than `w^-5/3`, with 3 to 4 % less than `sigma^2` of
  variance; intensities and
  scale lengths by altitude only for the low-altitude model
  (`dryden_low_altitude`, 10 ft to 1000 ft): none by probability of
  exceedance, and no interpolation to the high-altitude model between
  1000 ft and 2000 ft; no rotational gust components.
  `DrydenTurbulence`'s default `length_v` and `length_w`, 266.7 m, are
  MIL-HDBK-1797's numbers, whose spectra are written in `2 L`; the
  spectra the block uses are MIL-F-8785C's, whose lengths above 2000 ft
  are 533.4 m, so pass `length_v=533.4, length_w=533.4` for those. The sensor's bias-instability floor holds
  from about 30 sample periods to about 1000 s; it has no turn-on bias;
  its latency is a whole number of samples; a dropout is independent per
  sample and loses every channel together. `allan_terms` fits the white
  noise, bias instability and rate random walk only (no quantisation or
  rate-ramp term), one channel at a time. A campaign samples with a
  Latin hypercube only and finds the boundary only along segments
  between neighbouring samples of opposite outcome
- **Workaround**: scale `sigma` where the variance must be exact; add
  samples where the boundary matters

### Standard atmosphere and wind — scope

- **Area**: `StandardAtmosphere`, `isa_atmosphere`, `WindShear`
- **Status**: partial
- **What works**: the standard atmosphere to 20 km
  (`test/library/test_standard_atmosphere.py`); a steady horizontal wind
  by a power or logarithmic law (`test/library/test_wind.py`)
- **What doesn't**: no layers above 20 km (the isothermal layer is
  carried on); a non-standard day is a temperature offset only, with no
  pressure setting or humidity; the wind does not turn with height and
  knows no terrain. The booster example
  (`docs/examples/booster_part_3_atmosphere_and_phases.ipynb`) defines
  its own exponential density and sea-level speed of sound instead of
  these functions
- **Workaround**: above 20 km, supply the properties from a table; add a
  wind of your own to the shear profile

### Propeller and electric propulsion — scope

- **Area**: `rotational.Propeller`, `electrical.AveragedChopper`,
  `propulsion.electric_propulsion_unit`
- **Status**: partial
- **What works**: static or advance-ratio coefficients, and a battery-to-thrust
  chain checked against its own closed forms
  (`test/acausal/test_propeller.py`,
  `test/acausal/test_electric_propulsion_unit.py`)
- **What doesn't**: propeller aerodynamics are the coefficients only (thrust
  goes with `n^2` whichever way the shaft turns, so reverse rotation is not
  modelled; no Reynolds-number or in-plane inflow effect); the controller is
  averaged, with no commutation, ripple or losses beyond series resistances;
  `IdealMotor` has no no-load current or iron loss, so efficiencies are
  optimistic; heating is only what the parts' heat ports give; the compiled
  network's causal ports carry no unit metadata; nothing is compared with a
  bench measurement
- **Workaround**: put measured coefficients in the tables; add a friction
  component on the shaft for no-load loss

### Gradient of a run's end time is zero

- **Area**: `simulate` ended by a terminal event, `results.context.time`
- **Status**: known limitation
- **What works**: gradients of the state at a fixed end time;
  `simulation.event_gradient.event_time_gradient` for the time itself
- **What doesn't**: `jax.grad` of the end time of a run that a terminal event
  ended returns 0, with no error or warning, for a `Stop` block and for a
  zero crossing on a continuous signal alike
- **Workaround**: differentiate the guard signal at the end time and apply
  `event_time_gradient`

### BDF adjoint — not reliable on every closed acausal loop

- **Area**: `simulate` with `enable_autodiff=True` and BDF
- **Status**: known limitation
- **What works**: on the propulsion unit with a closed thrust loop, gradients
  within 3e-4 of finite differences on runs of up to 20 s, and on an 8 s
  discharge at `rtol=1e-8` and at the default tolerances; the gradients of
  its battery and motor currents at 8.5, 17.25 and 20 s match finite
  differences to 1e-3; its battery voltage's gradient matches them to 3e-4
  at 8 s with `rtol=1e-9`, `atol=1e-11`, with or without a 1 s
  `max_major_step_length`, and at 32 s with `rtol=1e-8`, with or without one
  (`test/acausal/test_electric_propulsion_unit.py`:
  `test_gradients_of_the_currents_match_finite_differences`,
  `test_the_voltage_gradient_holds_at_tight_tolerances_and_long_runs`)
- **What doesn't**: no other network is held by a test; at the default
  tolerances, on the battery-pack thermal example's eight-cell network
  (`docs/examples/battery_pack_thermal.ipynb`, its §6 objective), `jax.grad`
  is 0.6 % to 3.1 % from a central difference at three points of its
  optimisation, of the same sign; no error is raised
- **Workaround**: check against a finite difference

### `Battery` with tabulated resistances does not compile

- **Area**: `electrical.Battery` with `R`, `Rp`, `Cp` given against `SOC_v`
- **Status**: known limitation
- **What works**: scalar `R`, `Rp`, `Cp`
- **What doesn't**: compiling a network with the tabulated form raises (the
  three tables declare `SOC_v` three times)
- **Workaround**: scalar resistances and capacitance

### `Battery` starting values and state of charge

- **Area**: `electrical.Battery`, `battery.BatteryCellECM`
- **Status**: known limitation
- **What works**: `electrical.Battery` reads its series-resistance drop at
  `t = 0` and keeps its state of charge's start, with `initial_soc_fixed`
  set or not; `BatteryCellECM` reads it too, with `initial_v_rc_fixed` set
  or not (`test/acausal/test_battery_start_under_load.py`)
- **What doesn't**: `Battery` does not bound its state of charge: it runs
  below 0 and above 1 while the open-circuit table holds its end values. No
  acausal component clamps a state (the causal `BatteryCell` block does stop
  its own at 0 and 1)
- **Workaround**: watch the `soc` output and stop the run where it must end
  at empty; read `AcausalSystem.chosen_starts` to see what the compiler held

### An ideal source straight across a capacitor, or a speed source driven by an input, does not compile

- **Area**: `AcausalCompiler`, `electrical.VoltageSource`,
  `rotational.SpeedSource`, `translational.SpeedSource`
- **Status**: known limitation
- **What works**: a network compiles and starts alike in every `connect()`
  order and link direction: a current source charging a capacitor, with or
  without a `CurrentSensor` in series
  (`test/acausal/test_current_source_loop.py`), the integrated motor
  (`test/acausal/test_an_integrated_motor_in_other_orders.py`), and a speed
  source whose speed is a parameter, relative to a fixed flange or absolute
  (`test/acausal/test_a_prescribed_speed_in_any_order.py`)
- **What doesn't**: an ideal `VoltageSource` wired straight across a
  `Capacitor` raises `AcausalCompilerError` ("equation RHS has no
  functions"), or `AcausalModelError` with its voltage from an input, in
  each order; a `SpeedSource` with `enable_speed_port=True` on an inertia
  or a mass raises `AcausalModelError` in each order, naming the input whose
  derivative its load would need
  (`test/acausal/test_a_prescribed_speed_in_any_order.py`)
- **Workaround**: a resistance in series between the voltage source and
  the capacitor; for a speed from a signal, none tested

### An acausal network numbers its ports in the order it is listed in

- **Area**: `AcausalCompiler`
- **Status**: known limitation
- **What works**: a network made the same way reruns bit for bit, in one
  process and across processes under any hash seed
  (`test/determinism/test_an_rc_network_reruns_the_same_bits.py`); listed
  in another order, or with a link drawn from its other end, an RC network,
  the lowpass document and the integrated motor run the same bits, their
  nodes, equations and unknowns ordered by their parts' and ports' names
  (`test/determinism/test_an_acausal_network_runs_the_same_bits_in_any_order.py`,
  `test/acausal/test_an_integrated_motor_in_other_orders.py`)
- **What doesn't**: the compiled system's input and output ports are
  numbered in the order their parts were first connected, so the same
  network listed in another order can give a port another index
- **Workaround**: find a port by its symbol (`insym_to_portid`,
  `outsym_to_portid`), not by its index

### Faults, runtime assurance and library parts — scope

- **Area**: `Fault`, `simulate_faults`, `check_safe_state`,
  `RuntimeAssurance`, `ReferenceSubdiagram` versions, `moved_parts`
- **Status**: partial
- **What works**: six fault kinds from a time or a trigger, one batch of
  scenarios, deadlines checked (`test/library/test_faults.py`); a
  margin-and-hysteresis switch to a fallback with its takeovers
  (`test/library/test_runtime_assurance.py`); numbered part versions,
  pins, and the parts a run used with those that moved since
  (`test/library/test_reference_subdiagram.py`)
- **What doesn't**: `check_safe_state` reads the recorded grid, so its
  times have the grid's resolution (members are resampled onto the first
  member's grid without fixed-interval results options); a guard whose
  input jumps at another block's event is not tested again at that
  instant, so a `Relay` fed by a `Fault` (or by any block's mode switch)
  does not switch; `RuntimeAssurance` uses a margin on `h`, not a
  look-ahead; a part's fingerprint covers its constructor's own code, not
  the functions it calls, and compares within one Python version; a
  signal derived from a `Comparator` that also feeds a sampling block and
  is itself recorded is not located in time
- **Workaround**: sample a faulted signal with a `ZeroOrderHold` before a
  `Relay`; register a part again when a function it calls changes

### Kalman filter outputs — scope

- **Area**: `enable_output_innovation`, `enable_output_state_covariance`,
  `enable_validity`, `innovation_consistency`
- **Status**: partial
- **What works**: on `KalmanFilter`, `ExtendedKalmanFilter`,
  `UnscentedKalmanFilter` and `AugmentedStateEKF`
  (`test/library/test_filter_consistency.py`,
  `test/library/test_filter_validity.py`)
- **What doesn't**: `InfiniteHorizonKalmanFilter` has neither the
  outputs nor the validity input (it refuses them)
- **Workaround**: use `KalmanFilter` with the same matrices

### Linear MPC — bounds at the samples

- **Area**: `LinearDiscreteTimeMPC(lbx=, ubx=, lby=, uby=, slack_weight=)`
- **Status**: partial
- **What works**: per-channel input bounds, state and output bounds on
  the predicted samples and soft constraints, held in closed loop on a
  model that is the plant (`test/library/test_linear_mpc_bounds.py`)
- **What doesn't**: the bounds hold at the predicted samples only: a
  continuous plant, or a plant the model does not match, can pass a
  bound between samples; OSQP meets constraints to its `eps_abs` (1e-3
  unless `osqp_settings` tightens it); the solve log's times are
  wall-clock, kept on the host and not in the results; the stage cost
  penalizes the input itself, not its distance from a steady-state
  input, so a plant that needs a nonzero steady input settles short of a
  reference unless the input weight is small
- **Workaround**: tighten a state bound by the margin the plant needs
  between samples; discretize the model by zero-order hold at the MPC
  rate

### Model-based feedforward — a linear model's inverse

- **Area**: `ModelInverseFeedforward`, `SmoothTrajectory`
- **Status**: partial
- **What works**: the exact inverse of a SISO linear model with stable
  zeros tracks a smooth move without feedback to 1e-6; feedforward
  leaves the loop margins unchanged to 1e-9; a non-minimum-phase zero is
  refused and named (`test/library/test_model_feedforward.py`)
- **What doesn't**: SISO linear models only: a nonlinearity outside the
  model is left to the feedback (on a motor with quadratic drag, a model
  linearized at the move's mean speed cuts the tracking error 5.6 times,
  where the motor's exact nonlinear inverse cut it 7.3 times); the
  non-minimum-phase part of a model is not split off and inverted
  approximately; `SmoothTrajectory` is a point-to-point polynomial move
  only
- **Workaround**: write the plant's nonlinear inverse as a
  `FeedthroughBlock` fed by `SmoothTrajectory`'s derivatives

### Precision is process-wide while `simulate` runs

- **Area**: `SimulatorOptions(precision=...)`
- **Status**: known limitation
- **What works**: `precision="float32"` or `"float64"` runs the call at
  that precision and restores the previous setting afterwards
- **What doesn't**: the setting is JAX's process-wide `jax_enable_x64`
  flag, not scoped to the call: another thread running JAX, or a second
  `simulate` at a different precision, sees it change
- **Workaround**: run simulations at different precisions one after
  another, or in separate processes

### Backends

- **Area**: `MathDispatcher` backend coverage (DEC-030)
- **Status**: partial
- **What works**: JAX (primary) and NumPy (fallback). `numpy_api as
  npa` dispatches both transparently.
- **What doesn't**: the PyTorch backend is partial — it covers ML
  block wrappers but is not a full simulation backend. CasADi / Numba
  backends are explicitly not planned.

### Determinism across hardware

- **Area**: bit-exact reproducibility across CPU / GPU / TPU
- **Status**: partial
- **What works**: bit-exact reproducibility for a given seed, inputs,
  and tolerance settings on the same hardware
- **What doesn't**: cross-hardware determinism (CPU vs GPU vs TPU) is
  a goal but not guaranteed, and the deviations are not yet
  systematically documented

### Provenance fingerprint — digest algorithm

- **Area**: `ProvenanceManifest.system["hash"]`
- **Status**: known limitation
- **What works**: the fingerprint is a handle over the canonical bytes of
  a JSON document of block types and parameter values, the same byte form
  Jaxterity and Jaxility hash with (`test/simulation/canonical_hash_vectors.json`);
  manifests written before it still load and the old form can be recomputed
- **What doesn't**: the digest is BLAKE2b-256 (`hashlib`), not the BLAKE3
  the rest of the stack uses and this package now depends on (block seeds
  use it); the bytes under the two are identical, so moving the
  fingerprint to BLAKE3 is a one-constant change that moves every
  `system["hash"]`. `config_hash` still hashes the older tagged
  canonicalisation (`canonicalize_for_hash`) with SHA-256.
- **Workaround**: hash `system_fingerprint_document(system)` with
  `canonical_handle(..., algorithm="blake3")`

### Notable absences

- **Area**: legacy "missing capability" list
- **Status**: most items shipped
- **Note**: ONNX (`ONNX` + JAX-native `ONNXJax`, T-023), LQG
  (`LinearQuadraticGaussian`, T-109), distributed ensemble
  (`simulate_distributed`, T-021), lazy/on-demand results
  (`LazyResults`, T-108 + T-015a), and per-signal native-timestamp
  recording (T-013a) have all shipped. A `jaxonnxruntime`
  op-coverage gap on quantised models remains (T-023b).

### Documentation

- **Area**: user-facing tutorials and reference
- **Status**: partial
- **What works**: README quickstart, MkDocs site at `docs/`, ~80
  example notebooks under `docs/examples/`
- **What doesn't**: docs for several recently-shipped surfaces lag
  the code (e.g. `implicit_solver` has no docs page and the
  `pinn_across_stacks` tutorial series is not yet wired into the
  MkDocs nav); the Wave-2 tutorial roadmap is in progress

---

## Out of scope (intentional, not gaps)

These are things we are explicitly **not** building. If you need them,
Jaxonomy may not be the right tool.

- **Robotics-specific abstractions.** Rigid-body kinematics, URDF
  import, actuator-with-friction models, contact-rich simulation —
  these belong in a separate planned layer (Jaxterity). Jaxonomy stays
  general-purpose. See `AGENTS/CONTEXT.md` "What Jaxonomy is NOT" and
  "When modifying Jaxonomy".
- **Cloud-hosted simulation platform.** No web UI, no collaborative
  editing, no project server, no cloud ensemble HPC. Those are
  platform features outside Jaxonomy's scope (DEC-018).
- **Embedded deployment / codegen.** Embedded codegen (C, FPGA, Arm)
  lives in a separate downstream library. Two integration paths are
  documented (MISRA-compliant C from discrete logic blocks; XLA + the
  TensorFlow C API), but Jaxonomy itself does not own the codegen
  pipeline. See `AGENTS/DECISIONS.md` DEC-019.
- **Pure ODE solver.** If you only need to integrate an ODE, use
  Diffrax directly. Jaxonomy adds block-diagram composition, hybrid
  dynamics, event handling, state machines, and acausal modelling on
  top.
- **Fully implicit DAE solver.** Mass-matrix semi-explicit DAEs are
  supported by BDF; fully implicit DAEs are explicitly rejected per
  DEC-027.
- **Real-time collaborative editing, version history, project
  permissions, requirements traceability.** Platform features outside
  scope per DEC-018.
- **Classical-PDE PINNs and neural-operator *field* surrogates**
  (spatial collocation of `u(x, t)`; Burgers / Navier–Stokes /
  heat-equation neural fields). Use DeepXDE, NVIDIA PhysicsNeMo, or
  Neuromancer. Jaxonomy covers the *dynamical-system* side instead:
  physics-informed residual learning on ODEs / DAEs (Neural ODE, SINDy,
  UDE, Neural DAE); reduced-order modeling of ODE/DAE systems (linear
  MOR, POD–Galerkin/DEIM, DMD/DMDc/ERA, Koopman/eDMD — `jaxonomy.library.rom`);
  and statistical surrogates of input→output maps (Gaussian process,
  polynomial chaos, RBF). A spatially *discretized* PDE (method of lines)
  is a large ODE and **can** be reduced with POD–DEIM here. See
  `docs/scope/rom.md` and `docs/scope/pinn.md` for the in/out boundary.
- **Large-scale Krylov/moment-matching linear MOR (IRKA) and
  trajectory-piecewise-linear (TPWL) ROM.** The linear-MOR path is
  SVD/gramian-based (dense Lyapunov solves), which is fine to moderate
  order; Krylov/IRKA for very large sparse LTI systems, and TPWL for
  weakly-nonlinear reduction, are scoped but not yet implemented. Reduce
  in the supported families until a model needs these.

---

## How this file gets updated

- A gap closes only when the corresponding evidence (test or
  benchmark) is committed and passing, and the corresponding row in
  `CLAIMS.md` is updated.
- A gap gets added when someone discovers it. Reporting an
  undocumented gap is a contribution.
- This file is reviewed at every release.
