# State machines in chart form

A `StateMachine` has two forms.

- The **flat form** is the one `StateMachineBuilder` builds: states, prioritised
  exit transitions, and actions on the transitions. In one update every guard
  is tested on the values from before the update, each action string reads
  those same values, and one transition is taken.
- The **chart form**, described here, is opt-in. It adds regions that are
  active together, states inside states with memory of the last child, events,
  junctions, declared data (typed, vector, internal), a wake on an edge of an
  input, an update at the start time, several transitions per update, and
  guards and actions that run in execution order.

A machine is in chart form when it is built from a *chart document*: a plain
dictionary, the same one a model document carries. Nothing about a flat
machine changes: its behaviour, its ports and the bytes of its document are
what they were.

```python
from jaxonomy.library import StateMachine

chart = {
    "version": 1,
    "inputs": ["u"],
    "data": [
        {"name": "n", "dtype": "int32"},
        {"name": "y"},
    ],
    "states": [{"name": "A"}, {"name": "B"}, {"name": "J", "kind": "junction"}],
    "transitions": [
        {"default": True, "dest": "A"},
        {"source": "A", "dest": "J", "guard": "u > 0", "condition_actions": ["n = n + 1"]},
        {"source": "J", "dest": "B", "guard": "n >= 2", "actions": ["y = 10"]},
        {"source": "B", "dest": "A", "guard": "u < 0", "actions": ["y = 0"]},
    ],
    "active_state_outputs": [{"name": "mode", "numbers": {"A": 1, "B": 2}}],
}
block = StateMachine.from_chart(chart, dt=0.1, name="counter")
```

`block` has the input `u` and the outputs `n`, `y` and `mode`. With `u` held
at 1 it is entered at `t = 0`, counts `n = 1` at `t = 0.1` (the path through
`J` fails on `n >= 2`, and the condition action's write stays), and at
`t = 0.2` counts `n = 2`, passes `n >= 2` on the value just written, and
enters `B` with `y = 10`.

## How it runs

One update is one straight line of masked statements. The chart's structure
is walked in Python while the update is traced; every guard is a boolean and
every write is `where(taken, new, old)`. An update is therefore one pure
function of the block's state and inputs: it runs under `jit`, a batch runs
under `vmap`, and a value an action computes from an input is differentiated
through. All guards and actions of the chart are evaluated in every update,
with the ones not taken masked out, so a guard cannot protect a later
expression from being evaluated (`x > 0 and log(x) > 1` evaluates `log(x)`).

Guards and actions are read through a grammar, never run as source text, by
`load_model` and `load_model_strict` alike.

## The document

| key | meaning | default |
|---|---|---|
| `version` | `1` | required |
| `inputs` | the input ports, in order | none |
| `data` | declared data (below) | none |
| `events` | local and output events (below) | none |
| `triggers` | the input edges that wake the chart (below) | none |
| `wake` | `"period"`, `"trigger"`, `"guard"` or `"step"` (below) | by time mode |
| `at_start` | `"enter"` or `"enter_and_test"` (below) | `"enter"` |
| `transitions_per_update` | most passes in one update | `1` (`1000` when woken by guards) |
| `junction_visits` | most visits of one junction on one path | `1` |
| `decomposition` | of the chart's top level: `"exclusive"` or `"parallel"` | `"exclusive"` |
| `states` | the states and junctions (below) | required |
| `transitions` | the transitions, in priority order | none |
| `active_state_outputs` | outputs that number the active state (below) | none |

Inputs, data, events, triggers, states and active-state outputs share one
namespace. A name is an identifier that is not a function of the grammar and
does not start with `chart_` or `unsettled_`. An unknown key anywhere in the
document is refused, naming it.

The block's output ports are, in this order: the data with scope `"output"`,
the output events, the active-state outputs.

### Data

```json
{"name": "n", "scope": "local", "dtype": "uint8", "overflow": "wrap", "initial": 250}
```

- `scope`: `"output"` (a port, the default) or `"local"` (state of the block
  that is not a port: a counter, a flag, a remembered input).
- `dtype`: `bool`, `int8`, `int16`, `int32`, `int64`, `uint8`, `uint16`,
  `uint32`, `float32` or `float64` (the default).
- `initial`: a number, or a rectangular list of numbers for a vector or a
  matrix; it gives the datum its shape. Default `0`.
- `overflow`, for an integer type: `"saturate"` (the default) or `"wrap"`.

Arithmetic is carried in 64 bits: a whole-number datum is read as `int64`, a
real as `float64`. The result is brought to the datum's type when it is
assigned: a real written to an integer datum is rounded to the nearest whole
number, halves away from zero (NaN becomes 0), and a whole number outside
the type's range saturates or wraps as the datum says. A whole number
written to a real datum is widened, and anything written to a `bool` datum
is true when it is not zero. A datum keeps its type and shape for the whole
run, and a value whose shape does not fit is refused when the update is
first traced, naming the action.

An intermediate result is not brought back to the type: `k + 100 - 100` on
an `int8` at 100 gives 100, where arithmetic done in `int8` would saturate
on the way. `int64` data neither saturates nor wraps.

### States

```json
{"name": "Busy", "parent": "Run", "decomposition": "exclusive", "history": true,
 "entry": ["y = 0"], "during": ["k += 1"], "exit": ["send(done)"]}
```

- `parent`: the state this one is inside; none for the top level.
- `decomposition`: how the state's children are active. `"exclusive"` (the
  default): one at a time, chosen by a default transition. `"parallel"`: all
  together; they are *regions*, updated in the order they appear in `states`.
- `history`: on an exclusive state, remember the child that was active when
  the state was last left, and enter that child again when a transition ends
  on the state itself. The first entry takes the default transition.
- `entry`, `during`, `exit`: lists of actions.
- `"kind": "junction"`: a decision point. It has no actions and is never
  active; transitions lead into and out of it.

### Transitions

```json
{"source": "Idle", "dest": "Busy", "trigger": "go", "guard": "u > 0",
 "condition_actions": ["n = 0"], "actions": ["y = 1"]}
```

- `source`, `dest`: a state or a junction. The transitions of one source are
  tried in the order they appear in `transitions`.
- `trigger`: the name of a trigger or of a local event, or a list of them;
  the transition is tried only in an update where one of them is raised.
- `guard`: a test; it must give one true or false value.
- `condition_actions`: run as soon as the trigger and guard pass, before it
  is known whether the path reaches a state.
- `actions`: run when the path has reached a state, after the exit actions
  and before the entry actions.
- `"inner": true`: the source is not left; its active children are, and
  `dest` must be inside it.
- `{"default": true, "parent": "Busy", "dest": "B1"}`: a default transition
  of `Busy` (of the top level without `parent`). Every exclusive state with
  children has at least one; several are tried in order, with guards and
  actions as any transition. `dest` is inside the parent, at any depth.

A transition whose two ends sit in different regions of one parallel state
is refused: regions talk through data and events.

### Guards and actions

A guard is one expression. An action is a line of statements separated by
`;`, each `name = value`, `name[i] = value`, an augmented form (`n += 1`,
`v[i] *= 2`) or `send(event)`.

Expressions: numbers and `True` / `False`; the names of inputs and data;
`+ - * / // % **`; comparisons, chained or not; `and`, `or`, `not`; a
conditional value (`a if test else b`); one element of a vector (`v[i]`,
`m[i, j]`); `active(State)`, true while that state is active; and calls of

`abs`, `min`, `max`, `mod`, `rem`, `sqrt`, `exp`, `log`, `log10`, `sin`,
`cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`,
`floor`, `ceil`, `round`, `fix`, `sign`, `pow`, `hypot`, `all`, `any`.

`mod` and `%` take the sign of the divisor, `rem` that of the dividend;
`round` rounds halves away from zero and `fix` rounds toward zero; `min` and
`max` of one vector reduce it, of several values compare them; `/` is real
division. Division of whole numbers by zero is not defined.

Indices count from 0. An assignment to an element outside the datum writes
nothing; a read outside takes the nearest element.

Anything else is refused when the chart is built, naming the state or
transition and the text: other calls, attributes, strings, slices,
statements other than the ones above, a name the chart does not declare, an
assignment to an input.

### Events

```json
"events": [{"name": "go"},
           {"name": "done", "scope": "output", "form": "pulse"}]
```

`send(go)` raises an event. A **local** event is a flag for the rest of the
update: a transition with `"trigger": "go"` that is tried after the send, in
the same region or in a region later in order, sees it; a transition tried
before the send does not, and the flag is cleared when the next update
begins. With several transitions per update the flag lasts through the
update's later passes.

An **output** event is an output port of the block, a boolean:

- `"form": "pulse"` (the default): true from the update that sends it until
  the chart's next update.
- `"form": "edge"`: toggles at each update that sends it, so every send is
  one edge of the signal.

Sending an event twice in one update is one send.

### When the chart wakes

`StateMachine.from_chart(chart, dt=...)` runs in discrete time; without `dt`
it runs in zero-crossing time (`time_mode="agnostic"`).

| `wake` | time mode | the chart updates |
|---|---|---|
| `"period"` | discrete | at `t0, t0 + dt, ...` |
| `"trigger"` | discrete | at a sample `t0 + k dt` where a trigger's edge is seen |
| `"trigger"` | agnostic | when a trigger's edge is located in time |
| `"guard"` | agnostic | when a transition can be taken, located as a zero crossing |
| `"step"` | agnostic | at the start of every major step of the run |

`wake` defaults to `"trigger"` when the chart lists triggers, else to
`"period"` in discrete time and `"guard"` in zero-crossing time.

```json
"triggers": [{"name": "tick", "input": "clk", "edge": "rising"}]
```

With `"step"` the chart has no period of its own: it updates once at the
start of every major step the run takes, the first at the start time. A
major step is the span between two events of the model (a timed update of
another block, a located zero crossing, the end of the run) or
`max_major_step_length`; the ODE solver's own steps inside one are not
counted. The result therefore depends on the step sequence of the run: bound
it with `max_major_step_length`.

A trigger watches one input: `"rising"` (from not positive to positive),
`"falling"` or `"either"`. In an update the trigger that woke the chart is
raised, and a transition names it under `trigger` to be taken on that edge
only. Sampled at a period, each trigger compares the input with its last
sample, taken as not positive before the first; two triggers whose edges
fall on one sample are raised together in one update. Located in time, each
edge is its own update, and an input that starts positive gives no edge at
the start.

A call from another chart is an output event with `"form": "edge"` wired to
a trigger with `"edge": "either"`: each send wakes the called chart once.

**At the start.** A chart is entered at its first update: the default
transitions are taken and the entry actions run, on the inputs of that
instant. For a chart woken by its period that is the start time; for a chart
woken by triggers, the first edge. Before it, the outputs hold their
`initial` values and no state is active. With `"at_start": "enter"` the
exits of the states entered are first tested at the next update; with
`"enter_and_test"` they are tested in the first update too. A chart woken by
its guards is entered at the start time and tests its exits there.

**Between updates** the outputs hold. An update reads the inputs of its
instant and the outputs show the new values at that instant.

### One update

1. Local events are cleared, and the triggers that woke the chart are raised.
2. If the chart is not yet entered, it is entered.
3. The chart is tested from the top. For an active state, in this order:
   its transitions (not inner), in order; if none is taken, its `during`
   actions, then its inner transitions, then its active children: the one
   active child of an exclusive state, or every region of a parallel state in
   order. A state entered in this pass is not tested in it.
4. Taking a transition: the states being left run their `exit` actions,
   innermost first (the regions of a parallel state last to first); then the
   `actions` of each segment of the path, in order; then the states being
   entered run their `entry` actions, outermost first, each followed by its
   default (or remembered) children, the regions of a parallel state in
   order. A transition leaves every state up to, but not including, the
   lowest state that holds both of its ends, so one from a state to itself,
   or to a state that holds it, leaves and enters that state again.
5. A path through junctions is searched in order, backing up from a junction
   whose exits all fail to try the next segment; the condition actions that
   ran on the way stay. A junction with no exit ends the search with no
   transition taken, and the state goes on to its `during` actions. A
   segment that would bring the path to a junction more than
   `junction_visits` times is not tried; a chart whose junctions form a loop
   must state the bound.
6. With `transitions_per_update` above 1 the test is repeated while the pass
   before took a transition, up to that many passes. Only the first pass runs
   `during` actions.
7. Output events and active-state outputs take their values.

Every statement sees the writes of the statements before it in the update.

A chart woken by its guards has no `during` actions (nothing runs between
its transitions). It takes up to `transitions_per_update` passes at one
instant; if a transition can still be taken after that the run raises an
error naming the chart, as a flat machine does for guards that hold all
around a loop.

### The active state as a number

```json
"active_state_outputs": [
  {"name": "mode", "numbers": {"Idle": 0, "Run": 5}},
  {"name": "sub", "of": "Run", "numbers": {"R1": 1, "R2": 2}, "inactive": -1}
]
```

Each is an `int32` output: the number given to the active child of the
exclusive state `of` (of the top level without it), or `inactive` (default
`0`) while none is active. Every child is given a number.

## In a model document

A chart-form machine is a `core.StateMachine` node whose definition under
`state_machines` holds the chart document under `chart`, with empty `nodes`
and `links`. The node's `inputs` and `outputs` are the chart's ports, its
`time_mode` is `"discrete"` or `"agnostic"`, and `dt` is in its parameters
in discrete time. `convert` writes it, `load_model` and `load_model_strict`
read it, and the document exports to itself. A flat machine's definition has
no `chart` key.

## What it does not do

- An update at each of the ODE solver's own accepted steps: `"wake": "step"`
  updates at the run's major steps, which hold one or more of those.
- Time in a guard: connect a `Clock` to an input.
- A send that runs the receiving states at once: an event is seen by what is
  tried after it in the update.
- A transition between two regions of one parallel state.
- Fixed-point, enumerated and structured data; arithmetic that saturates at
  every operation.
- Coverage recording, `check_structure` and `exit_transitions`, which read a
  flat machine's transition table.
- `StateMachineBuilder` builds flat machines; a chart is written as its
  document.

The semantics above were worked out on paper for each test in
`test/library/test_state_chart.py`; no chart has been checked against an
independent implementation.
