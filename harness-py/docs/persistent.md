# Persistent mode

Persistent mode gives the agent a deadline and a dollar budget instead of a fixed number of turns. One
call becomes one long run. The run ends when the model calls `finish`, when the deadline passes, or when
the budget is spent. The call returns when the run ends.

```python
from strands_harness import create_harness

create_harness(persistent=True)                                   # up to 24 hours, no dollar limit
create_harness(persistent={"deadline": "6h", "budget_usd": 20})   # 6 hours or $20, whichever comes first
create_harness(persistent={"deadline": "2027-01-04T09:00:00Z"})   # a fixed end time
```

Pass a `Persistent` instance when you want to read, steer or extend the run:

```python
from strands_harness.plugins import Persistent

persistent = Persistent(deadline="6h", budget_usd=20)
agent = create_harness(persistent=persistent)
agent("Reproduce the benchmark in ./bench, then try to beat its best score")
report = persistent.report(agent)
print(report.status, report.spent_usd, report.summary)
```

## What the harness does

- **It keeps the model going.** When the model ends a turn before it calls `finish`, the harness resumes it
  with a short message: the time left, the money spent, and what to do next.
- **It stops on time.** Before each model call, the harness checks the deadline and the budget. When one
  is spent, it ends the turn without the model call. This also works in the middle of a long chain of
  tool calls.
- **It shows the clock.** Before each model call, a reminder shows the time left and the money spent. The
  `clock` tool returns the same information when the model asks for it.
- **It waits without tokens.** The `wait` tool pauses with no model calls, for example until a job is
  due to end. A wait never runs past the deadline, and a message from the user ends it early.
- **It asks for a wrap-up.** Near the end, the reminders and resumes tell the model to start no new work
  and to call `finish` with what is done, what is not, and where the results are. This starts at
  `wrap_up` before the deadline (by default a tenth of the run, at most one hour), or at 90% of the
  budget.

## Settings

| Setting | Default | What it does |
|---|---|---|
| `deadline` | `"24h"` | How long a run may take, from its start: seconds or a string such as `"45m"` or `"1h30m"`. A `datetime` with a time zone, or an ISO string such as `"2027-01-04T09:00:00Z"`, is a fixed end. |
| `budget_usd` | `None` | The most a run may spend, estimated from token usage at list prices, nested and auxiliary model calls included. Needs Python 3.11 or later and `pip install 'strands-agents[cost-estimator]'`. |
| `prices` | `()` | `ModelPrice` records that take precedence over the list prices. |
| `wrap_up` | a tenth of the run, at most 1 hour | How long before the deadline the model is told to wrap up. |
| `max_idle_turns` | `3` | Turns in a row that may end with no tool call before the run ends as `"stalled"`. |

The budget fails closed. When a model has no list price, the run ends at the next model call with a
message that names the model. Give its price in `prices` to run it under a budget.

## Steering and extending a run

From another thread, `persistent.send(agent, "Use the newer data set.")` gives the running agent a
message. The message arrives with the next tool result, ends a `wait` early, or comes with the next
resume. `persistent.extend(agent, "2h")` moves the deadline later.

## How a run ends

`persistent.report(agent)` returns a `PersistentReport`. Its `status` is one of these values:

| Status | Why the run ended |
|---|---|
| `finished` | The model called `finish`. `summary` holds what it passed. |
| `deadline` | The deadline passed. |
| `budget` | The budget is spent, or a model has no price. |
| `stalled` | `max_idle_turns` turns in a row ended with no tool call. |
| `cancelled` | The call was cancelled. |
| `stopped` | The agent stopped for another reason, such as an error or a request limit. |

An interrupt, such as an approval request from `interventions`, pauses the run. The run continues
when the caller answers the interrupt.

## State and sessions

The run is kept in `agent.state`. With a session, a restored agent keeps the deadline and the spend of
its run, so the next call continues the same run.

## Limits

- The checks run before each model call. A tool call that runs past the deadline is not stopped. The
  run ends at the next model call.
- A `subagent` delegate does not get persistent mode. Its model calls count toward the budget, and the
  parent checks the deadline when the delegate returns.
- The spend is an estimate from list prices, not a bill.
