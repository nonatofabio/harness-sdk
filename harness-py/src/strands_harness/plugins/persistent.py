"""Persistent: keep the agent on its task until it calls ``finish``, its deadline passes, or its budget is spent.

One call becomes one long run. When the model ends a turn before it calls ``finish``, the plugin resumes it
with the time and money left. Before each model call it checks the deadline and the dollar budget and ends
the turn when either is spent, so a run stops on time even inside a long tool chain. The model gets three
tools: ``clock`` reports the time and money left, ``wait`` pauses without model calls (until a job is due or
a message arrives), and ``finish`` ends the run with its summary. A reminder before each model call shows the
time and money left, so the model can pace its work.

The run is kept in ``agent.state``, so a restored session keeps its deadline and its spend.
"""

from __future__ import annotations

import asyncio
import math
import re
import threading
import time
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal

from strands.hooks import AfterInvocationEvent, AfterToolCallEvent, BeforeInvocationEvent, BeforeModelCallEvent
from strands.plugins import Plugin
from strands.tools.decorator import tool
from strands.types.tools import ToolContext
from strands.vended_plugins.context_injector import ContextInjector, InjectionContext

if TYPE_CHECKING:
    from strands import Agent
    from strands.agent.invocation_context import InvocationContext
    from strands.vended_plugins.cost_estimator import ModelPrice

PersistentStatus = Literal["running", "finished", "deadline", "budget", "stalled", "cancelled", "stopped"]
"""Where a run is. Every value except ``"running"`` is an end: ``"finished"`` (the model called ``finish``),
``"deadline"``, ``"budget"``, ``"stalled"`` (turns in a row ended with no tool call), ``"cancelled"``, and
``"stopped"`` (the agent stopped for another reason, such as an error or a request limit)."""

_STATE_KEY = "persistent"
_DEFAULT_NAME = "strands:persistent"
_DURATION_PART = re.compile(r"(\d+(?:\.\d+)?)([smhd])")
_UNIT_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400}
_RESUMABLE_STOP_REASONS = frozenset({"end_turn", "max_tokens", "stop_sequence"})
_WRAP_UP_SHARE = 0.1
_WRAP_UP_MAX_SECONDS = 3600.0
_BUDGET_WRAP_UP_SHARE = 0.9
_WAIT_POLL_SECONDS = 1.0


def _now() -> float:
    return time.time()


def _iso(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _span(seconds: float) -> str:
    seconds = max(int(seconds), 0)
    days, rest = divmod(seconds, 86400)
    hours, rest = divmod(rest, 3600)
    minutes, secs = divmod(rest, 60)
    if days:
        return f"{days}d {hours}h"
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def parse_duration(value: float | str, name: str = "duration") -> float:
    """Seconds in ``value``: a positive number of seconds, or a string such as ``"90s"``, ``"1h30m"`` or ``"2d"``.

    Raises:
        ValueError: If ``value`` is not a positive, finite duration.
    """
    seconds: float | None = None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        seconds = float(value)
    elif isinstance(value, str):
        text = value.strip().lower().replace(" ", "")
        parts = _DURATION_PART.findall(text)
        if parts and "".join(number + unit for number, unit in parts) == text:
            seconds = sum(float(number) * _UNIT_SECONDS[unit] for number, unit in parts)
    if seconds is None or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(
            f'{name} must be a positive number of seconds or a duration such as "45m" or "24h", got {value!r}.'
        )
    return seconds


def _deadline_setting(value: float | str | datetime) -> tuple[float | None, float | None]:
    """``(seconds, None)`` for a duration counted from the start of a run, ``(None, timestamp)`` for a fixed time."""
    if isinstance(value, str):
        try:
            return parse_duration(value, "deadline"), None
        except ValueError:
            try:
                value = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
            except ValueError:
                raise ValueError(
                    f'deadline must be a duration such as "24h" or a time such as "2027-01-04T09:00:00Z", '
                    f"got {value!r}."
                ) from None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise ValueError(f"deadline must carry a time zone, such as 2027-01-04T09:00:00Z, got {value!r}.")
        return None, value.timestamp()
    return parse_duration(value, "deadline"), None


@dataclass(frozen=True)
class PersistentReport:
    """The latest run of an agent, read with :meth:`Persistent.report`.

    Attributes:
        status: Where the run is; ``"running"`` until it ends.
        detail: Why the run ended, in words, or ``None`` while it runs.
        summary: What the model passed to ``finish``, if it did.
        started_at: When the run started.
        deadline: When the run must end.
        ended_at: When the run ended, or ``None`` while it runs.
        spent_usd: The estimated spend of the run, or ``None`` when it has no budget.
        budget_usd: The dollar budget of the run, or ``None`` for none.
    """

    status: PersistentStatus
    detail: str | None
    summary: str | None
    started_at: datetime
    deadline: datetime
    ended_at: datetime | None
    spent_usd: float | None
    budget_usd: float | None


class Persistent(Plugin):
    """Keeps the agent working until it calls ``finish``, its deadline passes, or its dollar budget is spent.

    The run starts with the agent's next call and ends inside it, so ``agent("task")`` returns only when the
    run ends. Read the outcome with :meth:`report`. From another thread, :meth:`send` gives the running agent a
    message and :meth:`extend` moves its deadline. Run state is per agent, in ``agent.state``.

    Args:
        deadline: How long a run may take, counted from its start: seconds, or a string such as ``"45m"`` or
            ``"24h"``. A ``datetime`` with a time zone, or an ISO string such as ``"2027-01-04T09:00:00Z"``, is a
            fixed end instead. Defaults to ``"24h"``.
        budget_usd: The most a run may spend, estimated from token usage at list prices, nested and auxiliary
            model calls included. Needs ``pip install 'strands-agents[cost-estimator]'``. A model with no list
            price ends the run, so pass its price in ``prices``. Defaults to ``None`` (no dollar limit).
        prices: Prices that take precedence over the list prices, as the SDK's ``ModelPrice`` records.
        wrap_up: How long before the deadline the model is told to wrap up: seconds or a duration string.
            Defaults to a tenth of the run, at most one hour. The model is also told to wrap up at 90% of
            the budget.
        max_idle_turns: Turns in a row that may end with no tool call before the run ends as ``"stalled"``.
            Defaults to 3.
        name: Plugin name. Defaults to ``"strands:persistent"``.
        state_key: Agent-state key the run is kept under. Defaults to ``"persistent"``.
    """

    def __init__(
        self,
        *,
        deadline: float | str | datetime = "24h",
        budget_usd: float | None = None,
        prices: Sequence[ModelPrice] = (),
        wrap_up: float | str | None = None,
        max_idle_turns: int = 3,
        name: str = _DEFAULT_NAME,
        state_key: str = _STATE_KEY,
    ) -> None:
        self._duration, self._fixed_deadline = _deadline_setting(deadline)
        if budget_usd is not None and (
            isinstance(budget_usd, bool)
            or not isinstance(budget_usd, (int, float))
            or not math.isfinite(budget_usd)
            or budget_usd <= 0
        ):
            raise ValueError(f"budget_usd must be a positive number of dollars, got {budget_usd!r}.")
        if isinstance(max_idle_turns, bool) or not isinstance(max_idle_turns, int) or max_idle_turns < 1:
            raise ValueError(f"max_idle_turns must be a whole number of at least 1, got {max_idle_turns!r}.")
        self._budget_usd = None if budget_usd is None else float(budget_usd)
        self._estimator = None
        if self._budget_usd is not None:
            # Kept lazy: the estimator needs the optional genai-prices package, and only a budget uses it.
            from strands.vended_plugins.cost_estimator import GenAIPricesEstimator

            self._estimator = GenAIPricesEstimator(prices=prices)
        self._wrap_up = None if wrap_up is None else parse_duration(wrap_up, "wrap_up")
        self._max_idle_turns = max_idle_turns
        self._name = name
        self._state_key = state_key
        self._lock = threading.RLock()
        # The request each agent's run is in, to tell a resumed pass (same request) from a new call.
        self._requests: weakref.WeakKeyDictionary[Agent, Any] = weakref.WeakKeyDictionary()
        super().__init__()

    @property
    def name(self) -> str:
        return self._name

    def init_agent(self, agent: Agent) -> None:
        """Register the hooks and the reminder. The ``clock``, ``wait`` and ``finish`` tools are auto-registered."""
        agent.add_hook(self._before_invocation, BeforeInvocationEvent)
        agent.add_hook(self._before_model_call, BeforeModelCallEvent)
        agent.add_hook(self._after_tool_call, AfterToolCallEvent)
        agent.add_hook(self._after_invocation, AfterInvocationEvent)
        ContextInjector(self._render_reminder, name=f"{self._name}:clock", trigger="everyTurn").init_agent(agent)

    def report(self, agent: Agent) -> PersistentReport | None:
        """The latest run of ``agent``, or ``None`` if it has had none."""
        run = agent.state.get(self._state_key)
        if not run:
            return None
        return PersistentReport(
            status=run["status"],
            detail=run["detail"],
            summary=run["summary"],
            started_at=datetime.fromtimestamp(run["started_at"], timezone.utc),
            deadline=datetime.fromtimestamp(run["deadline"], timezone.utc),
            ended_at=None if run["ended_at"] is None else datetime.fromtimestamp(run["ended_at"], timezone.utc),
            spent_usd=run["spent_usd"] if run["budget_usd"] is not None else None,
            budget_usd=run["budget_usd"],
        )

    def send(self, agent: Agent, message: str) -> None:
        """Give the running agent a message. It arrives with the next tool result, a ``wait``, or the next resume.

        Raises:
            RuntimeError: If ``agent`` has no running run.
        """
        with self._lock:
            run = self._running(agent)
            run["inbox"].append({"at": _now(), "text": str(message)})
            agent.state.set(self._state_key, run)

    def extend(self, agent: Agent, duration: float | str) -> None:
        """Move the deadline of the running run later by ``duration`` (seconds, or a string such as ``"2h"``).

        Raises:
            RuntimeError: If ``agent`` has no running run.
        """
        seconds = parse_duration(duration)
        with self._lock:
            run = self._running(agent)
            run["deadline"] += seconds
            agent.state.set(self._state_key, run)

    def _running(self, agent: Agent) -> dict[str, Any]:
        run = agent.state.get(self._state_key)
        if not run or run["status"] != "running":
            raise RuntimeError(f"{self._name}: the agent has no running run.")
        return run

    def _new_run(self) -> dict[str, Any]:
        start = _now()
        deadline = self._fixed_deadline if self._fixed_deadline is not None else start + (self._duration or 0)
        wrap_up = self._wrap_up
        if wrap_up is None:
            wrap_up = min(max(deadline - start, 0) * _WRAP_UP_SHARE, _WRAP_UP_MAX_SECONDS)
        return {
            "status": "running",
            "detail": None,
            "summary": None,
            "started_at": start,
            "deadline": deadline,
            "wrap_up_seconds": wrap_up,
            "ended_at": None,
            "budget_usd": self._budget_usd,
            "spent_usd": 0.0,
            "spent_before_usd": 0.0,
            "unpriced": [],
            "tool_calls": 0,
            "turn_start_tool_calls": 0,
            "idle_turns": 0,
            "inbox": [],
        }

    def _end(self, run: dict[str, Any], status: PersistentStatus, detail: str) -> None:
        run.update(status=status, detail=detail, ended_at=_now())

    def _update_spend(self, run: dict[str, Any], request: InvocationContext | None) -> None:
        if self._estimator is None or request is None:
            return
        estimate = self._estimator.estimate(request)
        if estimate.total_usd is None:
            run["unpriced"] = sorted({str(model.model_id) for model in estimate.unpriced})
            return
        run["spent_usd"] = run["spent_before_usd"] + estimate.total_usd

    def _limit_reached(self, run: dict[str, Any]) -> tuple[PersistentStatus, str] | None:
        if _now() >= run["deadline"]:
            return "deadline", f"the deadline {_iso(run['deadline'])} passed"
        if run["budget_usd"] is None:
            return None
        if run["unpriced"]:
            return "budget", (
                f"the budget cannot be checked: no price for {', '.join(run['unpriced'])}. "
                "Pass prices=[ModelPrice(...)] for it."
            )
        if run["spent_usd"] >= run["budget_usd"]:
            return "budget", f"${run['spent_usd']:.2f} of the ${run['budget_usd']:.2f} budget is spent"
        return None

    def _clock_line(self, run: dict[str, Any]) -> str:
        now = _now()
        line = f"Time: {_iso(now)}. {_span(run['deadline'] - now)} left until the deadline {_iso(run['deadline'])}."
        if run["budget_usd"] is not None:
            share = run["spent_usd"] / run["budget_usd"]
            line += f" Spent ${run['spent_usd']:.2f} of the ${run['budget_usd']:.2f} budget ({share:.0%})."
        return line

    def _advice(self, run: dict[str, Any]) -> str:
        late = run["deadline"] - _now() <= run["wrap_up_seconds"]
        spent = run["budget_usd"] is not None and run["spent_usd"] >= _BUDGET_WRAP_UP_SHARE * run["budget_usd"]
        if late or spent:
            return (
                "Wrap up now: start no new work, complete what is open, and call finish with what is done, "
                "what is not, and where the results are."
            )
        return (
            "Keep working until the task is done or you are told to wrap up, and decide for yourself instead of "
            "asking the user. To wait for a job or a message, call wait. When the task is done, call finish."
        )

    @staticmethod
    def _messages(inbox: list[dict[str, Any]]) -> str:
        return "\n\n".join(f"Message from the user ({_iso(item['at'])}):\n{item['text']}" for item in inbox)

    def _take_inbox(self, agent: Agent) -> list[dict[str, Any]]:
        with self._lock:
            run = agent.state.get(self._state_key)
            if not run or not run["inbox"]:
                return []
            inbox, run["inbox"] = run["inbox"], []
            agent.state.set(self._state_key, run)
            return inbox

    def _before_invocation(self, event: BeforeInvocationEvent) -> None:
        agent = event.agent
        with self._lock:
            run = agent.state.get(self._state_key)
            if not run or run["status"] != "running":
                run = self._new_run()
            if self._requests.get(agent) is not event.invocation_context:
                # A new call continues the spend of the run from where the previous call left it.
                self._requests[agent] = event.invocation_context
                run["spent_before_usd"] = run["spent_usd"]
            run["turn_start_tool_calls"] = run["tool_calls"]
            agent.state.set(self._state_key, run)

    def _before_model_call(self, event: BeforeModelCallEvent) -> None:
        agent = event.agent
        with self._lock:
            run = agent.state.get(self._state_key)
            if not run or run["status"] != "running":
                return
            self._update_spend(run, event.invocation_context)
            reached = self._limit_reached(run)
            if reached is not None:
                self._end(run, *reached)
            agent.state.set(self._state_key, run)
        if reached is not None:
            event.cancel = f"[persistent] Stopped: {reached[1]}."

    def _after_tool_call(self, event: AfterToolCallEvent) -> None:
        agent = event.agent
        with self._lock:
            run = agent.state.get(self._state_key)
            if not run or run["status"] != "running":
                return
            run["tool_calls"] += 1
            agent.state.set(self._state_key, run)
        inbox = self._take_inbox(agent)
        if inbox:
            event.result = {**event.result, "content": [*event.result["content"], {"text": self._messages(inbox)}]}

    def _after_invocation(self, event: AfterInvocationEvent) -> None:
        agent = event.agent
        with self._lock:
            run = agent.state.get(self._state_key)
            if not run:
                return
            # Counts the last model call of the pass too, which no later check sees.
            self._update_spend(run, event.invocation_context)
            if run["status"] != "running":
                agent.state.set(self._state_key, run)
                return
            stop_reason = event.result.stop_reason if event.result is not None else None
            if stop_reason == "interrupt":
                # The caller answers the interrupt with its next call, and the run goes on in that call.
                return
            if stop_reason == "cancelled":
                self._end(run, "cancelled", "the call was cancelled")
            elif stop_reason not in _RESUMABLE_STOP_REASONS:
                self._end(run, "stopped", f"the agent stopped ({stop_reason or 'error'})")
            else:
                worked = run["tool_calls"] > run["turn_start_tool_calls"]
                run["idle_turns"] = 0 if worked else run["idle_turns"] + 1
                if run["idle_turns"] >= self._max_idle_turns:
                    self._end(run, "stalled", f"{run['idle_turns']} turns in a row ended with no tool call")
                else:
                    inbox, run["inbox"] = run["inbox"], []
                    parts = [f"[persistent] You ended your turn before calling finish. {self._clock_line(run)}"]
                    parts.append(self._advice(run))
                    if inbox:
                        parts.append(self._messages(inbox))
                    event.resume = "\n\n".join(parts)
            agent.state.set(self._state_key, run)

    def _render_reminder(self, context: InjectionContext) -> str | None:
        run = context.state.get(self._state_key)
        if not run or run["status"] != "running":
            return None
        return f"<system-reminder>\nPersistent run. {self._clock_line(run)}\n{self._advice(run)}\n</system-reminder>"

    @tool(name="clock", context="tool_context")
    def clock(self, tool_context: ToolContext) -> str:
        """Report the time, the time left until the deadline, and the money spent against the budget.

        Call it before you start long work, to check that the work fits in the time and money left.

        Args:
            tool_context: Injected by the framework. Not user-facing.
        """
        run = tool_context.agent.state.get(self._state_key)
        if not run or run["status"] != "running":
            return "No persistent run is active."
        inbox = self._take_inbox(tool_context.agent)
        text = f"{self._clock_line(run)}\n{self._advice(run)}"
        return f"{text}\n\n{self._messages(inbox)}" if inbox else text

    @tool(name="wait", context="tool_context")
    async def wait(self, seconds: float, reason: str, tool_context: ToolContext) -> str:
        """Pause with no model calls, for example until a job is due to end. A message from the user ends it early.

        The pause never runs past the deadline. Use it instead of checking again and again.

        Args:
            seconds: How long to pause, in seconds.
            reason: What you wait for.
            tool_context: Injected by the framework. Not user-facing.
        """
        agent = tool_context.agent
        run = agent.state.get(self._state_key)
        if not run or run["status"] != "running":
            return "No persistent run is active."
        start = _now()
        until = min(start + max(float(seconds), 0.0), run["deadline"])
        while _now() < until:
            current = agent.state.get(self._state_key)
            if not current or current["status"] != "running" or current["inbox"]:
                break
            await asyncio.sleep(min(_WAIT_POLL_SECONDS, until - _now()))
        run = agent.state.get(self._state_key) or run
        inbox = self._take_inbox(agent)
        text = f"Waited {_span(_now() - start)} for: {reason}\n{self._clock_line(run)}\n{self._advice(run)}"
        return f"{text}\n\n{self._messages(inbox)}" if inbox else text

    @tool(name="finish", context="tool_context")
    def finish(self, summary: str, tool_context: ToolContext) -> str:
        """End the persistent run. Call it once: when the task is done, or when you must stop.

        Args:
            summary: What is done, what is not, and where the results are.
            tool_context: Injected by the framework. Not user-facing.
        """
        agent = tool_context.agent
        with self._lock:
            run = agent.state.get(self._state_key)
            if not run or run["status"] != "running":
                return "No persistent run is active."
            self._end(run, "finished", "the model called finish")
            run["summary"] = summary
            agent.state.set(self._state_key, run)
        return "The run is finished. End your turn now with your final answer."
