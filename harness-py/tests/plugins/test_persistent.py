import asyncio
import json
from datetime import datetime, timezone

import pytest
from strands.models import Model
from strands.tools.decorator import tool

from strands_harness import create_harness
from strands_harness.plugins import Persistent
from strands_harness.plugins import persistent as persistent_module
from strands_harness.plugins.persistent import parse_duration

START = 1_800_000_000.0


class _ScriptedModel(Model):
    """Replays canned assistant turns, moves the fake clock by each turn's ``advance``, and records each input."""

    def __init__(self, turns: list[dict], clock: list[float] | None = None) -> None:
        self.turns = list(turns)
        self.clock = clock
        self.inputs: list[str] = []
        self._config = {"model_id": "scripted-model", "context_window_limit": 1_000_000}

    def update_config(self, **model_config):
        self._config.update(model_config)

    def get_config(self):
        return self._config

    async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):
        raise NotImplementedError
        yield

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        self.inputs.append(json.dumps(messages[-1]["content"]))
        turn = self.turns.pop(0)
        if self.clock is not None:
            self.clock[0] += turn.get("advance", 0)
        yield {"messageStart": {"role": "assistant"}}
        if "tool" in turn:
            name, tool_use_id, tool_input = turn["tool"]
            yield {"contentBlockStart": {"start": {"toolUse": {"name": name, "toolUseId": tool_use_id}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(tool_input)}}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
        else:
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": turn["text"]}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}
        if "usage" in turn:
            tokens_in, tokens_out = turn["usage"]
            usage = {"inputTokens": tokens_in, "outputTokens": tokens_out, "totalTokens": tokens_in + tokens_out}
            yield {"metadata": {"usage": usage, "metrics": {"latencyMs": 1}}}


@pytest.fixture
def clock(monkeypatch):
    now = [START]
    monkeypatch.setattr(persistent_module, "_now", lambda: now[0])
    return now


def _harness(model: Model, plugin: Persistent, tools: list | None = None):
    return create_harness(
        model=model,
        persistent=plugin,
        tools=tools,
        builtin_tools=[],
        builtin_plugins=[],
        skills=False,
        session=False,
        memory=False,
        background_tasks=False,
        caching=False,
    )


def test_resumes_an_early_end_of_turn_until_finish(clock):
    model = _ScriptedModel(
        [
            {"text": "I will start with the data."},
            {"tool": ("finish", "t1", {"summary": "all done"})},
            {"text": "Final answer."},
        ],
        clock,
    )
    plugin = Persistent(deadline="1h")
    agent = _harness(model, plugin)

    result = agent("do the task")

    assert str(result).strip() == "Final answer."
    report = plugin.report(agent)
    assert report.status == "finished"
    assert report.summary == "all done"
    assert report.deadline == datetime.fromtimestamp(START + 3600, timezone.utc)
    assert "You ended your turn before calling finish" in model.inputs[1]
    assert "1h 00m left until the deadline" in model.inputs[1]
    assert "Persistent run." in model.inputs[0]


def test_the_deadline_ends_the_turn_before_the_next_model_call(clock):
    model = _ScriptedModel([{"tool": ("clock", "t1", {}), "advance": 61}, {"text": "never reached"}], clock)
    plugin = Persistent(deadline=60)
    agent = _harness(model, plugin)

    result = agent("do the task")

    assert str(result).startswith("[persistent] Stopped: the deadline")
    assert plugin.report(agent).status == "deadline"
    assert len(model.inputs) == 1


def test_the_budget_ends_the_run(clock):
    # The SDK's cost estimator needs Python 3.11 or later and genai-prices.
    ModelPrice = pytest.importorskip("strands.vended_plugins.cost_estimator").ModelPrice

    price = ModelPrice(model_id="scripted-model", input_per_million=1_000_000.0, output_per_million=0.0)
    model = _ScriptedModel([{"tool": ("clock", "t1", {}), "usage": (2, 1)}, {"text": "never reached"}], clock)
    plugin = Persistent(deadline="1h", budget_usd=1.0, prices=[price])
    agent = _harness(model, plugin)

    result = agent("do the task")

    assert "$2.00 of the $1.00 budget is spent" in str(result)
    report = plugin.report(agent)
    assert (report.status, report.spent_usd, report.budget_usd) == ("budget", 2.0, 1.0)
    assert len(model.inputs) == 1


def test_the_report_counts_the_spend_of_the_last_model_call(clock):
    ModelPrice = pytest.importorskip("strands.vended_plugins.cost_estimator").ModelPrice

    price = ModelPrice(model_id="scripted-model", input_per_million=1_000_000.0, output_per_million=0.0)
    model = _ScriptedModel(
        [{"tool": ("finish", "t1", {"summary": "done"}), "usage": (1, 0)}, {"text": "ok", "usage": (3, 0)}], clock
    )
    plugin = Persistent(deadline="1h", budget_usd=100.0, prices=[price])
    agent = _harness(model, plugin)

    agent("do the task")

    report = plugin.report(agent)
    assert (report.status, report.spent_usd) == ("finished", 4.0)


def test_turns_with_no_tool_call_end_the_run_as_stalled(clock):
    model = _ScriptedModel([{"text": "thinking"}, {"text": "still thinking"}], clock)
    plugin = Persistent(deadline="1h", max_idle_turns=2)
    agent = _harness(model, plugin)

    agent("do the task")

    assert plugin.report(agent).status == "stalled"
    assert len(model.inputs) == 2


def test_a_message_from_the_user_arrives_with_the_next_tool_result(clock):
    plugin = Persistent(deadline="1h")

    @tool(context=True)
    def step(tool_context) -> str:
        """Do one step."""
        plugin.send(tool_context.agent, "Use the newer data set.")
        return "step done"

    model = _ScriptedModel(
        [{"tool": ("step", "t1", {})}, {"tool": ("finish", "t2", {"summary": "done"})}, {"text": "ok"}], clock
    )
    agent = _harness(model, plugin, tools=[step])

    agent("do the task")

    assert "step done" in model.inputs[1]
    assert "Message from the user" in model.inputs[1]
    assert "Use the newer data set." in model.inputs[1]
    assert plugin.report(agent).status == "finished"


def test_a_restored_run_keeps_its_deadline(clock):
    model = _ScriptedModel([{"tool": ("clock", "t1", {}), "advance": 30}, {"text": "never reached"}], clock)
    plugin = Persistent(deadline="1h")
    agent = _harness(model, plugin)
    run = plugin._new_run()
    run["deadline"] = START + 10
    agent.state.set("persistent", run)

    agent("continue")

    assert plugin.report(agent).status == "deadline"
    assert len(model.inputs) == 1


def test_extend_moves_the_deadline_of_a_running_run(clock):
    plugin = Persistent(deadline="1h")
    agent = _harness(_ScriptedModel([]), plugin)
    with pytest.raises(RuntimeError, match="no running run"):
        plugin.extend(agent, "1h")
    agent.state.set("persistent", plugin._new_run())

    plugin.extend(agent, "30m")

    assert plugin.report(agent).deadline == datetime.fromtimestamp(START + 5400, timezone.utc)


def test_wait_returns_early_when_a_message_arrives():
    plugin = Persistent(deadline="1h")
    agent = _harness(_ScriptedModel([]), plugin)
    agent.state.set("persistent", plugin._new_run())
    plugin.send(agent, "The job ended.")

    class _Context:
        pass

    context = _Context()
    context.agent = agent
    text = asyncio.run(plugin.wait._tool_func(seconds=600, reason="the job", tool_context=context))

    assert text.startswith("Waited 0s for: the job")
    assert "The job ended." in text
    assert agent.state.get("persistent")["inbox"] == []


@pytest.mark.parametrize(
    ("value", "seconds"), [(90, 90.0), ("90s", 90.0), ("45m", 2700.0), ("1h30m", 5400.0), ("2d", 172800.0)]
)
def test_parse_duration(value, seconds):
    assert parse_duration(value) == seconds


@pytest.mark.parametrize("value", ["soon", "0s", "-5m", 0, True, "1h 30x"])
def test_parse_duration_rejects_what_is_not_a_positive_duration(value):
    with pytest.raises(ValueError):
        parse_duration(value)


def test_a_fixed_deadline_needs_a_time_zone(clock):
    plugin = Persistent(deadline="2027-01-04T09:00:00Z")
    assert plugin._new_run()["deadline"] == datetime(2027, 1, 4, 9, tzinfo=timezone.utc).timestamp()
    with pytest.raises(ValueError, match="time zone"):
        Persistent(deadline="2027-01-04T09:00:00")


def test_create_harness_adds_the_tools_and_keeps_persistent_mode_from_subagents():
    from strands_harness.tools import AgentSpec

    agent = create_harness(persistent={"deadline": "2h"}, session=False, memory=False)
    assert {"clock", "wait", "finish"} <= set(agent.tool_names)
    child = agent.tool_registry.registry["subagent"]._builder(AgentSpec(name="subagent"))
    assert not {"clock", "wait", "finish"} & set(child.tool_names)
    assert "clock" not in create_harness(session=False, memory=False).tool_names


@pytest.mark.parametrize("value", ["24h", {"deadline": "1h", "budget": 5}])
def test_create_harness_rejects_an_unknown_persistent_setting(value):
    with pytest.raises(ValueError, match="persistent"):
        create_harness(persistent=value, session=False, memory=False)
