"""Fork-local: a foreground Bash call left waiting is not "agent running" on the LED.

Kept in its own file so upstream merges into test_sidepulse.py stay clean.
"""
from __future__ import annotations

import json
import unittest
from datetime import datetime, timedelta, timezone

from sidepulse import collector as collector_module
from sidepulse.collector import LiveAgentMonitor
from sidepulse.led_status import LedDisplayState, display_state_for_mode
from sidepulse.models import AgentMode
from sidepulse.providers import parse_log_line

THRESHOLD = collector_module.BASH_WAIT_IDLE_SECONDS
COMMAND = "until grep -q DONE /tmp/out; do sleep 15; done"


def _event(seconds_ago: float, event: str, session: str = "s-bash", **fields) -> object:
    stamp = datetime.now(timezone.utc) - timedelta(seconds=seconds_ago)
    payload = {
        "logged_at": stamp.isoformat(),
        "hook_event_name": event,
        "session_id": session,
        "cwd": "/tmp/project",
        **fields,
    }
    record = parse_log_line("claude", json.dumps(payload))
    assert record is not None
    return record


def _bash_pre(seconds_ago: float, session: str = "s-bash", tool: str = "Bash"):
    return _event(
        seconds_ago,
        "PreToolUse",
        session,
        tool_name=tool,
        tool_input={"command": COMMAND},
    )


def _monitor(*records) -> LiveAgentMonitor:
    monitor = LiveAgentMonitor()
    for record in records:
        monitor.ingest_record(record)
    return monitor


def _led(monitor: LiveAgentMonitor) -> LedDisplayState:
    return display_state_for_mode(monitor.snapshot().aggregate.mode)


class BashWaitTests(unittest.TestCase):
    def test_short_bash_stays_lit(self) -> None:
        monitor = _monitor(_bash_pre(THRESHOLD - 20))
        self.assertEqual(monitor.snapshot().aggregate.mode, AgentMode.TOOL_RUNNING)
        self.assertEqual(_led(monitor), LedDisplayState.WORKING)

    def test_long_bash_goes_off_then_post_tool_use_lights_it_again(self) -> None:
        monitor = _monitor(_bash_pre(THRESHOLD + 15))
        snapshot = monitor.snapshot()
        self.assertEqual(snapshot.aggregate.mode, AgentMode.IDLE_READY)
        self.assertEqual(snapshot.aggregate.active_count, 0)
        self.assertEqual(_led(monitor), LedDisplayState.IDLE)

        monitor.ingest_record(
            _event(0, "PostToolUse", tool_name="Bash", tool_input={"command": COMMAND},
                   tool_response={"stdout": "DONE", "stderr": "", "interrupted": False})
        )
        self.assertEqual(monitor.snapshot().aggregate.mode, AgentMode.WORKING)
        self.assertEqual(_led(monitor), LedDisplayState.WORKING)

    def test_permission_prompt_during_bash_is_orange(self) -> None:
        monitor = _monitor(
            _bash_pre(THRESHOLD + 15),
            _event(THRESHOLD + 10, "PermissionRequest", tool_name="Bash",
                   tool_input={"command": COMMAND}),
        )
        self.assertEqual(monitor.snapshot().aggregate.mode, AgentMode.WAITING_FOR_INPUT)
        self.assertEqual(_led(monitor), LedDisplayState.ASK)

    def test_only_bash_is_dimmed(self) -> None:
        monitor = _monitor(_bash_pre(THRESHOLD + 15, tool="Agent"))
        self.assertEqual(monitor.snapshot().aggregate.mode, AgentMode.TOOL_RUNNING)

    def test_waiting_agent_does_not_hide_a_working_one(self) -> None:
        monitor = _monitor(
            _bash_pre(THRESHOLD + 15, session="waiting"),
            _event(5, "UserPromptSubmit", session="busy", prompt="go"),
        )
        snapshot = monitor.snapshot()
        self.assertEqual(snapshot.aggregate.mode, AgentMode.WORKING)
        self.assertEqual([s.session_id for s in snapshot.statuses], ["busy"])

    def test_waiting_agent_falls_through_to_a_recent_completion(self) -> None:
        # "Not lit" means the waiting agent drops out; a sibling that finished
        # within COMPLETED_VISIBLE_SECONDS still shows its done light.
        monitor = _monitor(
            _bash_pre(THRESHOLD + 15, session="waiting"),
            _event(60, "Stop", session="finished", last_assistant_message="Done."),
        )
        self.assertEqual(monitor.snapshot().aggregate.mode, AgentMode.COMPLETED)
        self.assertEqual(_led(monitor), LedDisplayState.DONE)


if __name__ == "__main__":
    unittest.main()
