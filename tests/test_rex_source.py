"""Fork-local: Rex drives the light for Claude sessions in Rex panes (sidepulse-companion#2).

The companion's Rex bridge sends lines tagged source="rex-bridge". While a session is Rex-owned its own hook
status lines (main and subagent keys) are dropped and Rex's state is never held. Kept in its own file so
upstream merges into test_sidepulse.py stay clean.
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
SID = "s-rex"
# Rex program_status state -> (hook-shaped event, explicit mode). Mirrors sidepulse-companion rex_source.py.
REX = {"working": ("UserPromptSubmit", "working"), "blocked": ("PermissionRequest", "waiting_for_input"),
       "done": ("Stop", "completed"), "idle": ("SessionStart", "idle_ready"),
       "error": ("StopFailure", "blocked_error"), "removed": ("SessionEnd", "completed")}


def _line(seconds_ago: float, event: str, session: str = SID, **fields) -> object:
    stamp = datetime.now(timezone.utc) - timedelta(seconds=seconds_ago)
    payload = {"logged_at": stamp.isoformat(), "hook_event_name": event, "session_id": session,
               "cwd": "/tmp/project", **fields}
    record = parse_log_line("claude", json.dumps(payload))
    assert record is not None
    return record


def rex(seconds_ago: float, state: str, session: str = SID):
    event, mode = REX[state]
    return _line(seconds_ago, event, session, sidepulse_status=mode, source="rex-bridge")


def hook(seconds_ago: float, event: str, session: str = SID, **fields):
    return _line(seconds_ago, event, session, **fields)


def bash(seconds_ago: float, event: str, session: str = SID, tid: str = "t1", agent=None, **extra):
    fields = {"tool_name": "Bash", "tool_input": {"command": "make build", **extra}, "tool_use_id": tid}
    if agent:
        fields["agent_id"] = agent
    return hook(seconds_ago, event, session, **fields)


def perm(seconds_ago: float, session: str = SID, agent=None):
    fields = {"tool_name": "Bash", "tool_input": {"command": "rm -rf build"}}
    if agent:
        fields["agent_id"] = agent
    return hook(seconds_ago, "PermissionRequest", session, **fields)


def _monitor(*records) -> LiveAgentMonitor:
    monitor = LiveAgentMonitor()
    for record in records:
        monitor.ingest_record(record)
    return monitor


def _mode(monitor):
    return monitor.snapshot().aggregate.mode


def _led(monitor) -> LedDisplayState:
    return display_state_for_mode(_mode(monitor))


class RexMappingTests(unittest.TestCase):
    def test_each_rex_state_maps(self) -> None:
        for state, mode in (("working", AgentMode.WORKING), ("blocked", AgentMode.WAITING_FOR_INPUT),
                            ("done", AgentMode.COMPLETED), ("error", AgentMode.BLOCKED_ERROR)):
            self.assertEqual(_mode(_monitor(rex(1, state))), mode, state)
        self.assertEqual(_led(_monitor(rex(1, "idle"))), display_state_for_mode(AgentMode.IDLE_READY))

    def test_blocked_is_orange_not_scan(self) -> None:
        self.assertEqual(_led(_monitor(rex(1, "blocked"))), display_state_for_mode(AgentMode.WAITING_FOR_INPUT))


class RexOwnershipTests(unittest.TestCase):
    def test_deny_clears_orange_hook_would_stick(self) -> None:
        # 11/27: hook PermissionRequest, then a denial: the hook path holds orange (no PostToolUse ever comes).
        hook_only = _monitor(perm(10), hook(5, "UserPromptSubmit", prompt="x"))  # hold popped only by a prompt
        stuck = _monitor(perm(10), hook(5, "PreToolUse", tool_name="Read", tool_input={"file_path": "/x"}))
        self.assertEqual(_mode(stuck), AgentMode.WAITING_FOR_INPUT)  # today's hook-only stick
        m = _monitor(rex(30, "idle"), perm(10), rex(10, "blocked"), rex(5, "idle"),
                     hook(4, "PreToolUse", tool_name="Read", tool_input={"file_path": "/x"}))
        self.assertNotEqual(_mode(m), AgentMode.WAITING_FOR_INPUT)
        self.assertEqual(_mode(hook_only), AgentMode.WORKING)

    def test_deny_after_takeover_mid_prompt_does_not_stick(self) -> None:
        # bridge (re)starts while a hook PermissionRequest is pending: Rex lines must not inherit the hold
        m = _monitor(perm(12), rex(10, "blocked"), rex(5, "idle"))
        self.assertNotEqual(_mode(m), AgentMode.WAITING_FOR_INPUT)

    def test_approve_clears_orange(self) -> None:
        m = _monitor(rex(30, "idle"), perm(10), rex(10, "blocked"))
        self.assertEqual(_mode(m), AgentMode.WAITING_FOR_INPUT)
        m.ingest_record(rex(9, "working"))
        self.assertEqual(_mode(m), AgentMode.WORKING)

    def test_hook_lines_dropped_for_owned_session_main_and_subagent(self) -> None:
        m = _monitor(rex(20, "working"), perm(10), perm(9, agent="sub1"),
                     hook(8, "Stop", last_assistant_message="Want me to continue?"))
        self.assertEqual(set(m.statuses_by_key), {f"claude:session:{SID}"})
        self.assertEqual(_mode(m), AgentMode.WORKING)

    def test_subagent_deny_does_not_stick(self) -> None:
        # condition 1: ownership is by session_id. A subagent hook PermissionRequest + deny must not leave orange.
        m = _monitor(rex(30, "working"), perm(10, agent="sub1"), rex(10, "blocked"), rex(5, "working"))
        self.assertEqual(_mode(m), AgentMode.WORKING)

    def test_stale_subagent_rows_dropped_on_ownership(self) -> None:
        m = _monitor(perm(60, agent="sub1"))
        self.assertEqual(_mode(m), AgentMode.WAITING_FOR_INPUT)
        m.ingest_record(rex(1, "working"))
        self.assertEqual(_mode(m), AgentMode.WORKING)

    def test_unowned_session_keeps_hook_path(self) -> None:
        # headless claude -p / non-Rex terminal: no bridge line ever, hooks drive it exactly as before
        m = _monitor(rex(5, "working", session="s-rex"), hook(3, "Stop", session="s-headless",
                                                               last_assistant_message="All done."))
        modes = {s.session_id: s.mode for s in m.statuses_by_key.values()}
        self.assertEqual(modes["s-headless"], AgentMode.COMPLETED)
        self.assertEqual(modes["s-rex"], AgentMode.WORKING)
        self.assertEqual(len(m.statuses_by_key), 2)  # one row per agent: no double count

    def test_removed_releases_ownership(self) -> None:
        m = _monitor(rex(20, "working"), rex(10, "removed"))
        self.assertNotIn(SID, m.rex_owned_sessions)
        m.ingest_record(hook(5, "UserPromptSubmit", prompt="again"))  # a later non-Rex run of the same id
        self.assertEqual(_mode(m), AgentMode.WORKING)

    def test_ownership_expires_without_bridge_lines(self) -> None:
        # Mitchell 11/28: a dead bridge must not freeze the light; after 3x resend with no bridge line, hooks drive
        t = [1000.0]
        m = LiveAgentMonitor()
        m.wall_clock = lambda: t[0]
        m.ingest_record(rex(5, "working"))
        m.ingest_record(perm(4))
        self.assertEqual(_mode(m), AgentMode.WORKING)  # still owned: hook dropped
        t[0] += collector_module.REX_OWNERSHIP_TTL_SECONDS + 1
        m.ingest_record(perm(1))
        self.assertEqual(_mode(m), AgentMode.WAITING_FOR_INPUT)  # expired: the hook PermissionRequest drives it
        self.assertNotIn(SID, m.rex_owned_sessions)

    def test_live_bridge_keeps_ownership(self) -> None:
        t = [1000.0]
        m = LiveAgentMonitor()
        m.wall_clock = lambda: t[0]
        m.ingest_record(rex(5, "working"))
        for _ in range(5):
            t[0] += 60; m.ingest_record(rex(5, "working"))  # the 60s resend
        m.ingest_record(perm(1))
        self.assertEqual(_mode(m), AgentMode.WORKING)

    def test_no_bridge_is_hook_only(self) -> None:
        m = _monitor(perm(10), hook(5, "PreToolUse", tool_name="Read", tool_input={"file_path": "/x"}))
        self.assertEqual(m.rex_owned_sessions, set())
        self.assertEqual(_mode(m), AgentMode.WAITING_FOR_INPUT)  # unchanged vendor behavior


class RexBashWaitTests(unittest.TestCase):
    def test_long_foreground_bash_goes_dark(self) -> None:
        m = _monitor(rex(THRESHOLD + 20, "working"), bash(THRESHOLD + 15, "PreToolUse"))
        self.assertEqual(_led(m), display_state_for_mode(AgentMode.IDLE_READY))

    def test_short_bash_stays_lit(self) -> None:
        m = _monitor(rex(10, "working"), bash(8, "PreToolUse"))
        self.assertEqual(_mode(m), AgentMode.WORKING)

    def test_finished_bash_back_to_lit(self) -> None:
        m = _monitor(rex(THRESHOLD + 20, "working"), bash(THRESHOLD + 15, "PreToolUse"),
                     bash(1, "PostToolUse"))
        self.assertEqual(_mode(m), AgentMode.WORKING)

    def test_background_bash_never_dark(self) -> None:
        m = _monitor(rex(THRESHOLD + 20, "working"), bash(THRESHOLD + 15, "PreToolUse", run_in_background=True))
        self.assertEqual(_mode(m), AgentMode.WORKING)

    def test_bash_started_after_last_rex_update_stays_lit(self) -> None:
        # Mitchell 11/28: Rex working at T0 (msg unchanged, so no newer update), Bash PreToolUse at T0+25s,
        # now T0+40s = 15s into the command: lit. A clock taken from Rex only would call it 40s and go dark.
        m = _monitor(rex(40, "working"), bash(15, "PreToolUse"))
        self.assertEqual(_mode(m), AgentMode.WORKING)

    def test_slow_approval_then_short_command_stays_lit(self) -> None:
        # condition 2: PreToolUse at -45s, Scott approves at -5s (Rex working), command still running: lit.
        m = _monitor(rex(46, "working"), bash(45, "PreToolUse"), rex(44, "blocked"), rex(5, "working"))
        self.assertEqual(_mode(m), AgentMode.WORKING)
        self.assertEqual(_led(m), display_state_for_mode(AgentMode.WORKING))


if __name__ == "__main__":
    unittest.main()
