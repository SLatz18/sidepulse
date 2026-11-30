"""Fork-local: an external source drives the light for Claude sessions it owns (sidepulse-companion#2).

A bridge sends hook-shaped lines carrying a non-empty top-level `external_source` label (any value; these tests
use "bridge-under-test"). While a session is externally owned its own hook status lines (main and subagent keys)
are dropped and the external state is never held. Kept in its own file so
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
SID = "s-ext"
# External state -> (hook-shaped event, explicit mode). A mirror of the bridge's map in sidepulse-companion#2;
# the companion's contract test feeds its real lines through this monitor.
EXTERNAL_STATES = {"working": ("UserPromptSubmit", "working"), "blocked": ("PermissionRequest", "waiting_for_input"),
       "done": ("Stop", "completed"), "idle": ("SessionStart", "idle_ready"),
       "error": ("StopFailure", "blocked_error"), "removed": ("SessionEnd", "completed")}


def _line(seconds_ago: float, event: str, session: str = SID, **fields) -> object:
    stamp = datetime.now(timezone.utc) - timedelta(seconds=seconds_ago)
    payload = {"logged_at": stamp.isoformat(), "hook_event_name": event, "session_id": session,
               "cwd": "/tmp/project", **fields}
    record = parse_log_line("claude", json.dumps(payload))
    assert record is not None
    return record


def ext(seconds_ago: float, state: str, session: str = SID):
    event, mode = EXTERNAL_STATES[state]
    return _line(seconds_ago, event, session, sidepulse_status=mode, external_source="bridge-under-test")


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


class ExternalMappingTests(unittest.TestCase):
    def test_each_external_state_maps(self) -> None:
        for state, mode in (("working", AgentMode.WORKING), ("blocked", AgentMode.WAITING_FOR_INPUT),
                            ("done", AgentMode.COMPLETED), ("error", AgentMode.BLOCKED_ERROR)):
            self.assertEqual(_mode(_monitor(ext(1, state))), mode, state)
        self.assertEqual(_led(_monitor(ext(1, "idle"))), display_state_for_mode(AgentMode.IDLE_READY))

    def test_blocked_is_orange_not_scan(self) -> None:
        self.assertEqual(_led(_monitor(ext(1, "blocked"))), display_state_for_mode(AgentMode.WAITING_FOR_INPUT))


class ExternalOwnershipTests(unittest.TestCase):
    def test_deny_clears_orange_hook_would_stick(self) -> None:
        # 11/27: hook PermissionRequest, then a denial: the hook path holds orange (no PostToolUse ever comes).
        hook_only = _monitor(perm(10), hook(5, "UserPromptSubmit", prompt="x"))  # hold popped only by a prompt
        stuck = _monitor(perm(10), hook(5, "PreToolUse", tool_name="Read", tool_input={"file_path": "/x"}))
        self.assertEqual(_mode(stuck), AgentMode.WAITING_FOR_INPUT)  # today's hook-only stick
        m = _monitor(ext(30, "idle"), perm(10), ext(10, "blocked"), ext(5, "idle"),
                     hook(4, "PreToolUse", tool_name="Read", tool_input={"file_path": "/x"}))
        self.assertNotEqual(_mode(m), AgentMode.WAITING_FOR_INPUT)
        self.assertEqual(_mode(hook_only), AgentMode.WORKING)

    def test_deny_after_takeover_mid_prompt_does_not_stick(self) -> None:
        # bridge (re)starts while a hook PermissionRequest is pending: external lines must not inherit the hold
        m = _monitor(perm(12), ext(10, "blocked"), ext(5, "idle"))
        self.assertNotEqual(_mode(m), AgentMode.WAITING_FOR_INPUT)

    def test_approve_clears_orange(self) -> None:
        m = _monitor(ext(30, "idle"), perm(10), ext(10, "blocked"))
        self.assertEqual(_mode(m), AgentMode.WAITING_FOR_INPUT)
        m.ingest_record(ext(9, "working"))
        self.assertEqual(_mode(m), AgentMode.WORKING)

    def test_hook_lines_dropped_for_owned_session_main_and_subagent(self) -> None:
        m = _monitor(ext(20, "working"), perm(10), perm(9, agent="sub1"),
                     hook(8, "Stop", last_assistant_message="Want me to continue?"))
        self.assertEqual(set(m.statuses_by_key), {f"claude:session:{SID}"})
        self.assertEqual(_mode(m), AgentMode.WORKING)

    def test_subagent_deny_does_not_stick(self) -> None:
        # condition 1: ownership is by session_id. A subagent hook PermissionRequest + deny must not leave orange.
        m = _monitor(ext(30, "working"), perm(10, agent="sub1"), ext(10, "blocked"), ext(5, "working"))
        self.assertEqual(_mode(m), AgentMode.WORKING)

    def test_stale_subagent_rows_dropped_on_ownership(self) -> None:
        m = _monitor(perm(60, agent="sub1"))
        self.assertEqual(_mode(m), AgentMode.WAITING_FOR_INPUT)
        m.ingest_record(ext(1, "working"))
        self.assertEqual(_mode(m), AgentMode.WORKING)

    def test_unowned_session_keeps_hook_path(self) -> None:
        # headless claude -p / terminal with no bridge: no bridge line ever, hooks drive it exactly as before
        m = _monitor(ext(5, "working", session="s-ext"), hook(3, "Stop", session="s-headless",
                                                               last_assistant_message="All done."))
        modes = {s.session_id: s.mode for s in m.statuses_by_key.values()}
        self.assertEqual(modes["s-headless"], AgentMode.COMPLETED)
        self.assertEqual(modes["s-ext"], AgentMode.WORKING)
        self.assertEqual(len(m.statuses_by_key), 2)  # one row per agent: no double count

    def test_removed_releases_ownership(self) -> None:
        m = _monitor(ext(20, "working"), ext(10, "removed"))
        self.assertNotIn(SID, m.external_owned_sessions)
        m.ingest_record(hook(5, "UserPromptSubmit", prompt="again"))  # a later hook-only run of the same id
        self.assertEqual(_mode(m), AgentMode.WORKING)

    def test_ownership_expires_without_bridge_lines(self) -> None:
        # Mitchell 11/28: a dead bridge must not freeze the light; after 3x resend with no bridge line, hooks drive
        t = [1000.0]
        m = LiveAgentMonitor()
        m.wall_clock = lambda: t[0]
        m.ingest_record(ext(5, "working"))
        m.ingest_record(perm(4))
        self.assertEqual(_mode(m), AgentMode.WORKING)  # still owned: hook dropped
        t[0] += collector_module.EXTERNAL_OWNERSHIP_TTL_SECONDS + 1
        m.ingest_record(perm(1))
        self.assertEqual(_mode(m), AgentMode.WAITING_FOR_INPUT)  # expired: the hook PermissionRequest drives it
        self.assertNotIn(SID, m.external_owned_sessions)

    def test_live_bridge_keeps_ownership(self) -> None:
        t = [1000.0]
        m = LiveAgentMonitor()
        m.wall_clock = lambda: t[0]
        m.ingest_record(ext(5, "working"))
        for _ in range(5):
            t[0] += 60; m.ingest_record(ext(5, "working"))  # the 60s resend
        m.ingest_record(perm(1))
        self.assertEqual(_mode(m), AgentMode.WORKING)

    def test_no_bridge_is_hook_only(self) -> None:
        m = _monitor(perm(10), hook(5, "PreToolUse", tool_name="Read", tool_input={"file_path": "/x"}))
        self.assertEqual(m.external_owned_sessions, set())
        self.assertEqual(_mode(m), AgentMode.WAITING_FOR_INPUT)  # unchanged vendor behavior


class ExternalBashWaitTests(unittest.TestCase):
    def test_long_foreground_bash_goes_dark(self) -> None:
        m = _monitor(ext(THRESHOLD + 20, "working"), bash(THRESHOLD + 15, "PreToolUse"))
        self.assertEqual(_led(m), display_state_for_mode(AgentMode.IDLE_READY))

    def test_short_bash_stays_lit(self) -> None:
        m = _monitor(ext(10, "working"), bash(8, "PreToolUse"))
        self.assertEqual(_mode(m), AgentMode.WORKING)

    def test_finished_bash_back_to_lit(self) -> None:
        m = _monitor(ext(THRESHOLD + 20, "working"), bash(THRESHOLD + 15, "PreToolUse"),
                     bash(1, "PostToolUse"))
        self.assertEqual(_mode(m), AgentMode.WORKING)

    def test_background_bash_never_dark(self) -> None:
        m = _monitor(ext(THRESHOLD + 20, "working"), bash(THRESHOLD + 15, "PreToolUse", run_in_background=True))
        self.assertEqual(_mode(m), AgentMode.WORKING)

    def test_bash_started_after_last_external_update_stays_lit(self) -> None:
        # Mitchell 11/28: external working at T0 (msg unchanged, so no newer update), Bash PreToolUse at T0+25s,
        # now T0+40s = 15s into the command: lit. A clock taken from the external source only would call it 40s and go dark.
        m = _monitor(ext(40, "working"), bash(15, "PreToolUse"))
        self.assertEqual(_mode(m), AgentMode.WORKING)

    def test_slow_approval_then_short_command_stays_lit(self) -> None:
        # condition 2: PreToolUse at -45s, Scott approves at -5s (external working), command still running: lit.
        m = _monitor(ext(46, "working"), bash(45, "PreToolUse"), ext(44, "blocked"), ext(5, "working"))
        self.assertEqual(_mode(m), AgentMode.WORKING)
        self.assertEqual(_led(m), display_state_for_mode(AgentMode.WORKING))


class ExternalSourceFieldTests(unittest.TestCase):
    """The seam: ownership keys on a non-empty `external_source` string, never on `source` (repo split)."""

    def test_field_survives_parse_into_raw(self) -> None:
        for label in ("some-bridge", "bridge-under-test", "br\u00fccke \u2192 1"):
            payload = {"hook_event_name": "UserPromptSubmit", "session_id": SID, "sidepulse_status": "working",
                       "logged_at": "2026-11-30T14:00:00.000000Z", "source": "legacy-tag", "external_source": label}
            record = parse_log_line("claude", json.dumps(payload))
            self.assertIsNotNone(record)
            self.assertEqual(record.raw["external_source"], label)
            self.assertEqual(record.raw["source"], "legacy-tag")

    def test_source_only_line_is_not_owned(self) -> None:
        # a line with only a `source` tag (what bridges sent before the split) is a plain hook line: not owned
        event, mode = EXTERNAL_STATES["working"]
        m = _monitor(_line(5, event, sidepulse_status=mode, source="legacy-tag"), perm(1))
        self.assertEqual(m.external_owned_sessions, set())
        self.assertEqual(_mode(m), AgentMode.WAITING_FOR_INPUT)

    def test_empty_or_non_string_label_is_not_owned(self) -> None:
        event, mode = EXTERNAL_STATES["working"]
        for bad in ("", "   ", 1, True, None, {"name": "x"}):
            m = _monitor(_line(5, event, sidepulse_status=mode, external_source=bad))
            self.assertEqual(m.external_owned_sessions, set(), repr(bad))

    def test_ownership_ttl_is_the_wire_contract(self) -> None:
        # 3x the bridge's 60s resend; the companion's contract test hardcodes 181s against this
        self.assertEqual(collector_module.EXTERNAL_OWNERSHIP_TTL_SECONDS, 180.0)


if __name__ == "__main__":
    unittest.main()
