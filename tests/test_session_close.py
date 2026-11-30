"""Fork-local: closing a Claude session clears its green and never re-arms it (sidepulse-companion#3).

Both arrival orders (bridge SessionEnd first, hook SessionEnd first), externally owned and hooks-only, subagent rows
included. The backdate uses the MONITOR's completed_visible_seconds, so a non-default window is tested too.
"""
from __future__ import annotations

import unittest
from datetime import datetime, timezone

from sidepulse.collector import LiveAgentMonitor
from sidepulse.models import AgentMode

from test_external_source import hook, ext, SID


def lit(m: LiveAgentMonitor) -> bool:
    return m.snapshot().aggregate.mode == AgentMode.COMPLETED


def feed(m: LiveAgentMonitor, *records) -> LiveAgentMonitor:
    for r in records:
        m.ingest_record(r)
    return m


def sub_stop(seconds_ago: float):
    return hook(seconds_ago, "SubagentStop", agent_id="sub1", agent_type="general-purpose")


class SessionCloseTests(unittest.TestCase):
    def test_hooks_only_stop_keeps_window_and_close_clears(self) -> None:
        m = feed(LiveAgentMonitor(), hook(30, "UserPromptSubmit", prompt="x"), hook(10, "Stop"))
        self.assertTrue(lit(m))  # a hooks-only finished turn keeps its 20 minutes
        feed(m, hook(1, "SessionEnd", reason="prompt_input_exit"))
        self.assertFalse(lit(m))

    def test_hooks_only_close_never_re_arms_after_window(self) -> None:
        # Diana 9:41pm case (903fdc44): done long ago, then closed: the close must not light 20 more minutes
        m = feed(LiveAgentMonitor(), hook(25 * 60, "Stop"), hook(1, "SessionEnd", reason="other"))
        self.assertFalse(lit(m))

    def test_hooks_only_close_clears_subagent_rows(self) -> None:
        m = feed(LiveAgentMonitor(), hook(40, "UserPromptSubmit", prompt="x"), sub_stop(20), hook(10, "Stop"))
        self.assertTrue(lit(m))
        feed(m, hook(1, "SessionEnd"))
        self.assertFalse(lit(m))
        self.assertTrue(all(s.mode == AgentMode.COMPLETED for s in m.statuses_by_key.values()))

    def test_bridge_first_then_hook(self) -> None:
        m = feed(LiveAgentMonitor(), ext(30, "working"), ext(10, "done"))
        self.assertTrue(lit(m))
        feed(m, ext(1, "removed"))
        self.assertFalse(lit(m))
        feed(m, hook(0.5, "SessionEnd"))  # arrives unowned now: must not re-arm
        self.assertFalse(lit(m))

    def test_hook_first_then_bridge(self) -> None:
        m = feed(LiveAgentMonitor(), ext(30, "working"), ext(10, "done"))
        feed(m, hook(1, "SessionEnd"))  # still externally owned at this point
        self.assertFalse(lit(m))
        feed(m, ext(0.5, "removed"))
        self.assertFalse(lit(m))

    def test_externally_owned_close_clears_subagent_rows_both_orders(self) -> None:
        for order in ("bridge", "hook"):
            m = feed(LiveAgentMonitor(), ext(30, "working"), ext(10, "done"))
            # a fresh completed subagent row of this session (external takeover drops old ones; plant one directly)
            sub = feed(LiveAgentMonitor(), sub_stop(5)).statuses_by_key
            self.assertEqual(len(sub), 1)
            m.statuses_by_key.update(sub)
            ends = [ext(1, "removed"), hook(0.5, "SessionEnd")]
            feed(m, *(ends if order == "bridge" else ends[::-1]))
            self.assertFalse(lit(m), order)
            self.assertEqual(len(m.statuses_by_key), 2, order)

    def test_subagent_session_end_is_not_a_close(self) -> None:
        m = feed(LiveAgentMonitor(), hook(10, "Stop"), hook(1, "SessionEnd", agent_id="sub1"))
        self.assertEqual(m.statuses_by_key[f"claude:session:{SID}"].mode, AgentMode.COMPLETED)
        self.assertTrue(lit(m))  # only a MAIN SessionEnd expires the session

    def test_backdate_uses_monitor_window(self) -> None:
        window = 6 * 3600.0  # far longer than the 20-minute module constant
        m = feed(LiveAgentMonitor(completed_visible_seconds=window), hook(10, "Stop"))
        self.assertTrue(lit(m))
        feed(m, hook(1, "SessionEnd"))
        self.assertFalse(lit(m))  # a module-constant backdate (21 min) would still be inside a 6h window
        age = (datetime.now(timezone.utc) - m.statuses_by_key[f"claude:session:{SID}"].updated_at).total_seconds()
        self.assertGreater(age, window)


if __name__ == "__main__":
    unittest.main()
