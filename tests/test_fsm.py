import unittest

from runtime.fsm.rule_fsm import RuleConfig, RulePolicy, apply_action, normalize_state


class TestFSM(unittest.TestCase):
    def test_normalize_ready_after_user_stops(self):
        self.assertEqual(
            normalize_state("silence", t_ms=1800, user_speaking=False, last_user_end_ms=1500, ready_window_ms=1500),
            "ready_to_speak",
        )

    def test_normalize_silence_after_window(self):
        self.assertEqual(
            normalize_state("silence", t_ms=4000, user_speaking=False, last_user_end_ms=1500, ready_window_ms=1500),
            "silence",
        )

    def test_normalize_user_speaks_while_agent_speaking(self):
        self.assertEqual(
            normalize_state("speaking", t_ms=100, user_speaking=True, last_user_end_ms=None, ready_window_ms=1500),
            "interrupted",
        )

    def test_apply_interrupted_hold_yields(self):
        self.assertEqual(apply_action("interrupted", "hold", user_speaking=True), "yielding")
        self.assertEqual(apply_action("yielding", "hold", user_speaking=True), "listening")

    def test_apply_ready_hold_silence(self):
        self.assertEqual(apply_action("ready_to_speak", "hold", user_speaking=False), "silence")
        self.assertEqual(apply_action("ready_to_speak", "speak", user_speaking=False), "speaking")

    def test_rule_decisions(self):
        p = RulePolicy()
        self.assertEqual(
            p.decide(state="ready_to_speak", semantic_state={"requires_response": True}, t_ms=100, history=[])[0],
            "speak",
        )
        self.assertEqual(
            p.decide(state="ready_to_speak", semantic_state={"requires_response": False}, t_ms=100, history=[])[0],
            "hold",
        )
        self.assertEqual(
            p.decide(state="listening", semantic_state={"user_speech_ms": 1000, "user_cue": "none"}, t_ms=100, history=[])[0],
            "continue_listen",
        )
        self.assertEqual(
            p.decide(state="listening", semantic_state={"user_speech_ms": 1000, "user_cue": "backchannel_cue"}, t_ms=100, history=[])[0],
            "backchannel",
        )
        self.assertEqual(
            p.decide(state="listening", semantic_state={"user_speech_ms": 5000, "user_cue": "long_monologue"}, t_ms=100, history=[])[0],
            "continue_listen",
        )
        self.assertEqual(
            p.decide(state="interrupted", semantic_state={}, t_ms=100, history=[])[0],
            "hold",
        )

    def test_backchannel_cooldown(self):
        p = RulePolicy()
        history = [{"t_ms": 0, "action": "backchannel"}]
        action, _ = p.decide(
            state="listening",
            semantic_state={"user_speech_ms": 1500, "user_cue": "backchannel_cue"},
            t_ms=1000,
            history=history,
        )
        self.assertEqual(action, "continue_listen")

    def test_rule_never_interrupts_by_default(self):
        self.assertFalse(RuleConfig().allow_interrupt)


if __name__ == "__main__":
    unittest.main()
