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

    def test_speaking_stays_speaking_while_agent_speaks(self):
        self.assertEqual(
            normalize_state(
                "speaking",
                t_ms=100,
                user_speaking=True,
                user_bargein=True,
                agent_speaking=True,
                last_user_end_ms=None,
                ready_window_ms=1500,
            ),
            "speaking",
        )

    def test_apply_interrupted_hold_yields(self):
        self.assertEqual(apply_action("interrupted", "hold", user_speaking=True), "yielding")
        self.assertEqual(apply_action("yielding", "hold", user_speaking=True), "listening")
        self.assertEqual(apply_action("speaking", "hold", user_speaking=True, user_bargein=True), "interrupted")

    def test_normalize_interrupted_yields_then_listens(self):
        self.assertEqual(
            normalize_state("interrupted", t_ms=100, user_speaking=True, last_user_end_ms=None, ready_window_ms=1500),
            "yielding",
        )
        self.assertEqual(
            normalize_state("yielding", t_ms=100, user_speaking=True, last_user_end_ms=None, ready_window_ms=1500),
            "listening",
        )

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


    def test_user_backchannel_while_agent_speaking_does_not_interrupt(self):
        self.assertEqual(
            normalize_state(
                "speaking",
                t_ms=100,
                user_speaking=True,
                user_bargein=False,
                agent_speaking=True,
                last_user_end_ms=None,
                ready_window_ms=1500,
            ),
            "speaking",
        )

    def test_speaking_remains_decision_state_on_user_bargein(self):
        # 用户打断时，决策点仍在“说话”状态：由时机头决定继续(speak)还是让出(hold)
        self.assertEqual(
            normalize_state(
                "speaking",
                t_ms=100,
                user_speaking=True,
                user_bargein=True,
                agent_speaking=True,
                last_user_end_ms=None,
                ready_window_ms=1500,
            ),
            "speaking",
        )

    def test_agent_speech_end_returns_to_silence(self):
        self.assertEqual(
            normalize_state(
                "speaking",
                t_ms=10000,
                user_speaking=False,
                user_bargein=False,
                agent_speaking=False,
                last_user_end_ms=1000,
                ready_window_ms=1500,
            ),
            "silence",
        )

    def test_rule_never_interrupts_by_default(self):
        self.assertFalse(RuleConfig().allow_interrupt)


if __name__ == "__main__":
    unittest.main()
