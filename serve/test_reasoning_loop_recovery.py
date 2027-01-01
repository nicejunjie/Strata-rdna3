"""CPU-only regression for reasoning-loop handling: python -m unittest serve.test_reasoning_loop_recovery."""
import threading
import unittest
from serve.server import (Service, ByteTokenizer, MockEngine, REASONING_WRAP_UP, LOOP_CHECKS, LOOP_COVERAGE,
                          reasoning_repeat_coverage)

# ~11,000 words repeating one 20-word passage: past the trigger (coverage ~1.0) for many looks in a row
LOOP = ('Let me examine the conversation cache parking trigger again and check every step of the flow before I '
        'write the call. ') * 700
# the same passage held for fewer looks than LOOP_CHECKS (one token a byte in this tokenizer), then new words
SPIKE = 90


class Tokenizer(ByteTokenizer):
    def token_bytes(self, token):
        return self.SPECIALS[token - 256].encode() if token >= 256 else bytes([token])


class RecordingEngine(MockEngine):
    def __init__(self, tokenizer, scripts):
        super().__init__(tokenizer, scripts, max_context=200000)
        self.calls = []
        self.sampling_calls = []

    def generate(self, ids, max_new, sampling, cancel, **kwargs):
        self.calls.append((list(ids), max_new))
        self.sampling_calls.append(dict(sampling or {}))
        yield from super().generate(ids, max_new, sampling, cancel, **kwargs)


class ReasoningLoopRecovery(unittest.TestCase):
    def setUp(self):
        self.tok = Tokenizer()
        self.ids = self.tok.encode('<|im_start|>user\nSolve this unchanged task<|im_end|>\n'
                                   '<|im_start|>assistant\n<think>\n', parse_special=True)

    def service(self, scripts, mode=None):
        engine = RecordingEngine(self.tok, scripts)
        service = Service(engine, self.tok, None)
        service.answer_room = False      # these cases test the loop guards at the cap itself
        if mode is not None:
            service.reasoning_loop_recovery = mode
        return engine, service

    def run_service(self, service, max_new=60000, sampling=None, ids=None):
        return list(service.run(ids or self.ids, True, [], max_new, sampling or {}, threading.Event()))

    def test_repetition_and_novel_work(self):
        self.assertEqual(reasoning_repeat_coverage(' '.join(str(i) for i in range(4000))), 0)
        self.assertGreater(reasoning_repeat_coverage(LOOP), .9)

    def test_a_loop_written_as_one_long_word(self):
        """#1753: a 24k-digit string cycling an 11-digit pattern is one word to the split and never one token twice."""
        self.assertEqual(reasoning_repeat_coverage('Counting the digits of 9^104. ' + '58747693387' * 3000), 1)
        counted = 'Digits: ' + ''.join(str(i) for i in range(1000))     # 2,893 chars that never repeat
        self.assertEqual(reasoning_repeat_coverage(counted), 0)
        self.assertEqual(reasoning_repeat_coverage('58747693387' * 100), 0)   # a tail too short to judge

    def test_recover_is_the_default_with_the_measured_trigger(self):
        _, service = self.service(['x'])
        self.assertEqual(service.reasoning_loop_recovery, 'recover')
        self.assertEqual((service.loop_coverage, service.loop_checks), (LOOP_COVERAGE, LOOP_CHECKS))

    def test_recover_closes_the_thinking_and_the_model_answers(self):
        """[claude 12-31] The thinking is closed with the budget's wrap-up; the answer follows from the same session."""
        engine, service = self.service([LOOP, 'Complete solution.'])
        events = self.run_service(service, sampling={'temperature': .6, 'top_k': 20, 'seed': 7})
        self.assertEqual(len(engine.calls), 2)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 1)
        self.assertEqual(events[-1][1]['finish'], 'stop')
        content = ''.join(e.text or '' for kind, e in events if kind == 'event' and e.kind == 'content')
        self.assertEqual(content, 'Complete solution.')
        first, second = engine.calls[0][0], engine.calls[1][0]
        self.assertEqual(second[:len(first)], first)                     # the prompt and every token so far ...
        wrap = self.tok.encode(REASONING_WRAP_UP, parse_special=True)
        self.assertEqual(second[-len(wrap):], wrap)                      # ... then the wrap-up, nothing else
        generated = second[len(first):-len(wrap)]
        self.assertEqual(self.tok.decode(generated), LOOP[:len(generated)])
        self.assertEqual(engine.sampling_calls[1], engine.sampling_calls[0])   # the client's sampling, unchanged
        self.assertEqual(engine.calls[1][1], 60000 - len(generated) - len(wrap))   # never more output than asked

    def test_recover_works_with_any_system_prompt(self):
        """No effort sentence of ours is needed: an outside client's prompt is never changed."""
        ids = self.tok.encode('<|im_start|>system\nYou are DSH.<|im_end|>\n<|im_start|>user\nTask<|im_end|>\n'
                              '<|im_start|>assistant\n<think>\n', parse_special=True)
        engine, service = self.service([LOOP, 'Answer.'])
        events = self.run_service(service, ids=ids)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 1)
        self.assertEqual(engine.calls[1][0][:len(ids)], ids)

    def test_a_short_spike_of_repetition_is_not_a_loop(self):
        """Fewer than LOOP_CHECKS looks in a row over the trigger: one pass, nothing changed (replies that get out
        by themselves); the same passage held three times longer is a loop."""
        novel = ' '.join(f'w{i}' for i in range(6000))
        passage = LOOP[:LOOP.index('. ') + 2]
        engine, service = self.service([novel + ' ' + passage * SPIKE + ' ' + novel + '\n</think>\nAnswer.'])
        events = self.run_service(service, max_new=200000)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)
        text = ''.join(e.text or '' for kind, e in events if kind == 'event')
        self.assertTrue(text.endswith('Answer.'))
        engine, service = self.service([novel + ' ' + passage * SPIKE * 3 + ' ' + novel + '\n</think>\nA.', 'x'])
        events = self.run_service(service, max_new=200000)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 1)

    def test_stop_mode_ends_the_reply_at_the_loop(self):
        engine, service = self.service([LOOP], 'stop')
        events = self.run_service(service)
        self.assertEqual(len(engine.calls), 1)                   # no second pass
        self.assertEqual(events[-1][1]['finish'], 'length')
        self.assertLess(events[-1][1]['completion_tokens'], 30000)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)

    def test_stop_mode_ends_a_loop_written_as_one_long_word(self):
        """#1753: the word count never sees the digits, so only the tail's period ends the reply."""
        engine, service = self.service(['9^104 = ' + '58747693387' * 3000], 'stop')
        events = self.run_service(service)
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(events[-1][1]['finish'], 'length')
        self.assertLess(events[-1][1]['completion_tokens'], 8000)

    def test_disabled_is_one_pass(self):
        engine, service = self.service([LOOP, 'Complete solution.'], False)
        events = self.run_service(service, max_new=16384)
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)
        self.assertEqual(events[-1][1]['completion_tokens'], 16384)
        self.assertEqual(service.repeat_stop_tokens, 256)        # the single-token guard does not see passages

    def test_repeated_final_text_is_not_touched(self):
        """Only the thinking is watched: an answer is never cut or closed by this."""
        engine, service = self.service([LOOP])
        events = list(service.run(self.ids, False, [], 40000, {}, threading.Event()))
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)

    def test_cancel_during_reasoning_does_not_start_recovery(self):
        engine, service = self.service([LOOP, 'Unused'])
        cancel = threading.Event()
        events = []
        for event in service.run(self.ids, True, [], 40000, {}, cancel):
            events.append(event)
            if event[0] == 'event':
                cancel.set()
        self.assertEqual(len(engine.calls), 1)
        self.assertEqual(events[-1][1]['finish'], 'cancel')
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 0)

    def test_batch_status_and_history_record_recovery(self):
        engine, service = self.service([LOOP, 'Answer.'])
        engine.batch = 2
        events = self.run_service(service)
        self.assertEqual(events[-1][1]['reasoning_recoveries'], 1)
        self.assertEqual(service.history[-1]['reasoning_recoveries'], 1)
        self.assertGreaterEqual(service.history[-1]['reasoning_repeat_coverage'], LOOP_COVERAGE)
        self.assertFalse(service.status['busy'])
        self.assertEqual(service.live_reqs, {})


class LoopAtTheHold(unittest.TestCase):
    """[claude 12-31] "recover" closes the thinking only where the engine holds, so the reply does not depend on how
    far the engine ran ahead (timing: another request beside it, a slower card)."""

    def run_engine(self, thought, mode='recover', **kw):
        from serve.test_thinking_hold import ThinkTokenizer, WindowEngine
        tok = ThinkTokenizer()
        engine = WindowEngine(tok, thought=thought, **kw)
        engine.max_context = 200000
        service = Service(engine, tok, None)
        service.answer_room = False
        service.reasoning_loop_recovery = mode
        ids = tok.encode('<|im_start|>user\nTask<|im_end|>\n<|im_start|>assistant\n<think>\n', parse_special=True)
        events = list(service.run(ids, True, [], 100000, {}, threading.Event()))
        text = ''.join(e.text or '' for kind, e in events if kind == 'event')
        return text, events[-1][1], engine.passes

    def test_the_wrap_up_is_the_same_whatever_the_engine_ran_ahead(self):
        replies = {self.run_engine(LOOP[:60000], windows=w, overrun=o)[0]
                   for w, o in (((3, 2, 4), True), ((1,), False), ((7, 5, 9), True), ((16,), True))}
        self.assertEqual(len(replies), 1)
        text, done, passes = self.run_engine(LOOP[:60000])
        self.assertEqual(done['reasoning_recoveries'], 1)
        self.assertIn(REASONING_WRAP_UP.split('</think>')[0].strip(), text)
        self.assertTrue(text.endswith('The answer is 4.'))
        from serve.test_thinking_hold import ThinkTokenizer
        wrap_len = len(ThinkTokenizer().encode(REASONING_WRAP_UP, parse_special=True))
        self.assertLessEqual(passes[-1]['read'], wrap_len + 1)       # only the wrap-up is read: the live session
        self.assertTrue(all(p['reused'] >= passes[0]['prompt'] - 1 for p in passes[1:]))   # always the live session

    def test_a_long_reply_without_a_loop_is_the_same_as_with_the_guard_off(self):
        novel = ' '.join(f'word{i}' for i in range(4000))          # ~35,000 tokens, holds every 2,048
        on, done, passes = self.run_engine(novel)
        off, _, _ = self.run_engine(novel, mode=False)
        self.assertEqual(on, off)
        self.assertEqual(done['reasoning_recoveries'], 0)
        self.assertGreater(len(passes), 1)                           # it did stop at holds on the way

    def test_a_short_reply_gets_no_hold(self):
        """(its pass carries the first hold, at 4,096 tokens, which the end of the thinking clears: one pass)"""
        _, _, passes = self.run_engine('A short thought. ' * 100)
        self.assertEqual(len(passes), 1)


if __name__ == '__main__':
    unittest.main()
