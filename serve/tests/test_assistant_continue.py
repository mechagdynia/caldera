"""Trailing assistant message continuation (#1245): open turn instead of closing and reopening."""
from __future__ import annotations

import http.client
import json
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate, is_assistant_continuation
from serve.handler import serve
from serve.models.deepseek41 import EOS as DS_EOS, DeepseekTemplate
from serve.models.ernie55 import END as ERNIE_END, THINK as ERNIE_THINK, THINK_END as ERNIE_THINK_END, Ernie55Template
from serve.models.mistral5 import EOS as M5_EOS, THINK as M5_THINK, THINK_END as M5_THINK_END, Mistral5Template
from serve.models.nemotron_h import IM_END as NEM_END, NemotronHTemplate
from serve.models.qwen import Qwen
from serve.models.qwen4 import Qwen4Template
from serve.models.qwen4_encoding import IM_END as Q4_END, THINK_C as Q4_THINK_C, THINK_O as Q4_THINK_O
from serve.service import Service
from serve.util.text import ByteTokenizer

TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"


class AssistantContinueUnitTests(unittest.TestCase):
    def test_helper_detection(self):
        self.assertFalse(is_assistant_continuation([]))
        self.assertFalse(is_assistant_continuation([{"role": "user", "content": "hi"}]))
        self.assertTrue(is_assistant_continuation([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "The answer is "},
        ]))
        self.assertFalse(is_assistant_continuation([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": {}}}]},
        ]))

    def test_default_jinja_continuation_and_whitespace(self):
        t = ChatTemplate.from_file(TEMPLATE)
        msgs = [
            {"role": "user", "content": "Count"},
            {"role": "assistant", "content": "The answer is "},
        ]
        prompt = t.render(msgs, continue_final_message=True)
        self.assertTrue(prompt.endswith("The answer is "), repr(prompt))
        self.assertFalse(prompt.endswith("<|im_end|>\n"))
        self.assertEqual(prompt.count("<|im_start|>assistant"), 1)

        # Open reasoning_content with empty content leaves <think> open
        msgs_think = [
            {"role": "user", "content": "Solve"},
            {"role": "assistant", "content": "", "reasoning_content": "Step 1: "},
        ]
        p_think = t.render(msgs_think, continue_final_message=True)
        self.assertTrue(p_think.endswith("<think>\nStep 1: "), repr(p_think))
        self.assertNotIn("</think>", p_think)

    def test_generic_pack_jinja_fallback_strips_closer(self):
        pack_src = (
            "{%- for m in messages -%}"
            "{{ '<|turn>' + m.role + '\n' + m.content + '<turn|>\n' }}"
            "{%- endfor -%}"
            "{%- if add_generation_prompt -%}{{ '<|turn>model\n' }}{%- endif -%}"
        )
        t = ChatTemplate(pack_src)
        msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "{"}]
        out = t.render(msgs, continue_final_message=True)
        self.assertTrue(out.endswith("{"), repr(out))
        self.assertFalse(out.endswith("<turn|>"))
        self.assertEqual(out.count("<|turn>assistant"), 1)

    def test_mistral5_continuation(self):
        t = Mistral5Template()
        msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello "}]
        out = t.render(msgs, continue_final_message=True)
        self.assertTrue(out.endswith("Hello "), repr(out))
        self.assertFalse(out.endswith(M5_EOS))

        # Reasoning-only leaves [THINK] open
        msgs_r = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "", "reasoning_content": "hmm"}]
        out_r = t.render(msgs_r, continue_final_message=True)
        self.assertTrue(out_r.endswith(M5_THINK + "hmm"), repr(out_r))
        self.assertNotIn(M5_THINK_END, out_r)

        # Tool calls stay closed
        msgs_tc = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": {}}}]},
        ]
        out_tc = t.render(msgs_tc, continue_final_message=True)
        self.assertTrue(out_tc.endswith(M5_EOS), repr(out_tc))

    def test_qwen4_continuation(self):
        t = Qwen4Template()
        msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Result: "}]
        out = t.render(msgs, continue_final_message=True)
        self.assertTrue(out.endswith("Result: "), repr(out))
        self.assertFalse(out.endswith(Q4_END + "\n"))
        self.assertEqual(out.count("<|im_start|>assistant"), 1)

        msgs_r = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "", "reasoning_content": "check "}]
        out_r = t.render(msgs_r, continue_final_message=True)
        self.assertTrue(out_r.endswith(Q4_THINK_O + "check "), repr(out_r))
        self.assertNotIn(Q4_THINK_C, out_r)

    def test_deepseek41_ernie55_nemotron_continuation(self):
        msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Prefix: "}]

        ds = DeepseekTemplate().render(msgs, continue_final_message=True)
        self.assertTrue(ds.endswith("Prefix: "), repr(ds))
        self.assertFalse(ds.endswith(DS_EOS))

        er = Ernie55Template().render(msgs, continue_final_message=True)
        self.assertTrue(er.endswith("Prefix: "), repr(er))
        self.assertFalse(er.endswith(ERNIE_END))

        er_r = Ernie55Template().render(
            [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "", "reasoning_content": "plan"}],
            continue_final_message=True,
        )
        self.assertTrue(er_r.endswith(ERNIE_THINK + "plan"), repr(er_r))
        self.assertNotIn(ERNIE_THINK_END, er_r)

        nem = NemotronHTemplate().render(msgs, continue_final_message=True)
        self.assertTrue(nem.endswith("Prefix: "), repr(nem))
        self.assertFalse(nem.endswith(NEM_END + "\n"))
        self.assertEqual(nem.count("<|im_start|>assistant"), 1)

    def test_service_prepare_thinking_and_effort_end(self):
        tok = ByteTokenizer()
        eng = MockEngine(tok, "42", max_context=4096)
        svc = Service(eng, tok, ChatTemplate.from_file(TEMPLATE), dialect=Qwen())
        svc.effort_end = True

        # Text continuation -> thinking=False, no effort_end system injection
        msgs_text = [{"role": "user", "content": "What is 6*7?"}, {"role": "assistant", "content": "The answer is "}]
        ids, thinking, _ = svc.prepare(msgs_text, None, {"reasoning_effort": "low"}, max_new=32)
        self.assertFalse(thinking)
        rendered, _, _ = svc.render_text(msgs_text, None, {"reasoning_effort": "low"})
        self.assertTrue(rendered.endswith("The answer is "))
        # effort_end must not inject a late system turn after the user/assistant turns
        self.assertLess(rendered.rfind("<|im_start|>system\n"), rendered.find("<|im_start|>user\n"))

        # Reasoning-only continuation -> thinking=True
        msgs_think = [{"role": "user", "content": "Solve"}, {"role": "assistant", "content": "", "reasoning_content": "Step 1"}]
        _, thinking_r, _ = svc.prepare(msgs_think, None, {}, max_new=32)
        self.assertTrue(thinking_r)

        # Tool-call trailing assistant -> not a continuation (stays closed + thinking=True)
        msgs_tc = [
            {"role": "user", "content": "Call f"},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": {}}}]},
        ]
        _, thinking_tc, _ = svc.prepare(msgs_tc, None, {}, max_new=32)
        self.assertTrue(thinking_tc)


class AssistantContinueHttpTests(unittest.TestCase):
    def _post(self, port, path, body):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            c.request("POST", path, body=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
            r = c.getresponse()
            return r.status, json.loads(r.read().decode())
        finally:
            c.close()

    def test_openai_and_anthropic_prefill_parsed_as_content(self):
        tok = ByteTokenizer()
        # MockEngine replies with plain continuation text (no </think> tag); if parser started in reasoning mode,
        # it would wrongly classify "42." as reasoning instead of content.
        eng = MockEngine(tok, "42.", max_context=4096)
        svc = Service(eng, tok, ChatTemplate.from_file(TEMPLATE), model_name="M")
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        port = httpd.server_address[1]

        code, body = self._post(port, "/v1/chat/completions", {
            "model": "M",
            "messages": [
                {"role": "user", "content": "6*7?"},
                {"role": "assistant", "content": "The answer is "},
            ],
            "max_tokens": 16,
        })
        self.assertEqual(code, 200)
        msg = body["choices"][0]["message"]
        self.assertEqual(msg["content"], "42.")
        self.assertIsNone(msg.get("reasoning_content"))

        code, body = self._post(port, "/v1/messages", {
            "model": "M",
            "messages": [
                {"role": "user", "content": "6*7?"},
                {"role": "assistant", "content": "The answer is "},
            ],
            "max_tokens": 16,
        })
        self.assertEqual(code, 200)
        text_blocks = [b["text"] for b in body["content"] if b.get("type") == "text"]
        self.assertEqual(text_blocks, ["42."])

    def test_add_generation_prompt_gating(self):
        tok = ByteTokenizer()
        eng = MockEngine(tok, "ok", max_context=4096)
        msgs = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "prefix "},
        ]
        # Default Jinja template (render_prompt)
        svc = Service(eng, tok, ChatTemplate.from_file(TEMPLATE), model_name="M")
        # Passing add_generation_prompt=True explicitly must not raise TypeError and must continue
        out_true = svc.render_prompt(msgs, None, {"add_generation_prompt": True})
        self.assertTrue(out_true.endswith("prefix "))
        self.assertNotIn("<|im_end|>", out_true.split("prefix ")[-1])
        # Passing add_generation_prompt=False must keep the trailing assistant turn closed
        out_false = svc.render_prompt(msgs, None, {"add_generation_prompt": False})
        self.assertTrue(out_false.endswith("<|im_end|>\n"))

        # Segmented template (render_text / render_spans, e.g. Qwen4Template)
        qsvc = Service(eng, tok, Qwen4Template(), model_name="Q")
        q_true, _, _ = qsvc.render_text(msgs, None, {"add_generation_prompt": True})
        self.assertTrue(q_true.endswith("prefix "))
        q_false, _, _ = qsvc.render_text(msgs, None, {"add_generation_prompt": False})
        self.assertTrue(q_false.endswith("<|im_end|>\n"))


if __name__ == "__main__":
    unittest.main()
