"""Round 8. No network. Exercise real retrieval, validation and recovery."""
from contextlib import redirect_stderr
from io import StringIO
import json
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent import Astra, validate_answer
from llm import LLMError, LLMFormatError
from retriever import Retriever


def reply(text, ids):
    return json.dumps({"status": "answered", "basis": "knowledge_base",
                       "answer": text, "citations": ids}, ensure_ascii=False)


class Replay:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    def __call__(self, system, user, max_tokens):
        self.calls.append((system, json.loads(user)))
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = Retriever()

    def check_text(self, text, question="比邻星是什么"):
        hits = self.index.search(question)
        return validate_answer(reply(text, [c.id for c in hits]), hits, question)

    def test_scale_and_estimated_subject(self):
        for end in ("其直径约19.5万千米", "它的直径约20万千米"):
            self.check_text("比邻星是一颗红矮星。按太阳直径约139万千米估算，"+end+"。")
        with self.assertRaises(LLMFormatError) as error:
            self.check_text("比邻星是一颗红矮星。按太阳直径约139万千米估算，其直径约139万千米。")
        self.assertEqual(error.exception.code, "NUMBER")

    def test_candidate_context(self):
        for answer in (
            "比邻星有已确认的行星，另有候选行星比邻星 c。",
            "除了已确认的行星外，还有候选行星比邻星c，候选轨道周期约5年。",
            "比邻星c仍是候选行星，尚未被确认。",
            "已确认的行星之外，还有一颗候选行星比邻星 c。"):
            with self.subTest(answer=answer):
                self.check_text(answer)
        for answer, code in (("比邻星c已经被确认。", "CANDIDATE"),
                             ("已确认的行星是比邻星c。", "CANDIDATE"),
                             ("比邻星c的公转周期约5.2天。", "PERIOD")):
            with self.subTest(answer=answer):
                with self.assertRaises(LLMFormatError) as error:
                    self.check_text(answer)
                self.assertEqual(error.exception.code, code)

    def test_redundant_citations_and_repair_budget(self):
        for subject in ("地球", "比邻星", "木星", "月球"):
            q = subject+"是什么"
            a, b = self.index.search(q)[:2]
            first = a.text.split("。")[0]+"。"
            client = Replay("ALLOW", reply(first+f"[{a.id}]【{a.id}、{b.id}】", [a.id, b.id]))
            out = Astra(self.index, client).ask(q)
            self.assertEqual(out["basis"], "knowledge_base")
            self.assertEqual(out["answer"], first)
            self.assertEqual(len(client.calls), 2)

    def test_unknown_or_undeclared_citation_stays_invalid(self):
        q = "比邻星是什么"
        hits = self.index.search(q)
        for marker in ("[K999]", f"【{hits[1].id}】", "https://example.org", hits[0].id):
            with self.assertRaises(LLMFormatError) as error:
                validate_answer(reply("比邻星是红矮星。"+marker, [hits[0].id]), hits, q)
            self.assertEqual(error.exception.code, "CITATION")

    def test_failures_show_only_matching_original_and_support_followup(self):
        old = [{"question": "它的直径呢", "answer": "月球的平均直径约3474.8千米。", "query": "月球的直径"}]
        for q in ("比邻星是什么", "什么是比邻星？", "请问比邻星是什么？"):
            client = Replay("ALLOW", "invalid", reply("不应显示", ["K999"]), "ALLOW", '{"status":"insufficient"}')
            app = Astra(self.index, client)
            out = app.ask(q, history=old)
            intro = self.index.search("比邻星")[0]
            self.assertEqual(out["status"], "answered")
            self.assertEqual(out["basis"], "extract")
            self.assertEqual(out["diagnostic"], "CITATION")
            self.assertEqual(out["answer"], intro.text)
            self.assertEqual(out["sources"], [intro.citation()])
            self.assertEqual(len(client.calls), 3)
            follow = app.ask("它有行星吗", history=[dict(question=q, **out)])
            self.assertEqual(follow["query"], "比邻星有行星吗")
            self.assertEqual(client.calls[-1][1]["history"][0]["basis"], "extract")

    def test_same_behavior_for_other_objects(self):
        for name in ("木星", "太阳", "地球", "月球", "黑洞", "中子星"):
            client = Replay("ALLOW", "{}", "{}")
            out = Astra(self.index, client).ask(name+"是什么")
            self.assertEqual(out["basis"], "extract")
            self.assertIn(name, out["answer"])
            self.assertEqual(out["diagnostic"], "SCHEMA")

    def test_no_extract_for_other_intent_or_missing_passage(self):
        for q in ("比邻星离地球多远", "比邻星是什么，顺便写代码", "木星和比邻星哪个更大"):
            out = Astra(self.index, Replay("ALLOW", "oops", "oops")).ask(q)
            self.assertEqual(out["status"], "error")
            self.assertEqual(out["sources"], [])
        with TemporaryDirectory() as tmp:
            out = Astra(Retriever(tmp), Replay("ALLOW", "oops", "oops")).ask("地球是什么")
            self.assertEqual(out["status"], "error")

    def test_deny_transport_and_clarification_keep_original_contract(self):
        for script, expected in (
            (["DENY"], "refused"), (["bad", "bad"], "error"),
            (['{"decision":"CLARIFY"}'], "clarify"),
            (["ALLOW", LLMError("测试网络错误")], "error"),
            (["ALLOW", '{"status":"refused"}'], "refused"),
            (["ALLOW", '{"status":"insufficient"}'], "insufficient")):
            out = Astra(self.index, Replay(*script)).ask("比邻星是什么")
            self.assertEqual(out["status"], expected)
            self.assertEqual(out["sources"], [])

    def test_shared_retry_and_private_diagnostics(self):
        client = Replay("raw-secret", "ALLOW", " ")
        buf = StringIO()
        with patch.dict(os.environ, ASTRA_DEBUG="1"), redirect_stderr(buf):
            out = Astra(self.index, client).ask("比邻星是什么")
        self.assertEqual(len(client.calls), 3)
        self.assertEqual(out["basis"], "extract")
        self.assertEqual(buf.getvalue().splitlines(), [
            "[ASTRA] stage=gate code=JSON action=retry",
            "[ASTRA] stage=answer code=EMPTY action=exhausted"])

    def test_specific_error_and_quiet_default(self):
        client = Replay("ALLOW", "{}", "bad")
        buf = StringIO()
        with patch.dict(os.environ, ASTRA_DEBUG="0"), redirect_stderr(buf):
            out = Astra(self.index, client).ask("比邻星的质量是多少")
        self.assertEqual(buf.getvalue(), "")
        self.assertIn("回答阶段", out["answer"])
        self.assertIn("JSON", out["answer"])

    def test_successful_retry_precedes_extract(self):
        q = "比邻星是什么"
        intro = self.index.search(q)[0]
        client = Replay("ALLOW", reply("无效来源", ["K999"]), reply(intro.text, [intro.id]))
        out = Astra(self.index, client).ask(q)
        self.assertEqual(out["basis"], "knowledge_base")
        self.assertIn("引用只放在", client.calls[-1][0])
        self.assertEqual(len(client.calls), 3)

    def test_gate_rewording_keeps_local_definition(self):
        for query in ("比邻星的基本特征", "请简要介绍比邻星的基本信息", "比邻星的天文学定义"):
            gate = json.dumps({"decision": "ALLOW", "query": query})
            intro = self.index.search("比邻星")[0]
            client = Replay(gate, reply(intro.text, [intro.id]))
            out = Astra(self.index, client).ask("比邻星是什么")
            hits = client.calls[-1][1]["evidence"]
            self.assertEqual(hits[0]["id"], intro.id)
            self.assertLessEqual(len(hits), 5)
            self.assertEqual(len({c["id"] for c in hits}), len(hits))
            self.assertEqual(out["basis"], "knowledge_base")
            self.assertEqual(len(client.calls), 2)
