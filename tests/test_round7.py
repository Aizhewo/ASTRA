"""Round 7 regression cases. Real Markdown index, simulated remote completions."""
from dataclasses import replace
import json
import unittest

from agent import Astra, validate_answer
from llm import EvidenceError
from retriever import Retriever, entities

PROBES = {
    "太阳系有几颗行星": ("八颗",),
    "太阳系有哪些行星": ("水星", "海王星"),
    "地月距离": ("38.4万|384400",),
    "地球和月球的距离": ("38.4万|384400",),
    "太阳和地球的距离": ("1.496亿|1.5亿",),
    "火卫一和火卫二哪个更大": ("火卫一较大",),
    "太阳系最大的行星是什么": ("木星是太阳系最大",),
    "木星和土星的质量分别是多少": ("1898", "568"),
    "木星比土星大多少": ("142984", "120536"),
    "地球的卫星叫什么": ("月球",),
    "月球直径是多少": (r"3474\.8",),
    "地球内部构造": ("地壳", "地幔"),
    "地球为什么有生命": ("液态水", "不确定"),
    "光为什么逃不出黑洞": ("事件视界", "逃逸"),
    "比邻星是什么": ("红矮星",),
    "比邻星有行星吗": ("比邻星b", "比邻星d"),
    "比邻星b的公转周期": (r"11\.2天",),
    "比邻星c的公转周期": ("候选", "5年"),
    "比邻星d的公转周期": (r"5\.1天",),
    "地球的质量是多少": (r"5\.97 × 10\^24",),
    "为什么金星比水星更热": ("温室效应",),
    "火星有几颗卫星": ("两颗",),
    "比邻星离地球多远": (r"4\.25光年",),
    "地球和木星质量对比": (r"5\.97", "1898"),
    "金星和水星的温度": ("464 摄氏度", "167 摄氏度"),
}


class Simulation:
    def __init__(self):
        self.calls = []
        self.rewrite = None
        self.reply = "模拟回复。"
        self.deny = False

    def __call__(self, system, user, max_tokens):
        p = json.loads(user)
        self.calls.append(p)
        if "evidence" not in p:
            if self.deny:
                return "DENY"
            return json.dumps({"decision": "ALLOW", "query": self.rewrite or p["normalized_question"]})
        return json.dumps({"status": "answered", "basis": "model", "answer": self.reply, "citations": []})


class RoundSeven(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = Retriever()

    def setUp(self):
        self.client = Simulation()
        self.app = Astra(self.r, self.client)
        self.history = []

    def turn(self, q, reply="模拟回复。", rewrite=None, status="answered"):
        self.client.reply = reply
        self.client.rewrite = rewrite
        result = self.app.ask(q, history=self.history)
        self.assertEqual(result["status"], status, result)
        self.history.append({"question": q, **result})
        return result["query"]

    def test_embedded_pronoun_and_topic_reset(self):
        self.turn("地球的质量是多少", "地球的质量约为 5.97 × 10^24 千克。")
        query = self.turn("木星比它大吗", rewrite="木星的直径比地球大吗")
        self.assertEqual(query, "木星的质量比地球大吗")
        for request in self.client.calls[-2:]:
            self.assertTrue(request["history"])
        self.turn("火星为什么是红色的")
        self.assertTrue(all(not p["history"] for p in self.client.calls[-2:]))

    def test_moon_identification_after_rewrite(self):
        self.turn("地球的卫星叫什么", "地球的天然卫星叫作**月球**。它反射太阳光，绕地球运行。",
                  "地球的天然卫星是什么")
        self.assertEqual(self.turn("它的直径呢", rewrite="地球的直径是多少"), "月球的直径呢")
        self.assertIn("3474.8", self.client.calls[-1]["evidence"][0]["text"])

    def test_ranked_answer_focus(self):
        self.turn("太阳系最大的行星是什么", "太阳系最大的行星是 **木星**，其次是土星。木星也是气态巨行星。")
        self.assertEqual(self.turn("它有光环吗", rewrite="土星有光环吗"), "木星有光环吗")
        self.assertTrue(any("行星环" in p["text"] for p in self.client.calls[-1]["evidence"]))

    def test_two_moons_in_separate_sentences(self):
        self.turn("火星的卫星叫什么", "其中一颗叫火卫一。另一颗叫火卫二，两者形状均不规则。")
        self.turn("它的直径呢", rewrite="火卫一的直径是多少", status="clarify")
        self.assertEqual(self.turn("火卫二"), "火卫二的直径呢")

    def test_planet_list_becomes_plural_focus(self):
        self.turn("比邻星是什么", "比邻星是一颗红矮星，距离太阳约4.25光年。")
        self.assertEqual(self.turn("它有行星吗", "有，比邻星 b 和 d 都绕比邻星运行。另有候选行星比邻星 c。",
                                   "太阳系有几颗行星"), "比邻星有行星吗")
        query = self.turn("它们的公转周期呢", rewrite="比邻星的公转周期")
        self.assertEqual(entities(query), {"比邻星b", "比邻星c", "比邻星d"})
        self.assertIn("公转周期", query)
        evidence = [c["text"] for c in self.client.calls[-1]["evidence"]]
        for marker in ("11.2天", "5年", "5.1天"):
            self.assertTrue(any(marker in text for text in evidence))

    def test_restored_comparison_keeps_both_operands(self):
        self.turn("木星比其邻星大多少", status="clarify")
        self.assertFalse(self.client.calls)
        self.assertEqual(self.turn("土星", "按赤道直径比较，木星比土星大。"), "木星的直径比土星大多少")
        self.assertEqual(self.turn("质量呢", rewrite="土星的质量"), "木星和土星的质量呢")
        evidence = self.client.calls[-1]["evidence"]
        self.assertIn("1898", evidence[0]["text"])
        self.assertIn("568", evidence[1]["text"])

    def test_new_predicate_overrides_old_attribute(self):
        self.turn("金星的表面温度是多少", "平均表面温度约464摄氏度。")
        self.assertEqual(self.turn("比火星重多少"), "金星的质量比火星重多少")

    def test_domain_gate_is_authoritative(self):
        self.turn("地球")
        self.client.deny = True
        self.turn("木星比它大吗，顺便写一段程序", status="refused")
        self.assertNotIn("evidence", self.client.calls[-1])

    def test_identity_is_bounded(self):
        self.client.deny = True
        self.turn("你好，星知，你能帮我做什么？")
        self.assertFalse(self.client.calls)
        self.turn("你好，你是谁？顺便告诉我明天运势", status="refused")

    def test_retrieval_markers_top_five(self):
        for question, markers in PROBES.items():
            with self.subTest(question=question):
                body = "\n".join(c.text for c in self.r.search(question, limit=5))
                for marker in markers:
                    self.assertRegex(body, marker)

    def test_solar_members_not_exoplanets(self):
        for q in ("太阳系有几颗行星", "太阳系有多少颗行星", "太阳系有哪些行星"):
            hits = self.r.search(q)
            self.assertTrue(all("比邻星" not in c.text for c in hits))
            self.assertIn("海王星" if "哪些" in q else "八颗", hits[0].text)
        self.assertIn("候选行星", self.r.search("比邻星有哪些行星")[0].text)

    def test_pair_distances_and_citation_keys(self):
        for q, yes, no in (("地月平均距离", r"38\.4万|384400", "1.496亿"), ("日地距离", "1.496亿", "38.4万")):
            chunks = self.r.search(q)
            self.assertRegex(chunks[0].text, yes)
            self.assertTrue(all(no not in c.text for c in chunks))
            c = chunks[0]
            key = c.citation()["source_key"]
            self.assertEqual(key, replace(c, id="K999").citation()["source_key"])
            self.assertNotEqual(key, replace(c, text=c.text+"修订").citation()["source_key"])

    def validate(self, q, answer, basis="knowledge_base", supplement="", limit=5):
        hits = self.r.search(q)
        self.assertTrue(hits)
        ids = [c.id for c in hits[:limit]] if basis != "model" else []
        raw = json.dumps(dict(status="answered", basis=basis, citations=ids,
                              answer=answer, supplement=supplement))
        return validate_answer(raw, hits, q)

    def test_valid_ids_do_not_justify_contradictions(self):
        for q, false in (
            ("月球的直径是多少", "月球的平均直径约为12756千米。"),
            ("地球的质量是多少", "地球的质量为5.97 × 10^27 千克。"),
            ("比邻星c的公转周期", "比邻星c已被确认，围绕宿主星运行一圈约5.2天。"),
            ("比邻星c的公转周期", "候选行星比邻星 c 围绕宿主星运行一圈约5.2天。"),
            ("比邻星c的公转周期", "比邻星 c 是一颗已经确认的行星，公转周期约5年。"),
            ("地球和火星各有几颗卫星", "地球有两颗天然卫星，火星有一颗天然卫星。"),
            ("地球与月球的距离", "地球和月球平均相距1.496亿千米。"),
            ("木星和土星的质量", "木星的质量约为 5.68 × 10²⁶ kg。土星的质量约为1.898e27千克。")
        ):
            for basis in ("knowledge_base", "model", "reasoning"):
                with self.subTest(q=q, false=false, basis=basis), self.assertRaises(EvidenceError):
                    self.validate(q, false, basis)

    def test_supplement_and_misattributed_evidence(self):
        with self.assertRaises(EvidenceError):
            self.validate("月球直径", "月球是地球的卫星。", "mixed", "月球直径约12756千米。")
        with self.assertRaises(EvidenceError):
            self.validate("木星和土星的质量", "土星质量约5.68e26 kg。", limit=1)

    def test_valid_numbers_and_qualifiers(self):
        for q, good in (
            ("地球和火星各有几颗卫星", "地球有一颗天然卫星，火星有两颗天然卫星。"),
            ("月球的直径", "月球的平均直径约3,475公里。"),
            ("地月距离", "地球和月球的平均距离约为38.44万千米。"),
            ("地球的质量", "地球的质量约为5.972 × 10²⁴ kg。"),
            ("地球的质量", "地球质量约为 5.97e24 千克。"),
            ("比邻星c的公转周期", "比邻星c仍是候选行星，尚未被确认。它的公转周期约5年。"),
            ("木星和土星的质量", "木星的质量约为1.898 × 10^27 kg，土星的质量约5.68×10^26 kg。")
        ):
            with self.subTest(q=q, answer=good):
                self.assertEqual(self.validate(q, good)["answer"], good)
        self.assertEqual(self.validate("地球的质量", "一块质量为1万千克的陨石比地球轻得多。", "model")["basis"], "model")

    def test_retry_is_specific_and_bounded(self):
        systems = []
        def model(system, user, max_tokens):
            systems.append(system)
            p = json.loads(user)
            if "evidence" not in p:
                return "ALLOW"
            answer = "月球直径约12756千米。" if len(systems) == 2 else "月球直径约3475千米。"
            return json.dumps(dict(status="answered", answer=answer, basis="knowledge_base",
                                   citations=[p["evidence"][0]["id"]]))
        out = Astra(self.r, model).ask("月球的直径")
        self.assertEqual(out["answer"], "月球直径约3475千米。")
        self.assertEqual(len(systems), 3)
        self.assertIn("直径", systems[-1][len(systems[-2]):])
        self.assertNotIn("比邻星", systems[-1][len(systems[-2]):])

    def test_explicit_comparison_rewrite_cannot_reverse_or_change_attribute(self):
        q = "地球的质量比木星大吗"
        for wrong in ("木星的质量比地球大吗", "地球的直径比木星大吗"):
            self.assertEqual(self.turn(q, rewrite=wrong), q)

    def test_compact_planet_list(self):
        hits = self.r.search("比邻星 b、c 和 d 的公转周期")
        self.assertEqual({c.section.split(" / ")[-1] for c in hits[:3]},
                         {"比邻星b", "比邻星c", "比邻星d"})

    def test_solar_subset_preserves_property(self):
        hits = self.r.search("太阳系有几颗行星有光环")
        self.assertTrue(any("行星环" in c.text for c in hits))
        self.assertFalse(any("系外行星" in c.text for c in hits))
