"""Replay the third audit with the real local index and synthetic answers."""
import json
import unittest
from unittest.mock import patch

from agent import Astra, validate_answer
from config import get_api_key
from conversation import resolve_context, independent_turn
from llm import EvidenceError
from retriever import Retriever


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = Retriever()

    def check(self, query, body, ids=None, basis="knowledge_base"):
        hits = self.index.search(query, limit=5)
        self.assertTrue(hits)
        payload = dict(status="answered", answer=body, basis=basis,
                       citations=ids or [c.id for c in hits])
        return validate_answer(json.dumps(payload), hits, query)

    def reject(self, code, *args):
        with self.assertRaises(EvidenceError) as error:
            self.check(*args)
        self.assertEqual(error.exception.code, code)

    def test_orbits(self):
        for planet, good, bad in [('b','11天','5.1天'),('d','5天','11.2天'),('c','5年','11.2天')]:
            intro = '比邻星' + planet + '的候选轨道周期' if planet == 'c' else '比邻星' + planet + '的公转周期'
            self.reject('PERIOD', intro, intro+'约'+bad)
            self.check(intro, intro+'约'+good)
        q = '比邻星b和d的公转周期分别是多少'
        self.check(q, '比邻星b和d的公转周期分别约11.2天和5.1天。')
        self.reject('PERIOD', q, '比邻星b和d的公转周期分别约5.1天和11.2天。')
        self.reject('CANDIDATE','比邻星有行星吗','比邻星b和比邻星c都是已经确认的行星。')
        self.check('比邻星有行星吗','比邻星b和d已确认，另有候选行星比邻星c。')

    def test_orbit_sources(self):
        q = "比邻星b和d的公转周期分别是多少"
        one = [c.id for c in self.index.search(q) if "0.049天文单位" in c.text]
        self.assertTrue(one)
        self.reject("SUPPORT", q, "比邻星b和d的周期分别是11.2天和5.1天。", one)
        self.reject("PERIOD", "比邻星d的公转周期", "约11.2天。")

    def test_reasoning_premises(self):
        q = '木星和土星的质量分别是多少'
        good = '木星和土星的质量分别是1.898 × 10^27 kg和5.68 × 10^26 kg。'
        ids = [c.id for c in self.index.search(q) if '木星的质量约为' in c.text]
        self.assertTrue(ids)
        self.reject('SUPPORT', q, good, ids, 'reasoning')
        self.reject('NUMBER', q, '木星和土星的质量分别是5.68 × 10^26 kg和1.898 × 10^27 kg。')
        self.check(q, good+'所以木星质量约为土星的3.34倍。', None, 'reasoning')

    def test_short_and_units(self):
        for a in ['约为5.97 × 10^27 kg。', '地球质量约5.97 × 10^{27} kg。']:
            self.reject('NUMBER','地球的质量是多少',a)
        self.reject('NUMBER','地球平均表面温度','地球平均表面温度约464摄氏度。')
        self.reject('NUMBER','地球平均密度','地球的平均密度约1326千克/立方米。')
        self.check('地球平均密度','地球平均密度约5514 kg/m³。')

    def test_controls(self):
        self.check('金星有几颗天然卫星','金星没有天然卫星，即0颗天然卫星。')
        self.check('月球的直径','地球的直径约12756千米。相比之下，月球的直径约3475千米。')
        self.reject('SUBJECT','月球的直径','地球的直径约12756千米。')

    def test_focus(self):
        for q, a, follow, expected in [
            ('地球的卫星叫什么','地球只有一颗天然卫星，就是月球。作对比，火星有火卫一和火卫二。','它的直径呢','月球'),
            ('比邻星有行星吗','有，两颗已确认的行星分别称为 b 和 d。','它们的公转周期呢','比邻星b、比邻星d'),
            ('比邻星有行星吗','比邻星 b 是一颗系外行星，另一颗名为 d。','它们的公转周期呢','比邻星b、比邻星d'),
            ('地球的内部构造是什么','地球有地核。','比火星大吗','地球比火星大吗')]:
            h = [dict(question='地球',answer='地球是行星。'),dict(question=q,answer=a)]
            result = resolve_context(follow, history=h)
            self.assertIn(expected, result.query)
            self.assertFalse(result.ambiguous)
        self.assertTrue(resolve_context('比木星远吗','地球的质量是多少').ambiguous)
        self.assertTrue(resolve_context('它的直径呢',history=[dict(question='火星的卫星叫什么',answer='火卫一和火卫二。')]).ambiguous)

    def test_reference(self):
        h = [dict(question="地球的质量是多少",answer="地球质量约5.97 × 10^24 千克。")]
        for q in ("比木星远吗","它比木星远吗"):
            self.assertTrue(resolve_context(q,history=h).ambiguous)
            pending = h + [dict(question=q,status="clarify")]
            self.assertEqual(resolve_context("太阳",history=pending).query,"地球到太阳的距离比木星远吗")

    def test_reset(self):
        for q in ('什么是比邻星','为什么金星比水星更热','比邻星是什么'):
            self.assertTrue(independent_turn(q,[dict(question='地球')]))
        self.assertFalse(independent_turn('为什么它比水星更热',[]))

    def test_intro_recovery(self):
        for name in ("冥王星","南门二","火卫一","火卫二"):
            for q in (name, name+"是什么", "什么是"+name):
                with self.subTest(q=q):
                    def client(system, user, max_tokens):
                        return "ALLOW" if "normalized_question" in user else "bad"
                    reply = Astra(self.index, client).ask(q)
                    self.assertEqual(reply.get("basis"), "extract")
                    self.assertTrue(reply["answer"].startswith(name))

    def test_key(self):
        for key in ('sk-', 'sk-a b', ''):
            with patch.dict('os.environ', DEEPSEEK_API_KEY=key), patch('config.KEY_FILE') as path:
                path.read_text.side_effect = OSError
                with self.assertRaises(RuntimeError):
                    get_api_key()

    def test_top_five(self):
        for questions, markers in [
            ('地月距离|地球和月球相距多远|月球离地球多少公里|地球离月亮几公里', ('384400|38.4万',)),
            ('日地距离|地球离太阳多远|地球离太阳多少公里|太阳距地球多少公里', ('1.496亿',)),
            ('金星和水星的温度|金星比水星热多少|金星比水星高多少度|金星和水星的温差', ('464 摄氏度','167 摄氏度')),
            ('木星和土星的质量|木星比土星重多少|土星有木星多少倍重|木星和土星哪个质量更大', ('1898 ×','568 ×')),
            ('比邻星b和d的周期分别是多少|比邻星b和比邻星d的公转周期|比邻星 b、d 各绕恒星一圈要几天|比邻星b与d公转一周需要多少天', ('0.049天文单位','0.029天文单位')),
            ('地球内部结构|地球内部构造|地球由哪几层组成|地球从地壳到地核有哪些层', ('地壳、地幔、外核与内核',))]:
            for q in questions.split('|'):
                with self.subTest(q=q):
                    hits = self.index.search(q, limit=5)
                    for marker in markers:
                        self.assertTrue(any(any(m in c.text for m in marker.split('|')) for c in hits),
                                        (marker, [c.id for c in hits]))
