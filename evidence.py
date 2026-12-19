"""Check narrow, direct scientific claims against local passages, not model memory."""
from collections import defaultdict
from math import isclose
import re

from llm import EvidenceError
from retriever import OBJECT_RE, OBJECTS, entities, normalize_query, primary_subject, leaf_heading

# Reject redundant large-unit mass expressions regardless of declared basis.
# Scientific notation is safer than ambiguous Chinese myriad-unit conversion.
LARGE_MASS_UNIT = re.compile(r"(?:\d[\d,.]*|[一二三四五六七八九十])\s*(?:[万亿]{2,8}|[兆京垓秭穰沟涧正载])\s*(?:千克|公斤|kg)", re.I)
# Approximate orbital periods in Earth days, including the proposed orbit of c.
ORBITS = {"比邻星b": 11.2, "比邻星c": 5.2 * 365.25, "比邻星d": 5.1}
PERIOD = re.compile(r"公转(?:周期|一周|一圈)|轨道周期|绕(?:恒星|比邻星|宿主星)(?:运行)?一(?:周|圈)|周期")
DURATION = re.compile(r"(\d+(?:\.\d+)?)\s*(?:个)?(?:地球)?(天|日|年)")


def ordered_names(text):
    names = entities(text)
    return list(dict.fromkeys(m[0] for m in OBJECT_RE.finditer(text) if m[0] in names))


def orbit_claims(text, query=None):
    for clause in re.split(r"[。!?;\n]|,(?=\s*比邻星[bcd])", text):
        names = [n for n in ordered_names(clause) if n in ORBITS]
        if query and not names and not entities(clause):
            names = [n for n in ordered_names(query) if n in ORBITS]
        if query is not None and "比邻星c" in names and confirms_candidate(clause):
            raise EvidenceError("比邻星c应保留候选状态，不能断言已获确认。", "CANDIDATE")
        label = PERIOD.search(clause)
        if not label and query and PERIOD.search(query) and re.fullmatch(
                r"(?:约为|约|大约|为|是)?\s*\d+(?:\.\d+)?\s*(?:个)?(?:地球)?[天日年]", clause.strip()):
            label = re.match("", clause)
        if not names or not label or re.search(r"不是|并非|错误|误写|自转|相差|差值", clause):
            continue
        values = list(DURATION.finditer(clause, label.end()))
        if len(names) == 1:
            values = values[:1]
        elif "分别" not in clause:
            continue
        if len(values) == len(names):
            for name, match in zip(names, values):
                yield name, float(match[1]) * (365.25 if match[2] == "年" else 1)

PROPERTY_SUBJECT = re.compile(r"^(?:请问)?("+"|".join(map(re.escape, sorted(OBJECTS, key=len, reverse=True)))+
                              r")(?:的)?(?:平均|赤道|表面)?(直径|半径|质量|密度|温度|公转周期|自转周期)")


CONFIRMATION = re.compile(r"(?:已(?:经)?(?:被|获|得到)?(?:正式)?(?:确认|证实)|是确认的行星)")
NEGATED = re.compile(r"未|并非|不能|不是|尚无|不宜|错误|并无|没有|不可|无法|并不|并未")


def confirms_candidate(clause):
    """Bind confirmation to c, not to other planets in a system overview."""
    for part in clause.split(","):
        for match in CONFIRMATION.finditer(part):
            before, after = part[:match.start()], part[match.end():]
            if NEGATED.search(before):
                continue
            if "比邻星c" in before:
                if not re.search(r"已(?:经)?确认的是|已确认的(?:其他|另)", part):
                    return True
            elif re.match(r"^\s*(?:的(?:系外)?行星)?(?:是|包括|为)?\s*比邻星c", after):
                return True
            elif not entities(part) and re.fullmatch(r"\s*(?:它|该行星|这颗行星)?\s*(?:是)?(?:一颗)?", before):
                if not re.search(r"之外|另有|以外|还有|的是|包括", after) and "候选" not in clause:
                    return True
    return False


def check_science_notation(text, query):
    if LARGE_MASS_UNIT.search(text):
        raise EvidenceError("大质量须用科学计数法和标准单位。", "UNIT")
    # Split sentences and table rows to avoid applying b's period to c.
    normalized = normalize_query(text.replace("*", "").replace("`", ""))
    requested = PROPERTY_SUBJECT.match(normalize_query(query))
    stated = [PROPERTY_SUBJECT.match(part.strip().removeprefix("而")) for part in re.split(r"[。!?;,]", normalized)]
    offered = PROPERTY_SUBJECT.match(normalized.strip())
    if (requested and offered and len(entities(query)) == 1
            and offered[2] == requested[2] and offered[1] != requested[1]
            and not any(m and m.groups() == requested.groups() for m in stated)):
        raise EvidenceError("答复的物理量主体与用户问题不一致。", "SUBJECT")
    claims = list(orbit_claims(normalized, normalize_query(query)))
    for name, days in claims:
        if not isclose(days, ORBITS[name], rel_tol=0.06):
            raise EvidenceError("请核对行星名称及公转周期、单位。", "PERIOD")
    return claims


# Restrict extraction to direct statements with units. Do not equate an
# unlabelled number, a relative difference or speed with a body's diameter.
NUMBER = r"([+-]?\d{1,10}(?:\.\d+)?)(?:[×x*]10\^([+-]?\d{1,2})|e([+-]?\d{1,2}))?([万亿]?)"
UNIT = r"(千克/立方米|kg/m\^?3|摄氏度|°c|千米|公里|km|千克|公斤|kg)(?!/|每)"
PAIR_VALUE = re.compile(NUMBER + UNIT)
MEASURE = re.compile(r"(直径|半径|质量|温度|密度|相距|距离|距|离)(?:地球|月球|太阳)?"
                     r"(?:平均|大约|约为|约|为|是|有|:|等于){0,4}" + NUMBER +
                     UNIT)
COUNT = re.compile(r"(?:(\d{1,6}|[零一二两三四五六七八九十]{1,3})颗(?:天然)?卫星|唯一的天然卫星|没有(?:天然)?卫星)")
DIGITS = {c: i for i, c in enumerate("零一二三四五六七八九十")}
DIGITS["两"] = 2
PLANETS = set(OBJECTS[1:10])
DISTANCE = {"距", "离", "相距", "距离"}


def count_number(token):
    if not token:
        return 1
    if token.isascii():
        return int(token)
    if token in DIGITS:
        return DIGITS[token]
    tens, sep, ones = token.partition("十")
    if sep and tens in ("", *DIGITS) and ones in ("", *DIGITS):
        return 10 * DIGITS.get(tens, 1) + DIGITS.get(ones, 0)


def direct_claims(text, scope, hint=""):
    """Yield ((subjects, property), value in km/kg/count/°C/kg per m³) for clear clauses."""
    text = re.sub(r"10([⁰¹²³⁴⁵⁶⁷⁸⁹]+)", r"10^\1", text)
    text = normalize_query(text.replace("**", "").replace(chr(96), ""))
    text = re.sub(r"\s+", "", text.replace("\n", "。"))
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    text = re.sub(r"10\^\{([+-]?\d{1,2})\}", r"10^\1", text)
    if hint and len(scope) == 1 and re.fullmatch(r"(?:约为|约|大约|为|是)?" + NUMBER + UNIT + "。?", text):
        text = hint + text
    for sentence in re.split(r"[。;!?]", text):
        pair = re.search(r"(直径|半径|质量|温度|密度)分别", sentence)
        if pair and not NEGATED.search(sentence):
            names = ordered_names(sentence[:pair.start()])
            values = list(PAIR_VALUE.finditer(sentence, pair.end()))
            if len(names) == len(values) == 2:
                for name, m in zip(names, values):
                    yield from direct_claims(name + pair[1] + m[0], {name})
                continue
        subjects = entities(sentence)
        context = subjects or scope
        for clause in sentence.split(","):
            if re.search(r"不是|并非|而非|误写|错误|小于|大于|不到|相差|总计|加起来|合计", clause):
                continue
            explicit = entities(clause)
            names = explicit or context
            # “按太阳直径…估算，其直径…” refers back to the requested
            # object, not the reference body used as a scale.
            if (not explicit and len(scope) == 1 and re.match(r"^(?:其|它的)", clause)
                    and re.search(r"(?:按|以|根据).{0,70}(?:估算|计算|推算|为参照|为基准)", sentence)):
                names = scope
            hosts = (names & PLANETS) or (scope & PLANETS if not explicit else set())
            for count in COUNT.finditer(clause):
                n = 0 if count[0].startswith("没有") else count_number(count[1])
                if n is not None and len(hosts) == 1:
                    yield (frozenset(hosts), "卫星数"), n
            for m in MEASURE.finditer(clause):
                prop, value, exponent, scientific, scale, unit = m.groups()
                kind = ("密度" if "/" in unit else "温度" if unit in {"摄氏度", "°c"}
                        else "质量" if unit in {"千克", "公斤", "kg"} else "长度")
                if kind != (prop if prop in {"密度", "温度", "质量"} else "长度"):
                    continue
                if prop == "温度" and re.search("最高|最低|核心|昼间|夜间|白天|夜晚", clause):
                    continue
                if prop in DISTANCE:
                    if re.search(r"近地点|远地点|近日点|远日点|最近|最远|最小|最大", sentence):
                        continue
                    pair = context if len(context) == 2 else scope
                    if len(pair) != 2 or not names <= pair:
                        continue
                    key = (frozenset(pair), "距离")
                elif len(names) == 1:
                    # A name appearing only after the measurement may instead
                    # be the comparison target ("质量为1万千克的陨石比地球轻").
                    prefix = clause[:m.start()]
                    if explicit and not entities(prefix):
                        continue
                    if not explicit and not re.fullmatch(r"(?:它|其|的|平均|赤道|极|约|[-:]){0,6}", prefix):
                        continue
                    if re.search(r"陨石|探测器|小行星|卫星|飞船|样品|物体", prefix):
                        continue
                    key = (frozenset(names), prop)
                else:
                    continue
                power = int(exponent or scientific or 0) + {"万": 4, "亿": 8, "": 0}[scale]
                yield key, float(value) * 10 ** power


def check_evidence(query, answer, supplement, basis, hits, cited):
    periods = check_science_notation(answer, query)
    if supplement:
        check_science_notation(supplement, query)
    if periods and basis != "model":
        supported = {name for c in cited for name, days in orbit_claims(normalize_query(c.text))
                     if isclose(days, ORBITS[name], rel_tol=0.06)}
        if any(name not in supported for name, _ in periods):
            raise EvidenceError("引用片段缺少对应行星的轨道周期。", "SUPPORT")
    available, selected = defaultdict(set), defaultdict(set)
    for chunk in hits:
        scope = primary_subject(chunk, leaf_heading(chunk))
        for key, value in direct_claims(chunk.text, scope):
            available[key].add(value)
            if chunk in cited:
                selected[key].add(value)
    scope = entities(normalize_query(query))
    requested = PROPERTY_SUBJECT.match(normalize_query(query))
    hint = requested[2] if requested else ""
    for body, grounded in ((answer, basis in ("knowledge_base", "mixed", "reasoning")), (supplement, False)):
        for key, value in direct_claims(body, scope, hint):
            prop = key[1]
            references = selected[key] if grounded else available[key]
            # Check contradictions even when the model drops its citations.
            if grounded and not references and (available[key] or prop == "卫星数"):
                raise EvidenceError("引用片段缺少对应天体的" + prop + "，请核对证据。", "SUPPORT")
            # The index mixes approximate and equatorial diameters. Allow
            # modest rounding, but never apply that slack to discrete counts.
            tolerance = {"卫星数": 0, "直径": 0.05, "半径": 0.05}.get(prop, 0.02)
            if references and not any(isclose(value, ref, rel_tol=tolerance, abs_tol=1 if prop == "温度" else 0) for ref in references):
                raise EvidenceError("答复中的" + prop + "与对应天体资料不符，请检查数值、单位和数量级。", "NUMBER")
