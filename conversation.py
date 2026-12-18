"""Conservative, deterministic resolution of short astronomical follow-ups.

History is a hint, not a trusted source or permission to answer.
"""
from dataclasses import dataclass
import re
from config import MAX_QUESTION
from retriever import OBJECTS, NON_OBJECTS, normalize_query, entities, BLACK_HOLE_ESCAPE

DIRECT_TERMS = frozenset(OBJECTS) | frozenset({
    "太阳系", "宇宙", "恒星", "行星", "星系", "星团", "星云", "卫星", "矮行星",
    "系外行星", "彗星", "小行星", "流星", "陨石", "日食", "月食", "月相",
    "暗物质", "暗能量", "宇宙微波背景", "光年", "天文单位", "白矮星",
    "红巨星", "超新星", "引力波", "大爆炸理论", "事件视界", "天文望远镜",
})
TERM_RE = re.compile("|".join(map(re.escape, sorted(
    DIRECT_TERMS | set(NON_OBJECTS), key=lambda word: (-len(word), word)))))
PUNCT = " \t\r\n?!。！？，、"
# Restrict replacements to grammatical prefixes, never arbitrary substrings.
LEAD = re.compile(r"^(?:那(?!颗|个|些|种|两)(?:么)?[，, ]*|所以[，, ]*)")
PRONOUN = re.compile(r"^(它们|它|二者|两者|这两颗(?:天体|行星)?|这颗(?:天体|行星|恒星)?|那颗(?:天体|行星|恒星)?|这个天体|其(?=的))")
PLURAL = frozenset({"它们", "二者", "两者", "这两颗", "这两颗天体", "这两颗行星"})
# A comparison must contain a complete known target and a comparative predicate.
# This avoids matching words beginning with 比, such as 比邻星.
_COMPARE_TARGET = "|".join(map(re.escape, sorted(DIRECT_TERMS, key=lambda t: (-len(t), t))))
COMPARE = re.compile(r"^(?:比|相比于?)(?:"+_COMPARE_TARGET+r")(?:的)?(?:质量|温度|体积|直径|半径|密度|公转周期|自转周期|距离)?(?:更|还|要|略|稍)?(?:大|小|高|低|热|冷|重|轻|长|短|快|慢|远|近|强|弱)(?:多少|得多|一些|很多|吗|么|呢|啊)?$")
# “比邻星” is a name; “比其邻星” is a comparison with an unspecified
# neighbour. Do not let an earlier named star fill the missing target.
NEIGHBOUR_COMPARE = re.compile(
    r"^(?P<subject>"+_COMPARE_TARGET+r")(?P<attribute>的(?:质量|体积|直径|半径|密度|温度))?"
    r"比(?P<possessor>其|它的|它|自己的|附近的)?邻(?:近)?(?:星|行星|天体)"
    r"(?P<tail>(?:更|还|要)?(?:大|小|重|轻|高|低|热|冷)(?:多少|吗|呢|么|一点|很多)?)$")
NAME_REQUEST = re.compile(
    r"(?:叫什么(?:名字)?|叫啥|叫什么名称|名称是什么|名字是什么|是哪(?:一)?颗|是哪(?:一)?个|是哪位|是什么名字)")
FOCUS_REQUEST = re.compile(r"(?:的)?(?:唯一(?:的)?|天然|主要|最大|最近)*"
                           r"(?:卫星|行星|恒星|伴星|宿主星|天体)(?:的)?")
FOLLOWUP_MARKER = re.compile(r"^(?:那|所以|它|其|这个|这颗|那颗|为什么呢)|"
                             r"(?:(?:它|其)的|上述|前面|刚才|上一|之前|另一颗|(?<!比)邻星)")
ATTRIBUTES = ("表面温度", "公转周期", "自转周期", "内部结构", "内部构造", "卫星数量",
              "质量", "密度", "温度", "体积", "直径", "半径", "寿命", "年龄", "距离", "磁场", "大气")
COLLECTIVES = frozenset({"恒星", "行星", "星系", "星团", "星云", "卫星", "矮行星", "系外行星",
                        "彗星", "小行星", "白矮星", "红巨星", "中子星", "脉冲星", "黑洞"})
PERSONAL_PLANETS = frozenset(OBJECTS[1:10]) | {"月球"}
WHY = re.compile(r"^(?:为什么|为何|原因是什么|什么原因)(?:呢|啊)?$")
PAIR = re.compile(r"^(?:哪个|哪颗|哪一个|谁)(?:更|比较|最大|最小)")
PROPERTY = re.compile(
    r"^(?:的)?(?:质量|密度|体积|直径|半径|大小|温度|表面温度|内部结构|内部构造|"
    r"公转周期|自转周期|自转轴|磁场|大气|卫星数量|行星环|年龄|寿命|距离|"
    r"(?:有)?多(?:大|小|重|热|冷|远|久|高)|有(?:几|多少)颗(?:天然)?卫星|"
    r"有(?:没有)?(?:大气|磁场|卫星|行星环)|(?:会|能)(?:不会|不能)?(?:自转|公转|发光))"
    r"(?:是(?:多少|什么)|有多(?:大|高|重|长|远)|多少|呢|吗|啊)?$")
LIGHT = re.compile(r"光子|光线|光(?!(?:年|谱|度|速))")
PHYSICAL = r"光子|光线|光|物质|物体|气体|粒子|辐射|电磁波"
CAUSE_SUBJECT = re.compile(r"^(?:为什么|为何|怎么|如何)?(" + PHYSICAL + r")(?=为什么|为何|怎么|如何|能|会|无法|不能|逃)")
OMITTED_ESCAPE = re.compile(r"^(为什么|为何|怎么|如何)(?=(?:还|仍|也|都|就|会|竟然)?(?:逃|无法逃|不能逃|不可能逃|无法离开|不能离开))")


@dataclass(frozen=True)
class Resolution:
    query: str
    # A deterministic resolution preserves subject order; ambiguous requests
    # may be clarified rather than choosing between unrelated objects.
    resolved: bool = False
    ambiguous: bool = False
    # Only mechanically clear completions may override a conflicting rewrite.
    certain: bool = False


def topics(text):
    matches = list(dict.fromkeys(t for t in TERM_RE.findall(text) if t in DIRECT_TERMS))
    concrete = [t for t in matches if t in OBJECTS]
    return tuple(concrete or matches)


def frame(text):
    names = topics(text)
    if len(names) == 1:
        return names, names[0]
    if len(names) == 2:
        # A directed comparison has an explicit subject; a symmetric one does not.
        if re.match(r"^(?:为什么|为何|请问)?"+re.escape(names[0])+r"(?:的[^比]{0,8})?(?:比|相比)", text):
            return names, names[0]
        # Do not turn a container/category question into a fabricated pair.
        if not all(n in OBJECTS for n in names) and not re.search(
                re.escape(names[0])+r"(?:和|与|及|、|或)"+re.escape(names[1]), text):
            return (), ""
    return names, ""


def neighbour_comparison(text):
    return NEIGHBOUR_COMPARE.fullmatch(normalize_query(text).strip(PUNCT))


def standalone_question(text):
    """Forget unrelated history only for clearly explicit new questions."""
    raw = normalize_query(text).strip(PUNCT)
    if raw in DIRECT_TERMS:
        return True
    if raw.endswith("呢") or FOLLOWUP_MARKER.search(raw):
        return False
    return any(raw.startswith(name) or raw.startswith("请问"+name) for name in OBJECTS)


def answer_focus(question, answer, previous_names):
    """Resolve naming/identification answers; avoid treating any mention as focus.

    A long natural-language answer often begins with a direct identification,
    then provides supporting explanation with several additional objects.
    """
    if not (NAME_REQUEST.search(question) and FOCUS_REQUEST.search(question)):
        return "", False
    answer = normalize_query(answer).replace("*","").replace("`","").strip(PUNCT)
    if answer in OBJECTS and answer not in previous_names:
        return answer, True
    # Stable Earth-Moon relationship, but only when the assistant actually
    # introduced the Moon as the answer, not for unrelated property questions.
    if (re.fullmatch(r"(?:请问)?地球(?:的)?(?:唯一(?:的)?|天然)?卫星(?:叫(?:什么(?:名字)?|啥)|(?:的)?(?:名字|名称)是什么|是(?:哪一?颗|哪个))", question)
            and "月球" in entities(answer)):
        return "月球", True
    # Prefer a unique newly named object in the answer's leading direct
    # identification; if several candidates appear, require model clarification.
    first = re.split(r"[。！？；\n]", answer, maxsplit=1)[0]
    introduced = entities(first) - set(previous_names)
    if len(introduced) == 1 and re.search(r"叫(?:做|作)?|(?:就)?是|名为|称为", first):
        return next(iter(introduced)), True
    all_new = entities(answer) - set(previous_names)
    if len(all_new) == 1:
        return next(iter(all_new)), False
    return "", False


def recent_queries(history, previous):
    """Keep contiguous usable turns; a refusal or unrelated turn ends a frame."""
    turns = history or ([{"question": previous}] if previous else [])
    recent = []
    for turn in reversed(turns):
        if turn.get("status") in ("refused", "invalid", "clarify") or turn.get("basis") == "local":
            break
        raw = normalize_query(turn["question"]).strip(PUNCT)
        canonical = normalize_query(turn.get("query") or raw).strip(PUNCT)
        # Error/insufficient turns can preserve the user's explicit subject.
        if not topics(canonical):
            break
        recent.append(canonical)
    return recent


def resolve_context(normalized, previous="", history=None):
    """Resolve a clear local antecedent before domain classification."""
    raw = normalized.strip(PUNCT)
    short = LEAD.sub("", raw, count=1).strip(PUNCT)
    # A named target may be outside our small vocabulary (e.g. 比邻星).
    # In that case let the model use the raw history instead of guessing.
    latest = history[-1] if history else {"question": previous}
    model_context = bool(latest.get("question") and
                         latest.get("status") not in ("refused", "invalid", "clarify")
                         and latest.get("basis") != "local")
    # If the assistant requested an object, a bare object can complete the
    # interrupted question. Full new questions are always separate.
    if neighbour_comparison(raw):
        return Resolution(normalized, ambiguous=True)
    if latest.get("status") == "clarify" and raw in DIRECT_TERMS:
        pending = normalize_query(latest["question"]).strip(PUNCT)
        pending = LEAD.sub("", pending, count=1).strip(PUNCT)
        neighbour = neighbour_comparison(pending)
        if neighbour and raw in OBJECTS and raw != neighbour["subject"]:
            attr = neighbour["attribute"] or ("的直径" if re.match(r"(?:更|还|要)?(?:大|小)", neighbour["tail"]) else "")
            return Resolution(neighbour["subject"] + attr + "比" + raw + neighbour["tail"], True, False, True)
        if COMPARE.fullmatch(pending) and raw not in topics(pending):
            return Resolution(raw + pending, True, False, True)
        pronoun = PRONOUN.match(pending)
        if pronoun and pronoun[1] not in PLURAL:
            return Resolution(raw + pending[pronoun.end():], True, False, True)
    recent = recent_queries(history, previous)
    last = recent[0] if recent else ""
    names, primary = frame(last)
    # A naming question can establish a new focus, even if the generated
    # explanation also mentions the original parent and other bodies.
    focus_certain = False
    if last and latest.get("status", "answered") == "answered":
        focus, focus_certain = answer_focus(last, latest.get("answer", ""), names)
        if focus:
            names, primary = (focus,), focus
        elif NAME_REQUEST.search(last) and FOCUS_REQUEST.search(last):
            # More than one possible answer referent: do not default to the parent.
            introduced = entities(normalize_query(latest.get("answer", ""))) - set(names)
            if len(introduced) > 1:
                names, primary = tuple(sorted(introduced)), ""
    pair = names if len(names) == 2 else ()
    if len(names) == 1 and not pair:
        for earlier in recent[1:]:
            other, _ = frame(earlier)
            if len(other) != 1:
                break
            if other[0] != names[0]:
                pair = other + names
                break

    def unresolved():
        # An explicit pair without a unique antecedent needs clarification;
        # unknown names or less structured histories are left to the gate.
        return Resolution(normalized, ambiguous=bool(names) or not model_context)

    def changed(query, certain=False):
        return Resolution(query, True, False, certain) if query != raw and len(query) <= MAX_QUESTION else Resolution(normalized)

    # Identify an attribute in the previous query instead of remembering just
    # the first noun. A new explicit attribute takes precedence.
    last_attr = next((a for a in ATTRIBUTES if a in last), "")
    if not last_attr:
        last_attr = next((a for cues, a in ((("多热", "多冷", "更热", "更冷"), "温度"),
                             (("多重", "更重", "更轻"), "质量")) if any(c in last for c in cues)), "")

    # Preserve the grammatical subject of a repeated mechanism question.
    if (last and OMITTED_ESCAPE.match(short) and not (entities(short) - entities(last))
            and BLACK_HOLE_ESCAPE.search(last)):
        subject = CAUSE_SUBJECT.match(last)
        if subject:
            query = OMITTED_ESCAPE.sub(lambda m: m[1] + subject[1], short, count=1)
            if not entities(short) and len(entities(last)) == 1:
                query += next(iter(entities(last)))
            return changed(query, certain=True)

    # E.g. 地球 -> 比木星大吗. The explicit name is the comparison target,
    # not the omitted subject. A prior symmetric comparison is ambiguous.
    if COMPARE.fullmatch(short):
        targets = topics(short)
        if primary and targets and primary not in targets:
            # Keep the earlier physical quantity unless the new question
            # states another one (e.g. "比木星的体积大吗").
            attr = next((a for a in ATTRIBUTES if a in short), last_attr)
            if (any(c in short for c in ("更热", "更冷", "热吗", "冷吗", "重吗", "轻吗", "远吗", "近吗"))
                    and not any(a in short for a in ATTRIBUTES)):
                attr = ""
            return changed(primary + ("的"+attr if attr else "") + short, certain=True)
        return unresolved()

    pronoun = PRONOUN.match(short)
    if pronoun:
        plural = pronoun[1] in PLURAL
        # Prefer answering the current question over guessing a type or
        # inventing a two-object pair for a collective concept.
        if ("恒星" in pronoun[1] and primary in PERSONAL_PLANETS
                or "行星" in pronoun[1] and primary in {"太阳", "比邻星", "黑洞", "中子星"}):
            return Resolution(normalized)
        if plural and primary in COLLECTIVES and len(names) == 1 and pronoun[1] == "它们":
            return changed(primary + short[pronoun.end():])
        referent = "和".join(pair) if plural and pair else primary if not plural else ""
        if referent:
            proposed = referent + short[pronoun.end():]
            if not plural and COMPARE.fullmatch(short[pronoun.end():]) and primary in topics(short[pronoun.end():]):
                return Resolution(normalized)
            # A direct follow-up explicitly states an attribute; only inherit
            # an omitted one in an actual comparative construction.
            tail = short[pronoun.end():]
            if not plural and COMPARE.fullmatch(tail) and last_attr and not any(a in tail for a in ATTRIBUTES):
                proposed = referent + "的" + last_attr + tail
            return changed(proposed, certain=focus_certain)
        return unresolved()

    if PAIR.match(short) and not topics(short):
        return changed("和".join(pair)+short) if pair else unresolved()

    if WHY.fullmatch(short):
        if last and last not in DIRECT_TERMS:
            # The original current question still asks for a reason. Reuse
            # the previous search topic without accumulating extra suffixes.
            prior = re.sub(r"(?:(?:,|，)请解释原因)+$", "", last)
            return changed(prior, certain=True)
        # A bare name or absent context does not specify what needs explaining.
        return unresolved()

    # Narrow property fragments only. Never prepend an astronomy subject to
    # arbitrary commands, explicit new subjects, or general everyday questions.
    if PROPERTY.fullmatch(short):
        if primary:
            return changed(primary + ("的" if not short.startswith("的") and not short.startswith(("多", "有", "会", "能")) else "") + short, certain=focus_certain)
        if len(names) == 2:
            return changed("和".join(names) + "的" + short.lstrip("的"))
        # Some are legitimate standalone concepts; leave them to the gate.
        return Resolution(normalized)

    # A switch such as "那土星呢" can carry over a simple property question,
    # but not a causal claim (e.g. why Earth has life) or a directed comparison.
    new = topics(short)
    if primary and len(new) == 1 and short == new[0] + "呢" and new[0] != primary:
        suffix = last[len(primary):] if last.startswith(primary) else ""
        if PROPERTY.fullmatch(suffix):
            return changed(new[0] + suffix)

    return Resolution(normalized)
