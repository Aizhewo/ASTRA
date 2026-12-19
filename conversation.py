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
    r"(?:叫什么(?:名字)?|叫啥|叫什么名称|名称是什么|名字是什么|是哪(?:一)?颗|是哪(?:一)?个|是哪位|是什么名字|是什么|是哪些|有哪些|有哪几颗|有几颗)")
FOCUS_REQUEST = re.compile(r"(?:的)?(?:唯一(?:的)?|天然|主要|最大|最近)*"
                           r"(?:卫星|行星|恒星|伴星|宿主星|天体)(?:的)?")
FOLLOWUP_MARKER = re.compile(r"^(?:那|所以|它|其|这个|这颗|那颗|为什么呢)|"
                             r"(?:它|其(?:的|中|与|相比)|这颗|那颗|两者|二者|上述|前面|刚才|上一|之前|另一颗|(?<!比)邻星)")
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
    raw = re.sub(r"^(?:请问)?(?:什么是|为什么|为何)?", "", raw)
    return raw.startswith(tuple(OBJECTS))


def independent_turn(question, history):
    """Share one context policy between the gate and the answer stage."""
    if history and history[-1].get("status") == "clarify":
        pending = history[-1]["question"]
        if normalize_query(question).strip(PUNCT) in DIRECT_TERMS and pending:
            return False
    return standalone_question(question)


# These are classes of referents, not facts about which planet has which moons.
MOONS = {"月球", "火卫一", "火卫二"}
PLANETS = set(OBJECTS[1:10]) | {"比邻星b", "比邻星c", "比邻星d"}
STARS = {"太阳", "比邻星", "中子星", "脉冲星"}


def answer_focus(question, canonical, answer):
    """Use original and rewritten identification intent, then scan the whole reply.

    Return only typed, explicitly named objects. A second sentence may contain
    another candidate. Never promote a numeric claim from history to evidence.
    """
    intent = question + " " + canonical
    listing = re.search(r"有(?:没有)?(?:系外)?行星|行星系统|有(?:没有)?(?:天然)?卫星", intent)
    if not (listing or (NAME_REQUEST.search(intent) and FOCUS_REQUEST.search(intent))):
        return ()
    if not listing and not entities(intent) and not re.search("最大|最小|最近|最远|最热|最冷|太阳系", intent):
        return ()
    answer = re.sub(r"[\s*]+", "", normalize_query(answer).replace(chr(96), ""))
    if "卫星" in intent:
        direct = re.split(r"[。;,](?:作对比|作为对比|相比之下|相较之下|而)", answer, maxsplit=1)[0]
        if entities(direct) & MOONS:
            answer = direct
        candidates = MOONS
    elif "行星" in intent:
        candidates = PLANETS
    elif re.search("恒星|伴星|宿主星", intent):
        candidates = STARS
    else:
        return ()
    # Exclude the host, and avoid mistaking other planets used as size units
    # or examples for members of an extrasolar system.
    if "比邻星" in entities(intent) and candidates is PLANETS:
        answer = re.sub(r"(?<!比邻星)(?<![a-z0-9])([bcd])(?![a-z0-9])", r"比邻星\1", answer)
        candidates = {n for n in PLANETS if n.startswith("比邻星")}
    mentioned = entities(question)
    names = tuple(n for n in topics(answer) if n in candidates and n not in mentioned)
    if re.search("最大|最小|最近|最远|最热|最冷", intent):
        # A unique explicit identification may be followed by comparisons.
        first = re.split(r"[。!?;,]", answer, maxsplit=1)[0]
        direct = [n for n in names if (first.startswith(n) or "是"+n in first)
                  and not re.search(r"(?:不是|并非)" + re.escape(n), first)]
        if len(direct) == 1:
            return tuple(direct)
    if len(names) == 1 and re.search(r"(?:不是|并非|不包括)" + re.escape(names[0]), answer):
        return ()
    return names


def compared_attribute(tail, previous):
    """A specific predicate supersedes incompatible earlier properties."""
    explicit = next((a for a in ATTRIBUTES if a in tail), "")
    if explicit:
        return explicit
    for cues, attr in (("重轻", "质量"), ("冷热", "温度"), ("远近", "距离")):
        if re.search("[" + cues + "](?:多少|得多|很多|一些|吗|呢|啊|么)?$", tail):
            return attr
    if previous in {"内部结构", "内部构造", "磁场", "大气"} or re.search(r"[快慢强弱]", tail):
        return ""
    return previous


def comparison_query(subject, tail, previous):
    attr = compared_attribute(tail, previous)
    return subject + ("的"+attr if attr else "") + tail


EMBEDDED = re.compile(r"^(?P<subject>"+_COMPARE_TARGET+r")(?P<attr>的(?:质量|温度|密度|直径|半径|体积))?"
                      r"(?P<link>比|和|与|离|距)它(?!们)(?P<tail>.*)$")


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
        distance_tail = PRONOUN.sub("", pending, count=1)
        if COMPARE.fullmatch(distance_tail) and compared_attribute(distance_tail, "") == "距离":
            # A bare reply supplies the distance reference, not a new subject.
            earlier = recent_queries(history[:-1], previous)
            if earlier:
                _, subject = frame(earlier[0])
                if subject and raw != subject and raw not in topics(pending):
                    return Resolution(subject + "到" + raw + "的距离" + distance_tail, True, False, True)
            return Resolution(normalized, ambiguous=True)
        if COMPARE.fullmatch(pending) and raw not in topics(pending):
            return Resolution(raw + pending, True, False, True)
        pronoun = PRONOUN.match(pending)
        if pronoun and pronoun[1] not in PLURAL:
            return Resolution(raw + pending[pronoun.end():], True, False, True)
    recent = recent_queries(history, previous)
    last = recent[0] if recent else ""
    names, primary = frame(last)
    focus = ()
    if last and latest.get("status", "answered") == "answered":
        focus = answer_focus(normalize_query(latest["question"]), last, latest.get("answer", ""))
        if focus:
            names, primary = focus, focus[0] if len(focus) == 1 else ""
    focus_certain = len(focus) == 1
    pair = names if len(names) == 2 else ()
    if len(names) == 1 and not focus and not re.search(r"有(?:没有)?(?:系外)?行星|行星系统|有(?:没有)?(?:天然)?卫星", last):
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

    embedded = EMBEDDED.fullmatch(short)
    if embedded:
        other = embedded["subject"]
        if not primary or primary == other:
            return unresolved()
        tail = embedded["link"] + primary + embedded["tail"]
        if embedded["link"] == "比" and COMPARE.fullmatch(tail):
            return changed(comparison_query(other, tail, (embedded["attr"] or "").lstrip("的") or last_attr),
                           certain=True)
        return changed(other + (embedded["attr"] or "") + tail, certain=True)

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
    comparison = PRONOUN.sub("", short, count=1)
    if COMPARE.fullmatch(comparison) and compared_attribute(comparison, "") == "距离":
        return Resolution(normalized, ambiguous=True)
    if COMPARE.fullmatch(short):
        targets = topics(short)
        if primary and targets and primary not in targets:
            return changed(comparison_query(primary, short, last_attr), certain=True)
        return unresolved()

    pronoun = PRONOUN.match(short)
    if pronoun:
        plural = pronoun[1] in PLURAL
        # Prefer answering the current question over guessing a type or
        # inventing a two-object pair for a collective concept.
        if ("恒星" in pronoun[1] and primary in PERSONAL_PLANETS
                or "行星" in pronoun[1] and primary in {"太阳", "比邻星", "黑洞", "中子星"}):
            return Resolution(normalized)
        if plural and len(names) >= 2:
            return changed("、".join(names) + short[pronoun.end():], certain=True)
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
            if not plural and COMPARE.fullmatch(tail):
                return changed(comparison_query(referent, tail, last_attr), certain=True)
            named_system = primary in STARS and re.fullmatch(r"有(?:没有)?(?:系外)?行星(?:吗|呢)?", tail)
            return changed(proposed, certain=focus_certain or bool(named_system))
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
        if len(names) >= 2 and any(a in short for a in ATTRIBUTES):
            return changed("和".join(names) + "的" + short.lstrip("的"), certain=True)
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
