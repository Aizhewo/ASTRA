"""Local BM25 retrieval with subject and topic-aware evidence filtering."""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from math import log
from pathlib import Path
import re
import unicodedata
from config import KNOWLEDGE_DIR

STOP = {"什么", "怎么", "为什么", "为何", "是否", "如何", "请问", "介绍", "一下",
        "什么是", "的是", "是什么", "这个", "那个", "可以", "请你", "是什", "为什",
        "么是", "的区", "区别", "有关", "关于", "之间", "有哪", "哪些", "多少",
        "what", "is", "the", "a", "an", "of", "and", "how", "why"}

# Longest-match phrases prevent interpreting 太阳系 or 地球日 as object mentions.
# This vocabulary is intentionally small and can grow with the knowledge base.
OBJECTS = ("太阳", "水星", "金星", "地球", "火星", "木星", "土星", "天王星",
           "海王星", "冥王星", "月球", "银河系", "仙女座星系", "黑洞", "中子星", "脉冲星", "比邻星b", "比邻星c", "比邻星d", "比邻星", "南门二", "火卫一", "火卫二")
ALIASES = {"月亮": "月球", "mercury": "水星", "venus": "金星", "earth": "地球",
           "mars": "火星", "jupiter": "木星", "saturn": "土星", "uranus": "天王星",
           "neptune": "海王星", "pluto": "冥王星", "moon": "月球", "sun": "太阳",
           "milky way": "银河系", "black hole": "黑洞", "neutron star": "中子星", "proxima centauri b": "比邻星b", "proxima centauri c": "比邻星c", "proxima centauri d": "比邻星d", "proxima c": "比邻星c", "proxima d": "比邻星d", "proxima centauri": "比邻星", "proxima b": "比邻星b", "半人马座α星": "南门二", "phobos": "火卫一", "deimos": "火卫二"}
NON_OBJECTS = ("太阳系", "地球日", "地球年", "地球式")
OBJECT_RE = re.compile("|".join(
    re.escape(word) for word in sorted((*OBJECTS, *NON_OBJECTS), key=len, reverse=True)
))
ALIAS_RE = re.compile("|".join(
    (r"(?<![a-z0-9])" + re.escape(word) + r"(?![a-z0-9])")
    if word.isascii() else re.escape(word)
    for word in sorted(ALIASES, key=len, reverse=True)
))
PLANET_RE = "|".join(OBJECTS[1:10])
# Deliberately do not replace the common verb 进行 outside a planet comparison.
TYPO_RE = re.compile(r"进行(?=比(?:" + PLANET_RE + r")(?:更|还|冷|热|大|小|高|低))")
REVERSE_TYPO_RE = re.compile(r"(" + PLANET_RE + r")比进行(?=更|还|冷|热|大|小|高|低)")

# Query triggers and evidence phrases need not be identical. These are
# retrieval hints, not facts and not a substitute for the answer model.
BLACK_HOLE_ESCAPE = re.compile(r"逃(?:不出|不掉|不脱|不了|逸|离|出|脱)|无法离开|不能离开|无法出去|不能出去")
ESCAPE_EVIDENCE = ("事件视界", "逃逸", "信号无法传给", "因果边界")
SIZE_EVIDENCE = ("较大", "较小", "更大", "更小", "最大", "最小", "第二大", "大小", "体积", "直径", "半径", "尺寸")
TOPICS = (
    (("哪几层", "内部构造", "内部结构", "内部组成", "地核", "地幔", "地壳", "构造"),
     ("内部构造", "内部结构", "内部组成", "内部含有", "地核", "地幔", "地壳",
      "核心区", "辐射区", "对流区", "内部主要分为", "内部的最外层")),
    (("热多少", "高多少度", "温度", "更热", "更冷", "最热", "最冷", "多热", "多冷", "温差", "温室效应", "有多热", "有多冷"),
     ("温度", "高温", "低温", "温室效应", "最热", "最冷", "温差", "热量", "更热", "更冷", "摄氏度", "开尔文")),
    (("生命", "宜居", "生存条件"), ("生命", "宜居", "生存条件")),
    (("有行星", "有哪些行星", "有几颗行星", "多少颗行星", "行星系统", "系外行星系统"),
     ("行星系统", "系外行星", "候选行星")),
    (("绕恒星一圈", "公转周期", "绕行一周", "公转一周", "绕太阳一圈"),
     ("公转周期", "公转一周", "完成一次公转", "绕行一周")),
    (("距离", "相距", "有多远", "多远", "离多远"),
     ("距离", "相距", "千米", "公里", "光年", "天文单位", "秒差距")),
    (("自转轴", "倾角", "侧着自转", "躺着旋转"),
     ("自转轴", "倾角", "倾斜角", "侧着自转", "躺着旋转", "自转姿态")),
    (("磁场", "磁层"), ("磁场", "磁层", "地磁")),
    (("卫星", "有几颗月亮"), ("卫星", "月球")),
    (("行星环", "光环"), ("行星环", "光环")),
    (("大气", "空气"), ("大气", "外逸层", "气体", "气压")),
    (("颜色", "红色", "蓝色", "什么色"), ("颜色", "红色", "蓝色", "蓝绿色", "光谱")),
    (("核聚变", "氢聚变", "能量来源"), ("核聚变", "氢聚变", "氢核聚变", "能量来源")),
    (("日食",), ("日食", "日全食", "日偏食", "日环食", "日月食")),
    (("月食",), ("月食", "日月食")),
    (("月相",), ("月相", "新月", "满月", "上弦月", "下弦月")),
    (("暗物质",), ("暗物质",)),
    (("暗能量",), ("暗能量",)),
    (("宇宙微波背景", "cmb"), ("宇宙微波背景", "微波背景", "cmb")),
    (("事件视界",), ("事件视界",)),
    (("密度",), ("密度",)),
    (("自转周期", "自转一周", "自转速度"), ("自转周期", "自转一周")),
    (("形成", "起源", "诞生"), ("形成", "起源", "诞生", "凝聚", "吸积")),
    (("倍重", "质量", "多重", "更重", "最重", "重多少", "轻多少", "谁重", "谁轻", "更轻"), ("质量", "更重", "最重", "更轻", "最轻")),
    (("更大", "更小", "最大", "最小", "大小", "体积", "直径", "半径", "尺寸"),
     SIZE_EVIDENCE),
)
# Drop interrogative boilerplate without gluing unrelated character runs.
FILLER_RE = re.compile(
    "为什么|是什么|什么是|请问|请你|怎么样|如何|怎么|为何|是否|有哪些|有多少|"
    "什么|多少|哪些|介绍一下|介绍|一下|能不能|可不可以|吗|呢|的"
)


# Comparison syntax contributes no evidence by itself. Remove it from
# the residual terms only for a multi-object comparison.
COMPARE_FILLER = re.compile(r"相比|比较|对比|区别|差异|不同|相同|一样|哪个|哪颗|哪一个|谁|和|与|及|比|有|是|更|在|之间")
UNQUALIFIED_SIZE = frozenset({"大", "小", "大小", "最大", "最小", "多大", "多小", "大运"})


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return ALIAS_RE.sub(lambda m: ALIASES[m.group()], text)


def normalize_query(text):
    # "有几颗月亮" asks for moons in general, not multiple copies of our Moon.
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"((?:几|多少|多|[一二两三四五六七八九十0-9]+)颗)月亮", r"\1天然卫星", text)
    text = normalize(text)
    text = re.sub(r"比邻星\s+([bcd])(?![a-z0-9])", r"比邻星\1", text)
    text = re.sub(r"(地月|月地|日地|地日)(?:之间|间)?(?:的)?(平均)?距离",
                  lambda m: ("地球与月球" if "月" in m[1] else "地球与太阳")
                  + "的" + (m[2] or "") + "距离", text)
    if re.search(r"比邻星[bcd]", text):
        # Compact lists such as “比邻星 b、c 和 d” denote separate bodies.
        text = re.sub(r"(?<=[、,和与及])\s*([bcd])(?![a-z0-9])", r"比邻星\1", text)
    text = TYPO_RE.sub("金星", text)
    return REVERSE_TYPO_RE.sub(r"\1比金星", text)


def entities(text):
    return set(OBJECT_RE.findall(text)) - set(NON_OBJECTS)


def tokenize(text):
    tokens = []
    for word in re.findall(r"[\u3400-\u9fff]+|[a-zA-Z0-9]+", normalize(text)):
        if re.fullmatch(r"[\u3400-\u9fff]+", word):
            tokens.extend(word[i:i+2] for i in range(len(word)-1))
            if len(word) == 1:
                tokens.append(word)
        else:
            tokens.append(word)
    return [token for token in tokens if token not in STOP]


def query_tokens(text):
    return {t for t in tokenize(FILLER_RE.sub(" ", text))
            if len(t) > 1 or t.isascii()}


def contains_any(text, phrases):
    return any(phrase in text for phrase in phrases)


def leaf_heading(chunk):
    return normalize(chunk.section.rsplit(" / ", 1)[-1])


def primary_subject(chunk, leaf):
    # A named planet subsection (e.g. 3.3 地球) or a single-object document
    # establishes scope; a passing mention in the body does not change it.
    name = re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", leaf).strip()
    if name in OBJECTS:
        return {name}
    title = normalize(chunk.title).strip()
    if title == "比邻星" and name == "行星系统":
        return {"比邻星"}
    if title in OBJECTS:
        return {title}
    # Named property document, not an arbitrary incidental mention.
    prefix = re.fullmatch(r"(" + "|".join(map(re.escape, OBJECTS)) + r")(?:内部结构|内部构造|参数)", title)
    return {prefix[1]} if prefix else set()


@dataclass(frozen=True)
class Chunk:
    id: str
    title: str
    section: str
    path: str
    url: str
    text: str

    def citation(self):
        # K numbers are scoped to the current index. A digest survives
        # unrelated document insertions and changes with edits to the passage.
        key = sha256("\0".join((self.path, self.section, self.text)).encode()).hexdigest()[:16]
        return {"source_key": key, "id": self.id, "title": self.title, "section": self.section,
                "path": self.path, "url": self.url, "excerpt": self.text[:280]}

def load_chunks(root=KNOWLEDGE_DIR):
    result = []
    root = Path(root)
    for path in sorted(root.rglob("*.md")):
        if path.is_symlink():
            continue
        text = path.read_text(encoding="utf-8")
        metadata = {}
        if text.startswith("---\n"):
            parts = text.split("---", 2)
            if len(parts) == 3:
                for line in parts[1].splitlines():
                    if ":" in line:
                        key, value = line.split(":", 1)
                        metadata[key.strip()] = value.strip()
                text = parts[2]
        title = metadata.get("title", path.stem)
        url = metadata.get("source_url", "")
        if not url.startswith("https://"):
            url = ""
        # Treat headings as chunk boundaries; skip navigation/reference sections.
        headers = []
        section = title
        section_url = url
        body = []
        def flush():
            content = "\n".join(body).strip()
            if not content or "参考资料" in section or "关键词" in section:
                return
            # Use overlapping character windows for unusually long sections.
            for start in range(0, len(content), 600):
                piece = content[start:start+720].strip()
                if piece:
                    result.append(Chunk(f"K{len(result)+1:03}", title, section,
                                        path.relative_to(root).as_posix(), section_url, piece))
                if start+720 >= len(content):
                    break
        for line in text.splitlines():
            match = re.match(r"^(#{1,6})\s+(.+)$", line)
            if match:
                flush()
                body.clear()
                level = len(match.group(1))
                headers = [(n, name) for n, name in headers if n < level]
                headers.append((level, match.group(2).strip()))
                section = " / ".join(name for n, name in headers)
                section_url = url
            else:
                source = re.fullmatch(r"\s*<!--\s*source_url:\s*(https://[^\s<>]+)\s*-->\s*", line)
                if source:
                    section_url = source[1]
                else:
                    body.append(line)
        flush()
    return result

class Retriever:
    def __init__(self, root=KNOWLEDGE_DIR):
        self.chunks = load_chunks(root)
        self.document_count = len({c.path for c in self.chunks})
        # Index only the actual section heading and body, not repeated ancestors.
        self.leaves = [leaf_heading(c) for c in self.chunks]
        self.bodies = [normalize(c.text) for c in self.chunks]
        self.units = [[(unit, entities(unit)) for unit in re.split(r"[。！？；\n]", leaf + "\n" + body)]
                      for leaf, body in zip(self.leaves, self.bodies)]
        self.subjects = [primary_subject(c, leaf) for c, leaf in zip(self.chunks, self.leaves)]
        self.counts = [Counter(tokenize(leaf + " " + body))
                       for leaf, body in zip(self.leaves, self.bodies)]
        self.heading_tokens = [set(tokenize(leaf)) for leaf in self.leaves]
        self.mentions = [entities(leaf + " " + body) | subject
                         for leaf, body, subject in zip(self.leaves, self.bodies, self.subjects)]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.avg = sum(self.lengths) / max(1, len(self.counts)) or 1
        df = Counter()
        for c in self.counts:
            df.update(c.keys())
        n = len(self.chunks)
        self.idf = {t: log(1 + (n-f+0.5)/(f+0.5)) for t, f in df.items()}

    def search(self, query, limit=5):
        if limit <= 0:
            return []
        query = re.sub(r"(?:(?:,|，)请解释原因)+$", "", normalize_query(query))
        targets = entities(query)
        if len(targets) == 2:
            query = re.sub(r"(?<![距相])(?:离|距)(.{1,12}?)(?:多少|几)(?:公里|千米|km)", r"与\1相距多远", query)
        ordered_targets = list(dict.fromkeys(m.group() for m in OBJECT_RE.finditer(query)
                                             if m.group() in targets))
        comparison = len(targets) > 1 and contains_any(
            OBJECT_RE.sub(" ", query), ("比", "区别", "差异", "不同", "相同", "一样", "哪个", "哪颗", "谁"))
        # Order is meaningful for comparisons ("A 比 B ..."): prefer A's
        # evidence without excluding B's independent relevant section.
        lead = ordered_targets[0] if ordered_targets else None
        tokens = query_tokens(query)
        topics = [evidence for triggers, evidence in TOPICS if contains_any(query, triggers)]
        solar_members = ("太阳系" in query and "太阳系外" not in query and not targets and
                         re.search(r"(?:哪些|几颗|多少颗?|哪八颗|哪八大)行星|行星(?:有哪|数量)", query))
        if solar_members and len(topics) > 1:
            # “有几颗行星有光环” asks for rings, not the total population.
            topics = [p for p in topics if "候选行星" not in p]
            solar_members = False
        if solar_members:
            topics = [("八颗", "八大行星")]
        # Conversational wording such as “光逃不出黑洞” refers to the
        # event-horizon explanation, even when no bigram matches “逃逸”.
        if "黑洞" in targets and BLACK_HOLE_ESCAPE.search(query):
            if ESCAPE_EVIDENCE not in topics:
                topics.append(ESCAPE_EVIDENCE)
        residual = OBJECT_RE.sub(lambda m: " " if m.group() in targets else m.group(), query)
        if comparison:
            residual = COMPARE_FILLER.sub(" ", residual)
            # Bare "A 比 B 大" asks about size; qualified comparisons of
            # temperature, mass, gravity, etc. must not retrieve generic size.
            property_text = re.sub(r"[\s?？。!！，、,]", "", FILLER_RE.sub(" ", residual))
            explicit_size = contains_any(query, ("体积", "直径", "半径", "尺寸"))
            if not explicit_size and property_text not in UNQUALIFIED_SIZE:
                topics = [p for p in topics if p != SIZE_EVIDENCE]
            if not topics and property_text in UNQUALIFIED_SIZE:
                topics.append(SIZE_EVIDENCE)
        details = query_tokens(residual)
        # In a question about the distance between specific objects, evidence
        # must concern that pair, not a different body's distance to one of them.
        pair_distance = len(targets) == 2 and contains_any(query, ("距离", "相距", "多远"))

        if not tokens:
            return []
        scored = []
        for i, counts in enumerate(self.counts):
            subject = self.subjects[i]
            named = targets & self.mentions[i]
            if targets and not named:
                continue
            if pair_distance:
                if not targets <= named:
                    continue
                actual_distance = any(
                    targets <= names and re.search(r"距离|相距|距|离", unit)
                    and re.search(r"[0-9][0-9.,]*\s*(?:万|亿)?\s*(?:千米|公里|光年|天文单位|秒差距|au)", unit)
                    for unit, names in self.units[i])
                if not actual_distance:
                    continue
            if subject and targets and not (targets & subject):
                # A different object may still be a genuine comparison;
                # require a local mention of the requested topic in that case.
                single_property = contains_any(query, ("质量", "密度", "直径", "半径", "温度",
                    "多热", "多冷", "多重", "几颗", "多少颗", "内部构造", "内部结构", "地核", "地幔", "地壳"))
                if not topics or len(targets) > 1 or single_property:
                    continue
            passage = self.leaves[i] + "\n" + self.bodies[i]
            if solar_members and "太阳系" not in passage:
                continue
            topic_hits = sum(contains_any(passage, phrases) for phrases in topics)
            if topics and not topic_hits:
                continue
            if targets and not (targets & subject):
                # Do not join an object mentioned in one table row/sentence
                # with a property stated about a different object elsewhere.
                local = any((targets <= unit_entities if pair_distance else unit_entities & targets)
                            and (not topics or any(contains_any(unit, p) for p in topics))
                            for unit, unit_entities in self.units[i])
                # Taxonomy paragraphs explicitly referring to a planet group
                # may use pronouns in the next sentence.
                group = not subject and contains_any(self.leaves[i],
                                                      ("类地行星", "气态巨行星", "冰巨行星"))
                if not local and not (group and not pair_distance):
                    continue
            matched = tokens & counts.keys()
            detail_matches = details & counts.keys()
            if not topics and details and targets and not detail_matches:
                continue
            if not matched and not (targets & subject) and not topic_hits:
                continue
            score = sum(self.idf[t] * counts[t] * 2.5 /
                        (counts[t] + 1.5*(0.25+0.75*self.lengths[i]/self.avg))
                        for t in sorted(matched))
            score += 0.7 * sum(self.idf[t] for t in sorted(matched & self.heading_tokens[i]))
            if solar_members:
                listing = any(word in query for word in ("哪些", "哪几", "哪八", "有哪"))
                if listing and all(name in passage for name in ("水星", "海王星")):
                    score += 15
                elif not listing and "有几颗行星" in self.leaves[i]:
                    score += 15
            if targets:
                score += 3.0 * len(targets & subject) + 1.0 * len(named)
                if len(targets) > 1 and lead in subject:
                    score += 3.0
                if not details and not topics and targets & subject:
                    if contains_any(self.leaves[i], ("基本介绍", "基本特征", "定义")):
                        score += 5.0
            if topics:
                if len(targets) == 2 and subject & targets and "摄氏度" in passage and contains_any(
                        query, ("温度", "温差", "热多少", "高多少度")) and not contains_any(query, ("为何", "为什么")):
                    score += 15
                score += 3.0 * topic_hits
                if targets == {"比邻星"} and self.leaves[i] == "行星系统" and contains_any(query, ("行星", "有几颗", "多少颗")):
                    score += 12.0
                if ESCAPE_EVIDENCE in topics and "逃逸" in passage:
                    score += 5.0
                score += sum(contains_any(self.leaves[i], p) for p in topics)
                if subject & targets and re.search(r"\d", passage):
                    if any(contains_any(self.leaves[i], p) for p in topics):
                        score += 4.0
                # A causal question favors passages that signal an explanation.
                if contains_any(query, ("为什么", "为何", "原因")) and contains_any(
                        self.bodies[i], ("因为", "导致", "因此", "造成", "使其", "所以")):
                    score += 1.0
            if details:
                score += 2.0 * len(detail_matches) / len(details)
            if score >= 0.7:
                scored.append((score, i))
        scored.sort(key=lambda item: (-item[0], item[1]))
        # Bare object names default to their own article/subsection, not every
        # incidental mention. Fall back to mentions if no such section exists.
        if query.strip(" ?？。!！") in OBJECTS:
            own = [i for _, i in scored if targets & self.subjects[i]]
            if own:
                introductions = [i for i in own if self.leaves[i].endswith(query.strip(" ?？。!！"))
                                 or contains_any(self.leaves[i], ("基本介绍", "基本特征", "定义"))]
                return [self.chunks[i] for i in (introductions or own)[:limit]]
        ranking = [i for _, i in scored]
        if (comparison or (len(targets) > 1 and topics)) and not pair_distance:
            # Reserve one eligible, directly scoped chunk per compared object
            # before filling remaining slots. Never bypass property filtering.
            reserved = []
            for target in ordered_targets:
                best = next((i for i in ranking if target in self.subjects[i]), None)
                if best is not None and best not in reserved:
                    reserved.append(best)
            ranking = reserved + [i for i in ranking if i not in reserved]
        return [self.chunks[i] for i in ranking[:limit]]
