import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace

from domain import ConfigError

ANNOTATION = re.compile(
    r"^[ \t]*//[ \t]*@AI[ \t]*:[ \t]*Generate[ \t]+Invariant[ \t]*\r?$",
    re.IGNORECASE | re.MULTILINE,
)

_LOOP_KEYWORDS = {"while", "for"}
_INVARIANT_KEYWORDS = {"invariant", "free"}
_KEPT_KEYWORDS = {"decreases", "modifies"}
_CLAUSE_KEYWORDS = _INVARIANT_KEYWORDS | _KEPT_KEYWORDS
_EXPECTS_EXPRESSION = {
    "in", "then", "else", "set", "iset", "multiset", "invariant", "decreases",
    "modifies", "free", "while", "for", "to", "downto", "by", "as", "is", "if",
    "match", "forall", "exists", "assert", "assume", "return",
}
_HINT = re.compile(r"^[ \t]*//[ \t]*@AI[ \t]*:[ \t]*(?P<text>\S.*?)[ \t]*\r?$", re.MULTILINE)
_FORBID = re.compile(r"^forbid\b[ \t]*:?[ \t]*(?P<names>.*)$", re.IGNORECASE)
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_'?]*")
_NEGATION = re.compile(
    r"\b(?:forbid(?:s|den)?|prohibit(?:s|ed)?|banned?|disallow(?:s|ed)?|not\s+allowed|"
    r"do(?:es)?\s+not|don[\'’]t|doesn[\'’]t|can[\'’]t|cannot|can\s+not|must\s+not|mustn[\'’]t|"
    r"should\s+not|shouldn[\'’]t|never|avoid|without|no)\b",
    re.IGNORECASE,
)
_USAGE = re.compile(
    r"\b(?:us(?:e|es|ed|ing)|mention(?:s|ed|ing)?|referenc(?:e|es|ed|ing)|"
    r"involv(?:e|es|ed|ing)|contain(?:s|ed|ing)?)\b",
    re.IGNORECASE,
)
_NAME = r"[A-Za-z_][A-Za-z0-9_]*"
_QUOTED = re.compile(rf"[\"`“”‘’]\s*({_NAME})\s*[\"`“”‘’]|(?<!\w)'({_NAME})'(?!\w)")
_AFTER_USAGE = re.compile(
    rf"\b(?:us(?:e|es|ed|ing)|mention(?:s|ed|ing)?|referenc(?:e|es|ed|ing)|"
    rf"involv(?:e|es|ed|ing)|contain(?:s|ing)?)\s+(?:the\s+)?(?:variables?\s+)?"
    rf"({_NAME}(?:\s*(?:,|\band\b|\bor\b)\s*{_NAME})*)",
    re.IGNORECASE,
)
_BEFORE_VERDICT = re.compile(
    rf"({_NAME})\s+(?:(?:is|are)\s+(?:forbidden|not\s+allowed|prohibited|banned|disallowed)|"
    r"(?:must|should|can)(?:\s+not|n[\'’]t)\s+be\s+(?:used|mentioned|referenced)|"
    r"cannot\s+be\s+(?:used|mentioned|referenced))",
    re.IGNORECASE,
)
_NOT_NAMES = frozenset(
    "a an the any all it its this that these those variable variables invariant invariants "
    "loop loops here there them each every one of in on to for and or is are be".split()
)
_DECLARATION = re.compile(
    rf"\b(?:var|const)\s+({_NAME})|\bfor\s+({_NAME})\s*:=|[(,]\s*({_NAME})\s*:(?![:=])"
)
_COMMENT_OR_STRING = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"', re.DOTALL)
_WORD = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_'?]*")
_INVARIANT_CLAUSE = re.compile(r"(free\s+)?invariant\b")
_INDENT = re.compile(r"[ \t]*")


@dataclass(frozen=True, slots=True)
class Token:
    kind: str
    text: str
    offset: int


@dataclass(frozen=True, slots=True)
class Loop:
    annotation_line: int
    line: int
    keyword_start: int
    body_start: int
    indent: str
    head: str
    invariants: tuple[str, ...]
    other_clauses: tuple[str, ...]
    hints: tuple[str, ...] = ()
    forbidden: tuple[str, ...] = ()
    inferred: tuple[tuple[str, str], ...] = ()


def find_annotated_loops(source: str) -> list[Loop]:
    loops = []
    declared = _declared_names(source)
    for match in ANNOTATION.finditer(source):
        loop = _parse_loop(source, match)
        hints, forbidden, inferred = _rules_of(source, match, loop, declared)
        loops.append(replace(loop, hints=hints, forbidden=forbidden, inferred=inferred))
    return loops


def apply_invariants(source: str, invariants: Sequence[Sequence[str]]) -> str:
    loops = find_annotated_loops(source)
    if len(invariants) != len(loops):
        raise ValueError(f"got invariants for {len(invariants)} loops, found {len(loops)}")
    newline = "\r\n" if "\r\n" in source else "\n"
    # Rebuilding from the last loop to the first keeps earlier offsets valid
    for loop, clauses in reversed(list(zip(loops, invariants, strict=True))):
        source = _rebuild(source, loop, clauses, newline)
    return source


def _tokens(source: str, start: int) -> Iterator[Token]:
    i, n = start, len(source)
    while i < n:
        char = source[i]
        if char.isspace():
            i += 1
        elif source.startswith("//", i):
            end = source.find("\n", i)
            i = n if end == -1 else end + 1
        elif source.startswith("/*", i):
            end = source.find("*/", i + 2)
            i = n if end == -1 else end + 2
        elif char in "\"'":
            end = i + 1
            while end < n and source[end] != char:
                end += 2 if source[end] == "\\" else 1
            yield Token("literal", source[i:end + 1], i)
            i = end + 1
        elif match := _WORD.match(source, i):
            yield Token("word", match.group(), i)
            i = match.end()
        else:
            yield Token("punct", char, i)
            i += 1


def _is_body_brace(previous: Token, next_char: str) -> bool:
    if next_char == ":":
        return False
    if previous.kind == "literal" or previous.text in ")]}":
        return True
    return previous.kind == "word" and previous.text.lower() not in _EXPECTS_EXPRESSION


def _parse_loop(source: str, annotation: re.Match) -> Loop:
    annotation_line = _line_of(source, annotation.start())
    tokens = _tokens(source, annotation.end())
    first = next(tokens, None)
    if first is None or first.text not in _LOOP_KEYWORDS:
        raise ConfigError(f"line {annotation_line}: the annotation must be followed by a loop")

    clauses: list[tuple[int, str]] = []
    depth = 0
    braces = 0
    previous = first
    for token in tokens:
        text = token.text
        if text in "([" and token.kind == "punct":
            depth += 1
        elif text in ")]" and token.kind == "punct":
            depth = max(0, depth - 1)
        elif depth == 0 and text == "{" and token.kind == "punct":
            next_char = source[token.offset + 1:token.offset + 2]
            if braces == 0 and _is_body_brace(previous, next_char):
                return _build_loop(source, annotation_line, first, token.offset, clauses)
            braces += 1
        elif depth == 0 and text == "}" and token.kind == "punct":
            braces = max(0, braces - 1)
        elif depth == 0 and braces == 0 and token.kind == "word" and text in _CLAUSE_KEYWORDS:
            if not (text == "invariant" and previous.text == "free"):
                clauses.append((token.offset, text))
        previous = token
    raise ConfigError(
        f"line {_line_of(source, first.offset)}: cannot find the body of the loop"
    )


def _build_loop(
    source: str,
    annotation_line: int,
    keyword: Token,
    body_start: int,
    clauses: list[tuple[int, str]],
) -> Loop:
    head_end = clauses[0][0] if clauses else body_start
    ends = [offset for offset, _ in clauses[1:]] + ([body_start] if clauses else [])
    invariants = []
    others = []
    for (start, word), end in zip(clauses, ends, strict=True):
        text = source[start:end].strip()
        (invariants if word in _INVARIANT_KEYWORDS else others).append(text)

    line_start = source.rfind("\n", 0, keyword.offset) + 1
    return Loop(
        annotation_line=annotation_line,
        line=_line_of(source, keyword.offset),
        keyword_start=keyword.offset,
        body_start=body_start,
        indent=_INDENT.match(source, line_start).group(),
        head=source[keyword.offset:head_end].strip(),
        invariants=tuple(invariants),
        other_clauses=tuple(others),
    )


def _declared_names(source: str) -> frozenset[str]:
    code = _COMMENT_OR_STRING.sub(" ", source)
    return frozenset(name for m in _DECLARATION.finditer(code) for name in m.groups() if name)


def _infer_forbidden(text: str, declared: frozenset[str]) -> list[str]:
    """Names banned by a hint such as 'Using min is forbidden', empty unless the hint is clearly a prohibition"""
    if not (_NEGATION.search(text) and _USAGE.search(text)) and not _BEFORE_VERDICT.search(text):
        return []
    names: list[str] = [(m[1] or m[2]) for m in _QUOTED.finditer(text)]
    quoted = set(names)
    for match in _AFTER_USAGE.finditer(text):
        names += [n for n in re.split(r"\s*(?:,|\band\b|\bor\b)\s*", match[1]) if n]
    names += [m[1] for m in _BEFORE_VERDICT.finditer(text)]
    result: list[str] = []
    for name in names:
        if name in result or name.lower() in _NOT_NAMES:
            continue
        if name in quoted or name in declared:
            result.append(name)
    return result


def _rules_of(
    source: str, annotation: re.Match, loop: Loop, declared: frozenset[str]
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[tuple[str, str], ...]]:
    """Hint lines ``// @AI : text`` that belong to the annotation: those directly above it and those between it and the loop"""
    above: list[str] = []
    lines = source[:annotation.start()].splitlines()
    for line in reversed(lines):
        if not (match := _HINT.match(line)):
            break
        above.append(match["text"])
    texts = list(reversed(above))
    texts += [m["text"] for m in _HINT.finditer(source, annotation.end(), loop.keyword_start)]

    hints: list[str] = []
    forbidden: list[str] = []
    inferred: list[tuple[str, str]] = []
    for text in texts:
        if re.fullmatch(r"generate[ \t]+invariants?", text, re.IGNORECASE):
            continue
        if forbid := _FORBID.match(text):
            names = [n for n in re.split(r"[,\s]+", forbid["names"].strip()) if n]
            bad = [n for n in names if not _IDENTIFIER.fullmatch(n)]
            if not names or bad:
                raise ConfigError(
                    f"line {loop.annotation_line}: `forbid` needs variable names, got '{forbid['names']}'"
                )
            forbidden += [n for n in names if n not in forbidden]
        else:
            hints.append(text)
            for name in _infer_forbidden(text, declared):
                if name not in forbidden:
                    forbidden.append(name)
                    inferred.append((name, text))
    return tuple(hints), tuple(forbidden), tuple(inferred)


def _rebuild(source: str, loop: Loop, clauses: Sequence[str], newline: str) -> str:
    inner = loop.indent + "  "
    lines = [loop.head]
    lines += [inner + _as_invariant(clause, inner, newline) for clause in clauses if clause.strip()]
    lines += [inner + other for other in loop.other_clauses]
    header = newline.join(lines) + newline + loop.indent
    return source[:loop.keyword_start] + header + source[loop.body_start:]


def _as_invariant(clause: str, inner: str, newline: str) -> str:
    clause = clause.strip()
    if not _INVARIANT_CLAUSE.match(clause):
        clause = f"invariant {clause}"
    lines = [line.strip() for line in clause.splitlines() if line.strip()]
    return (newline + inner + "  ").join(lines)


def _line_of(source: str, offset: int) -> int:
    return source.count("\n", 0, offset) + 1
