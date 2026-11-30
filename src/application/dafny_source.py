import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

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


def find_annotated_loops(source: str) -> list[Loop]:
    return [_parse_loop(source, match) for match in ANNOTATION.finditer(source)]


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
        indent=_INDENT.match(source, line_start).group(), # type: ignore
        head=source[keyword.offset:head_end].strip(),
        invariants=tuple(invariants),
        other_clauses=tuple(others),
    )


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