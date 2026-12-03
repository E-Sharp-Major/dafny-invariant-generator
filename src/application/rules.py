import re
from collections.abc import Sequence

_LINE_COMMENT = re.compile(r"//.*")


def mentions(clause: str, name: str) -> bool:
    """Whole-word use of a variable; a member such as ``a[..i].min()`` is not the variable"""
    code = re.sub(r"\s*\.\s*", ".", _LINE_COMMENT.sub("", clause))
    return re.search(rf"(?<![A-Za-z0-9_'?.]){re.escape(name)}(?![A-Za-z0-9_'?])", code) is not None


def split_forbidden(
    clauses: Sequence[str], forbidden: Sequence[str]
) -> tuple[list[str], list[str]]:
    """Clauses without any forbidden name, and a description of each rejected clause"""
    kept: list[str] = []
    rejected: list[str] = []
    for clause in clauses:
        names = [name for name in forbidden if mentions(clause, name)]
        if names:
            listed = ", ".join(f"`{name}`" for name in names)
            rejected.append(f"{clause}  [mentions forbidden {listed}]")
        else:
            kept.append(clause)
    return kept, rejected
