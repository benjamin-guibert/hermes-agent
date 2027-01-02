"""The change between two texts as an edit question shows it: every changed part, with a little context.

Every line starts with ``- `` (old), ``+ `` (new), ``  `` (context) or ``@@`` (where), so no line of the text can pass
for another kind. Inside a long line only the changed part is shown, between ``⟦`` and ``⟧``. Context is cut, a change
never is. A character that would not be seen is written out.
"""

import re
import unicodedata
from difflib import SequenceMatcher

_CONTEXT_LINES = 2
_CONTEXT_CHARS = 60
LONG_LINE = 200
# Above this many comparisons the changed middle is shown as one change: complete, and no CPU for minutes.
_MAX_PAIRS = 4_000_000
_TOKENS = re.compile(r"\n|[^\s]+[^\S\n]*|[^\S\n]+")
_Op = tuple[str, int, int, int, int]


def is_long(text: str) -> bool:
    return len(text) > LONG_LINE or "\n" in text


# What prints nothing though its category says otherwise: fillers, the blank Braille cell, variation selectors.
_BLANKS = re.compile("[\u034f\u115f\u1160\u17b4\u17b5\u180b-\u180f\u2800\u3164\ufe00-\ufe0f\uffa0\U000e0000-\U000e0fff]")


def _picture(ch: str) -> bool:
    return unicodedata.category(ch) in {"So", "Sm", "Sk"} and not _BLANKS.match(ch)


def _unseen(text: str, n: int) -> bool:
    """Whether the character at *n* prints nothing or moves other ones, and is not simply a part of an emoji."""
    ch, before, after = text[n], text[n - 1:n], text[n + 1:n + 2]
    if ch == "\ufe0f" and before and (_picture(before) or after == "\u20e3"):
        return False
    if ch == "\u200d" and before and after and (_picture(before) or before == "\ufe0f") and _picture(after):
        return False
    return bool(_BLANKS.match(ch)) or unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"}


def has_unseen(text: str) -> bool:
    """Whether *text* can say something that a reader of it does not see."""
    return any(ch not in "\t\r\n" and _unseen(text, n) for n, ch in enumerate(text))


def _visible(text: str) -> str:
    """*text* with each character that a reader would not see, or take for a plain blank, as ``<U+200B>``."""
    return "".join(f"<U+{ord(ch):04X}>" if ch != "\n" and (_unseen(text, n) or (ch.isspace() and ch != " ")) else ch
                   for n, ch in enumerate(text))


def _prefixed(mark: str, text: str) -> list[str]:
    """Each line of *text* behind *mark*. Blanks at the end of a changed line are written out."""
    rows = []
    for line in _visible(text).split("\n"):
        bare = line.rstrip(" ") if mark != "  " else line
        rows.append(mark + bare + "<U+0020>" * (len(line) - len(bare)))
    return rows


def _opcodes(a: list[str], b: list[str]) -> list[_Op]:
    """``SequenceMatcher`` opcodes, with the equal start and end taken off first."""
    start = 0
    while start < min(len(a), len(b)) and a[start] == b[start]:
        start += 1
    end = 0
    while end < min(len(a), len(b)) - start and a[-1 - end] == b[-1 - end]:
        end += 1
    mid_a, mid_b = a[start:len(a) - end], b[start:len(b) - end]
    if len(mid_a) * len(mid_b) > _MAX_PAIRS:
        middle: list[_Op] = [("replace", 0, len(mid_a), 0, len(mid_b))]
    else:
        middle = list(SequenceMatcher(None, mid_a, mid_b, autojunk=False).get_opcodes())
    shifted = [(tag, i1 + start, i2 + start, j1 + start, j2 + start) for tag, i1, i2, j1, j2 in middle]
    return ([("equal", 0, start, 0, start)] if start else []) + shifted + (
        [("equal", len(a) - end, len(a), len(b) - end, len(b))] if end else [])


def _excerpts(old: str, new: str) -> list[str]:
    """The changed parts of a block with a very long line, each as an old and a new excerpt."""
    a, b = _TOKENS.findall(old), _TOKENS.findall(new)
    groups: list[list[_Op]] = []
    for op in _opcodes(a, b):
        if op[0] != "equal":
            if groups and len("".join(a[groups[-1][-1][2]:op[1]])) <= 2 * _CONTEXT_CHARS:
                groups[-1].append(op)
            else:
                groups.append([op])
    rows = []
    for group in groups:
        rows += _side("- ", a, [(op[1], op[2]) for op in group]) + _side("+ ", b, [(op[3], op[4]) for op in group])
    return rows


def _side(mark: str, tokens: list[str], spans: list[tuple[int, int]]) -> list[str]:
    before = "".join(tokens[:spans[0][0]])
    after = "".join(tokens[spans[-1][1]:])
    text = ("…" if len(before) > _CONTEXT_CHARS else "") + before[-_CONTEXT_CHARS:]
    for n, (i, j) in enumerate(spans):
        following = tokens[j:spans[n + 1][0]] if n + 1 < len(spans) else ()
        text += f"⟦{''.join(tokens[i:j])}⟧{''.join(following)}"
    return _prefixed(mark, text + after[:_CONTEXT_CHARS] + ("…" if len(after) > _CONTEXT_CHARS else ""))


def _context(lines: list[str]) -> list[str]:
    return [row for line in lines for row in _prefixed(
        "  ", line if len(line) <= LONG_LINE else line[:_CONTEXT_CHARS] + " … " + line[-_CONTEXT_CHARS:])]


def changed_lines(old: str, new: str) -> str:
    """Every difference between *old* and *new*, readable on its own."""
    a, b = old.split("\n") if old else [], new.split("\n") if new else []
    ops = _opcodes(a, b)
    rows: list[str] = []
    for n, (tag, i1, i2, j1, j2) in enumerate(ops):
        if tag == "equal":
            tail = a[i1:i2][:_CONTEXT_LINES] if n else []
            head = a[max(i1 + len(tail), i2 - _CONTEXT_LINES):i2] if n + 1 < len(ops) else []
            rows += _context(tail)
            if n + 1 < len(ops) and (not n or i1 + len(tail) < i2 - len(head)):
                rows.append(f"@@ line {i2 - len(head) + 1} @@")
            rows += _context(head)
        elif tag == "replace" and any(len(line) > LONG_LINE for line in a[i1:i2] + b[j1:j2]):
            rows += _excerpts("\n".join(a[i1:i2]), "\n".join(b[j1:j2]))
        else:
            rows += [row for line in a[i1:i2] for row in _prefixed("- ", line)]
            rows += [row for line in b[j1:j2] for row in _prefixed("+ ", line)]
    return "\n".join(rows)


def shows_lines(old: str, new: str) -> bool:
    return bool(old and new and (is_long(old) or is_long(new)))


def field_change(label: str, old: str, new: str) -> str:
    """One changed field of an edit question: a long text as its changed lines, anything else as old -> new."""
    if not shows_lines(old, new):
        return f"{label}: {old or '(none)'} -> {new or '(none)'}"
    return f"{label}:\n{changed_lines(old, new)}"


def joined(changes: list[str]) -> str:
    """The changes of one question: on one line, but a change of several lines ends its own."""
    return "".join(change + ("" if n == len(changes) else "\n" if "\n" in change else "; ")
                   for n, change in enumerate(changes, 1))
