from __future__ import annotations
from typing import Any, Collection, Dict, List, Optional
from dataclasses import dataclass, field, replace


@dataclass
class Comments():
    """ A dataclass for the comments of one line of an MPACT input card

    Attributes
    ----------
    leading : List[str]
        The comment-only lines directly above the line, without the leading '!'
    inline : Optional[str]
        The comment at the end of the line, without the leading '!'
    """

    leading: List[str]     = field(default_factory=list)
    inline:  Optional[str] = None

    def __post_init__(self):
        assert all("\n" not in text for text in self.leading), f"leading = {self.leading}"
        assert self.inline is None or "\n" not in self.inline, f"inline = {self.inline}"


def write_line(prefix: str, line: str, comments: Optional[Comments]) -> str:
    """ Function for writing a line of an input card with its comments

    Parameters
    ----------
    prefix : str
        A prefix with which to start the line and each of its leading comments
    line : str
        The line, without its comments or newline
    comments : Optional[Comments]
        The comments of the line

    Returns
    -------
    str
        The line with its comments
    """

    if comments is None:
        return prefix + line + "\n"
    string = "".join(prefix + f"!{text}\n" for text in comments.leading)
    inline = "" if comments.inline is None else f" !{comments.inline}"
    return string + prefix + line + inline + "\n"


def drop_inline(comments: Dict[Any, Comments]) -> Dict[Any, Comments]:
    """ Function for dropping the inline comment of a card line, as when the line's value changes

    Parameters
    ----------
    comments : Dict[Any, Comments]
        The comments of each line of the card (key: None for the card line)

    Returns
    -------
    Dict[Any, Comments]
        The comments without the card line's inline comment, in a new dict if it had one
    """

    if None not in comments:
        return comments
    return comments | {None: replace(comments[None], inline=None)}


def lift_leading(comments: Dict[Any, Comments]) -> Dict[Any, Comments]:
    """ Function for moving the leading comments of a map's rows above its card line

    MPACT reads a map's rows as the lines directly after the card line, so no comment-only line may come between them.

    Parameters
    ----------
    comments : Dict[Any, Comments]
        The comments of each line of the card (key: None for the card line, else the row index)

    Returns
    -------
    Dict[Any, Comments]
        The comments, with the rows' leading comments after the card line's, in row order,
        in a new dict if any row had leading comments
    """

    rows = sorted(key for key in comments if key is not None and comments[key].leading)
    if not rows:
        return comments
    card    = comments.get(None, Comments())
    leading = card.leading + [text for key in rows for text in comments[key].leading]
    return comments | {None: Comments(leading, card.inline)} | {key: Comments([], comments[key].inline) for key in rows}


def assert_keys_written(comments: Dict[Any, Comments], lines: Collection[Any]) -> None:
    """ Function for asserting that every comment of a card belongs to a line that is written

    Parameters
    ----------
    comments : Dict[Any, Comments]
        The comments of each line of the card (key: None for the card line)
    lines : Collection[Any]
        The keys of the other lines that are written
    """

    assert all(key is None or key in lines for key in comments), \
        f"comments = {comments}, expected keys None or {list(lines)}"


def join_comments(comments: List[Comments]) -> Dict[Any, Comments]:
    """ Function for joining the comments of the lines a card was read from into the comments of its card line

    The comments of the continuation lines become comment-only lines above the card line.

    Parameters
    ----------
    comments : List[Comments]
        The comments of each line the card was read from, in order

    Returns
    -------
    Dict[Any, Comments]
        The comments of the card line (key: None), or no comments if there are none
    """

    first   = comments[0]
    leading = first.leading + [text for line in comments[1:] for text in line.leading + [line.inline] if text is not None]
    return {None: Comments(leading, first.inline)} if leading or first.inline is not None else {}
