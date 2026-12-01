from __future__ import annotations
from typing import List
from dataclasses import dataclass, field
import re

from mpactpy.comments import Comments


# The inputs of the GEOM block in the MPACT manual (§4.3)
GEOM_KEYWORDS = {"file", "mod_dim", "pinmesh", "pin", "module", "lattice", "assembly", "core", "crd_bank",
                 "shuffle_label", "crd_specs", "lumped_mats", "source", "unit", "cycle", "xlabel", "ylabel",
                 "reactor_type"}

# The inputs of the blocks in which only inputs from the MPACT manual start a new card (§4.3, §4.5)
BLOCK_KEYWORDS = {"GEOM": GEOM_KEYWORDS, "MATERIAL": {"mat"}}


@dataclass
class Line():
    """ A dataclass for one line of an MPACT input deck

    Attributes
    ----------
    number : int
        The line number in the deck, starting at 1
    tokens : List[str]
        The whitespace-separated tokens of the line, with quoted strings kept whole
    comments : Comments
        The comment at the end of the line, and the comment-only lines directly above it
    """

    number:   int
    tokens:   List[str]
    comments: Comments = field(default_factory=Comments)


@dataclass
class Card():
    """ A dataclass for one input card of an MPACT input deck

    Attributes
    ----------
    lines : List[Line]
        The lines of the card, the first of which starts with the card keyword and holds
        the card's leading comments
    keyword : str
        The card keyword, as written
    number : int
        The line number of the card's first line
    """

    lines: List[Line]

    @property
    def keyword(self) -> str:
        return self.lines[0].tokens[0]

    @property
    def number(self) -> int:
        return self.lines[0].number


@dataclass
class Block():
    """ A dataclass for one block of an MPACT input deck

    Attributes
    ----------
    line : Line
        The line with the block name (and, for CASEID, the block value)
    cards : List[Card]
        The cards of the block, in order
    trailing : List[str]
        The comment-only lines after the block's last line, without the leading '!'
    name : str
        The block name, as written
    """

    line:     Line
    cards:    List[Card] = field(default_factory=list)
    trailing: List[str]  = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.line.tokens[0]


def split_deck(text: str) -> List[Block]:
    """ Function for splitting the text of an MPACT input deck into blocks and cards

    Comment-only lines are kept as leading comments of the next line of the same block,
    or as trailing comments of the block if no line follows.  Comment-only lines before
    the first block are leading comments of the first block's line.  A '.' in the first
    column ends the deck.

    Parameters
    ----------
    text : str
        The text of the deck

    Returns
    -------
    List[Block]
        The blocks of the deck, in order
    """

    blocks  = []
    leading = []
    for number, string in enumerate(text.splitlines(), start=1):
        if string.startswith("."):
            break
        content, bang, comment = string.partition("!")
        tokens                 = re.findall(r'"[^"]*"|\S+', content)
        if not tokens:
            if bang:
                leading.append(comment)
            continue
        is_block = not content[0].isspace()
        if is_block and blocks:
            blocks[-1].trailing, leading = leading, []
        line    = Line(number, tokens, Comments(leading, comment if bang else None))
        leading = []
        if is_block:
            assert len(tokens) == 1 or tokens[0].upper() == "CASEID", \
                f"line {number}: text after block name {tokens[0]}"
            blocks.append(Block(line))
            continue
        assert blocks, f"line {number}: input before the first block"
        assert blocks[-1].name.upper() != "CASEID", f"line {number}: CASEID has no inputs"
        if _starts_card(blocks[-1].name, tokens[0]):
            if tokens[0].lower() == "file":
                raise NotImplementedError(f"line {number}: the file input is not supported")
            blocks[-1].cards.append(Card([line]))
        else:
            assert blocks[-1].cards, f"line {number}: expected a {blocks[-1].name} input, found {tokens[0]}"
            blocks[-1].cards[-1].lines.append(line)
    if blocks:
        blocks[-1].trailing = leading
    return blocks


def expand_repeats(tokens: List[str], number: int) -> List[str]:
    """ Function for expanding the repeated tokens of an input line (e.g. 3*4 is 4 4 4)

    Parameters
    ----------
    tokens : List[str]
        The tokens of the line
    number : int
        The line number, for error messages

    Returns
    -------
    List[str]
        The tokens with each r*n token replaced by r copies of n
    """

    expanded = []
    for token in tokens:
        if "*" not in token:
            expanded.append(token)
            continue
        match = re.fullmatch(r"(\d+)\*([^*]+)", token)
        assert match, f"line {number}: token = {token}, expected r*n with an integer r"
        expanded += [match.group(2)] * int(match.group(1))
    return expanded


def to_float(token: str, number: int) -> float:
    """ Function for reading a floating point number, including Fortran-style exponents (e.g. 1.0d0)

    Parameters
    ----------
    token : str
        The token to read
    number : int
        The line number, for error messages

    Returns
    -------
    float
        The value of the token
    """

    assert re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)([eEdD][+-]?\d+)?", token), \
        f"line {number}: token = {token}, expected a floating point number"
    return float(token.replace("d", "e").replace("D", "e"))


def _starts_card(block_name: str, token: str) -> bool:
    keywords = BLOCK_KEYWORDS.get(block_name.upper())
    return token[0].isalpha() if keywords is None else token.lower() in keywords
