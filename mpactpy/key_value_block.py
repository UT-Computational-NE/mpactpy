from __future__ import annotations
from typing import Dict, List, Tuple, Any, Optional, Union
from dataclasses import dataclass
from functools import lru_cache
from math import isclose
import re
from mpactpy.comments import Comments
from mpactpy.deck import Block
from mpactpy.utils import relative_round, ROUNDING_RELATIVE_TOLERANCE as TOL

Token = Union[float, str]

NUMERIC_TOKEN = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eEdD][+-]?\d+)?")
REPEAT_TOKEN  = re.compile(r"(\d+)\*(\S+)")


@lru_cache(maxsize=1024)
def _tokens(value: str) -> Tuple[Token, ...]:
    tokens = []
    for word in value.split():
        repeat      = REPEAT_TOKEN.fullmatch(word)
        count, word = (int(repeat[1]), repeat[2]) if repeat else (1, word)
        token       = float(word.replace("d", "e").replace("D", "e")) if NUMERIC_TOKEN.fullmatch(word) else word
        tokens.extend([token] * count)
    return tuple(tokens)


@lru_cache(maxsize=1024)
def _rounded_tokens(value: str) -> Tuple[Token, ...]:
    return tuple(relative_round(token, TOL) if isinstance(token, float) else token for token in _tokens(value))


def _match(lhs: Any, rhs: Any) -> bool:
    if lhs == rhs:
        return True
    if isinstance(lhs, float) and isinstance(rhs, float):
        return isclose(lhs, rhs, rel_tol=TOL)
    return (isinstance(lhs, tuple) and isinstance(rhs, tuple) and len(lhs) == len(rhs) and
            all(map(_match, lhs, rhs)))


class KeyValueBlock():
    """ An ordered collection of the input cards of an MPACT key/value block

    Blocks such as STATE, OPTION, XSEC, and TRANS are a list of cards, each of which
    is a keyword followed by its arguments.  This class keeps those cards in the order
    they were given, allows the same keyword to appear more than once
    (e.g. two `param` cards in an OPTION block), and keeps the comment attached to
    each card as well as comment-only lines (e.g. commented-out cards).

    Card values are stored as the raw argument text and are not validated, leaving
    validation to MPACT itself.  Keyword look-ups are not case sensitive, but keywords
    are written as they were originally given.

    Card values are compared token by token: `r*n` repeats are expanded, numbers
    are compared within MPACTPy's tolerance, and all other tokens exactly.

    Comments describe the value on their line, so setting a card to a different value
    drops its comment unless a new comment is given or the comment is explicitly kept.

    A block's hash is computed from `snapshot()` on every call, so it changes whenever
    the block's cards change.  Don't change a block while it is in a set or used as a
    dict key.

    Parameters
    ----------
    name : str
        The name of the block (e.g. 'STATE')

    Attributes
    ----------
    name : str
        The name of the block (e.g. 'STATE')
    entries : List[Entry]
        The cards and comment-only lines of the block, in order
    """

    @dataclass
    class Entry():
        """ A dataclass for a single line of a key/value block

        Attributes
        ----------
        keyword : Optional[str]
            The card keyword (None for a comment-only line)
        value : str
            The card arguments as written after the keyword
            (or the comment text for a comment-only line)
        comment : Optional[str]
            The comment following the card on the same line, without the leading '!'
        """
        keyword: Optional[str]
        value:   str           = ""
        comment: Optional[str] = None

    @property
    def name(self) -> str:
        return self._name

    @property
    def entries(self) -> List[Entry]:
        return self._entries

    def __init__(self, name: str):

        assert len(name) > 0 and not any(c.isspace() for c in name), f"name = {name}"

        self._name    = name
        self._entries = []

    def __eq__(self, other: Any) -> bool:
        if self is other:
            return True
        return (isinstance(other, KeyValueBlock)        and
                self.name.lower() == other.name.lower() and
                _match(self._cards(), other._cards())
               )

    def __hash__(self) -> int:
        return hash(self.snapshot())

    def __contains__(self, keyword: str) -> bool:
        return self._find(keyword) is not None

    def __getitem__(self, keyword: str) -> str:
        entry = self._find(keyword)
        if entry is None:
            raise KeyError(keyword)
        return entry.value

    def __setitem__(self, keyword: str, value: str) -> None:
        self.set(keyword, value)

    def __delitem__(self, keyword: str) -> None:
        if keyword not in self:
            raise KeyError(keyword)
        self._entries = [entry for entry in self.entries if not self._matches(entry, keyword)]

    @staticmethod
    def from_dict(name: str, cards: Dict[str, str]) -> KeyValueBlock:
        """ Method for creating a key/value block from a dictionary of keywords and values

        Parameters
        ----------
        name : str
            The name of the block (e.g. 'STATE')
        cards : Dict[str, str]
            The card values (key: keyword, value: card arguments)

        Returns
        -------
        KeyValueBlock
            The key/value block with one card per dictionary item, in dictionary order
        """

        block = KeyValueBlock(name)
        for keyword, value in cards.items():
            block.add(keyword, value)
        return block

    @staticmethod
    def read_from_block(block: Block) -> KeyValueBlock:
        """ Method for reading a key/value block from a block of an MPACT input deck

        The comments of the block name line become comment-only lines at the top of the
        block.  A card that runs onto more lines is joined into one value, and the comments
        of its continuation lines become comment-only lines before the card.

        Parameters
        ----------
        block : Block
            The block, as split by split_deck

        Returns
        -------
        KeyValueBlock
            The key/value block, with its cards and comments in order
        """

        key_value_block = KeyValueBlock(block.name)
        pending         = KeyValueBlock._comment_lines(block.line.comments)
        for card in block.cards:
            pending += card.lines[0].comments.leading
            for line in card.lines[1:]:
                pending += KeyValueBlock._comment_lines(line.comments)
            for text in pending:
                key_value_block.add_comment(text)
            pending = []
            key_value_block.add(card.keyword, " ".join(card.tokens[1:]), card.lines[0].comments.inline)
        for text in pending + block.trailing:
            key_value_block.add_comment(text)
        return key_value_block

    def get_all(self, keyword: str) -> List[str]:
        """ Method for getting the values of every card with a given keyword

        Parameters
        ----------
        keyword : str
            The card keyword

        Returns
        -------
        List[str]
            The values of the matching cards, in order
        """

        return [entry.value for entry in self.entries if self._matches(entry, keyword)]

    def snapshot(self) -> Tuple[str, Tuple[Tuple[str, Tuple[Token, ...]], ...]]:
        """ Method for getting an immutable snapshot of the block's contents

        The snapshot contains only what equality compares: the block name and the
        card keywords (both lower case, as MPACT is not case sensitive) and value tokens,
        with numeric tokens rounded using `relative_round()`.  Comments and comment-only
        lines are left out.  Later changes to the block do not change a snapshot that
        has already been taken.

        Returns
        -------
        Tuple[str, Tuple[Tuple[str, Tuple[Token, ...]], ...]]
            The block name and the (keyword, value tokens) pairs of its cards, in order
        """

        return (self.name.lower(),
                tuple((entry.keyword.lower(), _rounded_tokens(entry.value))
                      for entry in self.entries if entry.keyword is not None))

    def set(self,
            keyword:      str,
            value:        str,
            comment:      Optional[str] = None,
            keep_comment: bool = False,
            index:        int = 0) -> None:
        """ Method for setting the value of a card

        The card with the given keyword is updated, or a new card is added to the end of
        the block if there is no card with that keyword.  When the keyword appears more
        than once, index selects which of those cards to update.  If an existing card is
        given a different value, its comment is dropped unless a new comment is provided
        or keep_comment is True.

        Parameters
        ----------
        keyword : str
            The card keyword
        value : str
            The card arguments
        comment : Optional[str]
            A new comment for the card, without the leading '!'
        keep_comment : bool
            Whether to keep the card's existing comment when its value changes
        index : int
            Which card with this keyword to update, counting only cards with this keyword
            (0 for the first, the default; -1 for the last)
        """

        assert not (comment is not None and keep_comment), \
            "Cannot both provide a new comment and keep the existing comment"

        matches = [entry for entry in self.entries if self._matches(entry, keyword)]
        if not matches:
            assert index in (0, -1), f"index = {index}, but there is no card with keyword {keyword}"
            self.add(keyword, value, comment)
            return

        assert -len(matches) <= index < len(matches), \
            f"index = {index}, but there are {len(matches)} cards with keyword {keyword}"
        entry = matches[index]

        self._check_card(keyword, value, comment)
        if comment is not None:
            entry.comment = comment
        elif value != entry.value and not keep_comment:
            entry.comment = None
        entry.value = value

    def add(self, keyword: str, value: str, comment: Optional[str] = None) -> None:
        """ Method for adding a card to the end of the block

        A card is added even if the block already has a card with the same keyword.

        Parameters
        ----------
        keyword : str
            The card keyword
        value : str
            The card arguments
        comment : Optional[str]
            A comment for the card, without the leading '!'
        """

        self._check_card(keyword, value, comment)
        self._entries.append(KeyValueBlock.Entry(keyword, value, comment))

    def add_comment(self, text: str) -> None:
        """ Method for adding a comment-only line to the end of the block

        Parameters
        ----------
        text : str
            The comment text, without the leading '!'
        """

        assert "\n" not in text, f"text = {text}"
        self._entries.append(KeyValueBlock.Entry(None, text))

    def write_to_string(self, prefix: str = "  ") -> str:
        """ Method for writing the key/value block to a string

        Parameters
        ----------
        prefix : str
            A prefix with which to start each card line.  MPACT requires card
            keywords to start after the first column, so this must not be empty.

        Returns
        -------
        str
            The string that represents the key/value block
        """

        assert len(prefix) > 0, "prefix must not be empty"

        string = f"{self.name}\n"
        for entry in self.entries:
            if entry.keyword is None:
                string += prefix + f"!{entry.value}\n"
                continue
            line = entry.keyword if len(entry.value) == 0 else f"{entry.keyword} {entry.value}"
            if entry.comment is not None:
                line += f" !{entry.comment}"
            string += prefix + line + "\n"
        return string

    def _cards(self) -> Tuple[Tuple[str, Tuple[Token, ...]], ...]:
        return tuple((entry.keyword.lower(), _tokens(entry.value))
                     for entry in self.entries if entry.keyword is not None)

    def _find(self, keyword: str) -> Optional[Entry]:
        return next((entry for entry in self.entries if self._matches(entry, keyword)), None)

    @staticmethod
    def _matches(entry: Entry, keyword: str) -> bool:
        return entry.keyword is not None and entry.keyword.lower() == keyword.lower()

    @staticmethod
    def _comment_lines(comments: Comments) -> List[str]:
        return comments.leading + ([] if comments.inline is None else [comments.inline])

    @staticmethod
    def _check_card(keyword: str, value: str, comment: Optional[str]) -> None:
        assert len(keyword) > 0 and not any(c.isspace() for c in keyword), f"keyword = {keyword}"
        assert "!" not in keyword, f"keyword = {keyword}"
        assert "\n" not in value and "!" not in value, f"value = {value}"
        assert comment is None or "\n" not in comment, f"comment = {comment}"
