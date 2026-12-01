import pytest

from mpactpy import Comments
from mpactpy.deck import split_deck, expand_repeats, to_float


DECK = """\
! Deck header
CASEID test "a!b"
MATERIAL
  ! The fuel
  mat 1 2 "Fuel pin" 6.0 g/cc \\ ! fuel pin 1
    U235 1.0E-03
!   U234 1.0E-06
    U238 2.0E-02
  ! No more materials
geom
  MOD_DIM 1.26 1.26 10.0
  module 1 2 2 1
    1 1
    1 1
  crd_bank
    A -
    - A
STATE
  deplete DAYS 0.0 1.0
    2.0 3.0
  not_in_manual T
  T F
  ! End of deck

.
NOT_A_BLOCK
"""

def test_split_deck():
    blocks = split_deck(DECK)
    assert [block.name for block in blocks] == ["CASEID", "MATERIAL", "geom", "STATE"]
    assert blocks[0].line.tokens == ["CASEID", "test", '"a']
    assert blocks[0].line.comments == Comments([" Deck header"], 'b"')
    assert blocks[0].cards == []

    mat = blocks[1].cards[0]
    assert [line.tokens for line in mat.lines] == [["mat", "1", "2", '"Fuel pin"', "6.0", "g/cc", "\\"],
                                                   ["U235", "1.0E-03"],
                                                   ["U238", "2.0E-02"]]
    assert [line.comments for line in mat.lines] == [Comments([" The fuel"], " fuel pin 1"),
                                                     Comments(),
                                                     Comments(["   U234 1.0E-06"])]
    assert blocks[1].trailing == [" No more materials"]

    geom = blocks[2]
    assert geom.line.comments == Comments()
    assert [card.keyword for card in geom.cards] == ["MOD_DIM", "module", "crd_bank"]
    assert [card.number for card in geom.cards] == [11, 12, 15]
    assert [line.tokens for line in geom.cards[1].lines] == [["module", "1", "2", "2", "1"], ["1", "1"], ["1", "1"]]
    assert [line.number for line in geom.cards[1].lines] == [12, 13, 14]
    assert [line.tokens for line in geom.cards[2].lines] == [["crd_bank"], ["A", "-"], ["-", "A"]]

    state = blocks[3]
    assert [card.keyword for card in state.cards] == ["deplete", "not_in_manual", "T"]
    assert [line.tokens for line in state.cards[0].lines] == [["deplete", "DAYS", "0.0", "1.0"], ["2.0", "3.0"]]
    assert state.trailing == [" End of deck"]

def test_split_deck_errors():
    with pytest.raises(AssertionError, match="^line 1:"):
        split_deck("  mod_dim 1.26 1.26 10.0\n")
    with pytest.raises(AssertionError, match="^line 2:"):
        split_deck("CASEID test\nGEOM 1\n")
    with pytest.raises(AssertionError, match="^line 2:"):
        split_deck("caseid test\n  foo 1\n")
    with pytest.raises(AssertionError, match="^line 3:"):
        split_deck("CASEID test\nGEOM\n  1 1\n")
    with pytest.raises(AssertionError, match="^line 3:"):
        split_deck("CASEID test\nGEOM\n  not_in_manual 1\n")
    with pytest.raises(NotImplementedError, match="^line 3:"):
        split_deck("CASEID test\nGEOM\n  FILE geom.inp\n")

def test_expand_repeats():
    assert expand_repeats(["1", "3*32", "2*T", "-"], 4) == ["1", "32", "32", "32", "T", "T", "-"]

    with pytest.raises(AssertionError, match="^line 4:"):
        expand_repeats(["1.5*32"], 4)
    with pytest.raises(AssertionError, match="^line 4:"):
        expand_repeats(["3*"], 4)

def test_to_float():
    tokens = ["1", "1.", "1.0", "1.0e-0", "1.0e0", "1.0e+00", "1.0E+0", "1.0E+000", "1.0d0"]
    assert [to_float(token, 4) for token in tokens] == [1.0] * len(tokens)
    assert to_float("-2.5D-3", 4) == -2.5E-3
    assert to_float(".5", 4) == 0.5

    with pytest.raises(AssertionError, match="^line 4:"):
        to_float("inf", 4)
