import pytest

from mpactpy import Comments
from mpactpy.deck import split_deck, read_caseid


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
OPTION
  conv_crit 1E-5 1E-4
    -1.0
    2*T
    3*2.0
    3*abc
    12*abc
    "a b"
  2d1d_relax smooth
  -x 1
  _x 2
STATE
  deplete DAYS 0.0 1.0
    2.0 3.0
  mat_trans 1 2 / U235 / 0.1
    / grams / days
  not_in_manual T
  T F
  ! End of deck

.
NOT_A_BLOCK
"""

def test_split_deck():
    blocks = split_deck(DECK)
    assert [block.name for block in blocks] == ["CASEID", "MATERIAL", "geom", "OPTION", "STATE"]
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

    option = blocks[3]
    assert [card.keyword for card in option.cards] == ["conv_crit", "2d1d_relax", "-x", "_x"]
    assert [line.tokens for line in option.cards[0].lines] == [["conv_crit", "1E-5", "1E-4"], ["-1.0"], ["2*T"], ["3*2.0"],
                                                                ["3*abc"], ["12*abc"], ['"a b"']]

    state = blocks[4]
    assert [card.keyword for card in state.cards] == ["deplete", "mat_trans", "not_in_manual", "T"]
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

def test_read_caseid():
    assert read_caseid(split_deck("caseid test\n")[0]) == ("test", None)
    assert read_caseid(split_deck('CASEID test ""\n')[0]) == ("test", "")
    assert read_caseid(split_deck('CASEID "my case" "a description"\n')[0]) == ("my case", "a description")

    with pytest.raises(AssertionError, match="^line 1:"):
        read_caseid(split_deck("CASEID\n")[0])
    with pytest.raises(AssertionError, match="^line 2:"):
        read_caseid(split_deck('\nCASEID my case "a description"\n')[0])
    with pytest.raises(AssertionError, match="^line 1: expected CASEID"):
        read_caseid(split_deck("STATE\n")[0])
    with pytest.raises(AssertionError, match="^line 1: empty case name"):
        read_caseid(split_deck('CASEID "" desc\n')[0])
    for line in ['CASEID test "a!b"', 'CASEID test a"', 'CASEID "']:
        with pytest.raises(AssertionError, match="^line 1: stray quote"):
            read_caseid(split_deck(line + "\n")[0])
