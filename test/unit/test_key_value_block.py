import pytest

from mpactpy import KeyValueBlock
from mpactpy.deck import split_deck


@pytest.fixture
def key_value_block():
    block = KeyValueBlock("OPTION")
    block.add("bound_cond", "1 1 1 1 1 1")
    block.add("param",      "MOC_KERNEL SIK 2")
    block.add("param",      "SHIELD_MOC_KERNEL SIK 2")
    block.add_comment("simplifiedth T SS")
    block.add("conv_crit",  "1E-6 1E-4", comment="k and flux")
    return block

@pytest.fixture
def equal_key_value_block():
    block = KeyValueBlock("option")
    block.add("BOUND_COND", "6*1", comment="different comment")
    block.add("param",      "MOC_KERNEL SIK 2.0")
    block.add("param",      "SHIELD_MOC_KERNEL SIK 2")
    block.add("conv_crit",  "1.000001E-6 1.0d-4")
    return block

@pytest.fixture
def unequal_key_value_block():
    block = KeyValueBlock("OPTION")
    block.add("bound_cond", "1 1 1 1 1 1")
    block.add("param",      "SHIELD_MOC_KERNEL SIK 2")
    block.add("param",      "MOC_KERNEL SIK 2")
    block.add("conv_crit",  "1E-6 1E-4")
    return block

def test_key_value_block_initialization(key_value_block):
    assert key_value_block.name == "OPTION"
    assert len(key_value_block.entries) == 5
    assert key_value_block.entries[3] == KeyValueBlock.Entry(None, "simplifiedth T SS")
    assert key_value_block.entries[4] == KeyValueBlock.Entry("conv_crit", "1E-6 1E-4", "k and flux")

def test_key_value_block_equality(key_value_block, equal_key_value_block, unequal_key_value_block):
    assert key_value_block == equal_key_value_block
    assert key_value_block != unequal_key_value_block
    assert KeyValueBlock("STATE") != KeyValueBlock("OPTION")

    def state(cards):
        return KeyValueBlock.from_dict("STATE", cards)

    assert state({"power": "100.0"}) == state({"power": "100"})
    assert state({"power": "100.0"}) == state({"power": "1.0e2"})
    assert state({"power": "100.0"}) == state({"power": "1.0D2"})
    assert state({"power": "100.0"}) == state({"power": "100.0001"})
    assert state({"power": "100.0"}) != state({"power": "100.1"})
    assert state({"power": "200.0004999"}) != state({"power": "200.0005001"})
    assert hash(state({"power": "200.0004999"})) != hash(state({"power": "200.0005001"}))
    assert state({"deplete": "DAYS 3*1.0"}) == state({"deplete": "DAYS 1.0 1.0 1.0"})
    assert state({"deplete": "DAYS 3*1.0"}) != state({"deplete": "DAYS 1.0 1.0"})
    assert state({"power": "-.5 12*1"}) == state({"power": "-0.5" + " 1" * 12})
    assert state({"restart_write": "restart.h5 EOC"}) != state({"restart_write": "Restart.h5 EOC"})
    assert state({"restart_write": "restart.h5 EOC"}) != state({"restart_write": "restart.h5 eoc"})
    assert state({"power": "1e2"}) != state({"power": "1e2 MW"})
    assert state({"power": "1e2"}) != state({"rated_power": "1e2"})
    assert state({"power": "1e2"}) != state({"power": "1e2", "boron": "0"})

def test_key_value_block_hash(key_value_block, equal_key_value_block, unequal_key_value_block):
    assert hash(key_value_block) == hash(equal_key_value_block)
    assert hash(key_value_block) != hash(unequal_key_value_block)

    # The hash is derived on every call, so it follows the block's contents
    original = hash(key_value_block)
    key_value_block["conv_crit"] = "1E-7 1E-5"
    assert hash(key_value_block) != original

def test_key_value_block_snapshot(key_value_block):
    snapshot = key_value_block.snapshot()
    assert snapshot == ("option", (("bound_cond", (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)),
                                   ("param",      ("MOC_KERNEL", "SIK", 2.0)),
                                   ("param",      ("SHIELD_MOC_KERNEL", "SIK", 2.0)),
                                   ("conv_crit",  (1E-6, 1E-4))))

    key_value_block["conv_crit"] = "1.000001E-7 1E-5"
    assert snapshot[1][-1] == ("conv_crit", (1E-6, 1E-4))
    assert key_value_block.snapshot()[1][-1] == ("conv_crit", (1E-7, 1E-5))

def test_key_value_block_write_to_string(key_value_block):
    output = key_value_block.write_to_string(prefix="  ")
    expected_output = "OPTION\n" + \
                      "  bound_cond 1 1 1 1 1 1\n" + \
                      "  param MOC_KERNEL SIK 2\n" + \
                      "  param SHIELD_MOC_KERNEL SIK 2\n" + \
                      "  !simplifiedth T SS\n" + \
                      "  conv_crit 1E-6 1E-4 !k and flux\n"
    assert output == expected_output

    block = KeyValueBlock("TRANS")
    block.add("enable", "")
    assert block.write_to_string(prefix="  ") == "TRANS\n" + \
                                                 "  enable\n"

    with pytest.raises(AssertionError):
        key_value_block.write_to_string(prefix="")

def test_key_value_block_access(key_value_block):
    assert key_value_block["param"] == "MOC_KERNEL SIK 2"
    assert key_value_block["PARAM"] == "MOC_KERNEL SIK 2"
    assert key_value_block.get_all("param") == ["MOC_KERNEL SIK 2", "SHIELD_MOC_KERNEL SIK 2"]
    assert key_value_block.get_all("ray") == []
    assert "Conv_Crit" in key_value_block
    assert "ray" not in key_value_block
    assert "simplifiedth" not in key_value_block

    with pytest.raises(KeyError):
        _ = key_value_block["ray"]

def test_key_value_block_set(key_value_block):
    key_value_block["solver"] = "1 2"
    assert key_value_block.entries[-1] == KeyValueBlock.Entry("solver", "1 2")

    key_value_block["PARAM"] = "MOC_KERNEL LS 2"
    assert key_value_block.get_all("param") == ["MOC_KERNEL LS 2", "SHIELD_MOC_KERNEL SIK 2"]
    assert key_value_block.entries[1].keyword == "param"

    key_value_block.set("ray", "0.05 CHEBYSHEV-YAMAMOTO 16 3", comment="ray spacing")
    assert key_value_block.entries[-1] == KeyValueBlock.Entry("ray", "0.05 CHEBYSHEV-YAMAMOTO 16 3", "ray spacing")

def test_key_value_block_set_index(key_value_block):
    key_value_block.set("param", "SHIELD_MOC_KERNEL LS 2", index=1)
    assert key_value_block.get_all("param") == ["MOC_KERNEL SIK 2", "SHIELD_MOC_KERNEL LS 2"]

    key_value_block.set("param", "SHIELD_MOC_KERNEL SIK 3", index=-1)
    assert key_value_block.get_all("param") == ["MOC_KERNEL SIK 2", "SHIELD_MOC_KERNEL SIK 3"]

    key_value_block.set("ray", "0.05", index=-1)
    assert key_value_block.entries[-1] == KeyValueBlock.Entry("ray", "0.05")

    with pytest.raises(AssertionError):
        key_value_block.set("param", "MOC_KERNEL LS 2", index=2)
    with pytest.raises(AssertionError):
        key_value_block.set("solver", "1 2", index=1)

def test_key_value_block_set_comment_rule(key_value_block):
    key_value_block["conv_crit"] = "1E-6 1E-4"
    assert key_value_block.entries[4].comment == "k and flux"

    key_value_block.set("conv_crit", "1E-7 1E-5", keep_comment=True)
    assert key_value_block.entries[4].comment == "k and flux"

    key_value_block.set("conv_crit", "1E-8 1E-6", comment="tighter")
    assert key_value_block.entries[4].comment == "tighter"

    key_value_block["conv_crit"] = "1E-9 1E-7"
    assert key_value_block.entries[4].comment is None

    with pytest.raises(AssertionError):
        key_value_block.set("conv_crit", "1E-6 1E-4", comment="new", keep_comment=True)

def test_key_value_block_delete(key_value_block):
    del key_value_block["param"]
    assert "param" not in key_value_block
    assert len(key_value_block.entries) == 3

    with pytest.raises(KeyError):
        del key_value_block["param"]

def test_key_value_block_from_dict():
    block = KeyValueBlock.from_dict("STATE", {"power":   "1.0d2",
                                              "deplete": "DAYS 3*1.0"})
    expected_output = "STATE\n" + \
                      "  power 1.0d2\n" + \
                      "  deplete DAYS 3*1.0\n"
    assert block.write_to_string(prefix="  ") == expected_output

def test_key_value_block_from_block(key_value_block):
    deck = """\
! State header
STATE ! hot full power
  ! power in %
  power 100.0 ! full
  deplete DAYS 0.0 1.0
  ! more steps
    2.0 3.0 ! days
STATE
  power 50.0
  ! end of states
OPTION
  param MOC_KERNEL SIK 2
  Bound_Cond 1 1 1 1 1 1
  param SHIELD_MOC_KERNEL SIK 2
XSEC
  xslib ORNL mpact51g_71_4.3m2_03262018.fmt
TRANS ! no cards
  ! end of deck
"""
    blocks = [KeyValueBlock.from_block(block) for block in split_deck(deck)]
    assert [block.name for block in blocks] == ["STATE", "STATE", "OPTION", "XSEC", "TRANS"]
    assert blocks[0].entries == [KeyValueBlock.Entry(None,      " State header"),
                                 KeyValueBlock.Entry(None,      " hot full power"),
                                 KeyValueBlock.Entry(None,      " power in %"),
                                 KeyValueBlock.Entry("power",   "100.0", " full"),
                                 KeyValueBlock.Entry(None,      " more steps"),
                                 KeyValueBlock.Entry(None,      " days"),
                                 KeyValueBlock.Entry("deplete", "DAYS 0.0 1.0 2.0 3.0")]
    assert blocks[1].entries == [KeyValueBlock.Entry("power", "50.0"),
                                 KeyValueBlock.Entry(None,    " end of states")]
    assert blocks[2].entries == [KeyValueBlock.Entry("param",      "MOC_KERNEL SIK 2"),
                                 KeyValueBlock.Entry("Bound_Cond", "1 1 1 1 1 1"),
                                 KeyValueBlock.Entry("param",      "SHIELD_MOC_KERNEL SIK 2")]
    assert blocks[3].entries == [KeyValueBlock.Entry("xslib", "ORNL mpact51g_71_4.3m2_03262018.fmt")]
    assert blocks[4].entries == [KeyValueBlock.Entry(None, " no cards"),
                                 KeyValueBlock.Entry(None, " end of deck")]

    key_value_block.add_comment(" last line")
    block = KeyValueBlock.from_block(split_deck(key_value_block.write_to_string())[0])
    assert block.name    == key_value_block.name
    assert block.entries == key_value_block.entries

def test_key_value_block_invalid_input(key_value_block):
    with pytest.raises(AssertionError):
        KeyValueBlock("")
    with pytest.raises(AssertionError):
        key_value_block.add("rated power", "1.0")
    with pytest.raises(AssertionError):
        key_value_block.add("rated!power", "1.0")
    with pytest.raises(AssertionError):
        key_value_block.add("power", "1.0 !MW")
    with pytest.raises(AssertionError):
        key_value_block.add("power", "1.0\n  boron 0.0")
    with pytest.raises(AssertionError):
        key_value_block.add("power", "1.0", comment="MW\n")
    with pytest.raises(AssertionError):
        key_value_block.add_comment("first\nsecond")
