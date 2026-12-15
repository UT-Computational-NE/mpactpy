import pytest
from copy import deepcopy
from math import isclose
from datetime import date
from pathlib import Path
from numpy.testing import assert_allclose

from mpactpy  import Material, RectangularPinMesh, GeneralCylindricalPinMesh, \
                     Pin, Module, Lattice, Assembly, Core, Model, KeyValueBlock, Comments
from mpactpy.version import __version__
from test.unit.test_material import material, equal_material, unequal_material
from test.unit.test_pinmesh import general_cylindrical_pinmesh as pinmesh,\
                                   equal_general_cylindrical_pinmesh as equal_pinmesh,\
                                   unequal_general_cylindrical_pinmesh as unequal_pinmesh
from test.unit.test_pin import pin, equal_pin, unequal_pin
from test.unit.test_module import module, equal_module, unequal_module
from test.unit.test_lattice import lattice, equal_lattice, unequal_lattice
from test.unit.test_assembly import assembly, equal_assembly, unequal_assembly
from test.unit.test_core import core, equal_core, unequal_core


@pytest.fixture
def model(core):
    return Model(core          = core,
                 states        = [{"power": "0.0"}],
                 xsec_settings = {"xslib": "ORNL mpact_lib.fmt"},
                 options       = {"bound_cond": "1 1 1 1 1 1"})

@pytest.fixture
def equal_model(equal_core):
    return Model(core          = equal_core,
                 states        = [{"power": "0.0"}],
                 xsec_settings = {"xslib": "ORNL mpact_lib.fmt"},
                 options       = {"bound_cond": "1 1 1 1 1 1"})

@pytest.fixture
def unequal_model(unequal_core):
    return Model(core          = unequal_core,
                 states        = [{"power": "0.0"}],
                 xsec_settings = {"xslib": "ORNL mpact_lib.fmt"},
                 options       = {"bound_cond": "1 1 1 1 1 1"})

@pytest.fixture
def deck():
    return """!deck header
caseid small "A small deck" !case
!after caseid
state
  power 100.0 !rated
Material !materials
  !fuel
  mat 1 1 Fuel 10.0 g/cc 900.0 K \\ !hot
    92235 0.001 !hot
  mat 2 0 1.0 g/cc 300.0 K \\
    5010 0.001
  mat 4 0 1.0 g/cc 300.0 K \\
    8016 0.001 !oxygen
!after materials
STATE
  !second
  power 50.0
geom !geometry
  pin fuel mesh / 1 !fuel pin
  !dimensions
  MOD_DIM 2.0 1.0 1.0 !dx dy dz
  pinmesh Mesh rec 1.0 / 1.0 / 1.0 / 1 / 1 / 1
  pinmesh Mesh2 rec 1.0 / 1.0 / 1.0 / 1 / 1 / 1 !copy
  pin Fuel2 MESH2 / 1
  pin unused mesh / 4
  module M1 2 1 1
    FUEL fuel2
  lattice L1 1 1
    m1
  assembly A1
    l1
  core
    a1
  crd_bank !bank
    A
  crd_specs 2 / 1 / 38.1 960 / top
!after geom
XSEC
  xslib ORNL mpact_lib.fmt !library
OPTION
  bound_cond 1 1 1 1 1 1
TRANS
  enable T !transient
"""

def test_core_initialization(model, core):
    assert model.core          == core
    assert model.states        == [KeyValueBlock.from_dict("STATE", {"power": "0.0"})]
    assert model.xsec_settings == KeyValueBlock.from_dict("XSEC", {"xslib": "ORNL mpact_lib.fmt"})
    assert model.options       == KeyValueBlock.from_dict("OPTION", {"bound_cond": "1 1 1 1 1 1"})
    assert model.trans         is None
    assert model.caseid        is None
    assert model.description   is None
    assert model.comments      == {}
    assert model.trailing      == {}

    comments = {"CASEID": Comments(["header"])}
    trailing = {"GEOM": ["end"]}
    model    = Model(core, [], {}, {}, caseid="test", description="A test", comments=comments, trailing=trailing)
    comments["GEOM"] = Comments()
    trailing["GEOM"].append("more")
    assert model.caseid      == "test"
    assert model.description == "A test"
    assert model.comments    == {"CASEID": Comments(["header"])}
    assert model.trailing    == {"GEOM": ["end"]}

def test_model_equality(model, equal_model, unequal_model):
    assert model == equal_model
    assert model != unequal_model
    assert model != Model(model.core, model.states, model.xsec_settings, model.options, caseid="test")
    assert model != Model(model.core, model.states, model.xsec_settings, model.options, description="A test")

def test_model_hash(model, equal_model, unequal_model):
    assert hash(model) == hash(equal_model)
    assert hash(model) != hash(unequal_model)
    assert hash(model) != hash(Model(model.core, model.states, model.xsec_settings, model.options, caseid="test"))
    assert hash(model) != hash(Model(model.core, model.states, model.xsec_settings, model.options, description="A test"))

def test_model_write_to_string(model, pinmesh, material, equal_material, unequal_material):
    output = model.write_to_string(caseid="test", indent=2)
    expected_output = \
f"""CASEID test

MATERIAL
  mat 1 1 {material.density} g/cc 300.0 K \\
    6001 0.002
    92235 0.001

STATE
  power 0.0

GEOM
  mod_dim 4.0 4.0 3.0

  pinmesh 1 gcyl 0.5 1.0 / -1.0 1.0 -1.0 1.0 / 1.0 2.0 3.0 / 1 2 / 4*8 / 3*5

  pin 1 1 / 9*1

  module 1 2 2 1
    1 1
    1 1

  lattice 1 2 2
    1 1
    1 1

  assembly 1
    4*1

  core
    - 1 -
    1 1 1
    - 1 -

XSEC
  xslib ORNL mpact_lib.fmt

OPTION
  bound_cond 1 1 1 1 1 1

"""
    assert output == expected_output
    assert Model.read_from_string(output).write_to_string(caseid="test", indent=2) == output
    read = Model.read_from_string(output)
    assert read.replace(core=read.core.with_shared_materials()).write_to_string(report=True)[1] == \
           Model.Report([], [], [("pin", "1"), ("module", "1"), ("lattice", "1"), ("assembly", "1"), ("core", None)])
    header = f"  ! Modified by MPACTPy {__version__} on {date.today().isoformat()}\n"
    assert model.write_to_string(caseid="test", indent=2, header=True) == header + expected_output
    with pytest.raises(AssertionError):
        model.write_to_string()
    for comments, trailing in [({"STATE": Comments()}, {}), ({}, {"mod_dim": []}),
                               ({"MATERIAL": Comments(["note"])}, {}), ({"GEOM": Comments(["note"])}, {})]:
        with pytest.raises(AssertionError):
            Model(model.core, [], {}, {}, caseid="test", comments=comments, trailing=trailing).write_to_string()
    model.comments["STATE"] = Comments(["lost"])
    with pytest.raises(AssertionError):
        model.write_to_string(caseid="test")

    pins   = [Pin(pinmesh, [m] * pinmesh.number_of_material_regions) for m in [material, equal_material]]
    core   = Core([[Assembly([Lattice([[Module(1, [pins])]])])]])
    output = Model(core, [{"power": "0.0"}], {"xslib": "ORNL mpact_lib.fmt"}, {}).write_to_string(caseid="test", indent=2)
    assert output.count("  mat ") == 2
    assert "  pin 1 1 / 9*1\n  pin 2 1 / 9*2\n" in output
    assert Model.read_from_string(output).write_to_string(caseid="test", indent=2) == output

    crd_specs = Core.CrdSpecs([unequal_material], equal_material, 38.1, 960, "top")
    core      = Core(core.assembly_map, crd_bank=[["A"]], crd_specs=crd_specs)
    output    = Model(core, [{"power": "0.0"}], {"xslib": "ORNL mpact_lib.fmt"}, {}).write_to_string(caseid="test", indent=2)
    assert output.count("  mat ") == 3
    assert "  crd_specs 3 / 2 / 38.1 960 / top\n" in output
    assert Model.read_from_string(output).write_to_string(caseid="test", indent=2) == output

def test_model_key_value_blocks(core, material):
    state = KeyValueBlock("STATE")
    state.add("power", "100.0", comment="full power")
    state.add_comment("boron 0.0")
    options = KeyValueBlock("OPTION")
    options.add("param", "MOC_KERNEL SIK 2")
    options.add("param", "SHIELD_MOC_KERNEL SIK 2")

    model = Model(core          = core,
                  states        = [state],
                  xsec_settings = {"xslib": "ORNL mpact_lib.fmt"},
                  options       = options,
                  trans         = {"enable": "T"})
    assert model.trans == KeyValueBlock.from_dict("TRANS", {"enable": "T"})

    output = model.write_to_string(caseid="test", indent=2)
    expected_output = \
f"""CASEID test

MATERIAL
  mat 1 1 {material.density} g/cc 300.0 K \\
    6001 0.002
    92235 0.001

STATE
  power 100.0 !full power
  !boron 0.0

TRANS
  enable T

GEOM
  mod_dim 4.0 4.0 3.0

  pinmesh 1 gcyl 0.5 1.0 / -1.0 1.0 -1.0 1.0 / 1.0 2.0 3.0 / 1 2 / 4*8 / 3*5

  pin 1 1 / 9*1

  module 1 2 2 1
    1 1
    1 1

  lattice 1 2 2
    1 1
    1 1

  assembly 1
    4*1

  core
    - 1 -
    1 1 1
    - 1 -

XSEC
  xslib ORNL mpact_lib.fmt

OPTION
  param MOC_KERNEL SIK 2
  param SHIELD_MOC_KERNEL SIK 2

"""
    assert output == expected_output
    assert Model.read_from_string(output).write_to_string(caseid="test", indent=2) == output


def test_harder_model():
    """ This tests a harder model with multiple repeated element definitions that the model
        must successfully NOT repeat when writing to string
    """

    mat = [Material(300.0, {"U235": 1e-3, "H": 2e-3}, Material.MPACTSpecs(replace_isotopes={"H": "H1"})),
           Material(300.0, {"U235": 5e-3, "H": 8e-3}, Material.MPACTSpecs(replace_isotopes={"H": "H1"}))]

    pin_meshes = [RectangularPinMesh([0.5, 1.0], [0.5, 1.0], [1.0], [2, 2], [1, 1], [1]),
                  RectangularPinMesh([0.5, 1.0], [0.5, 1.0], [2.0], [2, 2], [1, 1], [1]),
                  GeneralCylindricalPinMesh([0.25, 0.5, 1.0], -0.5, 0.5, -0.5, 0.5, [1.0], [1, 1, 1], [16, 16, 16, 16], [1]), # Tests having a radius that falls outside the bounds
                  GeneralCylindricalPinMesh([0.25, 0.5],      -0.5, 0.5, -0.5, 0.5, [2.0], [1, 2], [16, 16, 16, 16], [1]),
                  RectangularPinMesh([0.5, 1.0], [0.5, 1.0], [1.0], [2, 2], [1, 1], [1])] # Adding a repeated pin mesh to test filtering of repeated pin meshes

    p = [Pin(pin_meshes[4], [mat[0], mat[0], mat[0], mat[0]]),
         Pin(pin_meshes[1], [mat[0], mat[0], mat[0], mat[0]]),
         Pin(pin_meshes[2], [mat[1], mat[1], mat[0], mat[1]]),  # Tests having a radius that falls outside the bounds.  The last material should not be written
         Pin(pin_meshes[3], [mat[1], mat[1], mat[0]]),
         Pin(pin_meshes[0], [mat[0], mat[0], mat[0], mat[0]])] # Adding a repeated to test filtering of repeated

    m = [Module(1, [[p[0],p[2]],
                    [p[2],p[0]]]),

         Module(1, [[p[2],p[0]],
                    [p[0],p[2]]]),

         Module(1, [[p[3],p[1]],
                    [p[1],p[3]]]),

         Module(1, [[p[0],p[2]],
                    [p[2],p[4]]])] # Adding a repeated to test filtering of repeated

    l = [Lattice([[m[3]]]),
         Lattice([[m[2]]]),
         Lattice([[m[1]]]),
         Lattice([[m[0]]])] # Adding a repeated to test filtering of repeated

    a = [Assembly([l[2], l[0], l[1], l[0]]),
         Assembly([l[0], l[2], l[1], l[2]]),
         Assembly([l[2], l[0], l[1], l[3]])] # Adding a repeated assembly to test filtering of repeated

    output = Model(core          = Core(symmetry_opt = "360", assembly_map = [[a[0],a[1]],
                                                                              [a[1],a[2]]]),
                   states        = [{"power": "0.0"}],
                   xsec_settings = {"xslib": "ORNL mpact_lib.fmt"},
                   options       = {"bound_cond": "1 1 1 1 1 1"}).write_to_string(caseid="test", indent=2)
    expected_output = \
f"""CASEID test

MATERIAL
  mat 1 0 1.964886388408138 g/cc 300.0 K \\
    1001 0.008
    92235 0.005
  mat 2 0 0.3936466908169646 g/cc 300.0 K \\
    1001 0.002
    92235 0.001

STATE
  power 0.0

GEOM
  mod_dim 2.0 2.0 1.0 2.0

  pinmesh 1 gcyl 0.25 0.5 / -0.5 0.5 -0.5 0.5 / 1.0 / 2*1 / 3*16 / 1
  pinmesh 2 rec 0.5 1.0 / 0.5 1.0 / 1.0 / 2*2 / 2*1 / 1
  pinmesh 3 gcyl 0.25 0.5 / -0.5 0.5 -0.5 0.5 / 2.0 / 1 2 / 4*16 / 1
  pinmesh 4 rec 0.5 1.0 / 0.5 1.0 / 2.0 / 2*2 / 2*1 / 1

  pin 1 1 / 2*1 2
  pin 2 2 / 4*2
  pin 3 3 / 2*1 2
  pin 4 4 / 4*2

  module 1 2 2 1
    1 2
    2 1
  module 2 2 2 1
    2 1
    1 2
  module 3 2 2 1
    3 4
    4 3

  lattice 1 1 1
    1
  lattice 2 1 1
    2
  lattice 3 1 1
    3

  assembly 1
    1 2 3 2
  assembly 2
    2 1 3 1

  core 360
    1 2
    2 1

XSEC
  xslib ORNL mpact_lib.fmt

OPTION
  bound_cond 1 1 1 1 1 1

"""
    assert output == expected_output
    assert Model.read_from_string(output).write_to_string(caseid="test", indent=2) == output


def test_model_read_from_string(deck, tmp_path):
    with pytest.warns(UserWarning, match="^Unused definitions are dropped: mat 4, pin unused$"):
        model = Model.read_from_string(deck)
    assert model.caseid      == "small"
    assert model.description == "A small deck"
    output = model.write_to_string()
    expected_output = \
"""  !deck header
CASEID small "A small deck" !case
  !after caseid

MATERIAL !materials
  !fuel
  mat 1 1 Fuel 0.3902996251402799 g/cc 900.0 K \\ !hot
    92235 0.001 !hot
  mat 2 0 0.016626872836496102 g/cc 300.0 K \\
    5010 0.001
  !after materials

state
  power 100.0 !rated
STATE
  !second
  power 50.0

TRANS
  enable T !transient

GEOM !geometry
  !dimensions
  mod_dim 2.0 1.0 1.0 !dx dy dz

  pinmesh 1 rec 1.0 / 1.0 / 1.0 / 1 / 1 / 1

  pin 1 1 / 1 !fuel pin

  module 1 2 1 1
    1 1

  lattice 1 1 1
    1

  assembly 1
    1

  core
    1
  crd_bank !bank
    A
  crd_specs 2 / 1 / 38.1 960 / top
  !after geom

XSEC
  xslib ORNL mpact_lib.fmt !library

OPTION
  bound_cond 1 1 1 1 1 1

"""
    assert output == expected_output
    assert Model.read_from_string(output).write_to_string() == output
    assert model.comments == {"CASEID": Comments(["deck header"], "case"), "MATERIAL": Comments([], "materials"),
                              "GEOM": Comments([], "geometry"), "mod_dim": Comments(["dimensions"], "dx dy dz")}
    assert model.trailing == {"CASEID": ["after caseid"], "MATERIAL": ["after materials"], "GEOM": ["after geom"]}
    assert model.write_to_string(caseid="other").startswith('  !deck header\nCASEID other "A small deck" !case\n')

    for text, error, match in [(deck.replace("TRANS", "EDIT"),                     NotImplementedError, "^line 42: the EDIT block is not supported"),
                               (deck.replace("  crd_bank", "  lumped_mats 1\n  crd_bank"), NotImplementedError, "^line 34: the lumped_mats input is not supported"),
                               (deck + "geom\n",                                   AssertionError, "^line 44: geom block is already defined"),
                               (deck + "XSEC\n",                                   AssertionError, "^line 44: XSEC block is already defined"),
                               (deck.replace("  mat 4", "  mat 2"),                AssertionError, "^line 12: mat 2 is already defined"),
                               (deck.replace("pin Fuel2", "pin Fuel"),             AssertionError, "^line 24: pin Fuel is already defined"),
                               (deck.replace("  pinmesh Mesh rec", "  mod_dim 2.0 1.0 1.0\n  pinmesh Mesh rec"), AssertionError, "^line 22: mod_dim is already defined"),
                               (deck.replace("  crd_bank", "  core\n    a1\n  crd_bank"), AssertionError, "^line 34: core is already defined"),
                               (deck.replace("  crd_specs", "  crd_bank\n    A\n  crd_specs"), AssertionError, "^line 36: crd_bank is already defined"),
                               (deck.replace("!after geom", "  crd_specs 2 / 1 / 38.1 960\n!after geom"), AssertionError, "^line 37: crd_specs is already defined"),
                               (deck.replace("  MOD_DIM 2.0 1.0 1.0 !dx dy dz\n", ""), AssertionError, "^line 18: expected a mod_dim card"),
                               (deck.replace("  core\n    a1\n", ""),             AssertionError, "^line 18: expected a core card"),
                               (deck.replace('caseid small "A small deck" !case\n', ""), AssertionError, r"^blocks \['CASEID'\] not found"),
                               ("!only comments\n",                                AssertionError, r"^blocks \['CASEID', 'MATERIAL', 'GEOM'\] not found")]:
        with pytest.raises(error, match=match):
            Model.read_from_string(text)

    with pytest.warns(UserWarning):
        model = Model.read_from_string(deck.replace("XSEC\n  xslib ORNL mpact_lib.fmt !library\nOPTION\n  bound_cond 1 1 1 1 1 1\n", ""))
    assert model.xsec_settings == KeyValueBlock("XSEC")
    assert model.options       == KeyValueBlock("OPTION")

    top    = "! Modified by MPACTPy 0.0.1 on 2020-01-01\n"
    header = f"  ! Modified by MPACTPy {__version__} on {date.today().isoformat()}\n"
    before, after = deck.split("geom !geometry\n")
    for text in [top + before[before.index("Material"):] + "geom !geometry\n" + after + 'caseid small "A small deck"\n',
                 top + "geom !geometry\n" + after + before,
                 top + before[before.index("state"):] + "geom !geometry\n" + after + 'caseid small "A small deck"\n']:
        with pytest.warns(UserWarning):
            model = Model.read_from_string(text)
        assert model.comments["CASEID"].leading == [top[1:-1]]
        output = model.write_to_string()
        assert output.startswith("  " + top + 'CASEID small "A small deck"')
        assert output.count("Modified by") == 1
        assert Model.read_from_string(output).write_to_string() == output
        assert model.write_to_string(header=True) == header + output[len(top) + 2:]

    path   = Path(__file__).parents[1] / "data" / "pwr_06k_m.inp"
    model  = Model.read(path)
    report = model.write(tmp_path / "pwr.inp", report=True)
    output = (tmp_path / "pwr.inp").read_text()
    expected_output = \
"""  ! Appendix C1 of ORNL CASL-U-2016-1164-000 (https://info.ornl.gov/sites/publications/files/Pub68984.pdf),
  ! with base_bench1_geom.inp inlined at its file input
CASEID pwr_06k_m

MATERIAL
  mat 1 2 10.399821363647273 g/cc 600.0 K \\
    8001 0.0464223
    92235 0.000939468
    92238 0.0222624
  mat 2 4 2.699972538574299 g/cc 600.0 K \\
    13027 0.060262
  mat 3 0 0.6999886541874637 g/cc 600.0 K \\
    1001 0.0468046
    8016 0.0234057


GEOM
  !Loads pin modular ray tracing and all pin types
  !Module 1 - common pin geometry
  !Ray tracing module dimensions
  mod_dim 1.262 1.262 1.0

  !Pin mesh
  pinmesh 1 gcyl 0.4025 0.4759 0.575 / -0.631 0.631 -0.631 0.631 / 1.0 / 3*1 / 4*8 / 1 !Pin mesh

  !  Material 1:  Fuel
  !  Material 2:  Clad
  !  Material 3:  Water
  pin 1 1 / 1 2 2*3 ! same for every problem, just different materials

  !Pin modular ray tracing
  module 1 1 1 1
    1

  !Define lattices, assemblies and core
  lattice 1 1 1
    1

  assembly 1
    1

  core 360
    1

XSEC
  addpath .
  xslib ORNL mpact51g_70m_v4.1m0_test.fmt

OPTION
  bound_cond 1 1 1 1 1 1
  solver 1 2
  ray 0.02 CHEBYSHEV-YAMAMOTO 8 3
  !parallel 1 1 1 16
  conv_crit 2*1.e-6
  iter_lim 2000 2 3
  scatt_meth P2
  vis_edits F
  validation T C

"""
    assert output == expected_output
    assert report == Model.Report()
    assert Model.read(tmp_path / "pwr.inp").write_to_string() == output

def test_model_write_report(deck, tmp_path):
    with pytest.warns(UserWarning):
        model = Model.read_from_string(deck)
    output, report = model.write_to_string(report=True)
    assert report == Model.Report([(("mat", "4"), "oxygen"), (("pinmesh", "Mesh2"), "copy")], [],
                                  [("mat", "4"), ("pinmesh", "Mesh2"), ("pin", "Fuel2"), ("pin", "unused")])
    assert Model.read_from_string(output).write_to_string(report=True)[1] == Model.Report()
    with pytest.warns(UserWarning):
        assert Model.read_from_string(deck.replace("geom !geometry", "geom !oxygen")).write_to_string(report=True)[1] == \
               Model.Report([(("mat", "4"), "oxygen"), (("pinmesh", "Mesh2"), "copy")], [],
                            [("mat", "4"), ("pinmesh", "Mesh2"), ("pin", "Fuel2"), ("pin", "unused")])

    with pytest.warns(UserWarning):
        shared = Model.read_from_string(deck.replace("!deck header", "!hot").replace("8016 0.001 !oxygen", "8016 0.001 !"))
    shared.core.materials[0].temperature = 600.0
    shared = shared.replace(comments=shared.comments | {"CASEID": Comments(inline="case"), "MATERIAL": Comments(inline="hot")})
    assert shared.write_to_string(report=True)[1].dropped_comments == \
           [(("MATERIAL", None), "materials"), (("mat", "1"), "hot"), (("mat", "4"), ""), (("pinmesh", "Mesh2"), "copy")]

    model = Model.read_from_string(output)
    assert model.write_to_string(report=True) == (output, Model.Report())
    assert model.write(tmp_path / "small.inp") is None
    assert (tmp_path / "small.inp").read_text() == output

    header = f"  ! Modified by MPACTPy {__version__} on {date.today().isoformat()}\n"
    old    = "  ! Modified by MPACTPy 0.0.1 on 2020-01-01\n"
    hand   = "  ! Modified by MPACTPy 0.0.1 on 2020-01-01 by hand\n"
    assert model.write(tmp_path / "small.inp", "other", 4, report=True, header=True) == Model.Report()
    assert (tmp_path / "small.inp").read_text() == model.write_to_string("other", 4, header=True)
    assert model.write_to_string(header=True) == header + output
    assert Model.read_from_string(old + hand + output).write_to_string() == old + hand + output
    assert Model.read_from_string(old + hand + output).write_to_string(header=True) == header + hand + output
    assert Model.read_from_string(old + output).write_to_string(report=True, header=True)[1] == \
           Model.Report([(("CASEID", None), old[3:-1])], [], [])

    assert model.replace().write_to_string(report=True) == (output, Model.Report())
    assert model.replace(states=deepcopy(model.states)).write_to_string(report=True)[1] == \
           Model.Report([], [], [("STATE", "1"), ("STATE", "2")])
    rebuilt = model.replace(core=model.core.with_shared_materials(), caseid="other")
    assert rebuilt.caseid == "other"
    assert rebuilt.write_to_string(report=True)[1] == \
           Model.Report([(("pin", "1"), "fuel pin"), (("crd_bank", None), "bank")], [],
                        [("pin", "1"), ("module", "1"), ("lattice", "1"), ("assembly", "1"),
                         ("core", None), ("crd_bank", None), ("crd_specs", None)])
    assert model.replace(trailing={}).write_to_string(report=True)[1] == \
           Model.Report([(("CASEID", None), "after caseid"), (("MATERIAL", None), "after materials"),
                         (("GEOM", None), "after geom")], [], [])
    with pytest.raises(TypeError):
        model.replace(name="other")

    model.core.materials[0].temperature = 600.0
    model.core.materials[0].comments.pop("U235")
    model.states[0].set("power", "50.0")
    removed = model.states.pop(1)
    removed.set("power", "25.0")
    model.trans.set("enable", "F")
    model.xsec_settings.set("xslib", "ORNL other.fmt")
    model.core.crd_bank_comments.clear()
    model.comments["CASEID"] = Comments(["hot"], "case")
    model.comments.pop("mod_dim")
    model.trailing.clear()
    expected = Model.Report([(("CASEID", None), "deck header"), (("CASEID", None), "after caseid"),
                             (("MATERIAL", None), "after materials"), (("mat", "1"), "hot"), (("STATE", "1"), "rated"),
                             (("STATE", "2"), "second"), (("TRANS", None), "transient"),
                             (("GEOM", None), "after geom"), (("mod_dim", None), "dimensions"),
                             (("mod_dim", None), "dx dy dz"), (("crd_bank", None), "bank"), (("XSEC", None), "library")],
                            [("mat", "1"), ("STATE", "1"), ("TRANS", None), ("XSEC", None)], [("STATE", "2")])
    assert model.write_to_string(report=True)[1] == expected
    assert model.write_to_string(report=True)[1] == expected
