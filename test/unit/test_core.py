import pytest
from copy import deepcopy
from dataclasses import FrozenInstanceError
from math import isclose
from numpy.testing import assert_allclose

import openmc

from mpactpy import build_rec_pin, PinMesh, Pin, Module, Lattice, Assembly, Core, Comments
from mpactpy.deck import split_deck
from test.unit.test_material import material, equal_material, unequal_material
from test.unit.test_pinmesh import general_cylindrical_pinmesh as pinmesh,\
                                   equal_general_cylindrical_pinmesh as equal_pinmesh,\
                                   unequal_general_cylindrical_pinmesh as unequal_pinmesh, \
                                   rectangular_pinmesh as overlay_mesh, \
                                   pinmesh_2D, openmc_pin, openmc_fuel_material, openmc_moderator_material
from test.unit.test_pin import pin, equal_pin, unequal_pin, pin_2D, overlay_pin, \
                               template_material, template_pin, overlay_material_cache
from test.unit.test_module import module, equal_module, unequal_module, module_2D, \
                                  template_module, overlay_module, openmc_module
from test.unit.test_lattice import lattice, equal_lattice, unequal_lattice, lattice_2D, \
                                   template_lattice, overlay_lattice, openmc_lattice
from test.unit.test_assembly import assembly, equal_assembly, unequal_assembly, assembly_2D, \
                                    template_assembly, overlay_assembly, openmc_assembly


@pytest.fixture
def core(assembly):
    return Core([[None,     assembly, None    ],
                 [assembly, assembly, assembly],
                 [None,     assembly, None    ]])

@pytest.fixture
def equal_core(equal_assembly):
    return Core([[None,           equal_assembly, None          ],
                 [equal_assembly, equal_assembly, equal_assembly],
                 [None,           equal_assembly, None          ]])

@pytest.fixture
def unequal_core(unequal_assembly):
    return Core([[None,             unequal_assembly, None            ],
                 [unequal_assembly, unequal_assembly, unequal_assembly],
                 [None,             unequal_assembly, None            ]])

@pytest.fixture
def core_2D(assembly_2D):
    return Core([[None,        assembly_2D, None       ],
                 [assembly_2D, assembly_2D, assembly_2D],
                 [None,        assembly_2D, None       ]])

@pytest.fixture
def template_core(template_assembly):
    return Core([[None,              template_assembly, None             ],
                 [template_assembly, template_assembly, template_assembly],
                 [None,              template_assembly, None             ]])

@pytest.fixture
def overlay_core(overlay_assembly):
    return Core([[None,             overlay_assembly, None            ],
                 [overlay_assembly, overlay_assembly, overlay_assembly],
                 [None,             overlay_assembly, None            ]])

@pytest.fixture
def openmc_core(openmc_assembly):
    assembly = openmc_assembly.root_universe

    lattice            = openmc.RectLattice(name='2x2 module lattice')
    lattice.pitch      = (12.0, 12.0)
    lattice.lower_left = (-18.0, -18.0, -6.0)
    lattice.universes  = [[assembly, assembly, assembly],
                          [assembly, assembly, assembly],
                          [assembly, assembly, assembly]]

    box           = openmc.model.rectangular_prism(36.0, 36.0, boundary_type='reflective')
    lattice_cell  = openmc.Cell(name='lattice cell', fill=lattice, region=box)

    universe  = openmc.Universe(cells=[lattice_cell])
    geometry  = openmc.Geometry(universe)

    return geometry

def test_core_non_square(assembly):
    core = Core([[assembly, assembly, assembly]])

    assert core.nx == 3
    assert core.ny == 1
    assert_allclose(core.pitch['column'], [8., 8., 8.])
    assert_allclose(core.pitch['row'], [8.])
    assert_allclose([core.width[i] for i in ['X','Y']], [24., 8.])

def test_core_initialization(core, assembly, material, equal_material):
    assert isclose(core.height, 12.0)
    assert core.symmetry_opt    == ""
    assert core.quarter_sym_opt == ""
    assert core.nx              == 3
    assert core.ny              == 3
    assert core.nz              == 4

    assert_allclose([core.mod_dim[i] for i in ['X','Y']], [4., 4.])
    assert_allclose(core.mod_dim['Z'], [3.])
    assert all([a == assembly for row in core.assembly_map for a in row if a])
    assert len(core.assemblies) == 1
    assert len(core.lattices)   == 1
    assert len(core.modules)    == 1
    assert len(core.pins)       == 1
    assert len(core.pinmeshes)  == 1
    assert len(core.materials)  == 1

    first_pin  = Pin(core.pins[0].pinmesh, core.pins[0].materials, {None: Comments(inline="first")})
    first_core = Core([[Assembly([Lattice([[Module(1, [[first_pin, core.pins[0]]])]])])]])
    assert first_core.pins[0].comments == {None: Comments(inline="first")}

    crd_specs = Core.CrdSpecs([material], equal_material, 38.1, 960, "top")
    core      = Core([[assembly, assembly]], crd_bank=[["A", None]], crd_specs=crd_specs)
    assert core.crd_bank       == [["A", None]]
    assert core.crd_specs      is crd_specs
    assert len(core.materials) == 2

    with pytest.raises(AssertionError):
        Core([[assembly, assembly]], crd_bank=[["A"]])
    with pytest.raises(AssertionError):
        Core([[assembly, assembly]], crd_bank=[["A", None], [None, None]])
    with pytest.raises(AssertionError):
        Core([[assembly, None]], crd_bank=[[None, "A"]])
    with pytest.raises(FrozenInstanceError):
        crd_specs.travel_distance = 0.

    for args in [([],         material, 38.1, 960, "top"),
                 ([material], material, 0.0,  960, "top"),
                 ([material], material, 38.1, 0,   "top"),
                 ([material], material, 38.1, 960, "up" )]:
        with pytest.raises(AssertionError):
            Core.CrdSpecs(*args)

    assembly_map = [[assembly, deepcopy(assembly)]]
    separate = Core(assembly_map)
    assert len(separate.materials) == 2
    shared_materials = {}
    for shared in [separate.with_shared_materials(), separate.with_shared_materials(share=shared_materials)]:
        assert len(shared.materials) == 1
        assert shared.materials[0] is separate.materials[0]
        assert all(material is shared.materials[0] for pin in shared.pins for material in pin.materials)
    assert len(separate.materials) == 2
    assert len(shared_materials) == 1
    assert separate.with_shared_materials(shared_materials, exclude=[deepcopy(separate.materials[0])]) == separate
    assert separate.with_shared_materials(share=shared_materials, keep=[separate.materials[-1]]) == separate
    assert len(separate.with_shared_materials(keep=[deepcopy(separate.materials[0])]).materials) == 1

    rodded = Core(assembly_map, crd_bank=[["A", None]],
                  crd_specs=Core.CrdSpecs([separate.materials[-1]], equal_material, 38.1, 960, "top"))
    shared = rodded.with_shared_materials()
    assert shared.crd_bank == rodded.crd_bank
    assert len(shared.materials) == 1
    assert all(material is shared.materials[0] for material in shared.crd_specs.materials)
    for kwargs in [{"keep": rodded.materials}, {"exclude": [material]}]:
        assert rodded.with_shared_materials(**kwargs).crd_specs == rodded.crd_specs

def test_core_equality(core, equal_core, unequal_core, assembly, material, equal_material):
    assert core == equal_core
    assert core != unequal_core

    crd_specs = Core.CrdSpecs([material], material, 38.1, 960, "top")
    core      = Core([[assembly, assembly]], crd_bank=[["A", None]], crd_specs=crd_specs)
    close     = Core([[assembly, assembly]], crd_bank=[["A", None]], crd_bank_comments={None: Comments(inline="banks")},
                     crd_specs=Core.CrdSpecs([material], material, 38.1*(1+1e-6), 960, "top", {None: Comments(inline="rods")}))
    assert core == close and hash(core) == hash(close)
    for other in [Core([[assembly, assembly]], crd_specs=crd_specs),
                  Core([[assembly, assembly]], crd_bank=[["A", None]]),
                  Core([[assembly, assembly]], crd_bank=[[None, "A"]], crd_specs=crd_specs)] + \
                 [Core([[assembly, assembly]], crd_bank=[["A", None]], crd_specs=Core.CrdSpecs(*args))
                  for args in [([equal_material], material,       38.1, 960, "top"   ),
                               ([material],       equal_material, 38.1, 960, "top"   ),
                               ([material],       material,       30.0, 960, "top"   ),
                               ([material],       material,       38.1, 100, "top"   ),
                               ([material],       material,       38.1, 960, "bottom")]]:
        assert core != other and hash(core) != hash(other)
    straddle = [Core.CrdSpecs([material], material, distance, 960) for distance in [38.10004999, 38.10005001]]
    assert straddle[0] != straddle[1] and hash(straddle[0]) != hash(straddle[1])

def test_core_hash(core, equal_core, unequal_core):
    assert hash(core) == hash(equal_core)
    assert hash(core) != hash(unequal_core)

def test_core_write_to_string(core, assembly, unequal_assembly, material, unequal_material):
    output = core.write_to_string(prefix="  ",
                                  assembly_mpact_ids={assembly: 3})
    expected_output = "  core\n" + \
                      "    - 3 -\n" + \
                      "    3 3 3\n" + \
                      "    - 3 -\n"
    assert output == expected_output
    assert core.write_to_string() == "core\n  - 1 -\n  1 1 1\n  - 1 -\n"

    # Tests trimming of empty Rows and Columns
    core = Core([[None, None,     None,     None,     None],
                 [None, None,     assembly, None,     None],
                 [None, assembly, assembly, assembly, None],
                 [None, None,     assembly, None,     None],
                 [None, None,     None,     None,     None]])

    output = core.write_to_string(prefix="  ",
                                  assembly_mpact_ids={assembly: 3})
    expected_output = "  core\n" + \
                      "    - 3 -\n" + \
                      "    3 3 3\n" + \
                      "    - 3 -\n"
    assert output == expected_output
    assert core.nx == 5
    assert core.ny == 5

    mixed_core = Core([[None, None,     None,             None,     None],
                       [None, None,     unequal_assembly, None,     None],
                       [None, assembly, assembly,         assembly, None],
                       [None, None,     assembly,         None,     None],
                       [None, None,     None,             None,     None]])
    assert mixed_core.write_to_string() == "core\n  - 1 -\n  2 2 2\n  - 2 -\n"

    comments       = {None: Comments(["CORE SYMMETRY"], "TRIGA"),
                      3:    Comments(["bottom"]),
                      2:    Comments(inline="M"),
                      1:    Comments(["top"])}
    commented_core = Core(core.assembly_map, comments=comments)
    output = commented_core.write_to_string(prefix="  ", assembly_mpact_ids={assembly: 3})
    expected_output = ("  !CORE SYMMETRY\n"
                       "  !top\n"
                       "  !bottom\n"
                       "  core !TRIGA\n"
                       "    - 3 -\n"
                       "    3 3 3 !M\n"
                       "    - 3 -\n")
    assert output == expected_output

    commented_core.comments[0] = Comments()
    assert 0 not in comments
    with pytest.raises(AssertionError):
        commented_core.write_to_string(assembly_mpact_ids={assembly: 3})
    del commented_core.comments[0]
    commented_core.comments[4] = Comments()
    with pytest.raises(AssertionError):
        commented_core.write_to_string(assembly_mpact_ids={assembly: 3})

    bank_comments = {None: Comments(["BANKS"], "banks"), 1: Comments(inline="A"), 2: Comments(["below"], "B")}
    core = Core([[None, None,     None,     None    ],
                 [None, assembly, assembly, assembly],
                 [None, None,     assembly, None    ]],
                crd_bank          = [[None, None, None, None ],
                                     [None, "A",  None, "ABC"],
                                     [None, None, None, None ]],
                crd_specs         = Core.CrdSpecs([unequal_material, material, material], material, 38.1, 960, "top"),
                crd_bank_comments = bank_comments)

    output = core.write_to_string(prefix="  ",
                                  assembly_mpact_ids={assembly: 3})
    expected_output = "  core\n" + \
                      "    3 3 3\n" + \
                      "    - 3 -\n" + \
                      "  !BANKS\n" + \
                      "  !below\n" + \
                      "  crd_bank !banks\n" + \
                      "    A   -   ABC !A\n" + \
                      "    -   -   - !B\n"
    assert output == expected_output
    core.crd_bank_comments[0] = Comments()
    assert 0 not in bank_comments
    with pytest.raises(AssertionError):
        core.write_to_string(assembly_mpact_ids={assembly: 3})
    del core.crd_bank_comments[0]
    core.crd_bank_comments[3] = Comments()
    with pytest.raises(AssertionError):
        core.write_to_string(assembly_mpact_ids={assembly: 3})
    with pytest.raises(AssertionError):
        Core(core.assembly_map, crd_bank_comments={None: Comments(inline="banks")}).write_to_string("", {assembly: 3})
    output = core.crd_specs.write_to_string(prefix="  ", material_mpact_ids={id(material): 7, id(unequal_material): 8})
    assert output == "  crd_specs 8 7 7 / 7 / 38.1 960 / top\n"

    specs_comments = {None: Comments(["CRD_SPECS CONTROL_MAT"], "rods")}
    crd_specs      = Core.CrdSpecs([material], material, 38.1, 960, comments=specs_comments)
    core           = Core([[assembly]], crd_bank=[[None]], crd_specs=crd_specs)
    assert core.write_to_string(assembly_mpact_ids={assembly: 1}).endswith("crd_bank\n  -\n")
    assert core.crd_specs.write_to_string("", {id(material): 1}) == \
           "!CRD_SPECS CONTROL_MAT\ncrd_specs 1 / 1 / 38.1 960 !rods\n"

    core.crd_specs.comments[0] = Comments()
    assert 0 not in specs_comments
    with pytest.raises(AssertionError):
        core.crd_specs.write_to_string("", {id(material): 1})

def read_core(text, assemblies, crd_specs=None, mod_dim="  mod_dim 4.0 4.0 3.0\n"):
    cards = {card.keyword.lower(): card for card in split_deck("GEOM\n" + mod_dim + text)[0].cards}
    return Core.from_card(cards["core"], cards["mod_dim"], assemblies, cards.get("crd_bank"), crd_specs)

def read_crd_specs(text, materials):
    return Core.CrdSpecs.from_card(split_deck("GEOM\n" + text)[0].cards[0], materials)

def test_core_from_card(core, assembly, material, unequal_material):
    read = read_core(core.write_to_string(prefix="  ", assembly_mpact_ids={assembly: 3}), {"3": assembly})
    assert read == core
    assert read.comments == {}

    comments = {None: Comments(["CORE SYMMETRY"], "TRIGA"), 1: Comments(inline="M")}
    read     = read_core(Core(core.assembly_map, comments=comments).write_to_string("  ", {assembly: 3}),
                         {"3": assembly})
    assert read.comments == comments

    assert read_core("  CORE 360\n  3\n  3*3\n  3\n", {"3": assembly}) == Core(core.assembly_map, "360")
    assert read_core("  core\n  3 3 3 3\n  3 3\n  3\n", {"3": assembly}).assembly_map == \
           [[assembly, assembly, assembly, assembly], [None, assembly, assembly, None], [None, None, assembly, None]]
    assert read_core("  core 90 cent\n  0003 a3\n  0003\n", {"0003": assembly, "A3": assembly}) == \
           Core([[assembly, assembly], [assembly, None]], "90", "CENT")

    rodded = Core([[assembly, assembly, assembly], [None, assembly, None]], crd_bank=[["A", None, "ABC"], [None, None, None]])
    assert read_core(rodded.write_to_string("  ", {assembly: 3}), {"3": assembly}) == rodded
    bank_comments = {None: Comments(["BANKS"], "banks"), 1: Comments(inline="B")}
    commented     = Core(rodded.assembly_map, crd_bank=rodded.crd_bank, crd_bank_comments=bank_comments)
    assert read_core(commented.write_to_string("  ", {assembly: 3}), {"3": assembly}).crd_bank_comments == bank_comments
    staircase = Core([[assembly, assembly, assembly], [None, assembly, assembly]],
                     crd_bank=[["A", None, None], [None, None, "B"]])
    assert read_core(staircase.write_to_string("  ", {assembly: 3}), {"3": assembly}) == staircase
    read = read_core("  core\n  3 3 3\n  3\n  CRD_BANK 360 !banks\n  A - ABC\n  - !none\n", {"3": assembly})
    assert read == rodded
    assert read.crd_bank_comments == {None: Comments(inline="banks"), 1: Comments(inline="none")}
    read = read_core("  core\n  - - - - -\n  - 3 3 3 - !T\n  - - 3 - - !M\n  - - - - -\n"
                     "  crd_bank\n  - - - - -\n  - A - ABC - !A\n  - - - - -\n  - - - - -\n", {"3": assembly})
    assert read == rodded
    assert read.comments          == {0: Comments(inline="T"), 1: Comments(inline="M")}
    assert read.crd_bank_comments == {0: Comments(inline="A")}

    sliced = assembly.get_axial_slice(0.0, 4.5)
    assert read_core("  core\n  3\n", {"3": sliced}, mod_dim="  MOD_DIM 4.0000000001 4.0d0 3.0 1.5 3.0\n") == Core([[sliced]])
    for mod_dim in ["5.0 4.0 3.0 1.5", "4.0 5.0 3.0 1.5", "4.0 4.0 2.0 3.0 1.5", "4.0 4.0 3.0 1.5 2.0",
                    "4.0 4.0 3.0", "4.0 4.0", "4.0"]:
        with pytest.raises(AssertionError, match="^line 2: mod_dim"):
            read_core("  core\n  3\n", {"3": sliced}, mod_dim=f"  mod_dim {mod_dim}\n")

    materials = {7: material, 8: unequal_material}
    crd_specs = Core.CrdSpecs([unequal_material, material, material], material, 38.1, 960, "top",
                              {None: Comments(["CRD"], "rods")})
    read      = read_crd_specs(crd_specs.write_to_string("  ", {id(material): 7, id(unequal_material): 8}), materials)
    assert read == crd_specs
    assert read.comments == crd_specs.comments
    assert read_core(rodded.write_to_string("  ", {assembly: 3}), {"3": assembly}, read).crd_specs is read
    assert read_crd_specs("  !CRD_SPECS\n  CRD_SPECS 8 7 7/7 / 3.81d1 960/Bottom !rods\n", materials) == \
           Core.CrdSpecs([unequal_material, material, material], material, 38.1, 960, "bottom")
    assert read_crd_specs("  crd_specs 8 / 7 / 38.1 960\n", materials).withdraw is None
    assert read_crd_specs("  crd_specs 8 / 7 !swap\n  / 38.1 960 !steps\n", materials).comments == \
           {None: Comments(["steps"], "swap")}

    pin, mod_dim, core_card = split_deck("GEOM\n  pin 1 1 / 1\n  mod_dim 4.0 4.0 3.0\n  core\n  3\n")[0].cards
    with pytest.raises(AssertionError, match="^line 2: expected core"):
        Core.from_card(pin, mod_dim, {"3": assembly})
    with pytest.raises(AssertionError, match="^line 2: expected crd_bank"):
        Core.from_card(core_card, mod_dim, {"3": assembly}, crd_bank=pin)
    with pytest.raises(AssertionError, match="^line 2: expected mod_dim"):
        Core.from_card(core_card, pin, {"3": assembly})
    with pytest.raises(AssertionError, match="^line 3: assembly_map has an empty position"):
        read_core("  core\n  3 - 3\n", {"3": assembly})
    with pytest.raises(AssertionError, match="^line 3: expected an assembly"):
        read_core("  core\n  - -\n", {"3": assembly})
    for text, line in [("  core 45\n  3\n",                                   3),
                       ("  core 90 MID\n  3\n",                               3),
                       ("  core 360 EDGE 3\n  3\n",                           3),
                       ("  core\n",                                           3),
                       ("  core\n  3 3 3\n  03\n",                            5),
                       ("  core\n  !inside\n  3\n",                           5),
                       ("  core\n  3 3 3\n\n  3\n",                           6),
                       ("  core\n  - - - !top\n  3 3 3\n  - 3 -\n",         4),
                       ("  core\n  3 3 3\n  - 3 -\n  - - - !bot\n",         6),
                       ("  core 90\n  3 3\n  3\n  crd_bank\n  A B\n  C\n",     6),
                       ("  core\n  3 3 3\n  3\n  crd_bank 90\n  A\n  -\n",    6),
                       ("  core\n  3 3 3\n  3\n  crd_bank\n  A\n",            6),
                       ("  core\n  3 3 3\n  3\n  crd_bank\n  A\n  !c\n  -\n", 9),
                       ("  core\n  3 3 3\n  3\n  crd_bank\n  - - -\n  A A\n", 8),
                       ("  core\n  3 3 3\n  3\n  crd_bank\n  - - - -\n  -\n", 7),
                       ("  core\n  3 3 3\n  - 3 -\n  - - -\n  crd_bank\n  A - -\n  - - -\n  - - - !edge\n", 10)]:
        with pytest.raises(AssertionError, match=f"^line {line}:"):
            read_core(text, {"3": assembly})
    for text in ["8 2*7 / 7 / 38.1 960", "8 / 7", "8 / 7 7 / 38.1 960",
                 "8 / 7 / 38.1", "8 / 7 / 38.1 960 /", "8 / 7 / 38.1 960 / up", "8 / 7 / 38.1 960 / top bottom",
                 "9 / 7 / 38.1 960", "8 / 7 / 0.0 960", "8 / 7 / 38.1 960.0", "/ 7 / 38.1 960", "8 / 7 / inf 960"]:
        with pytest.raises(AssertionError, match="^line 2:"):
            read_crd_specs(f"  crd_specs {text}\n", materials)
    with pytest.raises(AssertionError, match="^line 2: found 5 lists"):
        read_crd_specs("  crd_specs 8 / 7 / 38.1 960 / top / x\n", materials)
    with pytest.raises(AssertionError, match="^line 2:"):
        read_crd_specs("  core 8 / 7 / 38.1 960\n", materials)

def test_core_get_axial_slice(core, material):
    core_slice = core.get_axial_slice(0.5, 1.5)
    pin_slice  = core_slice.pins[-1]

    assert pin_slice.pinmesh.number_of_material_regions == 8
    assert pin_slice.pinmesh.regions_inside_bounds == [0, 1, 2, 4, 5, 6]
    assert isclose(core_slice.height, 1.0)
    assert_allclose(pin_slice.pinmesh.zvals, [0.5, 1.0])

    crd_specs  = Core.CrdSpecs([material], material, 38.1, 960, "top")
    core       = Core(core.assembly_map, crd_bank=[[None, "A", None], ["A", None, "A"], [None, "A", None]],
                      crd_specs=crd_specs)
    core_slice = core.get_axial_slice(0.5, 1.5)
    assert core_slice.crd_bank  == core.crd_bank
    assert core_slice.crd_specs is crd_specs

def test_core_axial_mesh_unionization(material):

    pin_1 = build_rec_pin(thicknesses = {"X": [1.0], "Y": [3.0], "Z": [4.0]},
                          materials   = [material])

    pin_2 = build_rec_pin(thicknesses = {"X": [1.0], "Y": [3.0], "Z": [1.0]},
                          materials   = [material])

    mod_1 = Module(1, [[pin_1]])
    mod_2 = Module(1, [[pin_2]])
    lat_1 = Lattice([[mod_1]])
    lat_2 = Lattice([[mod_2]])
    asy_1 = Assembly([lat_1], {None: Comments(inline="tall")})
    asy_2 = Assembly([lat_2, lat_2, lat_2, lat_2])

    core = Core([[asy_1, asy_2],
                 [asy_1, asy_1,]], comments={None: Comments(inline="TRIGA")})

    assert core.nx == 2
    assert core.ny == 2
    assert core.nz == 4

    assert_allclose(core.mod_dim['Z'], [1.])
    assert all([a == asy_2 for row in core.assembly_map for a in row if a])
    assert len(core.assemblies) == 1
    assert len(core.lattices)   == 1
    assert len(core.modules)    == 1
    assert len(core.pins)       == 1
    assert len(core.pinmeshes)  == 1
    assert len(core.materials)  == 1
    assert core.assemblies[0].comments == {}
    assert core.comments == {None: Comments(inline="TRIGA")}

def test_core_with_height(core, core_2D, material):
    new_core = Core(core_2D.assembly_map, "90", "CENT").with_height(3.0)
    assert isclose(new_core.height, 3.0)
    assert new_core.symmetry_opt    == "90"
    assert new_core.quarter_sym_opt == "CENT"

    crd_specs = Core.CrdSpecs([material], material, 38.1, 960, "top")
    rodded    = Core(core_2D.assembly_map, crd_bank=[[None, "A", None], ["A", None, "A"], [None, "A", None]],
                     crd_specs=crd_specs)
    new_core  = rodded.with_height(3.0)
    assert new_core.crd_bank  == rodded.crd_bank
    assert new_core.crd_specs is crd_specs

    with pytest.raises(AssertionError, match=f"nz = {core.nz}, Core must be strictly 2D"):
        new_core = core.with_height(3.0)

def test_module_overlay(openmc_core, template_core, template_assembly, template_lattice, template_module, template_pin, template_material, overlay_material_cache, overlay_core,
                        material, equal_material):
    geometry                            = openmc_core
    offset                              = (-18.0, -18.0, -6.0)
    overlay_policy                      = PinMesh.OverlayPolicy(method="centroid")
    pin_mask: Pin.OverlayMask           = {template_material}
    module_mask: Module.OverlayMask     = {template_pin : pin_mask}
    lattice_mask: Lattice.OverlayMask   = {template_module : module_mask}
    assembly_mask: Assembly.OverlayMask = {template_lattice : lattice_mask}
    include_only: Core.OverlayMask      = {template_assembly : assembly_mask}

    core          = Core(template_core.assembly_map, "90", "CENT").overlay(geometry, offset, include_only, overlay_policy,
                                                                       overlay_material_cache)
    expected_core = Core(overlay_core.assembly_map, "90", "CENT")
    assert core == expected_core

    old_fuel, old_moderator = overlay_material_cache.values()
    material_cache          = deepcopy(overlay_material_cache)
    fuel, moderator         = material_cache.values()
    rodded = Core(overlay_core.assembly_map, crd_bank=[[None, "A", None], ["A", None, "A"], [None, "A", None]],
                  crd_specs=Core.CrdSpecs([old_fuel], old_moderator, 38.1, 960, "top"))
    core   = rodded.overlay(geometry, offset, overlay_policy=overlay_policy, material_cache=material_cache)
    assert core.crd_bank  == rodded.crd_bank
    assert core.crd_specs == Core.CrdSpecs([fuel], moderator, 38.1, 960, "top")

    pins     = [Pin(template_pin.pinmesh, [m] * 9 + template_pin.materials[9:]) for m in [material, equal_material]]
    module   = Module(1, [pins, pins])
    lattice  = Lattice([[module, module], [module, module]])
    assembly = Assembly([lattice, lattice, lattice, lattice])
    mask     = {assembly: {lattice: {module: {pin: pin_mask for pin in pins}}}}
    rodded   = Core([[assembly, assembly]], crd_bank=[["A", "B"]],
                    crd_specs=Core.CrdSpecs([material, equal_material], equal_material, 38.1, 960))
    core     = rodded.overlay(geometry, offset, mask, PinMesh.OverlayPolicy(method="centroid", num_procs=2),
                              {**overlay_material_cache, 999: deepcopy(material)})
    assert {id(material), id(equal_material)} <= {id(m) for m in core.materials}
    assert core.crd_specs == rodded.crd_specs
