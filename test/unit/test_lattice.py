import pytest
from copy import deepcopy
from math import isclose
from numpy.testing import assert_allclose

import openmc

from mpactpy import PinMesh, Pin, Module, Lattice, Comments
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


@pytest.fixture
def lattice(module):
    return Lattice([[module, module],
                    [module, module]])

@pytest.fixture
def lattice_2D(module_2D):
    return Lattice([[module_2D, module_2D],
                    [module_2D, module_2D]])

@pytest.fixture
def equal_lattice(equal_module):
    return Lattice([[equal_module, equal_module],
                    [equal_module, equal_module]])

@pytest.fixture
def unequal_lattice(unequal_module):
    return Lattice([[unequal_module, unequal_module],
                    [unequal_module, unequal_module]])

@pytest.fixture
def template_lattice(template_module):
    return Lattice([[template_module, template_module],
                   [template_module, template_module]])

@pytest.fixture
def overlay_lattice(overlay_module):
    return Lattice([[overlay_module, overlay_module],
                    [overlay_module, overlay_module]])

@pytest.fixture
def openmc_lattice(openmc_module):
    module = openmc_module.root_universe

    lattice            = openmc.RectLattice(name='2x2 module lattice')
    lattice.pitch      = (6.0, 6.0)
    lattice.lower_left = (-6.0, -6.0)
    lattice.universes  = [[module, module],
                          [module, module]]

    box           = openmc.model.rectangular_prism(12.0, 12.0, boundary_type='reflective')
    lattice_cell  = openmc.Cell(name='lattice cell', fill=lattice, region=box)

    universe  = openmc.Universe(cells=[lattice_cell])
    geometry  = openmc.Geometry(universe)

    return geometry

def test_lattice_initialization(lattice, module):
    assert lattice.nx == 2
    assert lattice.ny == 2

    assert_allclose([lattice.pitch[i] for i in ['X','Y','Z']], [8., 8., 3.])
    assert all([m == module for row in lattice.module_map for m in row])

    module_map = [[module, deepcopy(module)]]
    separate = Lattice(module_map)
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

def test_lattice_equality(lattice, equal_lattice, unequal_lattice):
    assert lattice == equal_lattice
    assert lattice != unequal_lattice

def test_lattice_hash(lattice, equal_lattice, unequal_lattice):
    assert hash(lattice) == hash(equal_lattice)
    assert hash(lattice) != hash(unequal_lattice)

def test_lattice_write_to_string(lattice, module):
    output = lattice.write_to_string(prefix="  ",
                                     module_mpact_ids={module: 2},
                                     lattice_mpact_ids={lattice: 4})
    expected_output = "  lattice 4 2 2\n" + \
                      "    2 2\n" + \
                      "    2 2\n"
    assert output == expected_output

    comments          = {None: Comments(["LATTICE  ID  NX NY"], "P00"), 1: Comments(inline="S")}
    commented_lattice = Lattice(lattice.module_map, comments)
    output = commented_lattice.write_to_string(prefix="  ",
                                               module_mpact_ids={module: 2},
                                               lattice_mpact_ids={lattice: 4})
    expected_output = ("  !LATTICE  ID  NX NY\n"
                       "  lattice 4 2 2 !P00\n"
                       "    2 2\n"
                       "    2 2 !S\n")
    assert output == expected_output

    output = Lattice(lattice.module_map, {1: Comments(["row 2"])}).write_to_string("  ", {module: 2}, {lattice: 4})
    expected_output = ("  !row 2\n"
                       "  lattice 4 2 2\n"
                       "    2 2\n"
                       "    2 2\n")
    assert output == expected_output

    commented_lattice.comments[2] = Comments()
    assert 2 not in comments
    with pytest.raises(AssertionError):
        commented_lattice.write_to_string()

def read_lattice(text, modules):
    return Lattice.from_card(split_deck("GEOM\n" + text)[0].cards[0], modules)

def test_lattice_from_card(module, unequal_module, module_2D):
    comments = {None: Comments(["LATTICE  ID  NX NY"], "P00"), 1: Comments(inline="S")}
    lattice  = Lattice([[module, unequal_module],
                        [unequal_module, unequal_module]], comments)
    output   = lattice.write_to_string(prefix="  ", module_mpact_ids={module: 7, unequal_module: 8},
                                       lattice_mpact_ids={lattice: 4})
    name, read = read_lattice(output, {"7": module, "8": unequal_module})
    assert name == "4"
    assert read == lattice
    assert read.module_map[0][0] is module
    assert read.comments == comments

    name, read = read_lattice("  Lattice 0100 3 2 !top\n    0000 2*Fuel\n    3*0000\n",
                              {"0000": module, "FUEL": unequal_module})
    assert name == "0100"
    assert read == Lattice([[module, unequal_module, unequal_module],
                            [module, module, module]])
    assert read.comments == {None: Comments([], "top")}
    assert read_lattice("  lattice 1 2*1\n    7\n", {"7": module})[1] == Lattice([[module]])

    with pytest.raises(AssertionError, match="^line 2: expected lattice, found module"):
        read_lattice("  module 1 1 1 1\n    7\n", {"7": module})
    for text, inputs in [("  lattice 1 1\n    7\n", r"\['1', '1'\]"), ("  lattice 1 1 1 1\n    7\n", r"\['1', '1', '1', '1'\]")]:
        with pytest.raises(AssertionError, match=rf"^line 2: inputs = {inputs}, expected <lattice_name> <nx> <ny>"):
            read_lattice(text, {"7": module})
    with pytest.raises(AssertionError, match=r"^line 2: nx ny = \[1, 0\]"):
        read_lattice("  lattice 1 1 0\n", {"7": module})
    with pytest.raises(AssertionError, match=r"^line 2: nx ny = \[0, 1\]"):
        read_lattice("  lattice 1 0 1\n    0*7\n", {"7": module})
    with pytest.raises(AssertionError, match="^line 2: lattice 1: 1 rows, expected 2"):
        read_lattice("  lattice 1 1 2\n    7\n", {"7": module})
    with pytest.raises(AssertionError, match="^line 4: lattice 1: 3 modules, expected 2"):
        read_lattice("  lattice 1 2 2\n    7 7\n    7 2*7\n", {"7": module})
    with pytest.raises(AssertionError, match="^line 4: lattice 1: module 9 is not defined"):
        read_lattice("  lattice 1 2 2\n    7 7\n    7 9\n", {"7": module})
    with pytest.raises(AssertionError, match="^line 5: lattice 1: expected row 2 on line 4, with no comment-only or blank line above it"):
        read_lattice("  lattice 1 1 2\n    7\n  !between\n    7\n", {"7": module})
    with pytest.raises(AssertionError, match=r"^line 2: lattice 1: module X pitches = \[\[4.0, 6.0\]\], expected all equal"):
        read_lattice("  lattice 1 2 1\n    7 8\n", {"7": module, "8": module_2D})

def test_lattice_non_square(module):
    lattice = Lattice([[module, module, module]])

    assert lattice.nx == 3
    assert lattice.ny == 1
    assert_allclose([lattice.pitch[i] for i in ['X','Y','Z']], [12., 4., 3.])

    output = lattice.write_to_string(prefix="  ", module_mpact_ids={module: 2}, lattice_mpact_ids={lattice: 4})
    assert output == "  lattice 4 3 1\n" + \
                     "    2 2 2\n"

def test_lattice_get_axial_slice(lattice):
    lattice_slice = lattice.get_axial_slice(0.5, 1.5)
    module_slice  = lattice_slice.module_map[0][0]
    pin_slice     = module_slice.pin_map[0][0]

    assert pin_slice.pinmesh.number_of_material_regions == 8
    assert pin_slice.pinmesh.regions_inside_bounds == [0, 1, 2, 4, 5, 6]
    assert_allclose([lattice_slice.pitch[i] for i in ['X','Y','Z']], [8., 8., 1.])
    assert_allclose(pin_slice.pinmesh.zvals, [0.5, 1.0])

def test_lattice_with_height(lattice_2D):
    lattice = lattice_2D.with_height(3.0)
    assert isclose(lattice.pitch['Z'], 3.0)

def test_module_overlay(openmc_lattice, template_lattice, template_module, template_pin, template_material, overlay_material_cache, overlay_lattice,
                        material, equal_material):
    geometry                          = openmc_lattice
    offset                            = (-6.0, -6.0, 0.0)
    overlay_policy                    = PinMesh.OverlayPolicy(method="centroid")
    pin_mask: Pin.OverlayMask         = {template_material}
    module_mask: Module.OverlayMask   = {template_pin : pin_mask}
    include_only: Lattice.OverlayMask = {template_module : module_mask}

    lattice          = template_lattice.overlay(geometry, offset, include_only, overlay_policy, overlay_material_cache)
    expected_lattice = overlay_lattice
    assert lattice == expected_lattice

    pins    = [Pin(template_pin.pinmesh, [m] * 9 + template_pin.materials[9:]) for m in [material, equal_material]]
    module  = Module(1, [pins, pins])
    lattice = Lattice([[module, module], [module, module]]).overlay(geometry, offset, {module: {pin: pin_mask for pin in pins}},
                                                                    PinMesh.OverlayPolicy(method="centroid", num_procs=2),
                                                                    overlay_material_cache)
    assert {id(material), id(equal_material)} <= {id(m) for m in lattice.materials}