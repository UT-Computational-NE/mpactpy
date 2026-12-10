import pytest
from copy import deepcopy
from math import isclose
from numpy.testing import assert_allclose

import openmc

from mpactpy import PinMesh, Pin, Module, Lattice, Assembly, Comments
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


@pytest.fixture
def assembly(lattice):
    return Assembly([lattice, lattice,
                     lattice, lattice])

@pytest.fixture
def equal_assembly(equal_lattice):
    return Assembly([equal_lattice, equal_lattice,
                     equal_lattice, equal_lattice])

@pytest.fixture
def unequal_assembly(unequal_lattice):
    return Assembly([unequal_lattice, unequal_lattice,
                     unequal_lattice, unequal_lattice])

@pytest.fixture
def assembly_2D(lattice_2D):
    return Assembly([lattice_2D])

@pytest.fixture
def template_assembly(template_lattice):
    return Assembly([template_lattice, template_lattice,
                     template_lattice, template_lattice])

@pytest.fixture
def overlay_assembly(overlay_lattice):
    return Assembly([overlay_lattice, overlay_lattice,
                     overlay_lattice, overlay_lattice])

@pytest.fixture
def openmc_assembly(openmc_lattice):
    lattice = openmc_lattice.root_universe

    z = [openmc.ZPlane(-3.0),
         openmc.ZPlane(0.0),
         openmc.ZPlane(3.0)]

    cells = [openmc.Cell(fill=lattice, region=-z[0]),
             openmc.Cell(fill=lattice, region=-z[1] & +z[0]),
             openmc.Cell(fill=lattice, region=-z[2] & +z[1]),
             openmc.Cell(fill=lattice, region=+z[2]),]

    universe  = openmc.Universe(cells=cells)
    geometry  = openmc.Geometry(universe)

    return geometry

def test_assembly_initialization(assembly, lattice):
    assert isclose(assembly.height, 12.0)
    assert assembly.nz == 4

    assert_allclose([assembly.pitch[i] for i in ['X','Y']], [8., 8.])
    assert_allclose([assembly.mod_dim[i] for i in ['X','Y']], [4., 4.])
    assert_allclose(assembly.mod_dim['Z'], [3.])
    assert all([l == lattice for l in assembly.lattice_map])

    lattice_map = [lattice, deepcopy(lattice)]
    separate = Assembly(lattice_map)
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

def test_assembly_equality(assembly, equal_assembly, unequal_assembly):
    assert assembly == equal_assembly
    assert assembly != unequal_assembly

def test_assembly_hash(assembly, equal_assembly, unequal_assembly):
    assert hash(assembly) == hash(equal_assembly)
    assert hash(assembly) != hash(unequal_assembly)

def test_assembly_write_to_string(assembly, lattice):
    output = assembly.write_to_string(prefix="  ",
                                      lattice_mpact_ids={lattice: 4},
                                      assembly_mpact_ids={assembly: 3})
    expected_output = "  assembly 3\n" + \
                      "    4*4\n"
    assert output == expected_output

    comments           = {None: Comments(["ASSEMBLY ID"], "P00"), 0: Comments(["LATTICES"], "lattices")}
    commented_assembly = Assembly(assembly.lattice_map, comments)
    output = commented_assembly.write_to_string(prefix="  ",
                                                lattice_mpact_ids={lattice: 4},
                                                assembly_mpact_ids={assembly: 3})
    expected_output = ("  !ASSEMBLY ID\n"
                       "  !LATTICES\n"
                       "  assembly 3 !P00\n"
                       "    4*4 !lattices\n")
    assert output == expected_output

    commented_assembly.comments[1] = Comments()
    assert 1 not in comments
    with pytest.raises(AssertionError):
        commented_assembly.write_to_string()

def read_assembly(text, lattices):
    return Assembly.from_card(split_deck("GEOM\n" + text)[0].cards[0], lattices)

def test_assembly_from_card(lattice, unequal_lattice, module):
    comments = {None: Comments(["ASSEMBLY ID"], "P00"), 0: Comments(inline="lattices")}
    assembly = Assembly([lattice, unequal_lattice, unequal_lattice], comments)
    output   = assembly.write_to_string(prefix="  ", lattice_mpact_ids={lattice: 7, unequal_lattice: 8},
                                        assembly_mpact_ids={assembly: 3})
    name, read = read_assembly(output, {"7": lattice, "8": unequal_lattice})
    assert name == "3"
    assert read == assembly
    assert read.lattice_map[0] is lattice
    assert read.comments == comments

    name, read = read_assembly("  !above\n  ASSEMBLY 0100\n    0000 2*Fuel !first\n",
                               {"0000": lattice, "FUEL": unequal_lattice})
    assert name == "0100"
    assert read == Assembly([lattice, unequal_lattice, unequal_lattice])
    assert read.comments == {None: Comments(["above"]), 0: Comments([], "first")}
    assert read_assembly("  assembly 1\n    7\n", {"7": lattice})[1].comments == {}

    with pytest.raises(AssertionError, match="^line 2: expected assembly, found lattice"):
        read_assembly("  lattice 1 1 1\n    7\n", {"7": lattice})
    with pytest.raises(AssertionError, match=r"^line 2: inputs = \['1', '1'\], expected <assembly_name>"):
        read_assembly("  assembly 2*1\n    7\n", {"7": lattice})
    for text in ["  assembly 1\n", "  assembly 1\n    7\n    7\n", "  assembly 1\n  !between\n    7\n"]:
        with pytest.raises(AssertionError, match="^line 2: assembly 1: expected the lattice names on line 3 only, with no comment-only or blank line above them"):
            read_assembly(text, {"7": lattice})
    with pytest.raises(AssertionError, match="^line 3: assembly 1: lattice 9 is not defined"):
        read_assembly("  assembly 1\n    7 9\n", {"7": lattice})
    with pytest.raises(AssertionError, match=r"^line 2: assembly 1: lattice nx = \[2, 1\], expected all equal"):
        read_assembly("  assembly 1\n    7 8\n", {"7": lattice, "8": Lattice([[module]])})

def test_assembly_get_axial_slice(assembly):
    assembly_slice = assembly.get_axial_slice(0.5, 1.5)
    lattice_slice  = assembly_slice.lattice_map[0]
    module_slice  = lattice_slice.module_map[0][0]
    pin_slice     = module_slice.pin_map[0][0]

    assert pin_slice.pinmesh.number_of_material_regions == 8
    assert pin_slice.pinmesh.regions_inside_bounds == [0, 1, 2, 4, 5, 6]
    assert isclose(assembly_slice.height, 1.0)
    assert_allclose([assembly_slice.pitch[i] for i in ['X','Y']], [8., 8.])
    assert_allclose(pin_slice.pinmesh.zvals, [0.5, 1.0])

def test_assembly_with_height(assembly, assembly_2D):
    new_assembly = assembly_2D.with_height(3.0)
    assert isclose(new_assembly.height, 3.0)

    with pytest.raises(AssertionError, match=f"nz = {assembly.nz}, Assembly must be strictly 2D"):
        new_assembly = assembly.with_height(3.0)

def test_module_overlay(openmc_assembly, template_assembly, template_lattice, template_module, template_pin, template_material, overlay_material_cache, overlay_assembly):
    geometry                           = openmc_assembly
    offset                             = (-6.0, -6.0, -6.0)
    overlay_policy                     = PinMesh.OverlayPolicy(method="centroid")
    pin_mask: Pin.OverlayMask          = {template_material}
    module_mask: Module.OverlayMask    = {template_pin : pin_mask}
    lattice_mask: Lattice.OverlayMask  = {template_module : module_mask}
    include_only: Assembly.OverlayMask = {template_lattice : lattice_mask}

    assembly          = template_assembly.overlay(geometry, offset, include_only, overlay_policy, overlay_material_cache)
    expected_assembly = overlay_assembly
    assert assembly == expected_assembly