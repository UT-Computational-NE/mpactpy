import pytest
from copy import deepcopy
from math import isclose
from numpy.testing import assert_allclose
from mpactpy.deck import split_deck
from mpactpy import PinMesh, RectangularPinMesh, GeneralCylindricalPinMesh, Material, \
                    Pin, build_rec_pin, build_gcyl_pin, Comments
from test.unit.test_material import material, equal_material, unequal_material
from test.unit.test_pinmesh import general_cylindrical_pinmesh as pinmesh,\
                                   equal_general_cylindrical_pinmesh as equal_pinmesh,\
                                   unequal_general_cylindrical_pinmesh as unequal_pinmesh, \
                                   rectangular_pinmesh as overlay_mesh, \
                                   pinmesh_2D, openmc_pin, openmc_fuel_material, openmc_moderator_material


@pytest.fixture
def pin(material, pinmesh):
    materials = [material for _ in range(pinmesh.number_of_material_regions)]
    return Pin(pinmesh, materials)

@pytest.fixture
def equal_pin(material, equal_pinmesh):
    materials = [material for _ in range(equal_pinmesh.number_of_material_regions)]
    return Pin(equal_pinmesh, materials)

@pytest.fixture
def unequal_pin(unequal_material, unequal_pinmesh):
    materials = [unequal_material for _ in range(unequal_pinmesh.number_of_material_regions)]
    return Pin(unequal_pinmesh, materials)

@pytest.fixture
def template_material():
    return Material(300.0, {"H": 1e0}, Material.MPACTSpecs())

@pytest.fixture
def template_pin(template_material, overlay_mesh):
    T = template_material
    materials = [T, T, T,
                 T, T, T,
                 T, T, T] * 3
    return Pin(overlay_mesh, materials)

@pytest.fixture
def overlay_material_cache(openmc_fuel_material, openmc_moderator_material):
    return {material.id: Material.from_openmc_material(material)
            for material in [openmc_fuel_material, openmc_moderator_material]}

@pytest.fixture
def overlay_pin(overlay_material_cache, openmc_fuel_material, openmc_moderator_material, overlay_mesh):
    F = overlay_material_cache[openmc_fuel_material.id]
    M = overlay_material_cache[openmc_moderator_material.id]
    materials = [M, M, M,
                 M, F, M,
                 M, M, M] * 3
    return Pin(overlay_mesh, materials)

@pytest.fixture
def pin_2D(material, pinmesh_2D):
    materials = [material for _ in range(pinmesh_2D.number_of_material_regions)]
    return Pin(pinmesh_2D, materials)

def test_pin_initialization(pin, pinmesh, material):
    number_of_material_regions = pinmesh.number_of_material_regions
    assert pin.pinmesh        == pinmesh
    assert len(pin.materials) == number_of_material_regions
    assert pin.materials      == [material for _ in range(number_of_material_regions)]
    assert_allclose([pin.pitch[i] for i in ['X','Y','Z']], [2., 2., 3.])

    materials = [material] + [deepcopy(material)] * (number_of_material_regions - 1)
    separate = Pin(pinmesh, materials)
    assert len(separate.unique_materials) == 2
    shared_materials = {}
    for shared in [separate.with_shared_materials(), separate.with_shared_materials(share=shared_materials)]:
        assert len(shared.unique_materials) == 1
        assert all(mat is material for mat in shared.materials)
    assert separate.materials[1] is materials[1]
    assert len(separate.unique_materials) == 2
    assert len(shared_materials) == 1
    assert separate.with_shared_materials(shared_materials, exclude=[deepcopy(material)]) == separate
    assert separate.with_shared_materials(share=shared_materials, keep=[separate.materials[-1]]) == separate
    assert len(separate.with_shared_materials(keep=[deepcopy(separate.materials[0])]).unique_materials) == 1
    plain = Material(material.temperature, dict(material.number_densities), Material.MPACTSpecs(is_fluid=True))
    distinct = Pin(pinmesh, [plain] + materials[1:]).with_shared_materials()
    assert len(distinct.unique_materials) == 2
    mixed = Pin(pinmesh, [material, deepcopy(material), plain, deepcopy(plain)] + materials[4:])
    excluded = mixed.with_shared_materials(exclude=[deepcopy(material)])
    assert excluded.materials[0] is material
    assert excluded.materials[1] is mixed.materials[1]
    assert excluded.materials[2] is excluded.materials[3] is plain
    mixed_shared = mixed.with_shared_materials(share={}, exclude=[deepcopy(plain)], keep=[material])
    assert mixed_shared.materials[0] is material
    assert mixed_shared.materials[1] is mixed_shared.materials[4]
    assert mixed_shared.materials[1] is not material
    assert mixed_shared.materials[2] is plain
    assert mixed_shared.materials[3] is mixed.materials[3]

def test_pin_equality(pin, equal_pin, unequal_pin, equal_material):
    assert pin == equal_pin
    assert pin != unequal_pin
    assert pin != Pin(pin.pinmesh, [equal_material for _ in pin.materials])
    pin_copy = deepcopy(pin)
    assert pin_copy == Pin(pin_copy.pinmesh, pin_copy.materials)

def test_pin_hash(pin, equal_pin, unequal_pin):
    assert hash(pin) == hash(equal_pin)
    assert hash(pin) != hash(unequal_pin)

def test_pin_write_to_string(pin, pinmesh, material, equal_material):
    output = pin.write_to_string(prefix="  ",
                                 material_mpact_ids={id(material): 3},
                                 pinmesh_mpact_ids={pinmesh: 2},
                                 pin_mpact_ids={pin: 1})
    expected_output = "  pin 1 2 / 9*3\n"
    assert output == expected_output

    output = Pin(pinmesh, [equal_material] + pin.materials[1:]).write_to_string()
    expected_output = "pin 1 1 / 0 8*1\n"
    assert output == expected_output


    comments      = {None: Comments(["PIN  ID  MESH / MATS"], "P00 fuel")}
    commented_pin = Pin(pinmesh, pin.materials, comments)
    output = commented_pin.write_to_string(prefix="  ",
                                           material_mpact_ids={id(material): 3},
                                           pinmesh_mpact_ids={pinmesh: 2},
                                           pin_mpact_ids={pin: 1})
    expected_output = ("  !PIN  ID  MESH / MATS\n"
                       "  pin 1 2 / 9*3 !P00 fuel\n")
    assert output == expected_output

    commented_pin.comments[0] = Comments()
    assert 0 not in comments
    with pytest.raises(AssertionError):
        commented_pin.write_to_string()

def test_pin_from_card(material, unequal_material):
    pinmesh   = GeneralCylindricalPinMesh([0.5, 1.0], -1.0, 1.0, -1.0, 1.0, [1.0], [1, 1], [8, 8, 8], [1])
    materials = {7: material, 8: unequal_material}
    def read(text):
        return Pin.from_card(split_deck("GEOM\n" + text)[0].cards[0], {"5": pinmesh, "MESH": pinmesh}, materials)

    comments = {None: Comments(["PIN  ID  MESH / MATS"], "P00 fuel")}
    pin      = Pin(pinmesh, [unequal_material, material, material], comments)
    name, read_pin = read(pin.write_to_string("  ", {id(material): 7, id(unequal_material): 8}, {pinmesh: 5}, {pin: 30100}))
    assert name == "30100"
    assert read_pin == pin
    assert read_pin.comments == comments
    assert read_pin.materials[1] is read_pin.materials[2] is material

    name, read_pin = read("  !above\n  PIN 0100 5/8 !first\n  !between\n    2*7 !last\n")
    assert name == "0100"
    assert read_pin == pin
    assert read_pin.comments == {None: Comments(["above", "between", "last"], "first")}
    assert read("  pin 1\n    5 / 8 7 7\n")[1].comments == {}
    assert read("  pin 1 Mesh / 8 2*7\n")[1] == pin

    for text, match in [("  pin 1 05 / 8 2*7\n",      "^line 2: pin 1: pinmesh 05 is not defined"),
                        ("  pin 1\n    6 / 8 2*7\n",  "^line 3: pin 1: pinmesh 6 is not defined"),
                        ("  pin 1 5 / 8 7\n    9\n",  "^line 3: pin 1: material 9 is not defined"),
                        ("  pin 1 5 / 8 7\n",         "^line 2: pin 1: 2 materials, expected 3"),
                        ("  pin 1 5 8 2*7\n",         "^line 2: expected pin <pin_name>"),
                        ("  pin 1 5 / 8 / 2*7\n",     "^line 2: expected pin <pin_name>"),
                        ("  pin 1 / 8 2*7\n",         "^line 2: expected pin <pin_name>"),
                        ("  pin 1 5 6 / 8 7 7\n",     "^line 2: expected pin <pin_name>"),
                        ("  pin 1 5 / 8 7 7.0\n",     "^line 2: token = 7.0"),
                        ("  pinmesh 1 rec 1.0 / 1.0 / 1.0 / 5 / 5 / 1\n", "^line 2: expected pin, found pinmesh")]:
        with pytest.raises(AssertionError, match=match):
            read(text)

def test_pin_get_axial_slice(pin):
    pin.pinmesh.comments[None] = Comments(inline="fuel")
    pin_slice = pin.get_axial_slice(0.5, 1.5)

    assert pin_slice.pinmesh.comments == {}
    assert pin.with_shared_materials({}).pinmesh.comments == {None: Comments(inline="fuel")}

    assert pin_slice.pinmesh.number_of_material_regions == 8
    assert pin_slice.pinmesh.regions_inside_bounds == [0, 1, 2, 4, 5, 6]
    assert_allclose([pin_slice.pinmesh.pitch[i] for i in ['X','Y','Z']], [2., 2., 1.])
    assert_allclose(pin_slice.pinmesh.zvals, [0.5, 1.0])

def test_pin_axial_merge(pin):
    pin.pinmesh.comments[None] = Comments(inline="fuel")
    merged_pin = pin.axial_merge(pin)

    assert merged_pin.pinmesh.comments == {}

    assert merged_pin.pinmesh.number_of_material_regions == 24
    assert len(merged_pin.materials) == 24
    assert len(merged_pin.pinmesh.ndivz) == 6
    assert_allclose([merged_pin.pinmesh.pitch[i] for i in ['X','Y','Z']], [2., 2., 6.])
    assert_allclose(merged_pin.pinmesh.zvals, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

def test_pin_with_height(pin, pin_2D):
    pin_2D.pinmesh.comments[None] = Comments(inline="fuel")
    new_pin = pin_2D.with_height(3.0)
    assert isclose(new_pin.pitch["Z"], 3.0)
    assert new_pin.pinmesh.comments == {}

    with pytest.raises(AssertionError, match=f"len\(zvals\) = {len(pin.pinmesh.zvals)}, Pin must be strictly 2D"):
        new_pin = pin.with_height(3.0)

def test_pin_subdivide(pinmesh):
    materials = [Material(300.0, {"H1": (material_index + 1) * 1e-6}, Material.MPACTSpecs())
                 for material_index in range(pinmesh.number_of_material_regions)]
    pin = Pin(pinmesh, materials)
    subdivisions = GeneralCylindricalPinMesh.Subdivisions(subd_r=[2, 1, 1, 2], subd_z=[1, 2, 1])

    subdivided_pin = pin.subdivide(subdivisions)

    material_map = [0, 0, 1, 2, 3, 4, 4, 5, 6, 7, 4, 4, 5, 6, 7, 8, 8, 9, 10, 11]
    assert subdivided_pin.pinmesh.number_of_material_regions == 20
    assert len(subdivided_pin.materials) == 20
    assert all(actual_material is materials[material_index]
               for actual_material, material_index in zip(subdivided_pin.materials, material_map))

def test_pin_subdivide_rectangular(overlay_mesh):
    materials = [Material(300.0, {"H1": (material_index + 1) * 1e-6}, Material.MPACTSpecs())
                 for material_index in range(overlay_mesh.number_of_material_regions)]
    pin = Pin(overlay_mesh, materials)
    subdivisions = RectangularPinMesh.Subdivisions(subd_x=[2, 1, 1], subd_y=[1, 2, 1], subd_z=[1, 1, 2])

    subdivided_pin = pin.subdivide(subdivisions)

    material_map = [z * 9 + y * 3 + x
                    for z in [0, 1, 2, 2]
                    for y in [0, 1, 1, 2]
                    for x in [0, 0, 1, 2]]
    assert subdivided_pin.pinmesh.number_of_material_regions == 64
    assert len(subdivided_pin.materials) == 64
    assert all(actual_material is materials[material_index]
               for actual_material, material_index in zip(subdivided_pin.materials, material_map))

def test_pin_divide_into_quadrants_rectangular(overlay_mesh):
    materials = [Material(300.0, {"H1": (material_index + 1) * 1e-6}, Material.MPACTSpecs())
                 for material_index in range(overlay_mesh.number_of_material_regions)]
    pin = Pin(overlay_mesh, materials)

    quadrants = pin.divide_into_quadrants()

    expected_maps = [
        [[z * 9 + y * 3 + x for z in range(3) for y in [1, 2] for x in [0, 1]],
         [z * 9 + y * 3 + x for z in range(3) for y in [1, 2] for x in [1, 2]]],
        [[z * 9 + y * 3 + x for z in range(3) for y in [0, 1] for x in [0, 1]],
         [z * 9 + y * 3 + x for z in range(3) for y in [0, 1] for x in [1, 2]]],
    ]

    for row, expected_map_row in zip(quadrants, expected_maps):
        for quadrant_pin, expected_map in zip(row, expected_map_row):
            assert quadrant_pin.pinmesh.number_of_material_regions == 12
            assert len(quadrant_pin.materials) == 12
            assert all(actual_material is materials[material_index]
                       for actual_material, material_index in zip(quadrant_pin.materials, expected_map))

def test_pin_overlay(openmc_pin, template_pin, template_material, overlay_material_cache, overlay_pin):
    geometry                      = openmc_pin
    offset                        = (-1.5, -1.5, 0.0)
    overlay_policy                = PinMesh.OverlayPolicy(method="centroid")
    include_only: Pin.OverlayMask = {template_material}

    pin          = template_pin.overlay(geometry, offset, include_only, overlay_policy, overlay_material_cache)
    expected_pin = overlay_pin
    assert pin == expected_pin

    given = [deepcopy(template_material)] * 9 + [deepcopy(overlay_pin.materials[0])] * 9
    pin   = Pin(template_pin.pinmesh, given + template_pin.materials[18:]).overlay(geometry, offset, include_only,
                                                                                 overlay_policy, overlay_material_cache)
    assert pin == Pin(template_pin.pinmesh, given + overlay_pin.materials[18:])


def test_build_gcyl_pin(material):
    pin = build_gcyl_pin(bounds                  = (-2.5, 2.5, -2.5, 2.5),
                         thicknesses             = {"R": [2.0], "Z": [1.0]},
                         materials               = [material, material],
                         target_cell_thicknesses = {"R": 1.0, "S": 6.0, "Z": 0.5})

    materials    = [material, material, material]
    pin_mesh     = GeneralCylindricalPinMesh(r     = [1.0, 2.0],
                                             xMin  = -2.5, xMax = 2.5,
                                             yMin  = -2.5, yMax = 2.5,
                                             zvals = [1.0],
                                             ndivr = [1, 1], ndiva = [4, 4, 4], ndivz = [2])
    expected_pin = Pin(pin_mesh, materials)

    assert pin == expected_pin

def test_build_gcyl_pin_default_target_cell_thicknesses(material):
    pin = build_gcyl_pin(bounds      = (-2.5, 2.5, -2.5, 2.5),
                         thicknesses = {"R": [2.0], "Z": [1.0]},
                         materials   = [material, material])

    pin_mesh = GeneralCylindricalPinMesh(r     = [2.0],
                                         xMin  = -2.5, xMax = 2.5,
                                         yMin  = -2.5, yMax = 2.5,
                                         zvals = [1.0],
                                         ndivr = [1], ndiva = [1, 1], ndivz = [1])
    expected_pin = Pin(pin_mesh, [material, material])

    assert pin == expected_pin

def test_build_rec_pin(material):
    pin = build_rec_pin(thicknesses             = {"X": [1.0, 1.0], "Y": [3.0], "Z": [5.0]},
                        materials               = [material, material],
                        target_cell_thicknesses = {"X": 0.5, "Y": 1.5})

    materials    = [material, material]
    pin_mesh     = RectangularPinMesh(xvals = [1.0, 2.0],
                                      yvals = [3.0],
                                      zvals = [5.0],
                                      ndivx = [2, 2],
                                      ndivy = [2],
                                      ndivz = [1])
    expected_pin = Pin(pin_mesh, materials)

    assert pin == expected_pin

def test_build_rec_pin_rounds_up_target_cell_thicknesses(material):
    pin = build_rec_pin(thicknesses             = {"X": [1.1], "Y": [1.0], "Z": [1.0]},
                        materials               = [material],
                        target_cell_thicknesses = {"X": 0.5})

    pin_mesh = RectangularPinMesh(xvals = [1.1],
                                  yvals = [1.0],
                                  zvals = [1.0],
                                  ndivx = [3],
                                  ndivy = [1],
                                  ndivz = [1])
    expected_pin = Pin(pin_mesh, [material])

    assert pin == expected_pin
