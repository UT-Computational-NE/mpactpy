import pytest
from dataclasses import FrozenInstanceError
from math import isclose
from copy import copy
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from mpactpy import Material, Comments
from mpactpy.deck import split_deck
from mpactpy.utils import atomic_mass, AVOGADRO, ROUNDING_RELATIVE_TOLERANCE
import openmc

TOL = ROUNDING_RELATIVE_TOLERANCE * 1E-2

@pytest.fixture
def material():
    temp = 300.0
    numd = {"U235": 1e-3, "C": 2e-3}
    spec = Material.MPACTSpecs(replace_isotopes = {"C" : "C_in_Graphite"},
                               is_fluid         = True,
                               is_depletable    = False,
                               has_resonance    = False,
                               is_fuel          = False)
    return Material(temp, numd, spec)

@pytest.fixture
def equal_material():
    temp             = 300.0*(1-TOL)
    numd             = {"U235": 1e-3*(1+TOL), "C": 2e-3*(1-TOL)}
    spec = Material.MPACTSpecs(replace_isotopes = {"C" : "C_in_Graphite"},
                               is_fluid         = True,
                               is_depletable    = False,
                               has_resonance    = False,
                               is_fuel          = False)
    return Material(temp, numd, spec, name="UO2 4 wt%")

@pytest.fixture
def unequal_material():
    temp = 600.0
    numd = {"U238": 2e-3, "O16": 1e-3}
    spec = Material.MPACTSpecs(replace_isotopes = {},
                               is_fluid         = False,
                               is_depletable    = True,
                               has_resonance    = True,
                               is_fuel          = True)
    return Material(temp, numd, spec)


def test_material_initialization(material):
    expected_density = sum(num_dens * 1e24 * atomic_mass(iso) / AVOGADRO
                           for iso, num_dens in material.number_densities.items())
    assert isclose(material.density, expected_density)
    assert isclose(material.temperature, 300.0)
    assert material.number_densities == {"U235": 1e-3, "C": 2e-3}
    assert material.replace_isotopes == {"C" : "C_in_Graphite"}
    with pytest.raises(TypeError):
        material.number_densities["U235"] = 2e-3

    numd       = {"H1": 1e-3}
    material   = Material(300.0, numd)
    numd["H1"] = 2e-3
    assert material.number_densities == {"H1": 1e-3}

    replacements = {"C": "C_in_Graphite"}
    specs = Material.MPACTSpecs(replacements)
    replacements.clear()
    assert specs.replace_isotopes == {"C": "C_in_Graphite"}
    with pytest.raises(TypeError):
        specs.replace_isotopes["C"] = "C"
    with pytest.raises(FrozenInstanceError):
        specs.is_fluid = True
    with pytest.raises(FrozenInstanceError):
        specs.material_type = 1
    for name in ["1Fuel", "Éau", "f", "G/CC", "at%", "Fuel\t1", "Fuel \"1\"", "Fuel\\1", "Fuel!1"]:
        with pytest.raises(AssertionError):
            Material(300.0, {"H1": 1e-3}, name=name)

def test_using_fission_products():
    specs = Material.MPACTSpecs(replace_isotopes = {"H": "H1_in_ZrH"},
                                is_depletable    = True,
                                has_resonance    = True,
                                is_fuel          = True)

    fission_product_specs = specs.using_fission_product_ids(exclude=["Zr96"])

    assert fission_product_specs is not specs
    assert fission_product_specs.replace_isotopes["H"] == "H1_in_ZrH"
    assert fission_product_specs.replace_isotopes["Zr91"] == "Zr91_FP"
    assert "Zr96" not in fission_product_specs.replace_isotopes
    assert specs.replace_isotopes == {"H": "H1_in_ZrH"}
    assert fission_product_specs.is_depletable
    assert fission_product_specs.has_resonance
    assert fission_product_specs.is_fuel

def test_material_equality(material, equal_material, unequal_material):
    assert material == equal_material
    assert material != unequal_material
    plain = Material(material.temperature, dict(material.number_densities), Material.MPACTSpecs(is_fluid=True))
    assert material != plain
    for lhs, rhs in [(Material(300.00049, {"C": 2e-3}),         Material(300.00051, {"C": 2e-3})),
                     (Material(300.0,     {"C": 2.000004999e-3}), Material(300.0,     {"C": 2.000005001e-3}))]:
        assert lhs != rhs and hash(lhs) != hash(rhs)

def test_material_hash(material, equal_material, unequal_material):
    assert hash(material) == hash(equal_material)
    assert hash(material) != hash(unequal_material)
    denser_material = Material(300.0, {"U235": 2e-3, "C": 4e-3}, Material.MPACTSpecs(is_fluid=True))
    assert hash(material) != hash(denser_material)
    specs = Material.MPACTSpecs({"C": "C_in_Graphite", "H": "H1"})
    reordered = Material.MPACTSpecs({"H": "H1", "C": "C_in_Graphite"})
    assert specs == reordered
    assert hash(specs) == hash(reordered)
    plain = Material(material.temperature, dict(material.number_densities), Material.MPACTSpecs(is_fluid=True))
    assert len({material, plain}) == 2
    equal_material.temperature = 600.0
    assert equal_material._cached_hash is None
    assert hash(material) != hash(equal_material)

def hash_material(material):
    hash(material)
    return material

def test_material_hash_across_processes(material):
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as executor:
        returned_material = executor.submit(hash_material, material).result()
    assert hash(returned_material) == hash(material)
    assert returned_material == material
    with pytest.raises(TypeError):
        returned_material.replace_isotopes["C"] = "C"

def test_material_from_openmc_material():
    openmc_material = openmc.Material()
    openmc_material.set_density('sum')
    openmc_material.temperature = 300.0
    openmc_material.add_nuclide('U235', 1e-3)
    openmc_material.add_nuclide('C', 2e-3)

    material = Material.from_openmc_material(material    = openmc_material,
                                             mpact_specs = Material.MPACTSpecs(replace_isotopes = {"C" : "C_in_Graphite"}))

    expected_density = sum(num_dens * 1e24 * atomic_mass(iso) / AVOGADRO
                           for iso, num_dens in material.number_densities.items())
    assert isclose(material.density, expected_density)
    assert isclose(material.temperature, 300.0)
    assert material.number_densities["U235"] == openmc_material.get_nuclide_atom_densities()["U235"]
    assert material.number_densities["C"] == openmc_material.get_nuclide_atom_densities()["C"]
    assert material.replace_isotopes == {"C" : "C_in_Graphite"}

def test_isotope_MPACT_ID():
    assert Material.isotope_MPACT_ID("U235", False) == 92235
    assert Material.isotope_MPACT_ID("H1", False) == 1001
    assert Material.isotope_MPACT_ID("C", True) == 6001

def test_material_write_to_string(material):
    expected_density = sum(num_dens * 1e24 * atomic_mass(iso) / AVOGADRO
                           for iso, num_dens in material.number_densities.items())
    output = material.write_to_string(prefix="  ", mpact_ids={id(material): "42"})
    expected_output = (f"  mat 42 1 {expected_density} g/cc 300.0 K \\\n"
                        "    6001 0.002\n"
                        "    92235 0.001\n")
    assert output == expected_output

    specs              = Material.MPACTSpecs({"C": "C_in_Graphite"}, is_fluid=True)
    comments           = {None: Comments(["MODERATOR"], "graphite"), "C_in_Graphite": Comments(inline="C-nat")}
    commented_material = Material(300.0, {"U235": 1e-3, "C": 2e-3}, specs, name="Graphite moderator", comments=comments)
    output = commented_material.write_to_string(prefix="  ", mpact_ids={id(commented_material): "42"})
    expected_output = ( "  !MODERATOR\n"
                       f"  mat 42 1 \"Graphite moderator\" {expected_density} g/cc 300.0 K \\ !graphite\n"
                        "    6001 0.002 !C-nat\n"
                        "    92235 0.001\n")
    assert output == expected_output

    copied_material = copy(commented_material)
    copied_material.temperature = 300.0
    assert copied_material.write_to_string(prefix="  ", mpact_ids={id(copied_material): "42"}) == expected_output.replace(" !graphite", "")
    assert commented_material.write_to_string(prefix="  ", mpact_ids={id(commented_material): "42"}) == expected_output

    commented_material.comments["C"] = Comments()
    assert "C" not in comments
    with pytest.raises(AssertionError):
        commented_material.write_to_string()
    with pytest.raises(AssertionError):
        Material(300.0, {"H1": 1e-3, "As75": 1e-9}, comments={"As75": Comments()}).write_to_string()
    assert Material(300.0, {"H1": 1e-3, "As75": 1e-9}).write_to_string() == Material(300.0, {"H1": 1e-3}).write_to_string()
    specs = Material.MPACTSpecs(replace_isotopes={"U234": "U235"})
    for composition in [{"U234": 1e-5, "U235": 1e-3}, {"U235": 1e-3, "U234": 1e-5}]:
        assert Material(293.15, composition, specs).write_to_string() == \
               "mat 1 0 0.39420262139168266 g/cc 293.15 K \\\n92235 0.00101\n"
    specs = Material.MPACTSpecs(replace_isotopes={"U234": "U235", "U236": "U235"})
    for percents in [{"U234": 0.3, "U235": 0.2, "U236": 0.1, "U238": 99}, {"U236": 0.1, "U235": 0.2, "U234": 0.3, "U238": 99}]:
        assert Material(293.15, percents=percents, percent_unit="wt%", density=10.0, mpact_specs=specs).write_to_string() == \
               "mat 1 0 10.0 g/cc 293.15 K (wt%) \\\n92235 0.6\n92238 99\n"
    with pytest.raises(AssertionError):
        Comments(["line\nbreak"])
    with pytest.raises(AssertionError):
        Comments(inline="line\nbreak")

def test_material_from_card():
    def read(text):
        return Material.from_card(split_deck("MATERIAL\n" + text)[0].cards[0])

    specs    = Material.MPACTSpecs(is_depletable=True, has_resonance=True, is_fuel=True)
    comments = {None: Comments(["FUEL"], "uo2"), "O16": Comments(["oxygen", ""], "O-16")}
    for material in [Material(326.85, {"U238": 2e-3, "O16": 1e-3}, specs, temperature_unit="C",
                              name="UO2 fuel", comments=comments),
                     Material(293.15, percents={"H1": 2.0, "O16": 1.0}, percent_unit="at%", density=0.9,
                              name="Water")]:
        mpact_id, read_material = read(material.write_to_string("  ", {id(material): 7}))
        assert mpact_id == 7
        assert read_material == material
        assert read_material.comments == material.comments
        assert read_material.write_to_string("  ") == material.write_to_string("  ")

    _, material = read("  mat 1 0 \\\n    6001 1e-3\n    40001 2e-3\n    45001 3e-6\n    47710 4e-6\n")
    assert isclose(material.density, 3.241484207e-01, rel_tol=TOL)
    assert isclose(atomic_mass("Sm"), 1.503646532e+02, rel_tol=TOL)

    mpact_id, material = read( "  mat     737     4          \"M737\" 0.22 g/cc   294.15 K    (wt%) \\\n"
                               "    13027  0.995  !Al\n"
                               "     7014  0.0034  !N-14\n"
                               "     8016  0.001  !O-16\n")
    assert mpact_id == 737
    assert isclose(material.number_densities["Al27"], 4.888668745e-03, rel_tol=TOL)
    assert isclose(material.number_densities["N14"],  3.218768712e-05, rel_tol=TOL)
    assert isclose(material.number_densities["O16"],  8.288049037e-06, rel_tol=TOL)
    assert material.write_to_string("  ", {id(material): 737}) == ("  mat 737 4 M737 0.22 g/cc 294.15 K (wt%) \\\n"
                                                                   "    13027 0.995 !Al\n"
                                                                   "    7014 0.0034 !N-14\n"
                                                                   "    8016 0.001 !O-16\n")

    _, material = read("  mat 5 9 1.5D0 G/CC 20.0 c (%AT) \\ 1001 2.0 !water\n    8016 1.0 92235 1e-3 !mixed\n")
    assert material.is_fluid and material.is_depletable and material.has_resonance and material.is_fuel
    assert material.write_to_string("  ") == ("  mat 1 9 \"MAT 5\" 1.5 g/cc 20.0 C (at%) \\ !water\n"
                                              "    1001 2.0\n"
                                              "    8016 1.0 !mixed\n"
                                              "    92235 0.001\n")
    assert material.write_to_string("  ", {id(material): 5}).startswith("  mat 5 9 1.5 g/cc 20.0 C (at%) \\ !water\n")
    _, material = read("  mat 6 1 \"M6\" 9.9 g/cc \\\n    1001 1.0d-3\n")
    assert isclose(material.density, 1.673532838e-03, rel_tol=TOL)
    assert material.write_to_string("  ") == ("  mat 1 1 M6 0.0016735328383423573 g/cc 293.15 K \\\n"
                                              "    1001 0.001\n")
    _, material = read("  mat 7 0 (%wt) \\\n    1001 1.0\n")
    assert material.write_to_string("  ") == ("  mat 1 0 \"MAT 7\" 1.0 g/cc 293.15 K (wt%) \\\n"
                                              "    1001 1.0\n")

    for text, error in [("mat 1 0 300.0 K -> lib.xs \\ 1001 1.0", NotImplementedError),
                        ("mat 1 0 300.0 K :: 1001",               NotImplementedError),
                        ("mat 1 0 300.0 K 1001 1.0",              AssertionError),
                        ("mat 1 \\ 1001 1.0",                      AssertionError),
                        ("mat x 0 \\ 1001 1.0",                    AssertionError),
                        ("mat 1 ² \\ 1001 1.0",                    AssertionError),
                        ("mat ² 0 \\ 1001 1.0",                    AssertionError),
                        ("mat 1 0 \"abc \\ 1001 1.0",              AssertionError),
                        ("mat 1 10 \\ 1001 1.0",                   AssertionError),
                        ("mat 1 0 300.0 \\ 1001 1.0",              AssertionError),
                        ("mat 1 0 300.0 g \\ 1001 1.0",            AssertionError),
                        ("mat 1 0 300.0 K 400.0 K \\ 1001 1.0",    AssertionError),
                        ("mat 1 0 K 300.0 K \\ 1001 1.0",          AssertionError),
                        ("mat 1 0 0.0 K \\ 1001 1.0",              AssertionError),
                        ("mat 1 0 0.0 g/cc (wt%) \\ 1001 1.0",     AssertionError),
                        ("mat 1 0 0.0 g/cc \\ 1001 1.0",           AssertionError),
                        ("mat 1 0 \\",                             AssertionError),
                        ("mat 1 0 \\ 1001",                        AssertionError),
                        ("mat 1 0 \\ 99999 1.0",                   AssertionError),
                        ("mat 1 0 \\ ² 1.0",                       AssertionError),
                        ("mat 1 0 \\ 1001 1.0 1001 2.0",           AssertionError)]:
        with pytest.raises(error, match="^line 2:"):
            read("  " + text + "\n")
    with pytest.raises(AssertionError, match="^line 2: unit = g/cm3,"):
        read("  mat 1 0 1.0 g/cm3 300.0 K \\ 1001 1.0\n")

def test_material_temperature_units():
    for temp, unit in [(20.0, "c"), (68.0, "F"), (527.67, "R")]:
        material = Material(temp, {"H1": 1e-3}, temperature_unit=unit)
        assert isclose(material.temperature, 293.15, rel_tol=TOL)

        output = material.write_to_string(prefix="  ")
        expected_output = (f"  mat 1 0 {material.density} g/cc {temp} {unit.upper()} \\\n"
                            "    1001 0.001\n")
        assert output == expected_output

    material = Material(20.0, {"H1": 1e-3}, temperature_unit="C")
    material.temperature = 600.0
    assert material.temperature_unit == "C"
    output = material.write_to_string(prefix="  ")
    expected_output = (f"  mat 1 0 {material.density} g/cc 326.85 C \\\n"
                        "    1001 0.001\n")
    assert output == expected_output

def test_material_percents():
    material = Material(293.15, percents={"H1": 2.0, "O16": 1.0}, percent_unit="at%", density=1.0, name="Water")
    assert isclose(material.number_densities["H1"],  6.687342530e-2, rel_tol=TOL)
    assert isclose(material.number_densities["O16"], 3.343671265e-2, rel_tol=TOL)

    output = material.write_to_string(prefix="  ")
    expected_output = ("  mat 1 0 Water 1.0 g/cc 293.15 K (at%) \\\n"
                       "    1001 2.0\n"
                       "    8016 1.0\n")
    assert output == expected_output

    material = Material(293.15, percents={"H1": 11.19, "O16": 88.81}, percent_unit="WT%", density=1.0, name="Light water")
    assert isclose(material.number_densities["H1"],  6.686453796e-2, rel_tol=TOL)
    assert isclose(material.number_densities["O16"], 3.343727263e-2, rel_tol=TOL)

    output = material.write_to_string(prefix="  ")
    expected_output = ("  mat 1 0 \"Light water\" 1.0 g/cc 293.15 K (wt%) \\\n"
                       "    1001 11.19\n"
                       "    8016 88.81\n")
    assert output == expected_output

def test_material_mix_materials(material, unequal_material):

    policy  = Material.MixPolicy(percent_type='vo', replace_isotope_policy="intersection")
    mixture = Material.mix_materials([material, unequal_material], [0.5, 0.5], policy)

    expected_num_dens = {"U235": 0.5 * material.number_densities["U235"],
                         "C":    0.5 * material.number_densities["C"],
                         "U238": 0.5 * unequal_material.number_densities["U238"],
                         "O16":  0.5 * unequal_material.number_densities["O16"]}
    assert expected_num_dens.keys() == mixture.number_densities.keys()
    for iso, expected in expected_num_dens.items():
        assert isclose(mixture.number_densities.get(iso, 0.0), expected, rel_tol=TOL)

    expected_temp = 0.5 * material.temperature + 0.5 * unequal_material.temperature
    assert isclose(mixture.temperature, expected_temp, rel_tol=TOL)

    expected_density = 0.5 * material.density + 0.5 * unequal_material.density
    assert isclose(mixture.density, expected_density, rel_tol=TOL)

    assert mixture.is_fluid is False
    assert mixture.is_depletable is True
    assert mixture.has_resonance is True
    assert mixture.is_fuel is True
    assert mixture.replace_isotopes == {}

    policy  = Material.MixPolicy(percent_type='wo', replace_isotope_policy="union", temperature=500.0)
    mixture = Material.mix_materials([material, unequal_material], [0.5, 0.5], policy)

    assert expected_num_dens.keys() == mixture.number_densities.keys()
    assert isclose(mixture.temperature, 500.0, rel_tol=TOL)

    inv_densities    = [w / m.density for w, m in zip([0.5, 0.5], [material, unequal_material])]
    vol_fracs        = [inv_rho / sum(inv_densities) for inv_rho in inv_densities]
    expected_density = sum(vf * m.density for vf, m in zip(vol_fracs, [material, unequal_material]))
    assert isclose(mixture.density, expected_density, rel_tol=TOL)
    assert mixture.replace_isotopes == {"C" : "C_in_Graphite"}
