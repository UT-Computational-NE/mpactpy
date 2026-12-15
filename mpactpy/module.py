from __future__ import annotations
from decimal import Decimal
from typing import Dict, List, Any, TypedDict, Tuple, Optional, Collection
from math import isclose

import openmc

from mpactpy.pin import Pin, PinMesh
from mpactpy.comments import Comments, write_line, assert_keys_written, lift_leading
from mpactpy.deck import Card
from mpactpy.material import Material
from mpactpy.utils import list_to_str, unique_instances, is_rectangular, unique, process_parallel_work, \
                          build_material_sharing_map, expand_repeats, to_int


class Module():
    """  Module of an MPACT model

    Parameters
    ----------
    nz : int
        Number of pins along the z-dimension
    pin_map : List[List[Pin]]
        The 2-D array of pin.  This array is extruded
        nz times in the z-direction
    comments : Dict[Optional[int], Comments]
        The comments of each line of the `module` card
        (key: None for the `module` line, else the `pin_map` row index).
        A row's leading comments are written above the `module` line.

    Attributes
    ----------
    nx : int
        Number of pins along the x-dimension
    ny : int
        Number of pins along the y-dimension
    nz : int
        Number of pins along the z-dimension
    pitch : Pitch
        The pitch of the module in each axis direction (keys: 'X', 'Y', 'Z') (cm)
    pin_map : List[List[Pin]]
        The 2-D array of pin.  This array is extruded
        nz times in the z-direction
    pins : List[Pin]
        The unique pins contained in this module
    pinmeshes : List[PinMesh]
        The unique pinmeshes contained in this module
    materials : List[Material]
        The unique materials contained in this module
    comments : Dict[Optional[int], Comments]
        The comments of each line of the `module` card
        (key: None for the `module` line, else the `pin_map` row index).
        A row's leading comments are written above the `module` line.
    """

    class Pitch(TypedDict):
        """ A Typed Dictionary class for Module Pitches
        """
        X: float
        Y: float
        Z: float

    @property
    def nx(self) -> int:
        return len(self.pin_map[0])

    @property
    def ny(self) -> int:
        return len(self.pin_map)

    @property
    def nz(self) -> int:
        return self._nz

    @property
    def pitch(self) -> Pitch:
        return self._pitch

    @property
    def pin_map(self) -> List[List[Pin]]:
        return self._pin_map

    @property
    def pins(self) -> List[Pin]:
        return self._pins

    @property
    def pinmeshes(self) -> List[PinMesh]:
        return self._pinmeshes

    @property
    def materials(self) -> List[Material]:
        return self._materials

    @property
    def comments(self) -> Dict[Optional[int], Comments]:
        return self._comments

    def __init__(self, nz: int, pin_map: List[List[Pin]], comments: Dict[Optional[int], Comments] = None):

        self._cached_hash = None

        assert nz > 0
        assert is_rectangular(pin_map)

        self._nz       = nz
        self._pin_map  = pin_map
        self._comments = dict(comments) if comments else {}

        assert all(isclose(self.pin_map[i][j].pitch['X'], self.pin_map[0][j].pitch['X'])
                   for i in range(self.ny) for j in range(self.nx)), \
            f"pin X pitches = {[[pin.pitch['X'] for pin in row] for row in self.pin_map]}, expected equal within each column"

        assert all(isclose(self.pin_map[i][j].pitch['Y'], self.pin_map[i][0].pitch['Y'])
                   for i in range(self.ny) for j in range(self.nx)), \
            f"pin Y pitches = {[[pin.pitch['Y'] for pin in row] for row in self.pin_map]}, expected equal within each row"

        assert all(isclose(pin.pitch['Z'], self.pin_map[0][0].pitch['Z'])
                   for row in self.pin_map for pin in row), \
            f"pin Z pitches = {[pin.pitch['Z'] for row in self.pin_map for pin in row]}, expected all equal"

        # Sum the same decimal pitches that the pin meshes describe in the deck.
        x_pitch = sum(Decimal(str(pin.pitch['X'])) for pin in self.pin_map[0])
        y_pitch = sum(Decimal(str(row[0].pitch['Y'])) for row in self.pin_map)
        z_pitch = Decimal(str(self.pin_map[0][0].pitch['Z'])) * self.nz
        self._pitch = {'X': float(x_pitch), 'Y': float(y_pitch), 'Z': float(z_pitch)}

        self._pins      = unique([pin for row in self.pin_map for pin in row])
        self._pinmeshes = unique([pin.pinmesh for pin in self.pins])
        self._materials = unique_instances([material for pin in self.pins for material in pin.unique_materials])


    def __eq__(self, other: Any) -> bool:
        if self is other:
            return True
        return (isinstance(other, Module)     and
                self.nz      == other.nz      and
                self.pin_map == other.pin_map
               )

    def __hash__(self) -> int:
        if self._cached_hash is None:
            self._cached_hash = hash((self.nz, tuple(tuple(row) for row in self.pin_map)))
        return self._cached_hash

    def __getstate__(self) -> Dict[str, Any]:
        # String hashes differ between processes, so a cached hash must not be pickled
        return {**self.__dict__, "_cached_hash": None}

    def write_to_string(self,
                        prefix: str = "",
                        pin_mpact_ids: Dict[Pin, int] = None,
                        module_mpact_ids: Dict[Module, int] = None) -> str:
        """ Method for writing a module to a string

        Parameter
        ---------
        prefix : str
            A prefix with which to start each line of the written output string
        pin_mpact_ids : Dict[Pin, int]
            A collection of Pins and their corresponding MPACT IDs
        module_mpact_ids : Dict[Pin, int]
            A collection of Modules and their corresponding MPACT IDs

        Returns
        -------
        str
            The string that represents the module
        """

        assert_keys_written(self.comments, range(self.ny))

        if pin_mpact_ids is None:
            pins = unique(pin for row in self.pin_map for pin in row)
            pin_mpact_ids = {pin: i+1 for i, pin in enumerate(pins)}

        module_id = 1 if module_mpact_ids is None else module_mpact_ids[self]

        id_length = max(len(str(pin_mpact_ids[pin])) for row in self.pin_map for pin in row)

        comments = lift_leading(self.comments)
        string   = write_line(prefix, f"module {module_id} {self.nx} {self.ny} {self.nz}", comments.get(None))
        for i, row in enumerate(self.pin_map):
            pins = [pin_mpact_ids[pin] for pin in row]
            string += write_line(prefix + prefix, list_to_str(pins, id_length), comments.get(i))
        return string

    @staticmethod
    def from_card(card: Card, pins: Dict[str, Pin]) -> Tuple[str, Module]:
        """ Method for reading a module from a `module` card of an MPACT input deck, the inverse of write_to_string

        As MPACT reads the card, the rows must be on the ny lines directly below the `module` line.
        The comments of the `module` line are keyed by None, and those of each row by the row index.

        Parameters
        ----------
        card : Card
            The `module` card, as split by split_deck
        pins : Dict[str, Pin]
            The pins read so far, keyed by name in upper case, since MPACT input is not case sensitive

        Returns
        -------
        Tuple[str, Module]
            The module name, as written, and the module
        """

        number, header = card.number, expand_repeats(card.lines[0].tokens, card.number)
        assert header[0].lower() == "module", f"line {number}: expected module, found {header[0]}"
        if len(header) == 6 and header[5].upper() in ("FULL", "NE", "NW", "SE", "SW"):
            raise NotImplementedError(f"line {number}: the <modsym> input {header[5]} is not supported")
        assert len(header) == 5, f"line {number}: inputs = {header[1:]}, expected <module_name> <nx> <ny> <nz>"
        name       = header[1]
        nx, ny, nz = (to_int(token, number) for token in header[2:])
        assert min(nx, ny, nz) > 0, f"line {number}: nx ny nz = {[nx, ny, nz]}, expected positive integers"
        assert len(card.lines) - 1 == ny, f"line {number}: module {name}: {len(card.lines) - 1} rows, expected {ny}"

        pin_map = []
        for i, line in enumerate(card.lines[1:]):
            assert line.number == number + i + 1, \
                f"line {line.number}: module {name}: expected row {i + 1} on line {number + i + 1}, " \
                f"with no comment-only or blank line above it"
            names = expand_repeats(line.tokens, line.number)
            assert len(names) == nx, f"line {line.number}: module {name}: {len(names)} pins, expected {nx}"
            for pin in names:
                assert pin.upper() in pins, f"line {line.number}: module {name}: pin {pin} is not defined"
            pin_map.append([pins[pin.upper()] for pin in names])

        comments = {key: line.comments for key, line in zip([None, *range(ny)], card.lines) if line.comments != Comments()}
        try:
            module = Module(nz, pin_map, comments)
        except AssertionError as error:
            raise AssertionError(f"line {number}: module {name}: {error}") from error
        return name, module


    def get_axial_slice(self, start_pos: float, stop_pos: float) -> Module:
        """ Method for creating a new Module from an axial slice of this Module

        Parameters
        ----------
        start_pos : float
            The starting axial position of the slice
        stop_pos : float
            The stopping axial position of the slice

        Returns
        -------
        Module
            The new Module created from the axial slice
        """

        assert stop_pos > start_pos

        if stop_pos  <= 0.              or isclose(stop_pos,  0.) or \
           start_pos >= self.pitch["Z"] or isclose(start_pos, self.pitch["Z"]):
            return None

        start_pos = max(0,               start_pos)
        stop_pos  = min(self.pitch["Z"], stop_pos)

        pin_map = []
        for row in self.pin_map:
            pin_map.append([])
            for pin in row:
                stack = None
                for z in range(self.nz):
                    z0 = z * pin.pitch["Z"]
                    pin_slice = pin.get_axial_slice(start_pos-z0, stop_pos-z0)
                    if pin_slice:
                        stack = stack.axial_merge(pin_slice) if stack else pin_slice
                pin_map[-1].append(stack)

        return Module(1, pin_map)


    def with_height(self, height: float) -> Module:
        """ Method for changing the height of 2D Modules

        Parameters
        ----------
        height : float
            The height of the new 2D module

        Returns
        -------
        Module
            The new module with the new height
        """

        assert self.nz == 1, f"nz = {self.nz}, Module must be strictly 2D"

        return Module(1, [[pin.with_height(height) for pin in row]
                      for row in self.pin_map])


    OverlayMask = Dict[Pin, Optional[Pin.OverlayMask]]

    def has_overlay_work(self, include_only: Optional[OverlayMask] = None) -> bool:
        """Check if this module has actual overlay work to do based on the include mask.

        Parameters
        ----------
        include_only : Optional[OverlayMask]
            The dictionary of pins and their masks to include for this module

        Returns
        -------
        bool
            True if module has overlay work to do, False otherwise
        """
        if include_only is None:
            # No mask means include all pins in this module
            return True

        # Check if module contains any pins that have overlay work to do
        for pin in self.pins:
            if pin in include_only:
                if pin.has_overlay_work(include_only[pin]):
                    return True

        return False

    def overlay(self,
                geometry:       openmc.Geometry,
                offset:         Tuple[float, float, float] = (0.0, 0.0, 0.0),
                include_only:   Optional[OverlayMask] = None,
                overlay_policy: PinMesh.OverlayPolicy = PinMesh.OverlayPolicy(),
                material_cache: Optional[Dict[int, Material]] = None) -> Module:
        """ A method for overlaying an OpenMC geometry over top an MPACTPy Module

        Parameters
        ----------
        geometry : openmc.Geometry
            The OpenMC Geometry to be mapped onto the MPACTPy Module
        offset : Tuple(float, float, float)
            Offset of the OpenMC geometry's lower-left corner relative to the
            MPACT Module lower-left. Default is (0.0, 0.0, 0.0)
        include_only : Optional[OverlayMask]
            Specifies which MPACT elements should be considered during overlay.
            If None, all elements are included.
        overlay_policy : OverlayPolicy
            A configuration object specifying how a mesh overlay should be done.
        material_cache : Optional[Dict[int, Material]]
            Cache of converted MPACT materials keyed by OpenMC material ID. If not
            provided, a cache is built from the OpenMC geometry.

        Returns
        -------
        Module
            A new MPACTPy Module which is a copy of the original,
            but with the OpenMC Geometry overlaid on top.
        """

        material_cache = material_cache if material_cache is not None else overlay_policy.build_material_cache(geometry)

        include_only: Module.OverlayMask = include_only if include_only else \
                                           {pin: None for row in self.pin_map for pin in row}

        x0, y0, z0 = offset

        # Collect all pin work to be done
        pin_work = []
        y = y0 + self.pitch['Y']
        for i, row in enumerate(self.pin_map):
            x = x0
            y -= row[0].pitch['Y']
            for j, pin in enumerate(row):
                if pin in include_only:
                    if pin.has_overlay_work(include_only[pin]):
                        pin_work.append((pin, (x, y, z0), include_only[pin], i, j))
                x += pin.pitch['X']

        # Determine parallelization
        num_pins         = len(pin_work)
        num_module_procs = min(num_pins, overlay_policy.num_procs)
        child_policy     = overlay_policy.allocate_processes(num_pins)

        # Process pins
        overlaid_pins = process_parallel_work(pin_work,
                                              self._process_pin_chunk,
                                              num_module_procs,
                                              geometry,
                                              child_policy,
                                              material_cache,
                                              instances = self.materials + list(material_cache.values()))

        # Reconstruct the pin map with overlaid pins
        new_pin_map = [row[:] for row in self.pin_map]
        for (_, _, _, i, j), overlaid in zip(pin_work, overlaid_pins):
            new_pin_map[i][j] = overlaid

        share = {material: material for material in material_cache.values()}
        return Module(1, new_pin_map).with_shared_materials(share, keep=self.materials)

    def with_shared_materials(self, share: Optional[Dict[Material, Material]] = None,
                              exclude: Optional[Collection[Material]] = None,
                              keep: Optional[Collection[Material]] = None) -> Module:
        """ Method for rebuilding this Module so that materials with equal values and MPACT specifications are one instance

        Parameters
        ----------
        share : Optional[Dict[Material, Material]]
            The instance kept for each equivalent material. Missing materials are added.
            If omitted, a new mapping is used for this operation.
        exclude : Optional[Collection[Material]]
            Materials equal to any entry retain their existing instances, even if
            an equivalent material is already in share. Defaults to no exclusions.
        keep : Optional[Collection[Material]]
            Material objects matched by identity that retain their existing instances.
            Equal but different objects are still eligible for sharing unless excluded.
            Use a list to retain multiple equal instances. Defaults to keeping none.

        Returns
        -------
        Module
            The rebuilt Module
        """

        replacements = build_material_sharing_map(self.materials, share, exclude, keep)
        return self._with_materials(replacements)

    def _with_materials(self, replacements: Dict[int, Material]) -> Module:
        """Rebuild this module's pins using the resolved material-instance mapping."""
        # Child rebuilding methods are internal to this hierarchy traversal.
        # pylint: disable-next=protected-access
        return Module(self.nz, [[pin._with_materials(replacements) for pin in row] for row in self.pin_map])

    @staticmethod
    def _process_pin_chunk(pin_chunk, geometry, child_policy, material_cache):
        """Process a chunk of pins in a single worker process.

        Parameters
        ----------
        pin_chunk : List[Tuple[Pin, Tuple[float, float, float], Optional[Pin.OverlayMask], int, int]]
            A list of pin work items to process, where each item contains:
            - pin: The MPACTPy Pin to overlay
            - offset_pos: (x, y, z) offset coordinates for the pin
            - include_mask: Optional mask specifying which elements to include
            - i, j: Pin position indices in the module map
        geometry : openmc.Geometry
            The OpenMC Geometry to be overlaid onto the pins
        child_policy : PinMesh.OverlayPolicy
            Policy object specifying overlay method and process allocation for
            child operations within each pin
        material_cache : Dict[int, Material]
            Cache of converted MPACT materials keyed by OpenMC material ID.

        Returns
        -------
        List[Pin]
            A list of overlaid Pin objects corresponding to the input chunk,
            maintaining the same order as the input chunk
        """
        overlaid_pins = []
        for pin, offset_pos, include_mask, _, _ in pin_chunk:
            overlaid = Module._overlay_pin_worker(pin, offset_pos, include_mask, geometry, child_policy, material_cache)
            overlaid_pins.append(overlaid)
        return overlaid_pins

    @staticmethod
    def _overlay_pin_worker(pin:            Pin,
                            offset:         Tuple[float, float, float],
                            include_mask:   Optional[Pin.OverlayMask],
                            geometry:       openmc.Geometry,
                            overlay_policy: PinMesh.OverlayPolicy,
                            material_cache: Dict[int, Material]) -> Pin:
        """Worker function for parallel pin overlay processing.

        Parameters
        ----------
        pin : Pin
            The MPACTPy Pin to overlay with the OpenMC geometry.
        offset : Tuple[float, float, float]
            The (x, y, z) offset coordinates for the OpenMC geometry relative to
            the pin's lower-left corner.
        include_mask : Optional[Pin.OverlayMask]
            Optional mask specifying which elements within the pin should be
            included in the overlay operation. If None, all pin elements are included.
        geometry : openmc.Geometry
            The OpenMC Geometry to be overlaid onto the pin.
        overlay_policy : PinMesh.OverlayPolicy
            Configuration object specifying overlay method, sampling parameters,
            and process allocation for cascading parallelization.
        material_cache : Dict[int, Material]
            Cache of converted MPACT materials keyed by OpenMC material ID.

        Returns
        -------
        Pin
            A new Pin instance with the OpenMC geometry overlaid.
        """
        return pin.overlay(geometry, offset, include_mask, overlay_policy, material_cache)
