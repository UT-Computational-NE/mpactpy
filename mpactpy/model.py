from __future__ import annotations
from typing import List, Dict, Any, Optional, Union, Tuple, Callable, Set, Iterable
from dataclasses import dataclass, field
from collections import Counter
from datetime import date
import re
import warnings

from mpactpy.comments import Comments, write_line, join_comments
from mpactpy.material import Material
from mpactpy.pinmesh import pinmesh_from_card
from mpactpy.pin import Pin
from mpactpy.module import Module
from mpactpy.lattice import Lattice
from mpactpy.assembly import Assembly
from mpactpy.core import Core
from mpactpy.deck import Block, Card, split_deck, read_caseid
from mpactpy.key_value_block import KeyValueBlock
from mpactpy.utils import list_to_str
from mpactpy.version import __version__


Settings = Union[KeyValueBlock, Dict[str, str]]

# The lines of a deck that hold comments of the model itself, and the blocks whose trailing comments it keeps
COMMENT_LINES  = ("CASEID", "MATERIAL", "GEOM", "mod_dim")
TRAILING_LINES = ("CASEID", "MATERIAL", "GEOM")

# An element of a deck that was read: its card keyword or block name, and its ID in the deck
# (the STATE block's number, from 1; None for other blocks, mod_dim, core, crd_bank and crd_specs)
ElementID = Tuple[str, Optional[str]]

# The comment the writer can add at the top of a deck, without the leading '!'
HEADER_PATTERN = r" Modified by MPACTPy \S+ on \d{4}-\d{2}-\d{2}"


class Model():
    """ An input writer for MPACT

    It should noted that MPACT Model does not allow for repeated geometry
    element definitions.  This means that redudant geometry elements
    (i.e. geometry elements that are identical to some previously defined geometry
    element in all features except ID) are purged.

    Settings may be given as a KeyValueBlock or a dictionary, and are stored as
    KeyValueBlocks.  XSEC and OPTION dictionaries are written with their keys sorted.

    Parameters
    ----------
    states : List[Settings]
        The model states
    core : Core
        The model core
    xsec_settings : Settings
        The model cross-section settings
    options : Settings
        The model options
    trans : Optional[Settings]
        The model transient settings (optional)
    caseid : Optional[str]
        The case name (optional)
    description : Optional[str]
        The case description (optional)
    comments : Dict[str, Comments]
        The comments of the CASEID, MATERIAL and GEOM lines and of the mod_dim card, keyed by
        "CASEID", "MATERIAL", "GEOM" and "mod_dim".  The MATERIAL and GEOM lines have no
        leading comments, since those would be read as comments of the block above.
    trailing : Dict[str, List[str]]
        The comment-only lines after the last line of the CASEID, MATERIAL and GEOM blocks,
        keyed by block name

    Attributes
    ----------
    states : List[KeyValueBlock]
        The model states
    core : Core
        The model core
    xsec_settings : KeyValueBlock
        The model cross-section settings
    options : KeyValueBlock
        The model options
    trans : Optional[KeyValueBlock]
        The model transient settings
    caseid : Optional[str]
        The case name
    description : Optional[str]
        The case description
    comments : Dict[str, Comments]
        The comments of the CASEID, MATERIAL and GEOM lines and of the mod_dim card
    trailing : Dict[str, List[str]]
        The comment-only lines after the last line of the CASEID, MATERIAL and GEOM blocks
    """

    @dataclass(frozen=True)
    class Report():
        """ A dataclass for what a written deck lost or changed of the deck the model was read from

        Attributes
        ----------
        dropped_comments : List[Tuple[ElementID, str]]
            The comments of the read deck of which the written deck holds fewer copies, with the element
            each belonged to
        changed : List[ElementID]
            The written elements whose contents changed since the deck was read
        removed : List[ElementID]
            The elements of the read deck that are not written
        """

        dropped_comments: List[Tuple[ElementID, str]] = field(default_factory=list)
        changed:          List[ElementID]             = field(default_factory=list)
        removed:          List[ElementID]             = field(default_factory=list)

    @property
    def states(self) -> List[KeyValueBlock]:
        return self._states

    @property
    def core(self) -> Core:
        return self._core

    @property
    def xsec_settings(self) -> KeyValueBlock:
        return self._xsec_settings

    @property
    def options(self) -> KeyValueBlock:
        return self._options

    @property
    def trans(self) -> Optional[KeyValueBlock]:
        return self._trans

    @property
    def caseid(self) -> Optional[str]:
        return self._caseid

    @property
    def description(self) -> Optional[str]:
        return self._description

    @property
    def comments(self) -> Dict[str, Comments]:
        return self._comments

    @property
    def trailing(self) -> Dict[str, List[str]]:
        return self._trailing


    def __init__(self,
                 core          : Core,
                 states        : List[Settings],
                 xsec_settings : Settings,
                 options       : Settings,
                 trans         : Optional[Settings] = None,
                 caseid        : Optional[str] = None,
                 description   : Optional[str] = None,
                 comments      : Dict[str, Comments] = None,
                 trailing      : Dict[str, List[str]] = None
    ):
        self._core          = core
        self._states        = [self._as_block(state, "STATE") for state in states]
        self._xsec_settings = self._as_block(xsec_settings, "XSEC",   sort_keys=True)
        self._options       = self._as_block(options,       "OPTION", sort_keys=True)
        self._trans         = None if trans is None else self._as_block(trans, "TRANS")
        self._caseid        = caseid
        self._description   = description
        self._comments      = dict(comments) if comments else {}
        self._trailing      = {name: list(lines) for name, lines in trailing.items()} if trailing else {}
        self._read: List[Tuple[ElementID, Any, Optional[str], Optional[int], List[str]]] = []

    def __eq__(self, other: Any) -> bool:
        if self is other:
            return True
        return (isinstance(other, Model)                  and
                self.core          == other.core          and
                self.states        == other.states        and
                self.xsec_settings == other.xsec_settings and
                self.options       == other.options       and
                self.trans         == other.trans         and
                self.caseid        == other.caseid        and
                self.description   == other.description
               )

    def __hash__(self) -> int:
        return hash((self.core,
                    tuple(self.states),
                    self.xsec_settings,
                    self.options,
                    self.trans,
                    self.caseid,
                    self.description))

    def write_to_string(self, caseid: Optional[str] = None, indent: int = 2,
                        report: bool = False, header: bool = False) -> Union[str, Tuple[str, Report]]:
        """ Writes an MPACT input file of the model

        Parameters
        ----------
        caseid : Optional[str]
            The CASEID of this input (default: the model's caseid)
        indent : int
            The length of line indentations
        report : bool
            Whether to also return what the written deck lost or changed of the deck the model was read from
        header : bool
            Whether to start the deck with a '! Modified by MPACTPy <version> on <date>' comment,
            which replaces any such comment the model was read with

        Returns
        -------
        Union[str, Tuple[str, Report]]
            The MPACT input file as a string, and the report if requested
        """

        caseid = self.caseid if caseid is None else caseid
        assert caseid is not None, "caseid = None, expected a caseid on the model or as an argument"
        assert indent > 0
        assert all(key in COMMENT_LINES for key in self.comments), \
            f"comments keys = {list(self.comments)}, expected keys in {COMMENT_LINES}"
        assert all(key in TRAILING_LINES for key in self.trailing), \
            f"trailing keys = {list(self.trailing)}, expected keys in {TRAILING_LINES}"
        assert all(not self.comments[name].leading for name in ("MATERIAL", "GEOM") if name in self.comments), \
            f"comments = {self.comments}, expected no leading comments on MATERIAL or GEOM"

        material_ids = {id(material): i+1 for i, material  in enumerate(self.core.materials)}
        pinmesh_ids  = {pinmesh:      i+1 for i, pinmesh   in enumerate(self.core.pinmeshes)}
        pin_ids      = {pin:          i+1 for i, pin       in enumerate(self.core.pins)}
        module_ids   = {module:       i+1 for i, module    in enumerate(self.core.modules)}
        lattice_ids  = {lattice:      i+1 for i, lattice   in enumerate(self.core.lattices)}
        assembly_ids = {assembly:     i+1 for i, assembly  in enumerate(self.core.assemblies)}

        prefix = "".ljust(indent)

        def write_trailing(name: str) -> str:
            return "".join(prefix + f"!{text}\n" for text in self.trailing.get(name, []))

        # The comments above CASEID are indented, since MPACT doesn't allow a ! in the first column of the deck
        caseid_comments = self.comments.get("CASEID", Comments())
        leading = [text for text in caseid_comments.leading if not (header and re.fullmatch(HEADER_PATTERN, text))]
        if header:
            leading = [f" Modified by MPACTPy {__version__} on {date.today().isoformat()}"] + leading
        string  = "".join(prefix + f"!{text}\n" for text in leading)
        line    = f"CASEID {caseid}" + ("" if self.description is None else f' "{self.description}"')
        string += write_line("", line, Comments([], caseid_comments.inline))
        string += write_trailing("CASEID") + "\n"

        string += write_line("", "MATERIAL", self.comments.get("MATERIAL"))
        for material in self.core.materials:
            string += material.write_to_string(prefix, material_ids)
        string += write_trailing("MATERIAL") + "\n"

        for state in self.states:
            string += state.write_to_string(prefix)
        string += "\n"

        if self.trans is not None:
            string += self.trans.write_to_string(prefix) + "\n"

        string += write_line("", "GEOM", self.comments.get("GEOM"))
        mod_dim = self.core.mod_dim
        dimensions = [mod_dim['X'], mod_dim['Y'], *mod_dim['Z']]
        string += write_line(prefix, f"mod_dim {list_to_str(dimensions, rel_tol=None)}", self.comments.get("mod_dim"))
        string += "\n"

        for pinmesh in self.core.pinmeshes:
            string += pinmesh.write_to_string(prefix, pinmesh_ids)
        string += "\n"

        for pin in self.core.pins:
            string += pin.write_to_string(prefix, material_ids, pinmesh_ids, pin_ids)
        string += "\n"

        for module in self.core.modules:
            string += module.write_to_string(prefix, pin_ids, module_ids)
        string += "\n"

        for lattice in self.core.lattices:
            string += lattice.write_to_string(prefix, module_ids, lattice_ids)
        string += "\n"

        for assembly in self.core.assemblies:
            string += assembly.write_to_string(prefix, lattice_ids, assembly_ids)
        string += "\n"

        string += self.core.write_to_string(prefix, assembly_ids)
        if self.core.crd_specs is not None:
            string += self.core.crd_specs.write_to_string(prefix, material_ids)
        string += write_trailing("GEOM") + "\n"

        string += self.xsec_settings.write_to_string(prefix) + "\n"

        string += self.options.write_to_string(prefix) + "\n"

        return (string, self._report(string)) if report else string

    def _report(self, string: str) -> Report:
        core    = self.core
        written = {id(element) for element in [*core.materials, *core.pinmeshes, *core.pins, *core.modules, *core.lattices,
                                               *core.assemblies, core, core.crd_specs, *self.states, self.xsec_settings,
                                               self.options, self.trans]}
        texts   = Counter(comment for line in string.splitlines() for _, bang, comment in [line.partition("!")] if bang)

        # The written copies of a text go first to the read elements that still hold it, then in deck order
        pending = []
        for key, element, attribute, _, read_texts in self._read:
            held = Counter(self._current_texts(element, attribute) if element is None or id(element) in written else [])
            for text in read_texts:
                if held[text] > 0 and texts[text] > 0:
                    held[text]  -= 1
                    texts[text] -= 1
                else:
                    pending.append((key, text))
        dropped = []
        for key, text in pending:
            if texts[text] > 0:
                texts[text] -= 1
            else:
                dropped.append((key, text))
        changed = [key for key, element, _, read_hash, _ in self._read
                   if element is not None and id(element) in written and hash(element) != read_hash]
        removed = [key for key, element, _, _, _ in self._read if element is not None and id(element) not in written]
        return Model.Report(dropped, changed, removed)

    def replace(self, **changes: Any) -> Model:
        """ Method for creating a model with some of this model's inputs replaced, which keeps the record
        of the deck this model was read from.  The inputs not replaced are shared with this model.

        Parameters
        ----------
        changes : Any
            The inputs to replace, by constructor parameter name

        Returns
        -------
        Model
            The new model
        """

        inputs = {"core": self.core, "states": self.states, "xsec_settings": self.xsec_settings, "options": self.options,
                  "trans": self.trans, "caseid": self.caseid, "description": self.description,
                  "comments": self.comments, "trailing": self.trailing}
        model = Model(**(inputs | changes))
        # pylint: disable-next=protected-access
        model._read = self._read
        return model

    def _current_texts(self, element: Any, attribute: Optional[str]) -> List[str]:
        if element is None:
            return Model._texts([self.comments.get(attribute, Comments())]) + self.trailing.get(attribute, [])
        return Model._comment_texts(element, attribute)

    @staticmethod
    def _comment_texts(element: Any, attribute: Optional[str]) -> List[str]:
        if attribute is None:
            return [entry.value if entry.keyword is None else entry.comment for entry in element.entries
                    if entry.keyword is None or entry.comment is not None]
        return Model._texts(getattr(element, attribute).values())

    @staticmethod
    def _texts(lines: Iterable[Comments]) -> List[str]:
        return [text for line in lines for text in line.leading + ([] if line.inline is None else [line.inline])]

    @staticmethod
    def _as_block(settings: Settings, name: str, sort_keys: bool = False) -> KeyValueBlock:
        if isinstance(settings, KeyValueBlock):
            assert settings.name.upper() == name, f"settings.name = {settings.name}, expected {name}"
            return settings
        items = sorted(settings.items()) if sort_keys else settings.items()
        return KeyValueBlock.from_dict(name, dict(items))

    def write(self, path: str, caseid: Optional[str] = None, indent: int = 2,
              report: bool = False, header: bool = False) -> Optional[Report]:
        """ Writes an MPACT input file of the model to a file

        Parameters
        ----------
        path : str
            The path of the file to write
        caseid : Optional[str]
            The CASEID of this input (default: the model's caseid)
        indent : int
            The length of line indentations
        report : bool
            Whether to return what the written deck lost or changed of the deck the model was read from
        header : bool
            Whether to start the deck with a '! Modified by MPACTPy <version> on <date>' comment

        Returns
        -------
        Optional[Report]
            The report, if requested
        """

        output         = self.write_to_string(caseid, indent, report, header)
        string, result = output if report else (output, None)
        with open(path, "w", encoding="utf-8") as file:
            file.write(string)
        return result

    @staticmethod
    def read(path: str) -> Model:
        """ Function for reading an MPACT input file into a model

        Parameters
        ----------
        path : str
            The path of the MPACT input file

        Returns
        -------
        Model
            The model read from the file
        """

        with open(path, encoding="utf-8") as file:
            return Model.read_from_string(file.read())

    @staticmethod
    def read_from_string(string_to_read: str) -> Model:
        """ Function for reading an MPACT input file from a string into a model

        Definitions that are never placed in the core are dropped, with a warning.

        Parameters
        ----------
        string_to_read : str
            string representing the mpact input file to be read

        Returns
        -------
            The MPACTModel created from the input file string
        """

        deck                     = split_deck(string_to_read)
        blocks: Dict[str, Block] = {}
        states: List[Block]      = []
        for block in deck:
            name = block.name.upper()
            if name == "STATE":
                states.append(block)
                continue
            if name not in ("CASEID", "MATERIAL", "GEOM", "XSEC", "OPTION", "TRANS"):
                raise NotImplementedError(f"line {block.line.number}: the {block.name} block is not supported")
            assert name not in blocks, f"line {block.line.number}: {block.name} block is already defined"
            blocks[name] = block
        missing = [name for name in ("CASEID", "MATERIAL", "GEOM") if name not in blocks]
        assert not missing, f"blocks {missing} not found, expected CASEID, MATERIAL and GEOM blocks"

        # The comments above the deck's first block are kept above CASEID, which is written first
        first          = deck[0].line
        header         = first.comments.leading
        first.comments = Comments([], first.comments.inline)

        definitions: Dict[ElementID, Tuple[Any, int]] = {}
        materials = {}
        for card in blocks["MATERIAL"].cards:
            mpact_id, material = Material.from_card(card)
            assert mpact_id not in materials, f"line {card.number}: mat {mpact_id} is already defined"
            materials[mpact_id] = material
            definitions[("mat", str(mpact_id))] = (material, card.number)

        cards: Dict[str, List[Card]] = {}
        for card in blocks["GEOM"].cards:
            keyword = card.keyword.lower()
            if keyword not in ("mod_dim", "pinmesh", "pin", "module", "lattice", "assembly", "core", "crd_bank", "crd_specs"):
                raise NotImplementedError(f"line {card.number}: the {card.keyword} input is not supported")
            assert keyword in ("pinmesh", "pin", "module", "lattice", "assembly") or keyword not in cards, \
                f"line {card.number}: {card.keyword} is already defined"
            cards.setdefault(keyword, []).append(card)
        number = blocks["GEOM"].line.number
        assert "mod_dim" in cards, f"line {number}: expected a mod_dim card"
        assert "core"    in cards, f"line {number}: expected a core card"

        def read_cards(keyword: str, from_card: Callable[[Card], Tuple[str, Any]]) -> Dict[str, Any]:
            elements = {}
            for card in cards.get(keyword, []):
                name, element = from_card(card)
                assert name.upper() not in elements, f"line {card.number}: {keyword} {name} is already defined"
                elements[name.upper()]       = element
                definitions[(keyword, name)] = (element, card.number)
            return elements

        pinmeshes  = read_cards("pinmesh",  pinmesh_from_card)
        pins       = read_cards("pin",      lambda card: Pin.from_card(card, pinmeshes, materials))
        modules    = read_cards("module",   lambda card: Module.from_card(card, pins))
        lattices   = read_cards("lattice",  lambda card: Lattice.from_card(card, modules))
        assemblies = read_cards("assembly", lambda card: Assembly.from_card(card, lattices))
        crd_specs  = Core.CrdSpecs.from_card(cards["crd_specs"][0], materials) if "crd_specs" in cards else None
        core       = Core.from_card(cards["core"][0], cards["mod_dim"][0], assemblies,
                                    cards["crd_bank"][0] if "crd_bank" in cards else None, crd_specs)

        placed = Model._placed(core)
        unused = [f"{keyword} {name}" for (keyword, name), (element, _) in definitions.items() if id(element) not in placed]
        if unused:
            warnings.warn(f"Unused definitions are dropped: {', '.join(unused)}")

        caseid, description = read_caseid(blocks["CASEID"])
        mod_dim  = join_comments([line.comments for line in cards["mod_dim"][0].lines]).get(None, Comments())
        lines    = {"CASEID":   Comments(header, blocks["CASEID"].line.comments.inline),
                    "MATERIAL": Comments([], blocks["MATERIAL"].line.comments.inline),
                    "GEOM":     Comments([], blocks["GEOM"].line.comments.inline),
                    "mod_dim":  mod_dim}
        comments = {name: line for name, line in lines.items() if line != Comments()}
        trailing = {name: blocks[name].trailing for name in TRAILING_LINES if blocks[name].trailing}

        model = Model(core, [KeyValueBlock.from_block(block) for block in states],
                      KeyValueBlock.from_block(blocks["XSEC"])   if "XSEC"   in blocks else {},
                      KeyValueBlock.from_block(blocks["OPTION"]) if "OPTION" in blocks else {},
                      KeyValueBlock.from_block(blocks["TRANS"])  if "TRANS"  in blocks else None,
                      caseid, description, comments, trailing)

        # The record of each element (None for a line of the model itself) and its comments, in deck order
        records  = [(number, key, element, "comments") for key, (element, number) in definitions.items()]
        records += [(cards["core"][0].number, ("core", None), core, "comments")]
        if core.crd_bank is not None:
            records.append((cards["crd_bank"][0].number, ("crd_bank", None), core, "crd_bank_comments"))
        if crd_specs is not None:
            records.append((cards["crd_specs"][0].number, ("crd_specs", None), crd_specs, "comments"))
        records += [(block.line.number, ("STATE", str(i)), state, None)
                    for i, (block, state) in enumerate(zip(states, model.states), start=1)]
        records += [(blocks[name].line.number, (name, None), block, None)
                    for name, block in [("XSEC", model.xsec_settings), ("OPTION", model.options), ("TRANS", model.trans)]
                    if name in blocks]
        records += [(number, (name, None), None, name) for name, number in [("CASEID", 0),
                                                                           ("MATERIAL", blocks["MATERIAL"].line.number),
                                                                           ("GEOM", blocks["GEOM"].line.number),
                                                                           ("mod_dim", cards["mod_dim"][0].number)]]
        # pylint: disable-next=protected-access
        model._read = [(key, element, attribute, None if element is None else hash(element),
                        model._current_texts(element, attribute))  # pylint: disable=protected-access
                       for _, key, element, attribute in sorted(records, key=lambda record: record[0])]
        return model

    @staticmethod
    def _placed(core: Core) -> Set[int]:
        assemblies = {id(a): a for row in core.assembly_map for a in row if a}.values()
        lattices   = {id(l): l for a in assemblies for l in a.lattice_map}.values()
        modules    = {id(m): m for l in lattices for row in l.module_map for m in row}.values()
        pins       = {id(p): p for m in modules for row in m.pin_map for p in row}.values()
        materials  = [m for p in pins for m in p.materials] + (core.crd_specs.materials if core.crd_specs else [])
        return {id(element) for element in [*assemblies, *lattices, *modules, *pins, *(p.pinmesh for p in pins), *materials]}
