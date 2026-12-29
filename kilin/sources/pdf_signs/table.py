"""List the signs that PDFs lose or name wrongly.

A PDF does not always say which sign a character is. Some say nothing, so a
minus gets lost: "r = -0.39" becomes "r = 0.39". Others say something else,
because their publisher uses fonts in which "2" looks like a minus and "4" like
">". This table tells what such characters show.

It has data only. ``docs/pdf_signs.md`` explains how a sign is found and how
to add one: mostly a line in ``FONTS`` or a name in ``NAMES``.

Key Features
------------

- **What the page shows**

    An entry gives the printed sign for what the PDF says.

- **Where it was seen**

    An entry names a paper and a page, or a public description of the font,
    so that it can be checked again.

Module Structure
----------------

- ``Font`` and ``Names``

    The two kinds of entries.

- ``FONTS``

    Fonts whose characters are not what the PDF says.

- ``TEX_SYMBOLS``, ``TEX_LETTERS``, ``TEX_LARGE``

    The signs in the three kinds of TeX's fonts for formulas, which some
    publishers use under other names.

- ``NAMES``

    Names of signs that Adobe's list of names does not have.

- ``SIZES``

    Endings of such names that only tell a size.

- ``WRONG_TEXTS``

    Texts that do not belong to the names for which PDFs give them.

- ``CHARACTERS``

    What to write for some characters in every font.

Notes
-----
A sign is written with the character that Adobe's list has for it, such as
U+00B5 for the micro sign. So the same sign is the same character, whether it
comes from this table or from its name in a PDF. Letters that a font draws as
one sign are written as letters, so that a word is found. An empty text is a
character that has none of its own: a part of a large bracket, the bar over a
root, or an accent that is printed over a letter.

Examples
--------
>>> from kilin.sources.pdf_signs.table import FONTS
>>> next(font.signs["4"] for font in FONTS if font.name == "AdvPi1")
'>'

"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Final

__all__ = [
    "CHARACTERS", "FONTS", "Font", "NAMES", "Names", "SIZES", "TEX_LARGE",
    "TEX_LETTERS", "TEX_SYMBOLS", "WRONG_TEXTS",
]


@dataclass(frozen=True, slots=True)
class Font:
    """What the characters of a font show.

    Attributes
    ----------
    name: str
        Name of the font in the PDF, without the letters of a subset
        ("ABCDEF+") and without a style ("-Bold", ",Italic" or ".B").
    signs: Mapping[str, str]
        For what the PDF says, the sign that the page shows. The PDF says a
        sign, or a name that Adobe's list does not have, such as "C211".
    seen: str
        Where it can be checked: a paper and a page of its PDF, or a public
        description of the font.
    layout: str, optional
        Signs of the font in the order of their numbers, for all that is not
        in ``signs``. A space is a character without a text. Defaults to
        none.

    """

    name: str
    signs: Mapping[str, str]
    seen: str = field(repr=False)
    layout: str = ""


@dataclass(frozen=True, slots=True)
class Names:
    """Names of signs that Adobe's list does not have.

    Attributes
    ----------
    signs: Mapping[str, str]
        The sign for each name.
    seen: str
        Where it can be checked, as for a font.

    """

    signs: Mapping[str, str]
    seen: str = field(repr=False)


# --- The font Symbol, and copies of it -------------------------------------

# What fonts with Greek letters have at the places of Latin ones.
_GREEK: Final[Mapping[str, str]] = {
    "D": "∆", "G": "Γ", "S": "Σ", "a": "α", "b": "β", "d": "δ", "g": "γ",
    "k": "κ", "m": "µ", "p": "π", "r": "ρ", "s": "σ", "t": "τ",
}
# Symbol is one of the standard fonts of PDF. This is for a PDF that takes it
# for a usual font. A PDF that names its signs needs none of it.
_SYMBOL: Final[Mapping[str, str]] = {
    "A": "Α", "B": "Β", "C": "Χ", "D": "∆", "E": "Ε", "F": "Φ", "G": "Γ",
    "H": "Η", "I": "Ι", "J": "ϑ", "K": "Κ", "L": "Λ", "M": "Μ", "N": "Ν",
    "O": "Ο", "P": "Π", "Q": "Θ", "R": "Ρ", "S": "Σ", "T": "Τ", "U": "Υ",
    "V": "ς", "W": "Ω", "X": "Ξ", "Y": "Ψ", "Z": "Ζ",
    "a": "α", "b": "β", "c": "χ", "d": "δ", "e": "ε", "f": "φ", "g": "γ",
    "h": "η", "i": "ι", "j": "ϕ", "k": "κ", "l": "λ", "m": "µ", "n": "ν",
    "o": "ο", "p": "π", "q": "θ", "r": "ρ", "s": "σ", "t": "τ", "u": "υ",
    "v": "ϖ", "w": "ω", "x": "ξ", "y": "ψ", "z": "ζ",
    '"': "∀", "$": "∃", "'": "∋", "*": "∗", "-": "−", "@": "≅", "\\": "∴",
    "^": "⊥", "`": "", "~": "∼",
    "¡": "ϒ", "¢": "′", "£": "≤", "¤": "⁄", "¥": "∞", "¦": "ƒ", "§": "♣",
    "¨": "♦", "ª": "♠", "«": "↔", "¯": "↓", "°": "°", "±": "±", "²": "″",
    "³": "≥", "´": "×", "¶": "∂", "·": "•", "¸": "÷", "¹": "≠", "º": "≡",
    "»": "≈", "¼": "…", "½": "", "¾": "", "¿": "↵", "À": "ℵ", "Á": "ℑ",
    "Â": "ℜ", "Ã": "℘",
    "Ä": "⊗", "Å": "⊕", "Æ": "∅", "Ç": "∩", "È": "∪", "É": "⊃", "Ê": "⊇",
    "Ë": "⊄", "Ì": "⊂", "Í": "⊆", "Î": "∈", "Ï": "∉", "Ð": "∠", "Ñ": "∇",
    "Ò": "®", "Ó": "©", "Ô": "™", "Õ": "∏", "Ö": "√", "Ø": "¬", "Ù": "∧",
    "Ú": "∨", "Û": "⇔", "Ü": "⇐", "Ý": "⇑", "Þ": "⇒", "ß": "⇓", "à": "◊",
    "á": "⟨", "â": "®", "ã": "©", "ä": "™", "å": "∑", "ñ": "⟩", "ò": "∫",
    # Parts of large brackets and integrals.
    "æ": "", "ç": "", "è": "", "é": "", "ê": "", "ë": "", "ì": "", "í": "",
    "î": "", "ï": "", "ó": "", "ô": "", "õ": "", "ö": "", "ø": "", "ù": "",
    "ú": "", "û": "", "ü": "", "ý": "", "þ": "",
    # Signs that the font has at another number as well. Only the number
    # tells them apart, which is written as U+F000 plus the number.
    "\uf0a9": "♥", "\uf0ac": "←", "\uf0ad": "↑", "\uf0ae": "→",
    "\uf0b5": "∝", "\uf0d7": "⋅", "\uf0f7": "",
}
# Names that only count the characters in the file of the font.
_SYMBOL_PLACES: Final[Mapping[str, str]] = {
    "g11": "(", "g12": ")", "g14": "+", "g16": "−", "g19": "0", "g20": "1",
    "g21": "2", "g22": "3", "g23": "4", "g24": "5", "g25": "6", "g26": "7",
    "g27": "8", "g28": "9", "g39": "∆", "g68": "α", "g69": "β", "g70": "χ",
    "g71": "δ", "g72": "ε", "g73": "φ", "g74": "γ", "g75": "η", "g78": "κ",
    "g79": "λ", "g80": "µ", "g81": "ν", "g83": "π", "g84": "θ", "g85": "ρ",
    "g86": "σ", "g87": "τ", "g90": "ω",
}

# --- The font Mathematical Pi, and copies of it ----------------------------

_MATHEMATICAL_PI: Final[Mapping[str, str]] = {
    "#": "≤", "$": "≥", ",": "<", ".": ">", "1": "+", "2": "−", "3": "×",
    "5": "=", "6": "±", "8": "°", "9": "′", "D": "∆", "S": "Σ", "a": "α",
    "b": "β", "d": "δ", "g": "γ", "l": "λ", "m": "µ", "t": "τ", "u": "θ",
    "x": "χ", "Þ": "≠",
}

# --- Fonts of TeX ----------------------------------------------------------

# The signs with the numbers 0 to 127, sixteen in a line.
TEX_SYMBOLS: Final[str] = (
    "−·×∗÷⋄±∓⊕⊖⊗⊘⊙ °•"
    "≍≡⊆⊇≤≥⪯⪰∼≈⊂⊃≪≫≺≻"
    "←→↑↓↔↗↘≃⇐⇒⇑⇓⇔↖↙∝"
    "′∞∈∋△▽\u0338 ∀∃¬∅ℜℑ⊤⊥"
    "ℵABCDEFGHIJKLMNO"
    "PQRSTUVWXYZ∪∩⊎∧∨"
    "⊢⊣⌊⌋⌈⌉{}⟨⟩|‖↕⇕\\≀"
    "√⨿∇∫⊔⊓⊑⊒§†‡¶♣♦♥♠"
)
TEX_LETTERS: Final[str] = (
    "Γ∆ΘΛΞΠΣΥΦΨΩαβγδϵ"
    "ζηθικλµνξπρστυϕχ"
    "ψωεϑϖϱςφ↼↽⇀⇁  ▷◁"
    "0123456789.,</>⋆"
    "∂ABCDEFGHIJKLMNO"
    "PQRSTUVWXYZ♭♮♯  "
    "ℓabcdefghijklmno"
    "pqrstuvwxyzıȷ℘  "
)
TEX_LARGE: Final[str] = (
    "()[]⌊⌋⌈⌉{}⟨⟩  /\\"
    "()()[]⌊⌋⌈⌉{}⟨⟩/\\"
    "()[]⌊⌋⌈⌉{}⟨⟩/\\/\\"
    "                "
    "    ⟨⟩⊔⊔∮∮⊙⊙⊕⊕⊗⊗"
    "∑∏∫∪∩⊎∧∨∑∏∫∪∩⊎∧∨"
    "∐∐      []⌊⌋⌈⌉{}"
    "√√√√√           "
)
# What publishers call some signs of TeX's fonts that they moved to other
# numbers.
_MOVED_SYMBOLS: Final[Mapping[str, str]] = {
    "¼": "=", "½": "[", "C138": "]", "Þ": ")", "ð": "(", "þ": "+",
}
_MOVED_PARTS: Final[Mapping[str, str]] = {
    "C131": "", "Ð": "", "ð": "", "ﬃ": "",
}

# --- Fonts that say something else than they show --------------------------

FONTS: Final[tuple[Font, ...]] = (
    # Fonts of TeX under other names. The names of their characters are
    # numbers: "C21", or the letter that usually has this number.
    Font(
        "AdvP4C4E74", _MOVED_SYMBOLS,
        "10.1016/j.neuroimage.2013.10.067, page 2", TEX_SYMBOLS,
    ),
    Font(
        "AdvMT_SY", _MOVED_SYMBOLS,
        "10.1093/bioinformatics/btt703, page 2", TEX_SYMBOLS,
    ),
    Font(
        "AdvMacMthSyN", _MOVED_SYMBOLS,
        "10.1038/s41467-023-36025-x, page 3", TEX_SYMBOLS,
    ),
    Font(
        "AdvMathSymb", _MOVED_SYMBOLS,
        "10.1101/cshperspect.a003707, page 5", TEX_SYMBOLS,
    ),
    Font(
        "CM_Maths_Symbols", _MOVED_SYMBOLS,
        "10.1016/j.medj.2025.100881, page 9", TEX_SYMBOLS,
    ),
    Font(
        "TeX_CM_Maths_Symbols", _MOVED_SYMBOLS,
        "10.1371/journal.pbio.3002314, page 23", TEX_SYMBOLS,
    ),
    Font(
        "AdvP4C4E51", {}, "10.1016/j.neuroimage.2020.117038, page 2",
        TEX_LETTERS,
    ),
    Font(
        "AdvMT_MI", {}, "10.1093/bioinformatics/btt703, page 2", TEX_LETTERS,
    ),
    Font(
        "TeX_CM_Maths_Italic", {}, "10.1371/journal.pbio.3002314, page 4",
        TEX_LETTERS,
    ),
    Font(
        "AdvP4C4E46", _MOVED_PARTS,
        "10.1016/j.neuroimage.2009.10.003, page 8", TEX_LARGE,
    ),
    Font(
        "AdvMT_EX", _MOVED_PARTS, "10.1093/bioinformatics/btt703, page 2",
        TEX_LARGE,
    ),
    Font(
        "TeX_CM_Maths_Extension", _MOVED_PARTS,
        "10.1371/journal.pbio.3002314, page 18", TEX_LARGE,
    ),
    Font("AdvP4C4E59", {"€": "¨"}, "10.1002/pro.3307, page 11"),
    Font(
        "AdvMacAccI", {"#": "", "%": "", "*": ""},
        "10.1016/S0047-259X(03)00096-4, page 17",
    ),
    # Pieces of lines and arrows in diagrams.
    Font("LINE10", {}, "arXiv:cond-mat/0201285, page 3", " " * 128),
    Font("XYATIP", {}, "arXiv:1812.08853, page 7", " " * 128),
    Font("XYBTIP", {}, "arXiv:1812.08853, page 7", " " * 128),
    Font("XYDASH", {}, "arXiv:1812.08853, page 7", " " * 128),
    # Symbol.
    Font("Symbol", _SYMBOL, "ISO 32000-1, annex D.5"),
    Font(
        "SymbolMT", {**_SYMBOL, **_SYMBOL_PLACES},
        "10.1038/s42003-025-08492-z, page 3",
    ),
    Font("SymbolGreek", _SYMBOL, "10.1126/sciadv.abd1327, page 3"),
    Font(
        "SymbolProportionalBT", {**_SYMBOL, **_SYMBOL_PLACES},
        "10.1038/s41586-025-09573-z, page 6; "
        "10.1038/s41586-024-07606-7, page 6",
    ),
    Font("MT-Symbol", _SYMBOL, "10.1038/nn.4399, page 22"),
    Font("Advsymbol", _SYMBOL, "10.1038/ng1943, page 2"),
    Font("AdvPS4721B4", _SYMBOL, "10.1016/j.cell.2018.06.021, page 24"),
    Font("AdvTTcd7bcd39", _SYMBOL, "10.1126/science.aay0198, page 2"),
    # Greek letters.
    Font("AdvGreekM", _GREEK, "10.1101/cshperspect.a003707, page 17"),
    Font("AdvGreek_B", {**_GREEK, "h": "θ"}, "10.1038/ng1943, page 9"),
    Font("AdvP3E9D57", _GREEK, "10.1093/brain/awz026, page 3"),
    Font(
        "AdvP3EAA99", {**_GREEK, "c": "γ", "e": "ε", "x": "χ"},
        "10.1038/nature11283, page 1",
    ),
    Font("AdvP3F4C13", _GREEK, "10.1016/j.jalz.2018.01.013, page 1"),
    Font("AdvP3F8D2B", _GREEK, "10.1126/science.1121325, page 1"),
    Font("AdvP43A417", _GREEK, "10.1038/nature11283, page 1"),
    Font("AdvP4BCB5F", _GREEK, "10.1177/0271678X17724947, page 2"),
    Font(
        "AdvPS3F4C13", {**_GREEK, "3": "ε", "U": "Ω"},
        "10.1016/j.cell.2012.02.046, page 11",
    ),
    Font("AdvPS4BD310", _GREEK, "10.1016/j.neuron.2005.10.028, page 1"),
    Font("AdvPS7DA6", _GREEK, "10.1016/j.neuron.2019.05.002, page 23"),
    Font(
        "AdvPSMP10", {**_GREEK, "R": "Σ", "l": "µ"},
        "10.1016/j.neuroimage.2006.01.021, page 6",
    ),
    Font(
        "AdvPSMP13", {**_GREEK, "e": "ε", "l": "µ"},
        "10.1007/s00401-011-0910-3, page 4",
    ),
    Font(
        "AdvPi1",
        {**_GREEK, "*": "∼", "4": ">", "5": "<", "e": "ε", "l": "λ",
         "w": "χ"},
        "10.1038/ng1943, page 2",
    ),
    Font(
        "AdvPi2",
        {**_GREEK, "L": "Λ", "e": "ε", "l": "λ", "n": "ν", "y": "θ"},
        "10.1016/S0047-259X(03)00096-4, page 5",
    ),
    Font("AdvTT5f4b71f8", _GREEK, "10.1126/science.aay0198, page 1"),
    Font("PI_chars_1", _GREEK, "10.1371/journal.pbio.3000495, page 18"),
    Font(
        "PI_chars_2", {**_GREEK, "F": "Φ"},
        "10.1371/journal.pbio.3000495, page 18",
    ),
    # Mathematical Pi.
    Font(
        "MathematicalPi-One", _MATHEMATICAL_PI,
        "10.1006/nimg.1997.0303, page 2",
    ),
    Font(
        "MathematicalPi-Four", _MATHEMATICAL_PI,
        "10.1084/jem.20131685, page 6",
    ),
    Font("MathematicalPi-Five", {"z": "∼"}, "10.1084/jem.20131685, page 1"),
    Font("MathematicalPi-Six", {"p": "∗"}, "10.1006/nimg.1996.0066, page 2"),
    Font(
        "AdvOT8317d6aa", _MATHEMATICAL_PI,
        "10.1016/j.biopsych.2015.12.023, page 5",
    ),
    Font(
        "AdvOT8817665d", _MATHEMATICAL_PI,
        "10.2967/jnumed.124.267494, page 3",
    ),
    Font("AdvP414BFB", _MATHEMATICAL_PI, "10.1038/nature11283, page 2"),
    Font(
        "AdvP7DA6", _MATHEMATICAL_PI,
        "10.1371/journal.pone.0038268, page 5",
    ),
    Font(
        "AdvP7DED", _MATHEMATICAL_PI,
        "10.1016/j.neuron.2005.10.028, page 8",
    ),
    Font("AdvP80675", _MATHEMATICAL_PI, "10.1002/cne.23933, page 6"),
    Font(
        "AdvPS586B", _MATHEMATICAL_PI, "10.1016/j.jalz.2018.01.013, page 3",
    ),
    Font(
        "AdvPS7DED", _MATHEMATICAL_PI, "10.1016/j.jalz.2019.05.010, page 8",
    ),
    Font("AdvPS7DC6", {"p": "∗"}, "10.3389/fcell.2021.803800, page 5"),
    # Bullets and other ornaments.
    Font(
        "ZapfDingbats",
        {"3": "✓", "4": "✔", "H": "★", "l": "●", "n": "■", "s": "▲",
         "t": "▼", "u": "◆", "a19": "✓", "a20": "✔", "a35": "★", "a6": "✝",
         "a71": "●", "a73": "■", "a76": "▲", "a77": "▼", "a78": "◆"},
        "ISO 32000-1, annex D.6",
    ),
    Font(
        "Wingdings", {"\r": "✉", "*": "✉", "§": "▪"},
        "10.1007/s00259-022-06057-4, page 1; "
        "supplement of 10.1038/jcbfm.2014.21, page 2",
    ),
    # Fonts with a selection of their own.
    Font(
        "AdvEls-Ent1", {"-": "→", "3": "⇔"},
        "10.1016/S0047-259X(03)00096-4, page 12",
    ),
    Font(
        "AdvEls-ent2", {"/": "⟨", "S": "⟩"},
        "10.1016/S0047-259X(03)00096-4, page 4",
    ),
    Font(
        "AdvEls-ent3", {"&": "□", "r": "©"},
        "10.1016/S0047-259X(03)00096-4, pages 1 and 4",
    ),
    Font(
        "AdvEls-ent4",
        {",": "∪", "-": "∩", "4": "∧", "o": "<", "p": "≤", "r": "≤"},
        "10.1016/S0047-259X(03)00096-4, page 5; 10.1038/ng1943, page 3",
    ),
    Font(
        "AdvEls-ent5",
        {"!": "≺", "1": "°", "N": "∞", "X": "≥", "g": "≻", "y": "…"},
        "10.1016/S0047-259X(03)00096-4, page 10; 10.1038/ng1943, page 10",
    ),
    Font(
        "AdvEls-ent6", {"A": "∈"}, "10.1016/S0047-259X(03)00096-4, page 12",
    ),
    Font(
        "AdvEls-ent7", {"B": "∼", "E": "≈", "a": "≠", "w": "≀"},
        "10.1016/S0047-259X(03)00096-4, page 10; 10.1038/ng1943, page 4",
    ),
    Font("AdvMPi-Six", {"c": "▲"}, "10.1038/s41596-022-00696-5, page 10"),
    Font(
        "AdvOT463cc31e", {"1": "+", ";": "∼"},
        "10.1212/WNL.0000000000200148, page 8",
    ),
    Font(
        "AdvP0003", {";": "≅", "È": "∼"}, "10.1126/science.1121325, page 1",
    ),
    Font(
        "AdvP0004",
        {"-": "°", "0": "=", "B": "“", "E": "[", "F": "‘", "G": "<",
         "T": "±", "[": "”", "^": "]", "_": "’"},
        "10.1126/science.1121325, page 1",
    ),
    Font(
        "AdvP0005", {"&": "•", "^": "”"}, "10.1007/s00213-015-3938-6, page 1",
    ),
    Font("AdvP42A1B7", {"!": "©"}, "10.1177/0271678X20910038, page 1"),
    Font("AdvP448BFA", {"g": "¾"}, "10.1093/brain/awz026, page 3"),
    Font("AdvP7DB7", {",": "∼"}, "10.1038/nature11283, page 2"),
    Font("AdvP80516", {"V": "©"}, "10.1002/pro.3307, page 1"),
    Font("AdvPS3D85E2", {"«": "ε"}, "10.1212/WNL.0000000000200148, page 3"),
    Font(
        "AdvPS3FDD77", {".": "…", "/": "…", "w": "∼", "z": "≈"},
        "10.1016/j.cell.2018.06.021, page 9",
    ),
    Font("AdvPS40C6FB", {"/": "→"}, "10.1016/j.neuron.2022.07.005, page 9"),
    Font(
        "AdvPS44A44B", {"!": "×", "d": "—", "e": "–"},
        "10.1016/j.neurobiolaging.2013.12.010, page 3",
    ),
    Font(
        "AdvPS4731B1", {"%": "≤", "R": "≥", "y": "\\"},
        "10.1016/j.neuron.2019.05.002, page 9; "
        "10.1016/j.cell.2018.06.021, page 24",
    ),
    Font(
        "AdvPS480274", {"+": "★", "B": "○", "V": "€"},
        "10.1016/j.neuron.2018.10.031, page 16",
    ),
    Font(
        "AdvPS4C9543", {"difference": "∼"},
        "10.1101/cshperspect.a003707, page 3",
    ),
    Font("AdvPSMPi6", {"d": "●"}, "10.1016/j.neuron.2018.10.031, page 1"),
    Font(
        "AdvPSMP4", {"[": "≥", "\\": "<"},
        "10.1007/s00401-011-0910-3, page 5",
    ),
    Font(
        "AdvPSSym", {"C176": "°", "C211": "©", "C212": "™", "ª": "©"},
        "10.1016/j.neurobiolaging.2013.12.010, page 1",
    ),
    Font(
        "AdvPi3", {"#": "©", "&": "▪"},
        "10.1007/s00259-020-04814-x, page 1; "
        "10.1097/WCO.0000000000000494, page 3",
    ),
    # An accent over a letter.
    Font("MT-Extra", {"!": ""}, "10.1162/IMAG.a.110, page 16"),
    # The logo of the publisher.
    Font(
        "AdvSPRING-R", {"1": "", "2": "", "3": ""},
        "10.1007/s00401-011-0910-3, page 1",
    ),
    Font(
        "AdvT001", {"C213": "®", "C223": "©"},
        "10.1093/bioinformatics/btt703, page 1",
    ),
    Font("AdvT217", {"C223": "©"}, "10.1097/WCO.0000000000000494, page 1"),
    Font("AdvT373", {"C223": "©"}, "10.1093/brain/awz026, page 1"),
    Font("AdvT377", {"C223": "©"}, "10.1371/journal.pone.0038268, page 1"),
    Font(
        "AdvTA42", {"&": "©", "[": "|"},
        "10.1038/jcbfm.2012.20, page 1; 10.1038/ng1943, page 1",
    ),
    Font(
        "AdvTT2644a614", {"z": "≥"},
        "10.1016/j.neuroimage.2009.10.003, page 10",
    ),
    Font(
        "AdvTT432ab7ab", {"V": "′", "Y": ""},
        "10.1016/j.neuroimage.2009.10.003, pages 8 and 9",
    ),
    Font(
        "AdvTT454a7a89", {"N": ">", "b": "<"},
        "10.1016/j.neuroimage.2014.06.025, pages 4 and 7",
    ),
    Font("AdvTT4ff65459", {"*": "✉"}, "10.1007/s00259-020-04814-x, page 1"),
    Font(
        "AdvTT6199a046", {"X": "↔", "a": "∈"},
        "10.1016/j.neuroimage.2009.10.003, page 8",
    ),
    Font(
        "AdvTTa420abf6", {"D": "©"},
        "10.1016/j.neuroimage.2006.01.021, page 1",
    ),
    Font("AdvTir_symb", {"9": "×"}, "10.1007/s00401-011-0910-3, page 8"),
    Font(
        "AdvminionSymbols", {"equals": "="},
        "10.3389/fphy.2021.617322, page 5",
    ),
    Font(
        "Cgfences", {"3": "|", "4": "|", "5": "{", "6": "}"},
        "10.1006/nimg.1997.0303, pages 2 and 3",
    ),
    Font("ChemBats", {"s": "—"}, "10.1021/cr0782426, page 12"),
    Font(
        "ChemBats2", {")": "=", "-": "−", "R": "α", "V": "v"},
        "10.1021/cr0782426, pages 1 to 7",
    ),
    Font("EuclidExtra", {"r": ""}, "10.1038/nn.4478, page 2"),
    Font(
        "MathPackTen", {"afii9826": "β", "afii9829": "δ", "afii9838": "λ"},
        "10.1038/s41467-020-15701-2, page 3; "
        "10.1186/s41824-024-00232-6, page 9",
    ),
    Font(
        "STIXMathCalligraphy",
        {"\ue22d": "A", "\ue22e": "B", "\ue22f": "C", "\ue230": "D",
         "\ue231": "E", "\ue232": "F", "\ue233": "G", "\ue234": "H",
         "\ue235": "I", "\ue236": "J", "\ue237": "K", "\ue238": "L",
         "\ue239": "M", "\ue23a": "N", "\ue23b": "O", "\ue23c": "P",
         "\ue23d": "Q", "\ue23e": "R", "\ue23f": "S", "\ue240": "T",
         "\ue241": "U", "\ue242": "V", "\ue243": "W", "\ue244": "X",
         "\ue245": "Y", "\ue246": "Z"},
        "10.1016/j.neuroimage.2021.118126, page 2",
    ),
    Font(
        "TimesTenGreek", {"betatwo": "β"}, "10.1021/cr0782426, page 1",
    ),
    Font(
        "Universal-ChemicalPi", {"4": "←"},
        "10.1523/JNEUROSCI.5062-08.2009, page 7",
    ),
    Font(
        "Universal-NewswithCommPi", {"8": "′", "r": "©"},
        "10.1006/nimg.1996.0066, page 1",
    ),
)

# --- Names of signs --------------------------------------------------------

NAMES: Final[tuple[Names, ...]] = (
    # Mathematical Pi, in papers of many publishers. The Greek letters stand
    # in the order of the alphabet.
    Names(
        {
            "H9001": "Α", "H9002": "Β", "H9003": "Γ", "H9004": "∆",
            "H9005": "Ε", "H9006": "Ζ", "H9007": "Η", "H9008": "Θ",
            "H9009": "Ι", "H9010": "Κ", "H9011": "Λ", "H9012": "Μ",
            "H9013": "Ν", "H9014": "Ξ", "H9015": "Ο", "H9016": "Π",
            "H9017": "Ρ", "H9018": "Σ", "H9019": "Τ", "H9020": "Υ",
            "H9021": "Φ", "H9022": "Χ", "H9023": "Ψ", "H9024": "Ω",
            "H9251": "α", "H9252": "β", "H9253": "γ", "H9254": "δ",
            "H9255": "ε", "H9256": "ζ", "H9257": "η", "H9258": "θ",
            "H9259": "ι", "H9260": "κ", "H9261": "λ", "H9262": "µ",
            "H9263": "ν", "H9264": "ξ", "H9265": "ο", "H9266": "π",
            "H9267": "ρ", "H9268": "σ", "H9269": "ς", "H9270": "τ",
            "H9271": "υ", "H9272": "φ", "H9273": "χ", "H9274": "ψ",
            "H9275": "ω", "H9280": "ϵ",
        },
        "10.1152/physrev.00036.2003, page 3; "
        "10.1523/JNEUROSCI.3894-11.2011, pages 2 to 4; "
        "10.1016/S0896-6273(02)00569-X, page 9",
    ),
    Names(
        {
            "H6126": "", "H11001": "+", "H11002": "−", "H11003": "×",
            "H11005": "=", "H11006": "±", "H11008": "∝", "H11011": "∼",
            "H11015": "≈", "H11021": "<", "H11022": ">", "H11032": "′",
            "H11033": "″", "H11034": "°", "H11323": "∉", "H11349": "≤",
            "H11350": "≥", "H11545": "+", "H11549": "=", "H11550": "±",
            "H11601": "∼", "H17009": "▲", "H17034": "○", "H17039": "■",
            "H17055": "⊗", "H20669": "∩", "H20678": "∈", "H20841": "|",
            "H20849": "(", "H20850": ")", "H20851": "[", "H20852": "]",
            "H20858": "∑", "H20862": "/", "H20863": "∏", "H20881": "√",
            "H20888": "∑", "H20898": "(", "H20899": ")", "H20910": "∫",
            "H23040": "©", "HS11005": "≠",
        },
        "10.1006/nimg.1997.0303, pages 1 and 2; "
        "10.1016/S0896-6273(00)80284-6, pages 2 to 10; "
        "10.1016/S0896-6273(02)00569-X, pages 3 to 11; "
        "10.1212/WNL.0b013e3181cb3e25, page 3; "
        "10.1523/JNEUROSCI.3894-11.2011, pages 2 to 4; "
        "10.1523/JNEUROSCI.5062-08.2009, page 4; "
        "10.1073/pnas.0506580102, pages 1 to 6; "
        "10.2967/jnumed.124.267494, pages 2 to 11",
    ),
    # The fonts of TeX: cmsy10, cmmi10 and cmex10.
    Names(
        {
            "Ifractur": "ℑ", "Rfractur": "ℜ", "angbracketleft": "⟨",
            "angbracketright": "⟩", "arrowbothv": "↕", "arrowbt": "",
            "arrowdblbothv": "⇕", "arrowdblbt": "", "arrowdbltp": "",
            "arrowhookleft": "", "arrowhookright": "",
            "arrowleftbothalf": "↽", "arrowlefttophalf": "↼",
            "arrownortheast": "↗", "arrownorthwest": "↖",
            "arrowrightbothalf": "⇁", "arrowrighttophalf": "⇀",
            "arrowsoutheast": "↘", "arrowsouthwest": "↙", "arrowtp": "",
            "arrowvertexdbl": "", "bardbl": "‖", "bracehtipdownleft": "",
            "bracehtipdownright": "", "bracehtipupleft": "",
            "bracehtipupright": "", "ceilingleft": "⌈", "ceilingright": "⌉",
            "circlecopyrt": "", "circledivide": "⊘", "circledot": "⊙",
            "circleminus": "⊖", "contintegral": "∮", "coproduct": "∐",
            "diamondmath": "⋄", "epsilon1": "ϵ", "equivasymptotic": "≍",
            "flat": "♭", "floorleft": "⌊", "floorright": "⌋", "follows": "≻",
            "followsequal": "⪰", "greatermuch": "≫", "hatwide": "",
            "hatwider": "", "hatwidest": "", "intersectionsq": "⊓",
            "latticetop": "⊤", "lessmuch": "≪", "lscript": "ℓ",
            "mapsto": "", "natural": "♮", "negationslash": "\u0338",
            "owner": "∋", "pi1": "ϖ", "precedesequal": "⪯", "prime": "′",
            "radicalbt": "√", "radicaltp": "", "radicalvertex": "",
            "rho1": "ϱ", "sharp": "♯", "similarequal": "≃", "slurabove": "",
            "slurbelow": "", "star": "⋆", "subsetsqequal": "⊑",
            "supersetsqequal": "⊒", "tie": "", "tildewide": "",
            "tildewider": "", "tildewidest": "", "triangle": "△",
            "triangleinv": "▽", "triangleleft": "◁", "triangleright": "▷",
            "turnstileleft": "⊢", "turnstileright": "⊣", "unionmulti": "⊎",
            "unionsq": "⊔", "vector": "", "vextenddouble": "",
            "vextendsingle": "", "wreathproduct": "≀",
        },
        "the metrics of cmsy10, cmmi10 and cmex10",
    ),
    # Fonts of the American Mathematical Society: msam10 and msbm10.
    Names(
        {
            "anticlockwise": "⟲", "approxorequal": "≊", "archleftdown": "↶",
            "archrightdown": "↷", "arrowaxisleft": "", "arrowaxisright": "",
            "arrowparrleftright": "⇆", "arrowparrrightleft": "⇄",
            "arrowtailleft": "↢", "arrowtailright": "↣",
            "arrowtripleleft": "⇚", "arrowtripleright": "⇛", "axisshort": "",
            "barshort": "|", "beth": "ℶ", "between": "≬", "check": "✓",
            "circleasterisk": "⊛", "circleequal": "⊜", "circleR": "®",
            "circlering": "⊚", "circleS": "Ⓢ", "clockwise": "⟳",
            "complement": "∁", "curlyleft": "↫", "curlyright": "↬",
            "daleth": "ℸ", "dblarrowdwn": "⇊", "dblarrowheadleft": "↞",
            "dblarrowheadright": "↠", "dblarrowup": "⇈", "defines": "≜",
            "diamondsolid": "♦", "difference": "≏", "Digamma": "Ϝ",
            "dividemultiply": "⋇", "dotplus": "∔", "downfall": "⋎",
            "downslope": "⧹", "epsiloninv": "϶", "equaldotleftright": "≒",
            "equaldotrightleft": "≓", "equalorfollows": "⋟",
            "equalorgreater": "⪖", "equalorless": "⪕", "equalorprecedes": "⋞",
            "equalorsimilar": "≂", "equalsdots": "≑", "Finv": "Ⅎ",
            "follownotdbleqv": "⪺", "follownotslnteql": "⪶",
            "followornoteqvlnt": "⋩", "followsorcurly": "≽",
            "followsorequal": "≿", "forces": "⊩", "forcesbar": "⊪",
            "fork": "⋔", "frown": "⌢", "geomequivalent": "≎", "Gmir": "⅁",
            "greaterdbleqlless": "⪌", "greaterdblequal": "≧",
            "greaterdot": "⋗", "greaterlessequal": "⋛",
            "greaternotdblequal": "⪊", "greaternotequal": "⪈",
            "greaterorapproxeql": "⪆", "greaterorequalslant": "≥",
            "greaterornotdbleql": "≩", "greaterornotequal": "≩",
            "greaterornotsimilar": "⋧", "greaterorsimilar": "≳",
            "harpoondownleft": "⇃", "harpoondownright": "⇂",
            "harpoonleftright": "⇌", "harpoonrightleft": "⇋",
            "harpoonupleft": "↿", "harpoonupright": "↾", "integerdivide": "∖",
            "intercal": "⊺", "intersectiondbl": "⋒", "lessdbleqlgreater": "⪋",
            "lessdblequal": "≦", "lessdot": "⋖", "lessequalgreater": "⋚",
            "lessnotdblequal": "⪉", "lessnotequal": "⪇",
            "lessorapproxeql": "⪅", "lessorequalslant": "≤",
            "lessornotdbleql": "≨", "lessornotequal": "≨",
            "lessornotsimilar": "⋦", "lessorsimilar": "≲", "maltesecross": "✠",
            "measuredangle": "∡", "multicloseleft": "⋉",
            "multicloseright": "⋊", "multimap": "⊸", "multiopenleft": "⋋",
            "multiopenright": "⋌", "nand": "⊼", "notapproxequal": "≇",
            "notarrowboth": "↮", "notarrowleft": "↚", "notarrowright": "↛",
            "notbar": "∤", "notdblarrowboth": "⇎", "notdblarrowleft": "⇍",
            "notdblarrowright": "⇏", "notexistential": "∄", "notfollows": "⊁",
            "notfollowsoreql": "⋡", "notforces": "⊮", "notforcesextra": "⊯",
            "notgreaterdblequal": "≱", "notgreaterequal": "≱",
            "notgreaterorslnteql": "≱", "notlessdblequal": "≰",
            "notlessequal": "≰", "notlessorslnteql": "≰",
            "notprecedesoreql": "⋠", "notsatisfies": "⊭", "notshortbar": "∤",
            "notshortparallel": "∦", "notsimilar": "≁", "notsubseteql": "⊈",
            "notsubsetordbleql": "⊈", "notsubsetoreql": "⊊",
            "notsuperseteql": "⊉", "notsupersetordbleql": "⊉",
            "notsupersetoreql": "⊋", "nottriangeqlleft": "⋬",
            "nottriangeqlright": "⋭", "nottriangleleft": "⋪",
            "nottriangleright": "⋫", "notturnstile": "⊬", "Omegainv": "℧",
            "orunderscore": "⊻", "parallelshort": "‖", "perpcorrespond": "⩞",
            "planckover2pi": "ℏ", "planckover2pi1": "ℏ",
            "precedenotdbleqv": "⪹", "precedenotslnteql": "⪵",
            "precedeornoteqvlnt": "⋨", "precedesorcurly": "≼",
            "precedesorequal": "≾", "primereverse": "‵", "revasymptequal": "⋍",
            "revsimilar": "∽", "rightanglene": "⌝", "rightanglenw": "⌜",
            "rightanglese": "⌟", "rightanglesw": "⌞", "ringinequal": "≖",
            "satisfies": "⊨", "shiftleft": "↰", "shiftright": "↱",
            "smile": "⌣", "sphericalangle": "∢", "square": "□",
            "squaredot": "⊡", "squareimage": "⊏", "squareminus": "⊟",
            "squaremultiply": "⊠", "squareoriginal": "⊐", "squareplus": "⊞",
            "squaresmallsolid": "▪", "squaresolid": "■",
            "squiggleleftright": "↭", "squiggleright": "⇝", "subsetdbl": "⋐",
            "subsetdblequal": "⫅", "subsetnoteql": "⊊",
            "subsetornotdbleql": "⫋", "subsetornoteql": "⊊",
            "supersetdbl": "⋑", "supersetdblequal": "⫆", "supersetnoteql": "⊋",
            "supersetornotdbleql": "⫌", "supersetornoteql": "⊋",
            "triangledownsld": "▼", "triangleleftequal": "⊴",
            "triangleleftsld": "◀", "trianglerightequal": "⊵",
            "trianglerightsld": "▶", "trianglesolid": "▲", "uniondbl": "⋓",
            "uprise": "⋏", "upslope": "⧸", "Yen": "¥",
        },
        "glyphtounicode.tex, the list of names of pdfTeX",
    ),
    # MathTime: upright capital letters.
    Names(
        {
            "Delta1": "∆", "Gamma1": "Γ", "Lambda1": "Λ", "Omega1": "Ω",
            "Phi1": "Φ", "Pi1": "Π", "Psi1": "Ψ", "Sigma1": "Σ",
            "Theta1": "Θ", "Xi1": "Ξ",
        },
        "10.1038/s41598-022-22116-0, page 4; "
        "10.3389/fnimg.2023.1115965, page 4",
    ),
    Names({"nequal": "≠"}, "arXiv:2305.07654, page 5"),
)

# TeX's large signs have names such as "parenleftbigg" and "integraldisplay".
SIZES: Final[tuple[str, ...]] = (
    "bigg", "Bigg", "big", "Big", "text", "display",
)

# Many PDFs made with TeX have these texts for these names. The page shows the
# sign of the name: arXiv:0812.0244, pages 2 and 3; arXiv:1812.08853, page 6.
WRONG_TEXTS: Final[Mapping[str, str]] = {
    "arrowhookleft": "\u0592", "epsilon1": "ǫ", "triangleleft": "⊳",
    "triangleright": "⊲",
}

# --- Characters in every font ----------------------------------------------

CHARACTERS: Final[Mapping[str, str]] = {
    # Adobe's list has characters for private use for these names.
    "\uf6d9": "©", "\uf6da": "®", "\uf6db": "™",
    "\uf8e8": "®", "\uf8e9": "©", "\uf8ea": "™",
    # Letters that a font draws as one sign.
    "\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi",
    "\ufb04": "ffl", "\ufb05": "st", "\ufb06": "st",
    # Digits in old style.
    "\uf730": "0", "\uf731": "1", "\uf732": "2", "\uf733": "3",
    "\uf734": "4", "\uf735": "5", "\uf736": "6", "\uf737": "7",
    "\uf738": "8", "\uf739": "9",
    # Parts of roots, arrows, integrals and large brackets.
    "\uf8e5": "", "\uf8e6": "", "\uf8e7": "", "\uf8eb": "", "\uf8ec": "",
    "\uf8ed": "", "\uf8ee": "", "\uf8ef": "", "\uf8f0": "", "\uf8f1": "",
    "\uf8f2": "", "\uf8f3": "", "\uf8f4": "", "\uf8f5": "", "\uf8f6": "",
    "\uf8f7": "", "\uf8f8": "", "\uf8f9": "", "\uf8fa": "", "\uf8fb": "",
    "\uf8fc": "", "\uf8fd": "", "\uf8fe": "",
    # The same parts as Unicode has them.
    "⎛": "", "⎜": "", "⎝": "", "⎞": "", "⎟": "", "⎠": "", "⎡": "", "⎢": "",
    "⎣": "", "⎤": "", "⎥": "", "⎦": "", "⎧": "", "⎨": "", "⎩": "", "⎪": "",
    "⎫": "", "⎬": "", "⎭": "", "⎮": "",
}
