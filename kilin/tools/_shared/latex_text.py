"""Reduce lines of LaTeX to the readable text they print.

Tools that read LaTeX sources need the prose of a line, not its commands:
``reference_check`` to find citing sentences, ``writing_check`` to give a
model a paragraph to check. Each line is reduced on its own, so line
numbers stay those of the file. Citation commands are replaced by what the
caller chooses (reference numbers, a placeholder).

Key Features
------------

- **Line by line**

    Comments, definitions, labels and environment commands are removed;
    formatting commands keep their words; letters, accents and common
    signs that are written as commands are printed.

- **Commands of the author**

    A command that the file defines without arguments is replaced by its
    text. Another command that is used like a word ("\\ours{} is") is
    replaced by its name.

- **Caller-defined citations**

    Each ``\\cite``-family command is replaced by the caller's text.

Module Structure
----------------

- ``LATEX_CITE`` and ``NOT_CITING``

    The citation command, and citation-like commands that do not cite.

- ``LATEX_SUFFIXES``

    The suffixes of files with LaTeX text.

- ``without_comment``

    One line without its comment.

- ``own_commands``

    The commands that a file defines, with their text.

- ``readable_latex``

    One line of LaTeX as readable text.

- ``printed_marks``

    LaTeX text with its commands, but with quotation marks and accents as
    printed.

Examples
--------
>>> from kilin.tools._shared.latex_text import own_commands, readable_latex
>>> readable_latex(r"As \\emph{shown} \\cite{a}. % note", lambda m: "[1]")
'As shown [1]. '
>>> commands = own_commands("\\\\newcommand{\\\\ours}{Our App}")
>>> readable_latex("\\\\ours{} is local.", lambda m: "", commands)
'Our App is local.'

"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import re
from typing import Final
import unicodedata

from kilin.sources.extensions.sources_tex import _ACCENTS, _LETTERS

__all__ = [
    "LATEX_CITE",
    "LATEX_SUFFIXES",
    "NOT_CITING",
    "own_commands",
    "printed_marks",
    "readable_latex",
    "without_comment",
]

LATEX_SUFFIXES: Final[frozenset[str]] = frozenset({".tex", ".bbl", ".bib"})

# A citation command with its optional notes and its keys.
LATEX_CITE: Final[re.Pattern[str]] = re.compile(
    r"\\(?P<name>[A-Za-z]*[Cc]ite[A-Za-z]*)\*?"
    r"(?:\s*\[[^\]]*\]){0,2}\s*\{(?P<keys>[^{}]*)\}"
)
# Citation-like commands that do not cite in the text (lower case).
NOT_CITING: Final[frozenset[str]] = frozenset({
    "nocite", "citeauthor", "citeyear", "citeyearpar",
})
# A web address, in which "%20" and "~" are signs like others.
_ADDRESS: Final[str] = r"(https?://(?:[^\s{}%]|%(?=[0-9A-Fa-f]{2}))*)"
# A comment: from an unescaped % to the end of the line.
_COMMENT: Final[re.Pattern[str]] = re.compile(rf"{_ADDRESS}|(?<!\\)%.*$")
# A space that does not break: "Fig.~2". Behind a backslash, it is an accent.
_TIE: Final[re.Pattern[str]] = re.compile(rf"{_ADDRESS}|(?<!\\)~")
_INLINE_MATH: Final[re.Pattern[str]] = re.compile(
    r"(?<!\\)\$((?:\\.|[^$\\])*)\$|\\\((.*?)\\\)"
)
# A line that starts a section: its title becomes a sentence of its own.
_HEADING: Final[re.Pattern[str]] = re.compile(
    r"^\s*\\(?:part|chapter|section|subsection|subsubsection|paragraph)"
    r"(?![A-Za-z])"
)
_REFERENCE: Final[re.Pattern[str]] = re.compile(
    r"\\(?:ref|eqref|autoref|cref|Cref|pageref)\*?\s*\{[^{}]*\}"
)
_DROPPED: Final[re.Pattern[str]] = re.compile(
    r"\\(?:label|begin|end|includegraphics|input|include|bibliography"
    r"|bibliographystyle|addbibresource|vspace|hspace)\*?"
    r"(?:\s*\[[^\]]*\])?\s*\{[^{}]*\}"
)
_WRAPPED: Final[re.Pattern[str]] = re.compile(
    r"\\[A-Za-z]+\*?\s*(?:\[[^\]]*\])?\{([^{}]*)\}"
)
_COMMAND: Final[re.Pattern[str]] = re.compile(r"\\[A-Za-z]+\*?")
# A command before a brace or another command, whose text must not become a
# part of its name: "{\relax}Text", "\relax\emph{text}".
_GLUED: Final[re.Pattern[str]] = re.compile(r"(\\[A-Za-z]+)(?=[}\\])")
# A line that defines a command or an environment: it prints nothing.
_DEFINITION_LINE: Final[re.Pattern[str]] = re.compile(
    r"^\s*\\(?:(?:re)?newcommand|providecommand|DeclareRobustCommand|def"
    r"|DeclareMathOperator|(?:re)?newenvironment)(?![A-Za-z])"
)
# A command defined without arguments, up to the brace that opens its text:
# "\newcommand{\ours}", "\newcommand\ours" or "\def\ours".
_DEFINITION: Final[re.Pattern[str]] = re.compile(
    r"\\(?:(?:re)?newcommand|providecommand|DeclareRobustCommand|def)"
    r"(?![A-Za-z])\*?\s*(?:\{\s*\\([A-Za-z]+)\s*\}|\\([A-Za-z]+))\s*(?=\{)"
)
# How deep definitions that use each other are followed.
_DEFINITION_DEPTH: Final[int] = 5
_NAMED: Final[re.Pattern[str]] = re.compile(r"\\([A-Za-z]+)(?:\{\})?")
# A command used like a word: with empty braces ("\ours{} is") or before a
# control space ("\ours\ is").
_WORD: Final[re.Pattern[str]] = re.compile(r"\\([A-Za-z]+)(?:\{\}|(?=\\ ))")
# Commands that print nothing without an argument, also when they are written
# like a word: layout, fonts, LaTeX's own names ("\textbackslash"), and
# commands whose argument is empty.
_SILENT: Final[re.Pattern[str]] = re.compile(
    r"text[a-z]+|xspace|protect|relax|null|item|(?:no)?indent|par"
    r"|newline|(?:no)?(?:line|page)break|newpage|clear(?:double)?page"
    r"|(?:small|med|big)skip|[hv]fill?|q?quad|enspace|thinspace"
    r"|centering|ragged(?:left|right)|maketitle|tableofcontents|appendix"
    r"|(?:front|main|back)matter|tiny|scriptsize|footnotesize|small"
    r"|normalsize|[Ll]arge|LARGE|[Hh]uge|bf|it|rm|sc|sf|tt|em|normalfont"
    r"|(?:bf|md)series|(?:it|sc|sl|up)shape|(?:rm|sf|tt)family"
    r"|emph|underline|url|href|code|footnote(?:mark|text)?|thanks|caption"
    r"|title|author|date|(?:sub)*section|(?:sub)?paragraph|chapter|part"
    r"|[hmf]box|makebox|[hv]?phantom"
)
# Letters written as commands ("S\o{}ren", "{\AA}str\"om"), with the braces
# or the space that end the command. "\j" is a j without its dot, for an
# accent ("\v{\j}").
_COMMAND_LETTERS: Final[dict[str, str]] = {**_LETTERS, "j": "ȷ"}
_LETTER: Final[re.Pattern[str]] = re.compile(
    r"\\(" + "|".join(_COMMAND_LETTERS) + r")(?![A-Za-z])(?:\{\}|[ \t]*)"
)
# Signs written as commands, mostly in math ("15\times15\,\mu m").
_SYMBOLS: Final[dict[str, str]] = {
    "times": "×", "pm": "±", "approx": "≈", "le": "≤", "leq": "≤",
    "ge": "≥", "geq": "≥", "ne": "≠", "neq": "≠", "ll": "≪", "gg": "≫",
    "sim": "~", "propto": "∝", "infty": "∞", "cdot": "·", "degree": "°",
    "circ": "°", "to": "→", "rightarrow": "→", "ldots": "…", "dots": "…",
    "cdots": "…", "textmu": "µ", "textdegree": "°",
    "textendash": "–", "textemdash": "—", "textunderscore": "_",
    "textasciitilde": "~", "textquoteleft": "‘", "textquoteright": "’",
    "TeX": "TeX", "LaTeX": "LaTeX",
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ",
    "epsilon": "ε", "varepsilon": "ε", "zeta": "ζ", "eta": "η",
    "theta": "θ", "kappa": "κ", "lambda": "λ", "mu": "µ", "nu": "ν",
    "xi": "ξ", "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ",
    "phi": "φ", "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω",
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ",
    "Pi": "Π", "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
}
_SYMBOL: Final[re.Pattern[str]] = re.compile(
    r"\\(" + "|".join(_SYMBOLS) + r")(?![A-Za-z])(?:\{\})?"
)
# A line break, which can say how much space follows: "\\", "\\*", "\\[2pt]".
_LINE_BREAK: Final[re.Pattern[str]] = re.compile(r"\\\\\*?(?:\[[^\]]*\])?")
# Space with a length, "\hskip 1em plus 0.5em", and what it costs to break a
# line, "\penalty0 ".
_LENGTH: Final[str] = r"\s*-?[\d.]+\s*[a-z]{2}"
_SPACE: Final[re.Pattern[str]] = re.compile(
    rf"\\[hv]skip{_LENGTH}(?:\s*(?:plus|minus){_LENGTH})*"
)
_NO_SPACE: Final[re.Pattern[str]] = re.compile(
    rf"\\kern{_LENGTH}|\\penalty\s*-?\d+[ ]?"
)
# Spacing commands ("vs.\ 81", "15\,µm") and TeX dashes and quotes.
_SPACING: Final[re.Pattern[str]] = re.compile(r"\\[ ,;:!/]")
_TYPOGRAPHY: Final[tuple[tuple[str, str], ...]] = (
    ("---", "—"), ("--", "–"), ("``", "“"), ("''", "”"),
)
# A quotation in single marks: "the `long tail' of". Its last mark is the sign
# of an apostrophe too, so it counts only behind a first one.
_SINGLE_QUOTES: Final[re.Pattern[str]] = re.compile(r"`([^`]+?)'(?!\w)")
# The last marks of a quotation in double marks. Without the first ones, "''"
# can be a derivative.
_LAST_MARKS: Final[re.Pattern[str]] = re.compile(r"“([^“”]*?)''(?!')")
# A command that writes a letter with an accent. An accent named by a letter
# counts only with braces, "\c{c}" or "{\c c}": "\d x" and "\u of" are commands
# of the author.
_ACCENT: Final[re.Pattern[str]] = re.compile(
    r"\\(?:([`'^\"~=.])\s*\{?|([ruvHck])\s*\{|[ruvHckbdt](?![A-Za-z])\s*\{?)"
    r"\s*([^\W\d_])\}?"
)
_ACCENT_IN_BRACES: Final[re.Pattern[str]] = re.compile(
    r"\{\\([ruvHck])\s+([^\W\d_])\}"
)
# A letter can have two accents: "\~{\^e}".
_ACCENTS_MAX: Final[int] = 2
# Braces that print nothing, and signs that need a backslash: "50\%", "a\_b".
_BRACES: Final[re.Pattern[str]] = re.compile(r"(?<!\\)[{}]")
_SIGN: Final[re.Pattern[str]] = re.compile(r"\\([&%$#_{}~^])")


def without_comment(line: str) -> str:
    """Return a line of LaTeX without its comment.

    Parameters
    ----------
    line: str
        The line.

    Returns
    -------
    str
        The text before the first "%" that has no backslash and is no part
        of a web address ("https://example.org/a%20b").

    """

    return _COMMENT.sub(r"\1", line)


def own_commands(text: str) -> dict[str, str]:
    """Return the commands that a LaTeX file defines without arguments.

    Parameters
    ----------
    text: str
        The file.

    Returns
    -------
    dict[str, str]
        LaTeX text by name of the command, for ``\\newcommand``,
        ``\\renewcommand``, ``\\providecommand``,
        ``\\DeclareRobustCommand`` and ``\\def``. The last definition of a
        name counts. Commands with arguments are left out.

    """

    text = "\n".join(without_comment(line) for line in text.split("\n"))
    commands = {}
    for match in _DEFINITION.finditer(text):
        end = _closing_brace(text, match.end())
        if end is not None:
            commands[match[1] or match[2]] = re.sub(
                r"\s+", " ", text[match.end() + 1:end]
            )
    return commands


def _closing_brace(text: str, start: int) -> int | None:
    """Return where the brace that opens at a position is closed.

    Parameters
    ----------
    text: str
        LaTeX text.
    start: int
        Position of an opening brace.

    Returns
    -------
    int | None
        Position of its closing brace, or None. Escaped braces do not
        count.

    """

    depth = 0
    for brace in re.finditer(r"\\.|[{}]", text[start:], flags=re.S):
        if brace[0] == "{":
            depth += 1
        elif brace[0] == "}":
            depth -= 1
            if not depth:
                return start + brace.start()
    return None


def readable_latex(
    line: str, cite: Callable[[re.Match[str]], str],
    commands: Mapping[str, str] | None = None, *, named: bool = True,
) -> str:
    """Return one line of LaTeX as readable text.

    Parameters
    ----------
    line: str
        One line.
    cite: Callable[[re.Match[str]], str]
        The text replacing each citation command (a ``LATEX_CITE`` match,
        with groups ``name`` and ``keys``).
    commands: Mapping[str, str] | None, optional
        The commands that the file defines (``own_commands``). Defaults to
        ``None``.
    named: bool, optional
        Whether an unknown command that is used like a word is printed as
        its name. In a bibliography, such commands are those of its style.
        Defaults to True.

    Returns
    -------
    str
        The line without its comment, the author's own commands as their
        text, citations as ``cite`` writes them, math kept without
        brackets (so "[0, 1]" is not a citation), letters, accents and
        common signs printed ("\\o" as "ø", "\\times" as "×"), spacing
        commands and line breaks as spaces, TeX dashes and quotes printed,
        section titles ending with a full stop so they do not join the
        next sentence, cross-references as "(ref)", formatting commands
        reduced to their words, unknown commands with empty braces as
        their names, other commands and braces removed. Empty for a line
        that defines a command.

    """

    text = without_comment(line)
    if _DEFINITION_LINE.match(text):
        return ""
    text = _NO_SPACE.sub("", _SPACE.sub(" ", _LINE_BREAK.sub(" ", text)))
    text = _with_definitions(text, commands or {})
    text = _TIE.sub(lambda match: match[1] or " ", text)
    text = LATEX_CITE.sub(cite, text)
    text = _INLINE_MATH.sub(_math, text)
    text = _SYMBOL.sub(lambda match: _SYMBOLS[match[1]], text)
    text = _LETTER.sub(lambda match: _COMMAND_LETTERS[match[1]], text)
    text = _WORD.sub(
        lambda match: match[1]
        if named and not _SILENT.fullmatch(match[1]) else "",
        text,
    )
    text = _SPACING.sub(
        lambda match: " " if match.group(0)[1] in " ," else "", text
    )
    for tex, printed in _TYPOGRAPHY:
        text = text.replace(tex, printed)
    heading = _HEADING.match(text) is not None
    text = _REFERENCE.sub("(ref)", text)
    text = _DROPPED.sub("", text)
    text = _ACCENT_IN_BRACES.sub(r"\\\1{\2}", text)
    for _ in range(_ACCENTS_MAX):
        text = _ACCENT.sub(_accented, text)
    # The marks of accents are gone now. What is left opens a quotation, which
    # can end on another line. In Markdown, it would begin code.
    text = _SINGLE_QUOTES.sub(r"‘\1’", text).replace("`", "‘")
    previous = None
    while previous != text:
        previous, text = text, _WRAPPED.sub(r"\1", _GLUED.sub(r"\1{}", text))
    text = _BRACES.sub("", _COMMAND.sub("", text))
    text = _SIGN.sub(r"\1", text)
    if heading and text.strip() and text.rstrip()[-1] not in ".?!:":
        text = text.rstrip() + "."
    return text


def printed_marks(text: str) -> str:
    """Return LaTeX text with quotation marks and accents as printed.

    This is for text that an answer shows as the file has it, with all of its
    commands. In Markdown, the "`" of such a mark would begin code.

    Parameters
    ----------
    text: str
        Text of a LaTeX file.

    Returns
    -------
    str
        The text with "“long” and è" for "``long'' and \\`e".

    """

    text = _ACCENT.sub(_accented, text.replace("``", "“"))
    text = _LAST_MARKS.sub(r"“\1”", text)
    return _SINGLE_QUOTES.sub(r"‘\1’", text).replace("`", "‘")


def _with_definitions(text: str, commands: Mapping[str, str]) -> str:
    """Return a line with the author's own commands as their text.

    Parameters
    ----------
    text: str
        One line.
    commands: Mapping[str, str]
        The commands that the file defines.

    Returns
    -------
    str
        The line; a definition may use other definitions.

    """

    for _ in range(_DEFINITION_DEPTH if commands else 0):
        previous, text = text, _NAMED.sub(
            lambda match: commands.get(match[1], match[0]), text
        )
        if text == previous:
            break
    return text


def _math(match: re.Match[str]) -> str:
    """Return inline math without its signs and square brackets.

    Parameters
    ----------
    match: re.Match[str]
        The math (``_INLINE_MATH``).

    Returns
    -------
    str
        Its content with common signs printed. A command is never printed
        by its name here.

    """

    text = _SYMBOL.sub(
        lambda symbol: _SYMBOLS[symbol[1]],
        (match[1] or match[2] or "")
        .replace("^\\circ", "°").replace("^{\\circ}", "°"),
    )
    return _WORD.sub("", text).replace("[", "(").replace("]", ")")


def _accented(match: re.Match[str]) -> str:
    """Return the letter that an accent command writes.

    Parameters
    ----------
    match: re.Match[str]
        The command (``_ACCENT``).

    Returns
    -------
    str
        The letter with its accent if there is such a letter, otherwise
        the plain letter.

    """

    letter = {"ı": "i", "ȷ": "j"}.get(match[3], match[3])
    composed = unicodedata.normalize(
        "NFC", letter + _ACCENTS.get(match[1] or match[2], "")
    )
    return composed if len(composed) == 1 else letter
