"""Verify which signs inside a line mark text in an answer, and which do not.

The page's own renderer runs in Node.js with a small DOM. The same signs are
marks of Markdown and ordinary signs: stars of bold text and of a product,
underscores of italics and of a name.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from tests.kilin.gui._markdown_support import MarkdownFixture


class TestCodeInsideALine(MarkdownFixture):

    def test_any_number_of_backticks_enclose_code(self) -> None:
        self.check_shown({
            "Run `bake --slow *.txt` and `$x$ [1]`.":
                "Run <code>bake --slow *.txt</code> and"
                " <code>$x$ [1]</code>.",
            "Write ``a ` b`` or `` `a` `` to show some, not ``a``.":
                "Write <code>a ` b</code> or <code>`a`</code> to show"
                " some, not <code>a</code>.",
            "A block begins with ` ``` ` or ```` ``` ````.":
                "A block begins with <code>```</code> or <code>```</code>.",
            "The word ```rye``` and ``` oat ```.":
                "The word <code>rye</code> and <code>oat</code>.",
            "Run `bake\n--slow` now.": "Run <code>bake\n--slow</code> now.",
            "Begin with `- ` or ` x`, not with `  ` or ` rye `.":
                "Begin with <code>- </code> or <code> x</code>, not with"
                " <code>  </code> or <code>rye</code>.",
            "\u7528`.env`, f(`x`) and with`bake.py`":
                "\u7528<code>.env</code>, f(<code>x</code>) and"
                " with<code>bake.py</code>",
        })

    def test_end_of_code_without_its_beginning_is_no_beginning(self) -> None:
        self.check_shown({
            f"\u2026 {end}`{sign} it calls `bake`.":
                f"\u2026 {end}`{sign} it calls <code>bake</code>."
            for end, sign in (
                ("steam", ""), ("OVEN", ","), ("x2", "."), ("x\u2082", ";"),
                ("f(x)", ":"), ("a[0]", "!"), ("{x}", "?"), ("f(g(x)", ")"))
        })

    def test_other_backticks_stay(self) -> None:
        self.check_unchanged([
            "At 59\u00b0 51` N and 59\u00b0 47` N",
            "He calls it ``slow'' in ``Rye'' and ``Oat''",
            "See ``Rye, ``Oat, and `Wheat", "Two ``loose` and three ```",
            # An accent in LaTeX.
            "Voil\\`a, l\\`a",
        ])
        self.check_shown({
            "``Rye'' and `oat('')` (``Wheat'')":
                "``Rye'' and <code>oat('')</code> (``Wheat'')"})


class TestLoweredAndRaisedText(MarkdownFixture):

    def test_only_these_two_elements_are_read(self) -> None:
        self.check_shown({
            "H<sub>2</sub>O and 10<sup>-3</sup>":
                "H<sub>2</sub>O and 10<sup>-3</sup>",
            "x<sup>**n** + `a`</sup>":
                "x<sup><strong>n</strong> + <code>a</code></sup>",
            "`<sub>2</sub>` and CO<sub>2":
                "<code><sub>2</sub></code> and CO&lt;sub>2",
            "<sub></sub> and <sup>a<b></sup>":
                "&lt;sub>&lt;/sub> and &lt;sup>a&lt;b>&lt;/sup>",
            "<sub id=a>2</sub>": "&lt;sub id=a>2&lt;/sub>",
        })
        self.check_shown({
            "Rye<sup>[1]</sup>": "Rye<sup><cite>[1]</cite></sup>",
        }, cited=True)


class TestBoldItalicAndStruckText(MarkdownFixture):

    def test_marks_stand_inside_each_other(self) -> None:
        self.check_shown({
            "**A *slow* rise** takes a night.":
                "<strong>A <em>slow</em> rise</strong> takes a night.",
            "*a **very** slow rise*":
                "<em>a <strong>very</strong> slow rise</em>",
            "**Rise *slowly***: all night.":
                "<strong>Rise <em>slowly</em></strong>: all night.",
            "*Rise **slowly***": "<em>Rise <strong>slowly</strong></em>",
            "***Never*** open it.": "<em><strong>Never</strong></em> open it.",
            "***Never* open** it.": "<strong><em>Never</em> open</strong> it.",
            "__Rye__, _oat_, **_both_**, ___both___":
                "<strong>Rye</strong>, <em>oat</em>,"
                " <strong><em>both</em></strong>,"
                " <em><strong>both</strong></em>",
            "~~five **old**~~ six loaves":
                "<del>five <strong>old</strong></del> six loaves",
        })

    def test_marks_stand_beside_letters_and_other_signs(self) -> None:
        self.check_shown({
            "**H**ydration and pre**heat**ing":
                "<strong>H</strong>ydration and pre<strong>heat</strong>ing",
            "*slow*-rise (*or not*), **Time:**two hours":
                "<em>slow</em>-rise (<em>or not</em>),"
                " <strong>Time:</strong>two hours",
            "**2 * 3 loaves** and **3** more":
                "<strong>2 * 3 loaves</strong> and <strong>3</strong> more",
            "**The `oven*` names** and *`tray_a`*":
                "<strong>The <code>oven*</code> names</strong> and"
                " <em><code>tray_a</code></em>",
            "**A slow\nrise** is good.":
                "<strong>A slow\nrise</strong> is good.",
            "**https://example.org/a**":
                "<strong>https://example.org/a</strong>",
            # A slash between two words is not that of a path.
            "*m*/*z*, and/*or*, **rye**/*oat*, _slow_/_fast_":
                "<em>m</em>/<em>z</em>, and/<em>or</em>,"
                " <strong>rye</strong>/<em>oat</em>,"
                " <em>slow</em>/<em>fast</em>",
            "The *n*th loaf, **CO**2 and *loaf*.bake()":
                "The <em>n</em>th loaf, <strong>CO</strong>2 and"
                " <em>loaf</em>.bake()",
            "**Rye (**old**)**, __Flour b_1__ and __12__":
                "<strong>Rye (<strong>old</strong>)</strong>,"
                " <strong>Flour b_1</strong> and <strong>12</strong>",
            "***Rye***/*oat*, 5 *cm*\u00b2, *... or not*, Oats**(a)**":
                "<em><strong>Rye</strong></em>/<em>oat</em>, 5"
                " <em>cm</em>\u00b2, <em>... or not</em>,"
                " Oats<strong>(a)</strong>",
            # In Chinese, no space stands beside a mark.
            "\u6c34*\u5f88*\u70ed, \u7b2c**2**\u7ae0,"
            " *pH*\u503c, *\u6c34\u6e29*pH":
                "\u6c34<em>\u5f88</em>\u70ed,"
                " \u7b2c<strong>2</strong>\u7ae0, <em>pH</em>\u503c,"
                " <em>\u6c34\u6e29</em>pH",
        })

    def test_mark_without_a_partner_is_text(self) -> None:
        self.check_shown({
            "**A *slow rise** is good.":
                "<strong>A *slow rise</strong> is good.",
            "*a **b* c**": "<em>a **b</em> c**",
            "**open and *closed*": "**open and <em>closed</em>",
        })
        self.check_unchanged([
            "*a** b", "**a* b", "a ** b and ~~c", "Stars: **** and **"])

    def test_signs_of_sums_names_and_code_stay(self) -> None:
        self.check_unchanged([
            # Products, powers and functions.
            "2 * 3* 4, a*b* c, 2*3* 4, a *bc*d and 2 *3*4",
            "(a + b)*(c - d) = (e + f)*(g - h)", "x[i]*(a) + y[i]*(b)",
            "{a}*{b} + {c}*{d}", "a *(b)*c, a *[b]*c and a *{b}*c",
            "*rye, m*a, M*A, m*3, (m)*a, x[0]*a, {m}*a, 2*b*c and a*b*c",
            "x**2 + y**2", "X**2 + Y**2", "2**3 + 3**2",
            "(a)**2 + (b)**2", "a[0]**2 + b[0]**2", "{a}**2 + {b}**2",
            "\u03b1*\u03b2*\u03b3 and \u03b1**2 + \u03b2**2",
            "V = \u03c0r\u00b2*h and A = 2\u03c0r*(h)", "Q*(a) = Q*(b)",
            "f^*(x) = g^*(x)", "b = (X'*X)*(y)",
            "\u2211_{i} a_i + \u2211_{j} b_j",
            # Names, also in other languages.
            "snake_case_name, file_name_ and x2_y_",
            "_a_b, _x_2", "niv\u00e5_\u00e5r_", "_\u00e5r_\u00f6ver",
            "__init__, __main__, __FILE__, __A_1__ and _a_b_",
            "f(*args, **kwargs), g(*args, **kwargs)", "f(*a), g(b,*a)",
            # Files, addresses and patterns.
            "Files *.py and a/*", "a/**/b/**/c", "a/**/*b or oat*",
            "All *.py or oat*, and *.* too", "Use .*rye.* here",
            "https://example.org/?q=_x_&b=~~c~~",
            # Comments of C, footnotes, and \LaTeX{} with its "~".
            "/* bake */ oat*", "/*bake*/ and /*eat*/",
            "char *rye; /* old */", "-*- mode: c -*-",
            "Ada Lind a,*, Edda Berg b,*", "Rye & old \\\\*",
            "Fig.~2, Tab.~3 and ~~~waves~~~", "\\_x\\_ and \\~~x~~",
        ])
        self.check_shown({"3 \\* 4 and \\*x\\*": "3 * 4 and *x*"})

    def test_sign_in_quotation_marks_or_brackets_is_meant_itself(self) -> None:
        pairs = ("\"\"", "''", "\u201c\u201d", "\u2018\u2019", "\u201e\u201c",
                 "\u201d\u201d", "\u00ab\u00bb", "()", "[]", "{}")
        self.check_unchanged([
            text for before, after in pairs for sign in ("*", "**", "_")
            for text in (
                f"{sign}Rye {before}{sign}{after}",
                f"Type {before}{sign}{after} or rye{sign}",
            )
        ])
