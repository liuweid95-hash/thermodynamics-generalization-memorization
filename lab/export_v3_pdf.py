#!/usr/bin/env python3
"""
Single-Source Manuscript Compiler & PDF Exporter (v3 Camera-Ready)
==================================================================
Reads paper/main.tex, paper/supplement.tex, and paper/refs.bib as the SINGLE
canonical source of truth and compiles them into:
  1. paper/Manuscript_v3_Main_EN.pdf     (APS PRE two-column main text + Figs 1-4 + Refs)
  2. paper/Manuscript_v3_Complete_EN.pdf (Main text + single-column Supplemental Material S1-S5)
  3. paper/manuscript_complete_en.md     (Synchronized standalone Markdown from identical source)

Zero hand-copied formulas, tables, or citations — guarantees 100% synchronization
across LaTeX, Markdown, and rendered PDFs.
"""

import os
import re
import subprocess
import sys

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

CSS = r"""
@page {
  size: letter;
  margin: 0.46in 0.48in 0.50in 0.48in;
  @bottom-center {
    content: counter(page);
    font-family: "Times New Roman", Times, Georgia, serif;
    font-size: 8.5pt;
    color: #333;
  }
}
@page :first {
  @bottom-center {
    content: counter(page);
  }
}

* { box-sizing: border-box; }

body {
  font-family: "Times New Roman", "STIXGeneral", Times, Georgia, serif;
  font-size: 8.75pt;
  line-height: 1.23;
  color: #111;
  margin: 0;
  padding: 0;
  text-rendering: optimizeLegibility;
}

.journal-banner {
  border-top: 2px solid #111;
  border-bottom: 0.75px solid #555;
  padding: 2.5px 0 3.5px 0;
  margin-bottom: 8px;
  display: flex;
  justify-content: space-between;
  font-size: 7.2pt;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: #333;
  white-space: nowrap;
}

.title-block {
  text-align: center;
  margin-bottom: 8px;
}

.paper-title {
  font-size: 13.6pt;
  font-weight: 700;
  line-height: 1.18;
  margin: 0 0 5px 0;
  color: #000;
}

.authors { font-size: 9.5pt; margin: 0 0 2px 0; }
.affil { font-size: 8.4pt; font-style: italic; color: #333; margin: 0 0 2px 0; }
.date-line { font-size: 7.9pt; color: #555; margin: 0 0 6px 0; }

.abstract-box {
  width: 90%;
  margin: 0 auto 8px auto;
  text-align: justify;
  font-size: 8.05pt;
  line-height: 1.22;
  hyphens: auto;
}

.main-twocol {
  column-count: 2;
  column-gap: 0.22in;
  text-align: justify;
  hyphens: auto;
}

.main-twocol h2.sec-head {
  font-size: 9.1pt;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  text-align: center;
  margin: 8pt 0 4pt 0;
  color: #000;
  break-after: avoid;
}

.main-twocol h3.subsec-head {
  font-size: 8.7pt;
  font-weight: 700;
  text-align: left;
  margin: 6pt 0 3pt 0;
  color: #111;
  break-after: avoid;
}

.main-twocol p {
  margin: 0 0 4.2pt 0;
  text-indent: 1.05em;
}

.main-twocol p.no-indent { text-indent: 0; }

.main-twocol ul.tex-enum {
  list-style: none;
  margin: 2pt 0 4pt 0;
  padding-left: 0;
}

.main-twocol ul.tex-enum li {
  margin: 0 0 3.5pt 0;
  text-indent: 0;
}

.runin { font-style: italic; }

.eq-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin: 4.2pt 0;
  break-inside: avoid;
  page-break-inside: avoid;
}

.eq-math {
  flex: 1 1 auto;
  text-align: center;
  overflow-x: visible;
  font-size: 7.9pt;
}

.eq-num {
  flex: 0 0 auto;
  margin-left: 4px;
  font-size: 8.0pt;
  color: #111;
}

.fig-wide {
  column-span: all;
  margin: 5.5pt 0 6.5pt 0;
  padding: 3.5pt 0 3pt 0;
  border-top: 0.5px solid #ddd;
  border-bottom: 0.5px solid #ddd;
  break-inside: avoid;
  page-break-inside: avoid;
}

.fig-wide img {
  display: block;
  width: 93%;
  max-height: 3.75in;
  object-fit: contain;
  margin: 0 auto 3pt auto;
}

.fig-wide.fig-short img { max-height: 2.50in; }

.fig-caption {
  font-size: 7.65pt;
  line-height: 1.20;
  text-align: justify;
  color: #1a1a1a;
  margin: 0;
  text-indent: 0 !important;
}

.refs-section {
  margin-top: 7pt;
  border-top: 0.8px solid #666;
  padding-top: 4.5pt;
}

.refs-list {
  margin: 0;
  padding-left: 15pt;
  font-size: 7.15pt;
  line-height: 1.16;
}

.refs-list li {
  margin-bottom: 1.5pt;
  text-align: left;
  hyphens: none;
}

.sm-page-break {
  page-break-before: always;
  break-before: page;
}

.sm-container {
  font-size: 8.95pt;
  line-height: 1.27;
  text-align: justify;
  hyphens: auto;
}

.sm-container h2 {
  font-size: 10.2pt;
  font-weight: 700;
  margin: 8.5pt 0 4pt 0;
  padding-bottom: 1.5pt;
  border-bottom: 0.75px solid #bbb;
  color: #000;
  break-after: avoid;
}

.sm-container h3 {
  font-size: 9.15pt;
  font-weight: 700;
  margin: 6pt 0 2.5pt 0;
  color: #111;
  break-after: avoid;
}

.sm-container p { margin: 0 0 3.8pt 0; }
.sm-container .eq-math { font-size: 8.75pt; }
.sm-container ul.tex-enum {
  list-style: none;
  margin: 2.8pt 0 4.5pt 0;
  padding-left: 14pt;
}
.sm-container ul.tex-enum li { margin-bottom: 2pt; }

.sm-fig {
  margin: 5.5pt 0;
  break-inside: avoid;
  page-break-inside: avoid;
}

.sm-fig img {
  display: block;
  width: 80%;
  margin: 0 auto 3pt auto;
}

table.prl-table {
  width: 100%;
  border-collapse: collapse;
  margin: 5.5pt 0 7.5pt 0;
  font-size: 7.15pt;
  line-height: 1.21;
  break-inside: avoid;
  page-break-inside: avoid;
}

table.prl-table caption {
  caption-side: top;
  text-align: left;
  font-size: 7.95pt;
  margin-bottom: 3pt;
  color: #111;
}

table.prl-table th, table.prl-table td {
  padding: 2.2pt 3.0pt;
  text-align: center;
  border-bottom: 0.4px solid #ccc;
}

table.prl-table th:first-child, table.prl-table td:first-child {
  text-align: left;
}

table.prl-table thead th {
  border-top: 1.1px solid #111;
  border-bottom: 0.8px solid #111;
  font-weight: 700;
  background: #fafafa;
}

table.prl-table tbody tr:last-child td {
  border-bottom: 1.1px solid #111;
}

code {
  font-family: "Menlo", "Courier New", monospace;
  font-size: 0.87em;
  background: #f4f4f4;
  padding: 0 2px;
  border-radius: 2px;
}

.katex { font-size: 1.0em !important; }
"""


# ---------------------------------------------------------------------------
# Balanced-Brace & TeX Accent Utilities
# ---------------------------------------------------------------------------
ACCENT_MAP = {
    r"It\^o": "Itô",
    r"It{\^o}": "Itô",
    r"R\'enyi": "Rényi",
    r"R{\'e}nyi": "Rényi",
    r"Gy\"ongy": "Gyöngy",
    r"Gy{\"o}ngy": "Gyöngy",
    r"Hyv\"arinen": "Hyvärinen",
    r"Hyv{\"a}rinen": "Hyvärinen",
    r"Istv{\'a}n": "István",
    r"Alfr{\'e}d": "Alfréd",
    r"\'e": "é",
    r"{\'e}": "é",
    r"\"o": "ö",
    r"{\"o}": "ö",
    r"\"a": "ä",
    r"{\"a}": "ä",
    r"\^o": "ô",
    r"{\^o}": "ô",
    r"\'a": "á",
    r"{\'a}": "á",
}


def decode_accents(s):
    for k, v in ACCENT_MAP.items():
        s = s.replace(k, v)
    return s


def read_brace_group(text, open_idx):
    """Given text[open_idx] == '{', return (inner_str, next_idx_after_close)."""
    assert text[open_idx] == "{"
    j = open_idx + 1
    n = len(text)
    depth = 1
    while j < n and depth > 0:
        if text[j] == "{" and text[j - 1] != "\\":
            depth += 1
        elif text[j] == "}" and text[j - 1] != "\\":
            depth -= 1
        j += 1
    return text[open_idx + 1 : j - 1], j


def replace_cmd_balanced(text, cmd, repl_fn, trailing_label=False):
    """Replace \\cmd{...} (and optional \\label{...}) using balanced-brace matching."""
    pattern = "\\" + cmd + "{"
    out = []
    i = 0
    n = len(text)
    while i < n:
        idx = text.find(pattern, i)
        if idx == -1:
            out.append(text[i:])
            break
        # Ensure we don't match a suffix of a longer command name
        if idx > 0 and text[idx - 1] == "\\":
            out.append(text[i : idx + len(pattern)])
            i = idx + len(pattern)
            continue
        out.append(text[i:idx])
        inner, j = read_brace_group(text, idx + len(pattern) - 1)
        if trailing_label:
            lm = re.match(r"\s*\\label\{[^}]*\}", text[j:])
            if lm:
                j += lm.end()
        out.append(repl_fn(inner))
        i = j
    return "".join(out)


def replace_cmd2_balanced(text, cmd_prefix, repl_fn):
    """Replace e.g. \\renewcommand{\\thetable}{...} where the second arg has balanced braces."""
    out = []
    i = 0
    n = len(text)
    while i < n:
        idx = text.find(cmd_prefix, i)
        if idx == -1:
            out.append(text[i:])
            break
        out.append(text[i:idx])
        open_idx = idx + len(cmd_prefix)
        if open_idx < n and text[open_idx] == "{":
            inner, j = read_brace_group(text, open_idx)
            out.append(repl_fn(inner))
            i = j
        else:
            out.append(cmd_prefix)
            i = open_idx
    return "".join(out)


def expand_math_macros(m):
    """Expand custom LaTeX macros inside math mode for KaTeX & Markdown."""
    m = m.replace(r"\mathrm{It\hat{o}}", r"\text{Itô}")
    m = re.sub(r"\\E(?![A-Za-z])", r"\\mathbb{E}", m)
    m = re.sub(r"\\R(?![A-Za-z])", r"\\mathbb{R}", m)
    m = re.sub(r"\\gen(?![A-Za-z])", r"\\mathrm{gen}", m)
    m = re.sub(r"\\dd(?![A-Za-z])", r"\\mathrm{d}", m)
    m = re.sub(r"\\Tr(?![A-Za-z])", r"\\mathrm{Tr}", m)
    return m


# ---------------------------------------------------------------------------
# BibTeX Parser (APS PRE formatting)
# ---------------------------------------------------------------------------
def parse_bibtex(bib_path):
    with open(bib_path, "r", encoding="utf-8") as f:
        raw = f.read()
    entries = {}
    i = 0
    n = len(raw)
    while i < n:
        at = raw.find("@", i)
        if at == -1:
            break
        m = re.match(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", raw[at:])
        if not m:
            i = at + 1
            continue
        etype = m.group(1).lower()
        key = m.group(2).strip()
        pos = at + m.end()
        depth = 1
        start = pos
        while pos < n and depth > 0:
            if raw[pos] == "{":
                depth += 1
            elif raw[pos] == "}":
                depth -= 1
            pos += 1
        body = raw[start : pos - 1]
        i = pos

        fields = {}
        fpos = 0
        bn = len(body)
        while fpos < bn:
            fm = re.match(r"\s*([A-Za-z0-9_]+)\s*=\s*", body[fpos:])
            if not fm:
                fpos += 1
                continue
            fname = fm.group(1).lower()
            fpos += fm.end()
            if fpos >= bn:
                break
            if body[fpos] == "{":
                val, fpos = read_brace_group(body, fpos)
            elif body[fpos] == '"':
                val_start = fpos + 1
                fpos += 1
                while fpos < bn and body[fpos] != '"':
                    fpos += 1
                val = body[val_start:fpos]
                fpos += 1
            else:
                val_start = fpos
                while fpos < bn and body[fpos] not in ",\n":
                    fpos += 1
                val = body[val_start:fpos].strip()
            fields[fname] = re.sub(r"\s+", " ", val.strip())
            while fpos < bn and body[fpos] in " ,\t\r\n":
                fpos += 1
        entries[key] = {"type": etype, "fields": fields}
    return entries


def format_authors_aps(author_str):
    authors = [a.strip() for a in re.split(r"\s+and\s+", decode_accents(author_str))]
    formatted = []
    for a in authors:
        # Preserve brace-grouped surnames like {Van Vu}
        tokens = re.findall(r"\{[^}]*\}|\S+", a)
        tokens = [t[1:-1] if (t.startswith("{") and t.endswith("}")) else t for t in tokens]
        if len(tokens) <= 1:
            formatted.append(tokens[0] if tokens else "")
        else:
            initials = [p if p.endswith(".") else (p[0] + ".") for p in tokens[:-1]]
            formatted.append(" ".join(initials) + " " + tokens[-1])
    if len(formatted) == 1:
        return formatted[0]
    if len(formatted) == 2:
        return f"{formatted[0]} and {formatted[1]}"
    return ", ".join(formatted[:-1]) + ", and " + formatted[-1]


def format_bib_entry(entry, mode="html"):
    etype = entry["type"]
    f = entry["fields"]
    if "author" not in f and "note" in f:
        return convert_inline_tex(f["note"], {}, {}, mode=mode)
    auth = format_authors_aps(f.get("author", ""))
    title = decode_accents(f.get("title", "")).replace("{", "").replace("}", "").replace("--", "–")
    year = f.get("year", "")
    it = (lambda x: f"<i>{x}</i>") if mode == "html" else (lambda x: f"*{x}*")
    bf = (lambda x: f"<b>{x}</b>") if mode == "html" else (lambda x: f"**{x}**")

    if etype == "article":
        jour = decode_accents(f.get("journal", ""))
        vol = f.get("volume", "")
        pages = f.get("pages", "").replace("--", "–")
        s = f"{auth}, {title}, {it(jour)} {bf(vol)}, {pages} ({year})"
        if "doi" in f:
            s += f", doi:{f['doi']}"
        elif "note" in f:
            s += f" [{f['note']}]"
        return s + "."
    elif etype == "inproceedings":
        bk = decode_accents(f.get("booktitle", ""))
        vol = f.get("volume", "")
        pages = f.get("pages", "").replace("--", "–")
        vol_str = f" {bf(vol)}" if vol else ""
        pg_str = f", pp. {pages}" if pages else ""
        return f"{auth}, {title}, in {it(bk)}{vol_str}{pg_str} ({year})."
    elif etype == "incollection":
        bk = decode_accents(f.get("booktitle", ""))
        series = f.get("series", "")
        vol = f.get("volume", "")
        pages = f.get("pages", "").replace("--", "–")
        pub = f.get("publisher", "")
        ser_str = f", {series} {bf(vol)}" if series else ""
        return f"{auth}, {title}, in {it(bk)}{ser_str}, pp. {pages} ({pub}, {year})."
    else:
        eprint = f.get("eprint", "")
        pclass = f.get("primaryclass", "")
        if eprint:
            pc = f" [{pclass}]" if pclass else ""
            return f"{auth}, {title}, arXiv:{eprint}{pc} ({year})."
        note = f.get("note", "")
        return f"{auth}, {title}, {note} ({year})."


def compress_cite_nums(nums):
    nums = sorted(set(nums))
    if not nums:
        return ""
    ranges = []
    start = prev = nums[0]
    for x in nums[1:]:
        if x == prev + 1:
            prev = x
        else:
            ranges.append((start, prev))
            start = prev = x
    ranges.append((start, prev))
    parts = []
    for a, b in ranges:
        if a == b:
            parts.append(str(a))
        elif b == a + 1:
            parts.append(f"{a},{b}")
        else:
            parts.append(f"{a}–{b}")
    return "[" + ",".join(parts) + "]"


# ---------------------------------------------------------------------------
# Inline LaTeX Converter (Math-Safe)
# ---------------------------------------------------------------------------
def convert_inline_tex(text, cite_map, ref_map, mode="html"):
    text = re.sub(r"(?<!\\)%.*", "", text)
    math_slots = []

    def stash_math(m):
        idx = len(math_slots)
        inner = expand_math_macros(m.group(1))
        math_slots.append(inner)
        return f"@@MATH{idx}@@"

    text = re.sub(r"(?<!\\)\$(.+?)(?<!\\)\$", stash_math, text, flags=re.S)
    text = decode_accents(text)

    def repl_cite(keys_str):
        keys = [k.strip() for k in keys_str.split(",") if k.strip()]
        nums = [cite_map[k] for k in keys if k in cite_map]
        if len(nums) != len(keys):
            missing = [k for k in keys if k not in cite_map]
            raise ValueError(f"Missing citation keys: {missing}")
        return compress_cite_nums(nums)

    text = replace_cmd_balanced(text, "cite", repl_cite)

    def repl_eqref(lbl):
        lbl = lbl.strip()
        if lbl not in ref_map:
            raise ValueError(f"Undefined eqref label: {lbl}")
        return f"({ref_map[lbl]})"

    def repl_ref(lbl):
        lbl = lbl.strip()
        if lbl not in ref_map:
            raise ValueError(f"Undefined ref label: {lbl}")
        return ref_map[lbl]

    text = replace_cmd_balanced(text, "eqref", repl_eqref)
    text = replace_cmd_balanced(text, "ref", repl_ref)

    if mode == "html":
        text = replace_cmd_balanced(text, "textit", lambda s: f"<i>{convert_inline_tex(s, cite_map, ref_map, mode)}</i>")
        text = replace_cmd_balanced(text, "emph", lambda s: f"<i>{convert_inline_tex(s, cite_map, ref_map, mode)}</i>")
        text = replace_cmd_balanced(text, "textbf", lambda s: f"<b>{convert_inline_tex(s, cite_map, ref_map, mode)}</b>")
        text = replace_cmd_balanced(
            text,
            "texttt",
            lambda s: "<code>" + s.replace(r"\_", "_").replace(r"\&", "&amp;") + "</code>",
        )
        text = replace_cmd_balanced(
            text,
            "url",
            lambda s: f'<a href="{s}" style="color:#1b4f9c;text-decoration:none;word-break:break-all;"><code>{s}</code></a>',
        )
    else:
        text = replace_cmd_balanced(text, "textit", lambda s: f"*{convert_inline_tex(s, cite_map, ref_map, mode)}*")
        text = replace_cmd_balanced(text, "emph", lambda s: f"*{convert_inline_tex(s, cite_map, ref_map, mode)}*")
        text = replace_cmd_balanced(text, "textbf", lambda s: f"**{convert_inline_tex(s, cite_map, ref_map, mode)}**")
        text = replace_cmd_balanced(
            text,
            "texttt",
            lambda s: "`" + s.replace(r"\_", "_").replace(r"\&", "&") + "`",
        )
        text = replace_cmd_balanced(
            text,
            "url",
            lambda s: f"<{s}>",
        )

    text = text.replace("``", "“").replace("''", "”")
    if mode == "html":
        text = re.sub(r"`([^`\n]+)`", r"<code>\1</code>", text)
    text = text.replace("---", "—").replace("--", "–")
    text = text.replace(r"\ ", " ")
    text = text.replace(r"\&", "&amp;" if mode == "html" else "&")
    text = text.replace(r"\%", "%")
    text = text.replace(r"\_", "_")
    text = text.replace("~", "&nbsp;" if mode == "html" else " ")
    text = text.replace(r"\,", " ")

    for idx, inner in enumerate(math_slots):
        text = text.replace(f"@@MATH{idx}@@", f"${inner}$")

    return text


# ---------------------------------------------------------------------------
# Document Scanner (Collect Labels & Citations in Exact Appearance Order)
# ---------------------------------------------------------------------------
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]


def scan_doc_metadata(tex_body, is_sm=False, cite_order=None):
    if cite_order is None:
        cite_order = []
    ref_map = {}

    for m in re.finditer(r"\\cite\{([^}]*)\}", tex_body):
        for k in m.group(1).split(","):
            k = k.strip()
            if k and k not in cite_order:
                cite_order.append(k)

    # Pre-replace balanced \renewcommand{\thetable}{...} so regex scan never splits nested braces
    tmp = replace_cmd2_balanced(
        tex_body,
        r"\renewcommand{\theHtable}",
        lambda inner: "",
    )
    tmp = replace_cmd2_balanced(
        tmp,
        r"\renewcommand{\thetable}",
        lambda inner: f"@@THETABLE[{inner}]@@",
    )

    eq_idx = 0
    fig_idx = 0
    tab_idx = 0
    custom_tab_label = None

    block_re = re.compile(
        r"(@@THETABLE\[([^\]]*)\]@@)"
        r"|(\\setcounter\{table\}\{(\d+)\})"
        r"|(\\begin\{(equation|align)\}(.*?)\\end\{\6\})"
        r"|(\\begin\{(figure\*?)\}(.*?)\\end\{\9\})"
        r"|(\\begin\{(table\*?)\}(.*?)\\end\{\12\})",
        re.S,
    )

    for m in block_re.finditer(tmp):
        if m.group(1):
            val = m.group(2).strip()
            custom_tab_label = None if r"\arabic" in val else val
        elif m.group(3):
            tab_idx = int(m.group(4))
        elif m.group(5):
            env = m.group(6)
            content = m.group(7)
            if env == "equation":
                eq_idx += 1
                num = f"S{eq_idx}" if is_sm else f"{eq_idx}"
                lm = re.search(r"\\label\{([^}]*)\}", content)
                if lm:
                    ref_map[lm.group(1).strip()] = num
            else:
                for line in re.split(r"\\\\", content):
                    if not line.strip():
                        continue
                    if r"\nonumber" in line or r"\notag" in line:
                        continue
                    eq_idx += 1
                    num = f"S{eq_idx}" if is_sm else f"{eq_idx}"
                    lm = re.search(r"\\label\{([^}]*)\}", line)
                    if lm:
                        ref_map[lm.group(1).strip()] = num
        elif m.group(8):
            fig_idx += 1
            num = f"S{fig_idx}" if is_sm else f"{fig_idx}"
            lm = re.search(r"\\label\{([^}]*)\}", m.group(10))
            if lm:
                ref_map[lm.group(1).strip()] = num
        elif m.group(11):
            if custom_tab_label is not None:
                num = custom_tab_label
            else:
                tab_idx += 1
                num = f"S{tab_idx}" if is_sm else f"{tab_idx}"
            lm = re.search(r"\\label\{([^}]*)\}", m.group(13))
            if lm:
                ref_map[lm.group(1).strip()] = num

    return ref_map, cite_order


# ---------------------------------------------------------------------------
# Block Compiler (TeX Body -> HTML & Markdown)
# ---------------------------------------------------------------------------
def parse_tabular(tab_tex, cite_map, ref_map, mode="html"):
    start_tag = r"\begin{tabular}"
    si = tab_tex.find(start_tag)
    ei = tab_tex.find(r"\end{tabular}")
    if si == -1 or ei == -1:
        return ""
    pos = si + len(start_tag)
    while pos < ei and tab_tex[pos].isspace():
        pos += 1
    if pos < ei and tab_tex[pos] == "{":
        _, pos = read_brace_group(tab_tex, pos)
    inner = tab_tex[pos:ei]
    inner = inner.replace(r"\toprule", "").replace(r"\bottomrule", "")
    sections = inner.split(r"\midrule")

    def parse_rows(chunk):
        rows = []
        for raw_row in re.split(r"\\\\", chunk):
            r = raw_row.strip()
            if not r:
                continue
            # Split ONLY on unescaped '&' so '\&' stays intact inside cells
            cells = [convert_inline_tex(c.strip(), cite_map, ref_map, mode=mode) for c in re.split(r"(?<!\\)&", r)]
            rows.append(cells)
        return rows

    header_rows = parse_rows(sections[0])
    body_rows = []
    for sec in sections[1:]:
        body_rows.extend(parse_rows(sec))

    if mode == "html":
        html = ["<thead>"]
        for r in header_rows:
            html.append("<tr>" + "".join(f"<th>{c}</th>" for c in r) + "</tr>")
        html.append("</thead><tbody>")
        for r in body_rows:
            html.append("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>")
        html.append("</tbody>")
        return "\n".join(html)
    else:
        if not header_rows:
            return ""
        hdr = header_rows[0]
        lines = [
            "| " + " | ".join(hdr) + " |",
            "| " + " | ".join(["---"] * len(hdr)) + " |",
        ]
        for r in body_rows:
            lines.append("| " + " | ".join(r) + " |")
        return "\n".join(lines)


def compile_tex_body(tex_body, cite_map, ref_map, is_sm=False, mode="html"):
    tex_body = re.sub(r"(?<!\\)%.*", "", tex_body)
    blocks = []

    def stash_block(btype, payload):
        idx = len(blocks)
        blocks.append((btype, payload))
        return f"\n\n@@BLOCK{idx}@@\n\n"

    work = tex_body

    # 1. Balanced \renewcommand{\thetable}{...}, \renewcommand{\theHtable}{...}, and \setcounter{table}{...}
    work = replace_cmd2_balanced(
        work,
        r"\renewcommand{\theHtable}",
        lambda inner: "",
    )
    work = replace_cmd2_balanced(
        work,
        r"\renewcommand{\thetable}",
        lambda inner: stash_block("set_thetable", inner.strip()),
    )
    work = re.sub(
        r"\\setcounter\{table\}\{(\d+)\}",
        lambda m: stash_block("set_tabcounter", int(m.group(1))),
        work,
    )

    # 2. Balanced \section, \subsection, \paragraph (safe with nested math braces!)
    work = replace_cmd_balanced(work, "section", lambda s: stash_block("section", s), trailing_label=True)
    work = replace_cmd_balanced(work, "subsection", lambda s: stash_block("subsection", s), trailing_label=True)
    work = replace_cmd_balanced(work, "paragraph", lambda s: stash_block("paragraph", s), trailing_label=False)

    # 3. Figures
    work = re.sub(
        r"\\begin\{(figure\*?)\}(?:\[[^\]]*\])?(.*?)\\end\{\1\}",
        lambda m: stash_block("figure", (m.group(1), m.group(2))),
        work,
        flags=re.S,
    )

    # 4. Tables
    work = re.sub(
        r"\\begin\{(table\*?)\}(?:\[[^\]]*\])?(.*?)\\end\{\1\}",
        lambda m: stash_block("table", m.group(2)),
        work,
        flags=re.S,
    )

    # 5. Equations & Aligns
    work = re.sub(
        r"\\begin\{(equation|align)\}(.*?)\\end\{\1\}",
        lambda m: stash_block(m.group(1), m.group(2)),
        work,
        flags=re.S,
    )

    # 6. Enumerate lists
    work = re.sub(
        r"\\begin\{enumerate\}(.*?)\\end\{enumerate\}",
        lambda m: stash_block("enumerate", m.group(1)),
        work,
        flags=re.S,
    )

    chunks = [c.strip() for c in re.split(r"\n\s*\n", work) if c.strip()]

    out = []
    sec_idx = 0
    subsec_idx = 0
    eq_idx = 0
    fig_idx = 0
    tab_idx = 0
    custom_tab_label = None
    first_para_after_head = False
    pending_para_heading = None

    for ch in chunks:
        bm = re.fullmatch(r"@@BLOCK(\d+)@@", ch)
        if bm:
            btype, payload = blocks[int(bm.group(1))]
            if btype == "set_thetable":
                custom_tab_label = None if r"\arabic" in payload else payload
            elif btype == "set_tabcounter":
                tab_idx = payload
            elif btype == "section":
                sec_idx += 1
                subsec_idx = 0
                title = convert_inline_tex(payload, cite_map, ref_map, mode=mode)
                if is_sm:
                    out.append(f"<h2>S{sec_idx}. {title}</h2>" if mode == "html" else f"## S{sec_idx}. {title}")
                else:
                    rnum = ROMAN[sec_idx - 1]
                    out.append(f'<h2 class="sec-head">{rnum}. {title}</h2>' if mode == "html" else f"## {rnum}. {title}")
                first_para_after_head = True
            elif btype == "subsection":
                subsec_idx += 1
                title = convert_inline_tex(payload, cite_map, ref_map, mode=mode)
                if is_sm:
                    out.append(f"<h3>S{sec_idx}.{subsec_idx} {title}</h3>" if mode == "html" else f"### S{sec_idx}.{subsec_idx} {title}")
                else:
                    letter = chr(ord("A") + subsec_idx - 1)
                    out.append(f'<h3 class="subsec-head">{letter}. {title}</h3>' if mode == "html" else f"### {letter}. {title}")
                first_para_after_head = True
            elif btype == "paragraph":
                pending_para_heading = convert_inline_tex(payload, cite_map, ref_map, mode=mode)
            elif btype in ("equation", "align"):
                content = re.sub(r"\\label\{[^}]*\}", "", payload).strip()
                content = expand_math_macros(content)
                if btype == "equation":
                    eq_idx += 1
                    num = f"S{eq_idx}" if is_sm else f"{eq_idx}"
                    if mode == "html":
                        out.append(
                            f'<div class="eq-row"><div class="eq-math">$$ {content} $$</div>'
                            f'<div class="eq-num">({num})</div></div>'
                        )
                    else:
                        out.append(f"$$\n{content} \\tag{{{num}}}\n$$")
                else:
                    raw_lines = [l.strip() for l in re.split(r"\\\\", content) if l.strip()]
                    numbered_lines = [l for l in raw_lines if (r"\nonumber" not in l and r"\notag" not in l)]
                    nums = []
                    for _ in numbered_lines:
                        eq_idx += 1
                        nums.append(f"S{eq_idx}" if is_sm else f"{eq_idx}")
                    cleaned_lines = [l.replace(r"\nonumber", "").replace(r"\notag", "").strip() for l in raw_lines]
                    aligned_body = " \\\\ ".join(cleaned_lines)
                    num_str = ", ".join(f"({x})" for x in nums) if nums else ""
                    if mode == "html":
                        out.append(
                            f'<div class="eq-row"><div class="eq-math">$$ \\begin{{aligned}} {aligned_body} \\end{{aligned}} $$</div>'
                            f'<div class="eq-num">{num_str}</div></div>'
                        )
                    else:
                        tag_str = f" \\tag{{{','.join(nums)}}}" if nums else ""
                        out.append(f"$$\n\\begin{{aligned}}\n{aligned_body}\n\\end{{aligned}}{tag_str}\n$$")
            elif btype == "figure":
                fig_idx += 1
                fenv, fbody = payload
                num = f"S{fig_idx}" if is_sm else f"{fig_idx}"
                gm = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", fbody)
                img_path = gm.group(1) if gm else ""
                if img_path.endswith(".pdf"):
                    img_png = img_path[:-4] + ".png"
                    if os.path.exists(os.path.join("paper", img_png)):
                        img_path = img_png
                cap_raw = ""
                ci = fbody.find(r"\caption{")
                if ci != -1:
                    cap_raw, _ = read_brace_group(fbody, ci + len(r"\caption"))
                cap_html = convert_inline_tex(cap_raw, cite_map, ref_map, mode=mode)
                if mode == "html":
                    if is_sm:
                        out.append(
                            f'<div class="sm-fig"><img src="{img_path}" alt="Figure {num}" />'
                            f'<p class="fig-caption"><strong>FIG.&nbsp;{num}.</strong> {cap_html}</p></div>'
                        )
                    else:
                        short_cls = " fig-short" if "fig4_" in img_path else ""
                        out.append(
                            f'<div class="fig-wide{short_cls}"><img src="{img_path}" alt="Figure {num}" />'
                            f'<p class="fig-caption"><strong>FIG.&nbsp;{num}.</strong> {cap_html}</p></div>'
                        )
                else:
                    out.append(f"![Figure {num}]({img_path})\n\n**FIG. {num}.** {cap_html}")
            elif btype == "table":
                if custom_tab_label is not None:
                    num = custom_tab_label
                else:
                    tab_idx += 1
                    num = f"S{tab_idx}" if is_sm else f"{tab_idx}"
                cap_raw = ""
                ci = payload.find(r"\caption{")
                if ci != -1:
                    cap_raw, _ = read_brace_group(payload, ci + len(r"\caption"))
                cap_txt = convert_inline_tex(cap_raw, cite_map, ref_map, mode=mode)
                tab_body = parse_tabular(payload, cite_map, ref_map, mode=mode)
                if mode == "html":
                    out.append(
                        f'<table class="prl-table"><caption><strong>TABLE {num}.</strong> {cap_txt}</caption>\n'
                        f"{tab_body}\n</table>"
                    )
                else:
                    out.append(f"**TABLE {num}.** {cap_txt}\n\n{tab_body}")
            elif btype == "enumerate":
                items = re.split(r"\\item\b", payload)
                rendered_items = []
                for idx_it, raw_it in enumerate(items[1:]):
                    raw_it = raw_it.strip()
                    lm = re.match(r"^\[([^\]]*)\]\s*", raw_it)
                    if lm:
                        lbl = convert_inline_tex(lm.group(1), cite_map, ref_map, mode=mode)
                        body_it = raw_it[lm.end() :]
                    else:
                        lbl = f"({idx_it + 1})"
                        body_it = raw_it
                    parts = re.split(r"(@@BLOCK\d+@@)", body_it)
                    item_html_parts = []
                    for p_idx, part in enumerate(parts):
                        p = part.strip()
                        if not p:
                            continue
                        pbm = re.fullmatch(r"@@BLOCK(\d+)@@", p)
                        if pbm:
                            pbtype, ppayload = blocks[int(pbm.group(1))]
                            sub_content = re.sub(r"\\label\{[^}]*\}", "", ppayload).strip()
                            sub_content = expand_math_macros(sub_content)
                            if pbtype == "equation":
                                eq_idx += 1
                                num = f"S{eq_idx}" if is_sm else f"{eq_idx}"
                                if mode == "html":
                                    item_html_parts.append(
                                        f'<div class="eq-row"><div class="eq-math">$$ {sub_content} $$</div>'
                                        f'<div class="eq-num">({num})</div></div>'
                                    )
                                else:
                                    item_html_parts.append(f"\n$$\n{sub_content} \\tag{{{num}}}\n$$\n")
                            elif pbtype == "align":
                                raw_lines = [l.strip() for l in re.split(r"\\\\", sub_content) if l.strip()]
                                numbered_lines = [l for l in raw_lines if (r"\nonumber" not in l and r"\notag" not in l)]
                                nums = []
                                for _ in numbered_lines:
                                    eq_idx += 1
                                    nums.append(f"S{eq_idx}" if is_sm else f"{eq_idx}")
                                cleaned_lines = [l.replace(r"\nonumber", "").replace(r"\notag", "").strip() for l in raw_lines]
                                aligned_body = " \\\\ ".join(cleaned_lines)
                                num_str = ", ".join(f"({x})" for x in nums) if nums else ""
                                if mode == "html":
                                    item_html_parts.append(
                                        f'<div class="eq-row"><div class="eq-math">$$ \\begin{{aligned}} {aligned_body} \\end{{aligned}} $$</div>'
                                        f'<div class="eq-num">{num_str}</div></div>'
                                    )
                                else:
                                    tag_str = f" \\tag{{{','.join(nums)}}}" if nums else ""
                                    item_html_parts.append(f"\n$$\n\\begin{{aligned}}\n{aligned_body}\n\\end{{aligned}}{tag_str}\n$$\n")
                        else:
                            txt_p = convert_inline_tex(p, cite_map, ref_map, mode=mode)
                            if p_idx == 0:
                                if mode == "html":
                                    item_html_parts.append(f"<b>{lbl}</b> {txt_p}")
                                else:
                                    item_html_parts.append(f"- **{lbl}** {txt_p}")
                            else:
                                item_html_parts.append(txt_p)
                    if mode == "html":
                        rendered_items.append("<li>" + " ".join(item_html_parts) + "</li>")
                    else:
                        rendered_items.append("\n".join(item_html_parts))
                if mode == "html":
                    out.append('<ul class="tex-enum">\n' + "\n".join(rendered_items) + "\n</ul>")
                else:
                    out.append("\n".join(rendered_items))
        else:
            txt = convert_inline_tex(ch, cite_map, ref_map, mode=mode)
            cls = ' class="no-indent"' if first_para_after_head else ""
            if pending_para_heading:
                if mode == "html":
                    txt = f"<strong>{pending_para_heading}</strong> {txt}"
                else:
                    txt = f"**{pending_para_heading}** {txt}"
                pending_para_heading = None
                cls = ' class="no-indent"'
            out.append(f"<p{cls}>{txt}</p>" if mode == "html" else txt)
            first_para_after_head = False

    return "\n\n".join(out)


def extract_between(tex, start_pat, end_pat):
    ms = re.search(start_pat, tex, re.S)
    me = re.search(end_pat, tex, re.S)
    if not ms or not me:
        raise ValueError(f"Could not extract between {start_pat} and {end_pat}")
    return tex[ms.end() : me.start()].strip()


def wrap_html(title, body_html):
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{title}</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" />
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
    onload="renderMathInElement(document.body, {{
      delimiters: [
        {{left: '$$', right: '$$', display: true}},
        {{left: '$', right: '$', display: false}}
      ],
      throwOnError: false
    }});"></script>
  <style>{CSS}</style>
</head>
<body>
{body_html}
</body>
</html>
"""


def render_pdf(html_path, pdf_path):
    url = "file://" + os.path.abspath(html_path)
    cmd = [
        CHROME,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        "--virtual-time-budget=12000",
        f"--print-to-pdf={os.path.abspath(pdf_path)}",
        url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("Chrome error:", res.stderr, file=sys.stderr)
        sys.exit(1)
    size_kb = os.path.getsize(pdf_path) / 1024.0
    print(f"Exported {pdf_path} ({size_kb:.1f} KB)")


def main():
    paper_dir = os.path.abspath("paper")
    with open(os.path.join(paper_dir, "main.tex"), "r", encoding="utf-8") as f:
        main_tex = f.read()
    with open(os.path.join(paper_dir, "supplement.tex"), "r", encoding="utf-8") as f:
        sm_tex = f.read()
    bib_entries = parse_bibtex(os.path.join(paper_dir, "refs.bib"))

    title = re.search(r"\\title\{([^}]*)\}", main_tex).group(1).strip()
    author = re.search(r"\\author\{([^}]*)\}", main_tex).group(1).strip()
    affil = re.search(r"\\affiliation\{([^}]*)\}", main_tex).group(1).strip()
    abstract_tex = extract_between(main_tex, r"\\begin\{abstract\}", r"\\end\{abstract\}")
    main_body_tex = extract_between(main_tex, r"\\maketitle", r"\\bibliography\{refs\}")
    sm_body_tex = extract_between(sm_tex, r"\\tableofcontents", r"\\bibliography\{refs\}")

    main_ref_map, cite_order = scan_doc_metadata(main_body_tex, is_sm=False, cite_order=[])
    sm_ref_map, cite_order = scan_doc_metadata(sm_body_tex, is_sm=True, cite_order=cite_order)

    unused_bib = sorted(set(bib_entries.keys()) - set(cite_order))
    if unused_bib:
        print(f"WARNING: Unused BibTeX entries in refs.bib: {unused_bib}")
    main_cites = set()
    for m in re.finditer(r"\\cite\{([^}]*)\}", main_body_tex):
        for k in m.group(1).split(","):
            if k.strip():
                main_cites.add(k.strip())
    sm_only_cites = [k for k in cite_order if k not in main_cites]
    print(f"Compiled citation order: {len(cite_order)} total ({len(main_cites)} in main, {len(sm_only_cites)} SM-only: {sm_only_cites})")
    print(f"Main labels: {len(main_ref_map)} | SM labels: {len(sm_ref_map)}")

    cite_map = {k: idx + 1 for idx, k in enumerate(cite_order)}

    abstract_html = convert_inline_tex(abstract_tex, cite_map, main_ref_map, mode="html")
    main_compiled_html = compile_tex_body(main_body_tex, cite_map, main_ref_map, is_sm=False, mode="html")

    refs_html_items = []
    for k in cite_order:
        if k not in bib_entries:
            raise ValueError(f"Citation key '{k}' missing from refs.bib")
        refs_html_items.append(f"<li>{format_bib_entry(bib_entries[k], mode='html')}</li>")

    main_html_body = f"""
<div class="journal-banner">
  <span>Physical Review E &nbsp;&middot;&nbsp; Regular Article (v3)</span>
  <span>Statistical Physics &amp; Nonequilibrium Thermodynamics</span>
</div>

<div class="title-block">
  <h1 class="paper-title">{title}</h1>
  <div class="authors">{author}</div>
  <div class="affil">{affil}</div>
  <div class="date-line">(Dated: December 1, 2026)</div>
</div>

<div class="abstract-box">{abstract_html}</div>

<div class="main-twocol">
{main_compiled_html}

<div class="refs-section">
  <ol class="refs-list">
    {"".join(refs_html_items)}
  </ol>
</div>
</div>
"""

    sm_compiled_html = compile_tex_body(sm_body_tex, cite_map, sm_ref_map, is_sm=True, mode="html")
    sm_html_body = f"""
<div class="sm-page-break"></div>
<div class="journal-banner">
  <span>Supplemental Material &nbsp;&middot;&nbsp; Physical Review E (v3)</span>
  <span>{author} &nbsp;|&nbsp; Proofs, Counterexamples &amp; Benchmarks</span>
</div>

<div class="title-block">
  <h1 class="paper-title" style="font-size: 12.2pt;">Supplemental Material for &ldquo;{title}&rdquo;</h1>
  <div class="authors">{author}</div>
  <div class="affil">{affil}</div>
</div>

<div class="sm-container">
{sm_compiled_html}
</div>
"""

    sm_standalone_html_body = f"""
<div class="journal-banner">
  <span>Supplemental Material &nbsp;&middot;&nbsp; Physical Review E (v3)</span>
  <span>{author} &nbsp;|&nbsp; Proofs, Counterexamples &amp; Benchmarks</span>
</div>

<div class="title-block">
  <h1 class="paper-title" style="font-size: 12.2pt;">Supplemental Material for &ldquo;{title}&rdquo;</h1>
  <div class="authors">{author}</div>
  <div class="affil">{affil}</div>
  <div class="date-line">(Dated: December 1, 2026)</div>
</div>

<div class="sm-container">
{sm_compiled_html}

<div class="refs-section">
  <h3 style="margin-top: 4pt; margin-bottom: 4pt;">References (numbered as in the Main Text)</h3>
  <ol class="refs-list" style="column-count: 2; column-gap: 0.22in;">
    {"".join(refs_html_items)}
  </ol>
</div>
</div>
"""

    main_html_path = os.path.join(paper_dir, "_v3_main_render.html")
    sm_html_path = os.path.join(paper_dir, "_v3_sm_render.html")
    comp_html_path = os.path.join(paper_dir, "_v3_complete_render.html")
    with open(main_html_path, "w", encoding="utf-8") as f:
        f.write(wrap_html(f"{title} (v3)", main_html_body))
    with open(sm_html_path, "w", encoding="utf-8") as f:
        f.write(wrap_html(f"Supplemental Material: {title} (v3)", sm_standalone_html_body))
    with open(comp_html_path, "w", encoding="utf-8") as f:
        f.write(wrap_html(f"{title} (v3 Complete)", main_html_body + sm_html_body))

    render_pdf(main_html_path, os.path.join(paper_dir, "Manuscript_v3_Main_EN.pdf"))
    render_pdf(sm_html_path, os.path.join(paper_dir, "Manuscript_v3_SM_EN.pdf"))
    render_pdf(comp_html_path, os.path.join(paper_dir, "Manuscript_v3_Complete_EN.pdf"))
    os.remove(main_html_path)
    os.remove(sm_html_path)
    os.remove(comp_html_path)

    abstract_md = convert_inline_tex(abstract_tex, cite_map, main_ref_map, mode="md")
    main_compiled_md = compile_tex_body(main_body_tex, cite_map, main_ref_map, is_sm=False, mode="md")
    sm_compiled_md = compile_tex_body(sm_body_tex, cite_map, sm_ref_map, is_sm=True, mode="md")
    refs_md_items = [f"{idx+1}. {format_bib_entry(bib_entries[k], mode='md')}" for idx, k in enumerate(cite_order)]

    md_doc = (
        f"# {title}\n\n"
        f"**{author}**  \n"
        f"*{affil}*  \n"
        f"*(Dated: December 1, 2026 — Physical Review E Regular Article, Submission-Ready v3)*\n\n"
        f"## Abstract\n\n{abstract_md}\n\n"
        f"---\n\n{main_compiled_md}\n\n"
        f"## References\n\n" + "\n".join(refs_md_items) + "\n\n"
        f"---\n\n# Supplemental Material\n\n{sm_compiled_md}\n"
    )
    md_path = os.path.join(paper_dir, "manuscript_complete_en.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_doc)
    print(f"Exported synchronized single-source Markdown: {md_path} ({os.path.getsize(md_path)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
