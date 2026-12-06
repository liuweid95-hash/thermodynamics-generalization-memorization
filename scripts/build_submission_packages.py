#!/usr/bin/env python3
"""
Build Native REVTeX 4.2 Submission Tarballs (arXiv + APS PRE) and Reproducibility Bundle
========================================================================================
Generates:
  1. submission/arxiv_submission_v4.tar.gz
       - ms.tex          (merged Main + SM, \\pdfoutput=1, native revtex4-2, disjoint \\theH* anchors)
       - ms.bbl          (pre-compiled APS-style bibliography matching exact citation order 1..35;
                          required because arXiv AutoTeX does NOT run BibTeX!)
       - refs.bib        (arXiv-adjusted BibTeX so Overleaf latexmk verification also works out-of-the-box)
       - figures/*.pdf   (all 7 vector PDF figures)
       - anc/...         (arXiv ancillary reproducibility scripts, logs, and derived .npz archives)
  2. submission/pre_journal_source_v4.tar.gz
       - main.tex, main.bbl, supplement.tex, supplement.bbl, refs.bib, figures/*.pdf
  3. paper/v4_reproducibility_code_bundle.zip
       - Re-synced clean reproducibility archive with updated main.tex, supplement.tex, MD, and scripts

Performs exhaustive static verification on every generated .tex and .bbl file:
  - 0 missing or unused citation keys
  - 0 undefined or duplicate labels
  - 0 missing figure files
  - 0 environment/brace balance errors
  - 0 Markdown backticks or non-ASCII bytes in .tex/.bbl
"""

import hashlib
import os
import re
import shutil
import tarfile
import tempfile
import zipfile
from collections import Counter

import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from scripts.export_pdf import parse_bibtex


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def format_authors_latex(author_str):
    """Format BibTeX author list in APS Physical Review style preserving LaTeX accents."""
    authors = [a.strip() for a in re.split(r"\s+and\s+", author_str.strip())]
    formatted = []
    for a in authors:
        # Preserve brace-grouped tokens like {Van Vu} or accented tokens like Istv{\'a}n
        tokens = re.findall(r"(?:\{[^{}]*\}|[^\s{}])+", a)
        if len(tokens) <= 1:
            formatted.append(tokens[0] if tokens else "")
            continue
        surname = tokens[-1]
        given = tokens[:-1]
        initials = []
        for g in given:
            if g.endswith("."):
                initials.append(g)
            else:
                # First visible letter (strip leading brace if any)
                clean_first = re.sub(r"^[{\\]+", "", g)
                initials.append(clean_first[0] + ".")
        formatted.append("~".join(initials) + "~" + surname)
    if len(formatted) == 1:
        return formatted[0]
    if len(formatted) == 2:
        return f"{formatted[0]} and {formatted[1]}"
    return ", ".join(formatted[:-1]) + ", and " + formatted[-1]


def format_bibitem_latex(key, entry, sm_note_override=None):
    """Render a single clean, macro-free LaTeX \\bibitem in APS PRE longbibliography style."""
    etype = entry["type"]
    f = entry["fields"]

    if key == "SM" and sm_note_override is not None:
        return f"\\bibitem{{{key}}}\n{sm_note_override}\n"

    if "author" not in f and "note" in f:
        return f"\\bibitem{{{key}}}\n{f['note']}\n"

    auth = format_authors_latex(f.get("author", ""))
    title = f.get("title", "").strip()
    year = f.get("year", "").strip()

    if etype == "article":
        jour = f.get("journal", "").strip()
        vol = f.get("volume", "").strip()
        pages = f.get("pages", "").strip()
        line = f"{auth}, {title}, {jour} \\textbf{{{vol}}}, {pages} ({year})"
        if "doi" in f:
            doi = f["doi"].strip()
            line += f", \\href{{https://doi.org/{doi}}}{{doi:{doi}}}"
        elif "note" in f:
            line += f" [{f['note'].strip()}]"
        return f"\\bibitem{{{key}}}\n{line}.\n"

    if etype == "inproceedings":
        bk = f.get("booktitle", "").strip()
        vol = f.get("volume", "").strip()
        pages = f.get("pages", "").strip()
        vol_str = f" \\textbf{{{vol}}}" if vol else ""
        pg_str = f", pp.~{pages}" if pages else ""
        return f"\\bibitem{{{key}}}\n{auth}, {title}, in \\textit{{{bk}}}{vol_str}{pg_str} ({year}).\n"

    if etype == "incollection":
        bk = f.get("booktitle", "").strip()
        series = f.get("series", "").strip()
        vol = f.get("volume", "").strip()
        pages = f.get("pages", "").strip()
        pub = f.get("publisher", "").strip()
        ser_str = f", {series} \\textbf{{{vol}}}" if series else ""
        return f"\\bibitem{{{key}}}\n{auth}, {title}, in \\textit{{{bk}}}{ser_str}, pp.~{pages} ({pub}, {year}).\n"

    eprint = f.get("eprint", "").strip()
    pclass = f.get("primaryclass", "").strip()
    if eprint:
        pc = f" [{pclass}]" if pclass else ""
        return (
            f"\\bibitem{{{key}}}\n"
            f"{auth}, {title}, \\href{{https://arxiv.org/abs/{eprint}}}{{arXiv:{eprint}}}{pc} ({year}).\n"
        )
    note = f.get("note", "").strip()
    return f"\\bibitem{{{key}}}\n{auth}, {title}, {note} ({year}).\n"


def extract_cite_order(tex):
    order = []
    for m in re.finditer(r"\\cite\{([^}]*)\}", tex):
        for k in m.group(1).split(","):
            k = k.strip()
            if k and k not in order:
                order.append(k)
    return order


def generate_bbl(cite_order, bib_entries, sm_note_override=None):
    lines = [
        "% Pre-compiled APS Physical Review E bibliography (longbibliography style)",
        "% Auto-generated from paper/refs.bib in exact citation order for arXiv AutoTeX / REVTeX 4.2.",
        f"\\begin{{thebibliography}}{{{len(cite_order)}}}",
        "",
    ]
    for k in cite_order:
        if k not in bib_entries:
            raise ValueError(f"Citation key missing from refs.bib: {k}")
        lines.append(format_bibitem_latex(k, bib_entries[k], sm_note_override=sm_note_override))
    lines.append("\\end{thebibliography}")
    lines.append("")
    return "\n".join(lines)


def build_merged_arxiv_tex(main_tex, sm_tex):
    """Build single-file REVTeX 4.2 ms.tex merging Main Text + Bibliography + Supplemental Material."""
    # Extract Main preamble/body pieces cleanly
    title = re.search(r"\\title\{([^}]*)\}", main_tex).group(1).strip()
    author = re.search(r"\\author\{([^}]*)\}", main_tex).group(1).strip()
    affil = re.search(r"\\affiliation\{([^}]*)\}", main_tex).group(1).strip()
    abs_m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", main_tex, re.S)
    abstract_body = abs_m.group(1).strip()

    main_body_m = re.search(r"\\maketitle(.*?)\\bibliography\{refs\}", main_tex, re.S)
    main_body = main_body_m.group(1).strip()

    sm_body_m = re.search(r"\\tableofcontents(.*?)\\bibliography\{refs\}", sm_tex, re.S)
    sm_body = sm_body_m.group(1).strip()

    merged = f"""\\pdfoutput=1
\\documentclass[aps,pre,twocolumn,superscriptaddress,amsmath,amssymb,longbibliography]{{revtex4-2}}

\\usepackage{{graphicx}}
\\usepackage{{bm}}
\\usepackage{{booktabs}}
\\usepackage{{xcolor}}
\\usepackage{{hyperref}}

\\hypersetup{{
  colorlinks=true,
  linkcolor=blue!65!black,
  citecolor=blue!65!black,
  urlcolor=blue!65!black
}}

\\newcommand{{\\E}}{{\\mathbb{{E}}}}
\\newcommand{{\\R}}{{\\mathbb{{R}}}}
\\newcommand{{\\gen}}{{\\mathrm{{gen}}}}
\\newcommand{{\\dd}}{{\\mathrm{{d}}}}
\\newcommand{{\\Tr}}{{\\mathrm{{Tr}}}}

\\begin{{document}}

\\title{{{title}}}

\\author{{{author}}}
\\affiliation{{{affil}}}

\\date{{December 6, 2026}}

\\begin{{abstract}}
{abstract_body}
\\end{{abstract}}

\\maketitle

{main_body}

\\bibliography{{refs}}

% ===========================================================================
% SUPPLEMENTAL MATERIAL (Appended Single-Column for arXiv Unified PDF)
% ===========================================================================
\\clearpage
\\onecolumngrid
\\setcounter{{section}}{{0}}
\\setcounter{{subsection}}{{0}}
\\setcounter{{equation}}{{0}}
\\setcounter{{figure}}{{0}}
\\setcounter{{table}}{{0}}
\\renewcommand{{\\thesection}}{{S\\arabic{{section}}}}
\\renewcommand{{\\thesubsection}}{{S\\arabic{{section}}.\\arabic{{subsection}}}}
\\renewcommand{{\\theequation}}{{S\\arabic{{equation}}}}
\\renewcommand{{\\thefigure}}{{S\\arabic{{figure}}}}
\\renewcommand{{\\thetable}}{{S\\arabic{{table}}}}
\\renewcommand{{\\theHsection}}{{S\\arabic{{section}}}}
\\renewcommand{{\\theHsubsection}}{{S\\arabic{{section}}.\\arabic{{subsection}}}}
\\renewcommand{{\\theHequation}}{{S\\arabic{{equation}}}}
\\renewcommand{{\\theHfigure}}{{S\\arabic{{figure}}}}
\\renewcommand{{\\theHtable}}{{S\\arabic{{table}}}}

\\begin{{center}}
  \\textbf{{\\large Supplemental Material for ``{title}''}}\\\\[6pt]
  {author}\\\\
  \\textit{{{affil}}}
\\end{{center}}
\\vspace{{8pt}}

{sm_body}

\\end{{document}}
"""
    return merged


def verify_tex_and_bbl(tex_path, bbl_path, root_dir):
    with open(tex_path, "r", encoding="utf-8") as f:
        tex = f.read()
    with open(bbl_path, "r", encoding="utf-8") as f:
        bbl = f.read()

    # 1. ASCII check
    for label, content in [(tex_path, tex), (bbl_path, bbl)]:
        non_ascii = [c for c in content if ord(c) > 127]
        assert not non_ascii, f"Non-ASCII chars in {label}: {non_ascii[:10]}"

    # 2. No Markdown backticks in .tex
    bt = re.findall(r"`[^`'\n]+`", tex)
    assert not bt, f"Markdown backticks in {tex_path}: {bt}"

    # 3. Balanced environments and braces
    begins = Counter(re.findall(r"\\begin\{([^}]*)\}", tex))
    ends = Counter(re.findall(r"\\end\{([^}]*)\}", tex))
    env_diff = {k: begins[k] - ends[k] for k in set(begins) | set(ends) if begins[k] != ends[k]}
    assert not env_diff, f"Unbalanced envs in {tex_path}: {env_diff}"
    tex_no_esc = re.sub(r"\\[{}]", "", tex)
    brace_delta = tex_no_esc.count("{") - tex_no_esc.count("}")
    assert brace_delta == 0, f"Unbalanced braces in {tex_path}: delta={brace_delta}"

    # 4. Unique labels & resolved refs
    labels = re.findall(r"\\label\{([^}]*)\}", tex)
    dup_labels = [k for k, v in Counter(labels).items() if v > 1]
    assert not dup_labels, f"Duplicate labels in {tex_path}: {dup_labels}"
    label_set = set(labels)
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]*)\}", tex))
    missing_refs = sorted(refs - label_set)
    assert not missing_refs, f"Undefined refs in {tex_path}: {missing_refs}"

    # 5. Citations match .bbl keys in exact order
    cite_order = extract_cite_order(tex)
    bbl_keys = re.findall(r"\\bibitem\{([^}]*)\}", bbl)
    assert cite_order == bbl_keys, f"Citation order mismatch in {tex_path} vs {bbl_path}: {set(cite_order) ^ set(bbl_keys)}"

    # 6. Graphics files exist
    gfx = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", tex)
    missing_gfx = [g for g in gfx if not os.path.exists(os.path.join(root_dir, g))]
    assert not missing_gfx, f"Missing graphics in {tex_path}: {missing_gfx}"

    # 7. \pdfoutput=1 present in first 5 lines
    first_lines = "\n".join(tex.splitlines()[:5])
    assert r"\pdfoutput=1" in first_lines, f"Missing \\pdfoutput=1 near top of {tex_path}"

    print(
        f"  [PASS] {os.path.basename(tex_path)}: {len(cite_order)} cites == {len(bbl_keys)} bibitems | "
        f"{len(label_set)} unique labels | {len(refs)} refs | {len(gfx)} vector figs | 0 warnings"
    )


def create_tar_gz(src_dir, out_tar_gz):
    with tarfile.open(out_tar_gz, "w:gz") as tf:
        for root, dirs, files in os.walk(src_dir):
            dirs.sort()
            files.sort()
            for fn in files:
                full = os.path.join(root, fn)
                arc = os.path.relpath(full, src_dir)
                tf.add(full, arcname=arc)


def main():
    repo_root = os.path.abspath(".")
    paper_dir = os.path.join(repo_root, "paper")
    sub_dir = os.path.join(repo_root, "submission")
    os.makedirs(sub_dir, exist_ok=True)

    with open(os.path.join(paper_dir, "main.tex"), "r", encoding="utf-8") as f:
        main_tex = f.read()
    with open(os.path.join(paper_dir, "supplement.tex"), "r", encoding="utf-8") as f:
        sm_tex = f.read()
    with open(os.path.join(paper_dir, "refs.bib"), "r", encoding="utf-8") as f:
        refs_bib_raw = f.read()
    bib_entries = parse_bibtex(os.path.join(paper_dir, "refs.bib"))

    main_figs = [
        "fig1_grokking_carnot.pdf",
        "fig2_mp_double_descent.pdf",
        "fig3_real_mlp_3channel.pdf",
        "fig4_matrix_carnot_dynamical.pdf",
    ]
    sm_figs = [
        "figS1_exp1_annealing.pdf",
        "figS2_exp3a_convergence.pdf",
        "figS3_variational_fp_scaling.pdf",
    ]
    anc_files = [
        "README_REPRODUCE.md",
        "scripts/__init__.py",
        "scripts/verify_theorems.py",
        "scripts/pde_saddle_convergence.py",
        "scripts/mp_double_descent.py",
        "scripts/mlp_variational_benchmark.py",
        "scripts/ou_scaling_benchmark.py",
        "scripts/ou_1d_verification.py",
        "scripts/pde_annealing_1d.py",
        "paper/data/verify_theorems.log",
        "paper/data/mlp_variational_summary.log",
        "paper/data/ou_scaling_summary.log",
        "paper/data/mlp_variational_results.npz",
        "paper/data/ou_scaling_results.npz",
    ]

    # ------------------------------------------------------------------
    # 1. Build arXiv Submission Package (submission/arxiv_submission_v4.tar.gz)
    # ------------------------------------------------------------------
    print("=" * 84)
    print("BUILDING arXiv SUBMISSION PACKAGE")
    print("=" * 84)
    arxiv_stage = os.path.join(sub_dir, "arxiv_source_v4")
    if os.path.exists(arxiv_stage):
        shutil.rmtree(arxiv_stage)
    os.makedirs(os.path.join(arxiv_stage, "figures"), exist_ok=True)
    os.makedirs(os.path.join(arxiv_stage, "anc"), exist_ok=True)

    ms_tex = build_merged_arxiv_tex(main_tex, sm_tex)
    ms_tex_path = os.path.join(arxiv_stage, "ms.tex")
    with open(ms_tex_path, "w", encoding="utf-8") as f:
        f.write(ms_tex)

    arxiv_sm_note = (
        "See the Supplemental Material appended below for complete proofs of Theorems~1--4, "
        "the one-step It\\^o vs.\\ Duncan path-space distinction, the four-level random-design "
        "vs.\\ label-channel analysis, the unbounded-Gaussian and noncommuting-matrix counterexamples "
        "(including the exact 2D dynamical SDE breach and binary $|\\Theta|=2$ immunity proof), "
        "fixed-domain PDE convergence tables, and neural-network variational estimation and "
        "medium-dimensional benchmarks."
    )
    ms_cite_order = extract_cite_order(ms_tex)
    ms_bbl = generate_bbl(ms_cite_order, bib_entries, sm_note_override=arxiv_sm_note)
    ms_bbl_path = os.path.join(arxiv_stage, "ms.bbl")
    with open(ms_bbl_path, "w", encoding="utf-8") as f:
        f.write(ms_bbl)

    # Also include arXiv-adjusted refs.bib so Overleaf latexmk verification works cleanly
    arxiv_refs_bib = refs_bib_raw.replace(
        "See Supplemental Material at [URL will be inserted by publisher]",
        "See the Supplemental Material appended below",
    )
    with open(os.path.join(arxiv_stage, "refs.bib"), "w", encoding="utf-8") as f:
        f.write(arxiv_refs_bib)

    for fn in main_figs + sm_figs:
        shutil.copy2(os.path.join(paper_dir, "figures", fn), os.path.join(arxiv_stage, "figures", fn))

    for rel in anc_files:
        dst = os.path.join(arxiv_stage, "anc", rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(os.path.join(repo_root, rel), dst)

    verify_tex_and_bbl(ms_tex_path, ms_bbl_path, arxiv_stage)

    arxiv_tar = os.path.join(sub_dir, "arxiv_submission_v4.tar.gz")
    create_tar_gz(arxiv_stage, arxiv_tar)
    print(f"  Created: {arxiv_tar} ({os.path.getsize(arxiv_tar)/1024:.1f} KB, SHA-256: {sha256_file(arxiv_tar)[:16]}...)")

    # ------------------------------------------------------------------
    # 2. Build APS PRE Journal Source Package (submission/pre_journal_source_v4.tar.gz)
    # ------------------------------------------------------------------
    print("=" * 84)
    print("BUILDING APS PRE JOURNAL SOURCE PACKAGE")
    print("=" * 84)
    pre_stage = os.path.join(sub_dir, "pre_journal_source_v4")
    if os.path.exists(pre_stage):
        shutil.rmtree(pre_stage)
    os.makedirs(os.path.join(pre_stage, "figures"), exist_ok=True)

    pre_main_tex = "\\pdfoutput=1\n" + main_tex.replace("\\date{\\today}", "\\date{December 6, 2026}")
    pre_sm_tex = "\\pdfoutput=1\n" + sm_tex.replace("\\date{\\today}", "\\date{December 6, 2026}")

    pre_main_path = os.path.join(pre_stage, "main.tex")
    pre_sm_path = os.path.join(pre_stage, "supplement.tex")
    with open(pre_main_path, "w", encoding="utf-8") as f:
        f.write(pre_main_tex)
    with open(pre_sm_path, "w", encoding="utf-8") as f:
        f.write(pre_sm_tex)
    with open(os.path.join(pre_stage, "refs.bib"), "w", encoding="utf-8") as f:
        f.write(refs_bib_raw)

    main_bbl_path = os.path.join(pre_stage, "main.bbl")
    sm_bbl_path = os.path.join(pre_stage, "supplement.bbl")
    with open(main_bbl_path, "w", encoding="utf-8") as f:
        f.write(generate_bbl(extract_cite_order(pre_main_tex), bib_entries))
    with open(sm_bbl_path, "w", encoding="utf-8") as f:
        f.write(generate_bbl(extract_cite_order(pre_sm_tex), bib_entries))

    for fn in main_figs + sm_figs:
        shutil.copy2(os.path.join(paper_dir, "figures", fn), os.path.join(pre_stage, "figures", fn))

    verify_tex_and_bbl(pre_main_path, main_bbl_path, pre_stage)
    verify_tex_and_bbl(pre_sm_path, sm_bbl_path, pre_stage)

    pre_tar = os.path.join(sub_dir, "pre_journal_source_v4.tar.gz")
    create_tar_gz(pre_stage, pre_tar)
    print(f"  Created: {pre_tar} ({os.path.getsize(pre_tar)/1024:.1f} KB, SHA-256: {sha256_file(pre_tar)[:16]}...)")

    # ------------------------------------------------------------------
    # 3. Re-sync paper/v4_reproducibility_code_bundle.zip
    # ------------------------------------------------------------------
    print("=" * 84)
    print("RE-SYNCING REPRODUCIBILITY CODE BUNDLE")
    print("=" * 84)
    bundle_files = [
        "README_REPRODUCE.md",
        "scripts/__init__.py",
        "scripts/verify_theorems.py",
        "scripts/pde_saddle_convergence.py",
        "scripts/mp_double_descent.py",
        "scripts/mlp_variational_benchmark.py",
        "scripts/ou_scaling_benchmark.py",
        "scripts/ou_1d_verification.py",
        "scripts/pde_annealing_1d.py",
        "scripts/audit_manuscript.py",
        "scripts/export_pdf.py",
        "scripts/build_submission_packages.py",
        "paper/main.tex",
        "paper/supplement.tex",
        "paper/refs.bib",
        "paper/manuscript_complete_en.md",
        "paper/data/verify_theorems.log",
        "paper/data/mlp_variational_summary.log",
        "paper/data/ou_scaling_summary.log",
        "paper/data/mlp_variational_results.npz",
        "paper/data/ou_scaling_results.npz",
        "paper/figures/fig1_grokking_carnot.pdf",
        "paper/figures/fig1_grokking_carnot.png",
        "paper/figures/fig2_mp_double_descent.pdf",
        "paper/figures/fig2_mp_double_descent.png",
        "paper/figures/fig3_real_mlp_3channel.pdf",
        "paper/figures/fig3_real_mlp_3channel.png",
        "paper/figures/fig4_matrix_carnot_dynamical.pdf",
        "paper/figures/fig4_matrix_carnot_dynamical.png",
        "paper/figures/figS1_exp1_annealing.pdf",
        "paper/figures/figS1_exp1_annealing.png",
        "paper/figures/figS2_exp3a_convergence.pdf",
        "paper/figures/figS2_exp3a_convergence.png",
        "paper/figures/figS3_variational_fp_scaling.pdf",
        "paper/figures/figS3_variational_fp_scaling.png",
    ]
    bundle_zip = os.path.join(paper_dir, "v4_reproducibility_code_bundle.zip")
    with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in bundle_files:
            full = os.path.join(repo_root, rel)
            assert os.path.exists(full), f"Missing bundle file: {rel}"
            zf.write(full, arcname=rel)
    print(f"  Updated: {bundle_zip} ({os.path.getsize(bundle_zip)/1024:.1f} KB, {len(bundle_files)} files)")
    print(f"  SHA-256: {sha256_file(bundle_zip)}")

    # Print exact SHA-256 checksums for submission manifest
    print("=" * 84)
    print("FINAL SUBMISSION ARTIFACT SHA-256 CHECKSUMS")
    print("=" * 84)
    for p in [
        os.path.join(paper_dir, "Manuscript_v4_Main_EN.pdf"),
        os.path.join(paper_dir, "Manuscript_v4_SM_EN.pdf"),
        os.path.join(paper_dir, "Manuscript_v4_Complete_EN.pdf"),
        arxiv_tar,
        pre_tar,
        bundle_zip,
    ]:
        if os.path.exists(p):
            print(f"  {os.path.relpath(p, repo_root):45s} | {os.path.getsize(p)/1024:7.1f} KB | {sha256_file(p)}")


if __name__ == "__main__":
    main()
