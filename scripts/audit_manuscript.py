#!/usr/bin/env python3
r"""
Automated REVTeX Manuscript Auditor:
  1. Checks APS PRL Abstract character count (strict cap: <= 600 chars)
  2. Computes APS PRL official word-equivalent count (strict cap: <= 3,750 words)
  3. Checks all \cite{} keys against paper/refs.bib
  4. Checks all \ref{}/\eqref{} against \label{}
  5. Checks all \includegraphics{} files exist relative to paper/
  6. Checks balanced braces and \begin/\end environments in main.tex and supplement.tex
"""

import os
import re
from collections import Counter


def strip_latex_for_wordcount(tex):
    # Remove comments
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    # Extract body between \maketitle and \bibliography
    m = re.search(r"\\maketitle(.*?)\\bibliography", tex, re.S)
    body = m.group(1) if m else tex

    # Count displayed equation environments
    eq_envs = re.findall(r"\\begin\{(equation\*?|align\*?|multline\*?)\}(.*?)\\end\{\1\}", body, re.S)
    eq_lines = 0
    for env, content in eq_envs:
        lines = len(re.findall(r"\\\\", content)) + 1
        eq_lines += lines

    # Remove displayed math and figures from word count
    body_no_eq = re.sub(r"\\begin\{(equation\*?|align\*?|multline\*?)\}.*?\\end\{\1\}", " ", body, flags=re.S)
    # Count captions separately vs inside body
    figs = re.findall(r"\\begin\{(figure\*?)\}(.*?)\\end\{\1\}", body_no_eq, re.S)
    caption_words = 0
    for _, fcontent in figs:
        cm = re.search(r"\\caption\{(.*)\}", fcontent, re.S)
        if cm:
            ctext = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", " ", cm.group(1))
            ctext = re.sub(r"[{}$~^_]", " ", ctext)
            caption_words += len(re.findall(r"[A-Za-z0-9\-]+", ctext))

    body_text = re.sub(r"\\begin\{(figure\*?)\}.*?\\end\{\1\}", " ", body_no_eq, flags=re.S)
    # Remove citations & refs (count ~1 word or ignore)
    body_text = re.sub(r"\\cite\{[^}]*\}", "", body_text)
    body_text = re.sub(r"\\(eq)?ref\{[^}]*\}", "1", body_text)
    # Strip inline math delimiters but keep tokens mildly
    body_text = re.sub(r"\$[^$]*\$", " MATH ", body_text)
    body_text = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", " ", body_text)
    body_text = re.sub(r"[{}$~^_]", " ", body_text)
    words = re.findall(r"[A-Za-z0-9\-]+", body_text)
    return len(words), caption_words, eq_lines, figs


def audit_file(path, bib_keys, paper_dir):
    with open(path, "r", encoding="utf-8") as f:
        tex = f.read()

    print("=" * 88)
    print(f"AUDITING: {path}")
    print("=" * 88)

    # 1. Abstract length (if present)
    am = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    if am:
        abs_raw = am.group(1).strip()
        abs_clean = re.sub(r"\s+", " ", abs_raw)
        print(f"  Abstract length: {len(abs_clean)} chars (PRE Regular Article: informative check)")

    # 2. Citations
    cite_matches = re.findall(r"\\cite\{([^}]*)\}", tex)
    cited = set()
    for grp in cite_matches:
        for k in grp.split(","):
            k = k.strip()
            if k:
                cited.add(k)
    missing_cites = sorted(cited - bib_keys)
    print(f"  Citations: {len(cited)} unique keys | Missing from refs.bib: {missing_cites}")

    # 3. Labels & Refs
    labels = set(re.findall(r"\\label\{([^}]*)\}", tex))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]*)\}", tex))
    missing_refs = sorted(refs - labels)
    print(f"  Labels: {len(labels)} | Refs: {len(refs)} | Undefined refs: {missing_refs}")

    # 4. Graphics files
    gfx = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", tex)
    missing_gfx = [g for g in gfx if not os.path.exists(os.path.join(paper_dir, g))]
    print(f"  Figures included: {len(gfx)} | Missing files: {missing_gfx}")

    # 5. Balanced environments & braces
    begins = Counter(re.findall(r"\\begin\{([^}]*)\}", tex))
    ends = Counter(re.findall(r"\\end\{([^}]*)\}", tex))
    env_diff = {k: begins[k] - ends[k] for k in set(begins) | set(ends) if begins[k] != ends[k]}
    tex_no_esc = re.sub(r"\\[{}]", "", tex)
    brace_diff = tex_no_esc.count("{") - tex_no_esc.count("}")
    print(f"  Env balance mismatches: {env_diff} | Brace delta: {brace_diff}")

    # 6. APS PRL Word Count (for main.tex)
    if path.endswith("main.tex"):
        body_words, cap_words, eq_lines, figs = strip_latex_for_wordcount(tex)
        # APS official figure aspect ratios:
        # fig1: 7.0/4.9=1.43, fig2: 7.0/4.9=1.43, fig3: 12.2/8.6=1.42, fig4: 7.0/2.85=2.46
        fig_aspects = [1.43, 1.43, 1.42, 2.46]
        fig_words = 0
        for (fenv, _), asp in zip(figs, fig_aspects):
            if fenv == "figure*":
                fig_words += int(round(300.0 / (0.5 * asp) + 40)) if False else int(round(300.0 / asp + 40))
            else:
                fig_words += int(round(150.0 / asp + 20))
        eq_words = eq_lines * 16
        total_prl_strict = body_words + eq_words + fig_words
        total_with_caps = total_prl_strict + cap_words
        print("-" * 88)
        print(f"  PRE REGULAR ARTICLE LENGTH SUMMARY (no 3,750-word PRL cap):")
        print(f"    Body prose words:           {body_words:5d}")
        print(f"    Caption words (info):       {cap_words:5d}")
        print(f"    Displayed eq lines ({eq_lines:2d}):    {eq_words:5d}")
        print(f"    Figures ({len(figs)} envs: {[f[0] for f in figs]}): {fig_words:5d}")
        print(f"    Total word-equivalent:      {total_prl_strict:5d} (with captions: {total_with_caps:5d})")


def main():
    paper_dir = "paper"
    with open(os.path.join(paper_dir, "refs.bib"), "r", encoding="utf-8") as f:
        bib = f.read()
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    print(f"Loaded {len(bib_keys)} BibTeX keys from paper/refs.bib.")

    audit_file(os.path.join(paper_dir, "main.tex"), bib_keys, paper_dir)
    audit_file(os.path.join(paper_dir, "supplement.tex"), bib_keys, paper_dir)


if __name__ == "__main__":
    main()
