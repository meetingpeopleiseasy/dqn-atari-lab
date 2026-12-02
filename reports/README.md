# Report build instructions

The technical report is `final_report.tex`. It uses XeLaTeX with the `ctex`
package for CJK support, plus TikZ for the pipeline and protocol diagrams.

Build from the `reports/` directory:

```bash
export PATH=/home/friedrich/texlive/2026/bin/x86_64-linux:$PATH
xelatex -interaction=nonstopmode final_report.tex
xelatex -interaction=nonstopmode final_report.tex
```

The second pass resolves the bibliography and cross-references. The figures
are loaded from `../results/eval_500k_life_restart/` and `figures/` (the two
static frames extracted from the median-episode GIFs).
