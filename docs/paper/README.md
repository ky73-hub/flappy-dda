# IEEE paper (compile on Overleaf)

Upload this folder to Overleaf: `main.tex`, `refs.bib` and the `figures/` folder (all PDF). Overleaf
already provides the `IEEEtran` class, so no template upload is needed. Compile with pdfLaTeX and BibTeX
(Overleaf's default "Recompile" does both).

Before submitting:
- No red `[...]` placeholders should remain. These come from `\pending{...}` and mark text waiting for the
  final runs and the GitHub URL. Search `main.tex` for `\pending` to find them.
- The rubric requires 4–6 pages excluding references, at least 3 figures, and a GitHub link in Code
  Availability.

Regenerate the figures with:

```bash
python scripts/make_figures.py --out docs/figures
python scripts/phase4_report.py results/phase4 results/phase4_ablation --out docs/figures \
    --order p4_fixed p4_rule p4_qlearn p4abl_qlearn_nopenalty --figures-only
cp docs/figures/{system_vertical,presets,decisions,final,curves}.pdf docs/paper/figures/
```
