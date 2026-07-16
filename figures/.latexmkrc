# latexmk configuration for building standalone figure PDFs.
# Run `latexmk` in this directory to compile all fig_*.tex files.

# Use lualatex via the pdflatex slot (consistent with main paper build).
$pdf_mode = 4;
$lualatex = 'lualatex -interaction=nonstopmode -halt-on-error -shell-escape %O %S';

# Build all fig_*.tex, tab_*.tex and architecture_diagram.tex by default when no targets are given.
@default_files = (glob("fig_*.tex"), glob("tab_*.tex"), "architecture_diagram.tex");
