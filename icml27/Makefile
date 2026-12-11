# Requires TeX Live (pdflatex, latexmk, standalone, TikZ, and Times fonts).
.PHONY: paper
paper: fairsparsepart.pdf

figures/%.pdf: figures/%.tex
	@mkdir -p .build/figures
	pdflatex -halt-on-error -interaction=nonstopmode -output-directory=.build/figures $<
	cp .build/$@ $@

fairsparsepart.pdf: fairsparsepart.tex fairsparsepart.bib icml2027.sty icml2027.bst figures/framework.pdf figures/literature.pdf
	latexmk -pdf -halt-on-error -interaction=nonstopmode -outdir=.build fairsparsepart.tex
	cp .build/$@ $@
