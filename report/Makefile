# Build the report PDF.
#   make          build main.pdf
#   make clean    remove LaTeX build files (keeps main.pdf)
#
# Engine choice: latexmk if installed, else pdflatex + bibtex, else tectonic.
# Override the tectonic binary with: make TECTONIC=/path/to/tectonic

MAIN     := main
SOURCES  := $(MAIN).tex $(wildcard sections/*.tex) references.bib $(wildcard figures/*)

LATEXMK  := $(shell command -v latexmk 2>/dev/null)
PDFLATEX := $(shell command -v pdflatex 2>/dev/null)
BIBTEX   := $(shell command -v bibtex 2>/dev/null)
TECTONIC ?= $(shell command -v tectonic 2>/dev/null)

.PHONY: all clean

all: $(MAIN).pdf

$(MAIN).pdf: $(SOURCES)
ifneq ($(LATEXMK),)
	latexmk -pdf -interaction=nonstopmode -halt-on-error $(MAIN).tex
else ifneq ($(and $(PDFLATEX),$(BIBTEX)),)
	pdflatex -interaction=nonstopmode -halt-on-error $(MAIN).tex
	bibtex $(MAIN)
	pdflatex -interaction=nonstopmode -halt-on-error $(MAIN).tex
	pdflatex -interaction=nonstopmode -halt-on-error $(MAIN).tex
else ifneq ($(TECTONIC),)
	$(TECTONIC) --keep-logs $(MAIN).tex
else
	@echo "No TeX engine found. Install TeX Live (latexmk) or tectonic," >&2
	@echo "or run: make TECTONIC=/path/to/tectonic" >&2
	@exit 1
endif

clean:
	rm -f $(MAIN).aux $(MAIN).log $(MAIN).bbl $(MAIN).blg $(MAIN).out \
	      $(MAIN).fls $(MAIN).fdb_latexmk $(MAIN).synctex.gz
