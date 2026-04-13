PANDOC ?= pandoc
PDF_ENGINE ?=
MD_FILES := $(wildcard *.md)
PDF_FILES := $(MD_FILES:.md=.pdf)

.PHONY: help pdf clean

help:
	@echo "Targets:"
	@echo "  make pdf               # convert all .md files in docs/ to .pdf"
	@echo "  make <name>.pdf        # convert one markdown file to PDF"
	@echo "  make clean             # remove generated PDFs"
	@echo ""
	@echo "Requirements:"
	@echo "  pandoc and a PDF engine (pandoc default unless PDF_ENGINE is set)"

pdf: $(PDF_FILES)

%.pdf: %.md
	$(PANDOC) "$<" -o "$@" $(if $(PDF_ENGINE),--pdf-engine=$(PDF_ENGINE),)

clean:
	rm -f $(PDF_FILES)
