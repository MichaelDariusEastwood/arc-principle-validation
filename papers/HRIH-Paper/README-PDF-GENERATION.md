# HRIH paper: how its PDF is made

From version 3.53 (2 November 2026) the PDF in this folder is the monograph's LaTeX edition, built from HRIH-Paper-latex-source.tar.gz. Its HTML is the export of the same edition, so the two carry the same text.

Never print the HTML onto the PDF's file name. That would replace the edition's PDF with a browser print, which differs from the deposited bytes on OSF and on the websites.

To rebuild the PDF, unpack HRIH-Paper-latex-source.tar.gz and run pdflatex on main.tex until the references settle; main.bbl is included. The file names in this folder stay as they are, so every link already given out keeps working.

The instructions that stood here before 3.53, which printed the HTML in a headless browser, are kept in this file's history.
