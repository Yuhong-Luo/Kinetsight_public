"""Merge the vector parts written by fig2_vector.py on one 920 x 796 pt page. Needs pypdf."""
import json
from pathlib import Path
from pypdf import PdfReader,PdfWriter,Transformation
OUT=Path(__file__).resolve().parent
w=PdfWriter();pg=w.add_blank_page(920,796)
for f,x,y in json.loads((OUT/'parts.json').read_text()): pg.merge_transformed_page(PdfReader(OUT/f).pages[0],Transformation().translate(x,y))
w.write(OUT/'fig2_vector.pdf')
