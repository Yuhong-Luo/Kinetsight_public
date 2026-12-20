"""Reflow the original Python figures and assemble A/B above C."""
from pathlib import Path
import importlib.util
import re
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.text import Text
from matplotlib.ticker import FormatStrFormatter
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
DPI = 600
NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", NS)


