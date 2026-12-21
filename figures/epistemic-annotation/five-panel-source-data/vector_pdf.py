"""Embed the main style's OpenType fonts as editable TrueType text in Matplotlib PDFs."""

from pathlib import Path
from tempfile import TemporaryDirectory

from fontTools.fontBuilder import FontBuilder
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont
from matplotlib.font_manager import findfont
from matplotlib.text import Text


def truetype(path, folder):
    # The PDF Type 42 backend requires quadratic outlines. CMU Sans ships as CFF.
    with TTFont(path, recalcTimestamp=False) as font:
        if "CFF " not in font:
            return path
        outlines = {}
        for name, glyph in font.getGlyphSet().items():
            pen = TTGlyphPen(None)
            glyph.draw(Cu2QuPen(pen, max_err=1, reverse_direction=True))
            outlines[name] = pen.glyph()
        del font["CFF "]
        if "TeX " in font:
            del font["TeX "]
        font.sfntVersion = "\x00\x01\x00\x00"
        font["post"].formatType = 3.0
        builder = FontBuilder(font=font)
        builder.isTTF = True
        builder.setupGlyf(outlines)
        builder.setupMaxp()
        target = Path(folder) / (Path(path).stem + ".ttf")
        font.save(target)
    return str(target)


def save_pdf(fig, output, metadata):
    """Use temporary font copies for PDF only, leaving installed fonts untouched."""
    fig.canvas.draw()  # Materialise ticks before selecting fonts.
    originals = {}
    files = {}
    with TemporaryDirectory() as folder:
        try:
            for label in fig.findobj(Text):
                if not label.get_text():
                    continue
                props = label.get_fontproperties().copy()
                originals[label] = props.copy()
                path = findfont(props)
                if path not in files:
                    files[path] = truetype(path, folder)
                props.set_file(files[path])
                label.set_fontproperties(props)
            fig.savefig(
                output, format="pdf", metadata={**metadata, "CreationDate": None}
            )
        finally:
            for label, props in originals.items():
                label.set_fontproperties(props)
