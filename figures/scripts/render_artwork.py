"""Export the overview and Extended Data SVGs with the original CMU Sans faces."""

import os
import sys
from ctypes.util import find_library

from cffi import FFI
from matplotlib.font_manager import FontProperties, findfont
from paper_assets import EXTENDED, HERE

# macOS does not search Homebrew for Cairo by default.
if sys.platform == "darwin":
    os.environ.setdefault(
        "DYLD_FALLBACK_LIBRARY_PATH", "/opt/homebrew/lib:/usr/local/lib:/usr/lib"
    )

import cairocffi as cairo
from cairosvg.surface import PDFSurface


def cmu_faces(paths):
    """Select the actual font files, avoiding Cairo's silent Helvetica fallback."""
    ffi = FFI()
    ffi.cdef("""
        int FT_Init_FreeType(void **);
        int FT_New_Face(void *, const char *, long, void **);
        void *cairo_ft_font_face_create_for_ft_face(void *, int);
    """)
    ft = ffi.dlopen(find_library("freetype"))
    lib = ffi.dlopen(find_library("cairo"))
    library = ffi.new("void **")
    if ft.FT_Init_FreeType(library):
        raise RuntimeError("Cannot initialize FreeType")
    faces = {}
    # Cairo needs the FreeType faces until this export process exits.
    for weight, path in paths.items():
        font = ffi.new("void **")
        if ft.FT_New_Face(library[0], os.fsencode(path), 0, font):
            raise ValueError(f"Cannot load {path}")
        face = lib.cairo_ft_font_face_create_for_ft_face(font[0], 0)
        ptr = cairo.ffi.cast("cairo_font_face_t *", int(ffi.cast("uintptr_t", face)))
        faces[weight] = cairo.FontFace._from_pointer(ptr, incref=False)
    return faces


def render(svg, paths):
    faces = cmu_faces(paths)

    class ArtworkPDF(PDFSurface):
        def set_context_size(self, *args):
            def select_face(family, slant, weight):
                if family != "CMU Sans Serif" or slant != cairo.FONT_SLANT_NORMAL:
                    raise ValueError(
                        f"Unexpected font in {svg}: {family}, slant {slant}"
                    )
                self.context.set_font_face(faces[weight])

            self.context.select_font_face = select_face
            self.cairo.set_metadata(cairo.PDF_METADATA_CREATE_DATE, "")
            super().set_context_size(*args)

    return ArtworkPDF.convert(bytestring=svg.read_bytes())


def main():
    extended = HERE / "extended-data-1"
    for svg, paths in (
        (
            HERE / "overview/fig1-overview.svg",
            {
                cairo.FONT_WEIGHT_NORMAL: findfont(
                    FontProperties(family="CMU Sans Serif"), fallback_to_default=False
                ),
                cairo.FONT_WEIGHT_BOLD: findfont(
                    FontProperties(
                        family="CMU Sans Serif", weight="bold", stretch="expanded"
                    ),
                    fallback_to_default=False,
                ),
            },
        ),
        (
            extended / f"{EXTENDED}.svg",
            {
                cairo.FONT_WEIGHT_NORMAL: extended / "fonts/cmunss.ttf",
                cairo.FONT_WEIGHT_BOLD: extended / "fonts/cmunsx.ttf",
            },
        ),
    ):
        data = render(svg, paths)
        pdf = svg.with_suffix(".pdf")
        if not pdf.exists() or pdf.read_bytes() != data:
            pdf.write_bytes(data)


if __name__ == "__main__":
    main()
