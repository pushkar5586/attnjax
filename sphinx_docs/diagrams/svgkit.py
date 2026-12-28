r"""Tiny hand-rolled SVG builder shared by the attnjax doc figures.

No dependencies: every figure is a string of native SVG shapes, emitted twice
(once per palette) so furo's light/dark toggle can swap them with its
``only-light`` / ``only-dark`` classes.

Conventions used across the figures:

* monospace text is a tensor, written ``name : shape``;
* ``(+)`` is a residual add;
* a dotted line means "these are the same parameters";
* the encoder accent colours context-side data, the decoder accent the
  primary-side data.
"""

from pathlib import Path

SANS = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, monospace"

PALETTES = {
    "light": dict(
        ink="#1f2328", mut="#6a737d", rule="#d0d7de",
        fill="#f3f4f6", panel="none", mask="#c7ccd4",
        enc="#1d4ed8", enc_fill="#dbeafe",
        dec="#b45309", dec_fill="#fdf0d5",
    ),
    "dark": dict(
        ink="#e6edf3", mut="#9aa4b0", rule="#39414a",
        fill="#1c2128", panel="none", mask="#424b56",
        enc="#7aa8ff", enc_fill="#15243d",
        dec="#f0b429", dec_fill="#3a2b0c",
    ),
}


# --------------------------------------------------------------------------
# primitives
# --------------------------------------------------------------------------
def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def txt(x, y, s, *, size=13, fill, anchor="middle", font=SANS, weight=None,
        spacing=None, opacity=None):
    a = [f'x="{x}"', f'y="{y}"', f'font-family="{font}"', f'font-size="{size}"',
         f'fill="{fill}"', f'text-anchor="{anchor}"']
    if weight:
        a.append(f'font-weight="{weight}"')
    if spacing:
        a.append(f'letter-spacing="{spacing}"')
    if opacity:
        a.append(f'opacity="{opacity}"')
    return f'<text {" ".join(a)}>{esc(s)}</text>'


def box(x, y, w, h, *, stroke, fill, rx=7, sw=1.4, dash=None, opacity=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    o = f' stroke-opacity="{opacity}"' if opacity else ""
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}{o}/>')


def labelled_box(x, y, w, h, main, sub, *, stroke, fill, ink, mut,
                 main_size=13, sub_size=10.5, sub_font=MONO, main_font=SANS,
                 dash=None):
    cx = x + w / 2
    out = [box(x, y, w, h, stroke=stroke, fill=fill, dash=dash)]
    if sub:
        out.append(txt(cx, y + h / 2 - 2, main, size=main_size, fill=ink,
                       weight="600", font=main_font))
        out.append(txt(cx, y + h / 2 + 14, sub, size=sub_size, fill=mut, font=sub_font))
    else:
        out.append(txt(cx, y + h / 2 + 4.5, main, size=main_size, fill=ink,
                       weight="600", font=main_font))
    return out


def op_box(x, y, w, h, formula, *, p, stroke=None, fill=None, size=12):
    """A box whose whole label is a monospace formula."""
    return [box(x, y, w, h, stroke=stroke or p["rule"], fill=fill or p["fill"]),
            txt(x + w / 2, y + h / 2 + 4.5, formula, size=size, fill=p["ink"], font=MONO)]


def arrow(x1, y1, x2, y2, *, color, marker, dash=None, sw=1.4):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" '
            f'stroke-width="{sw}"{d} marker-end="url(#{marker})"/>')


def line(x1, y1, x2, y2, *, color, dash=None, sw=1.4):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" '
            f'stroke-width="{sw}"{d}/>')


def elbow(d, *, color, marker=None, dash=None, sw=1.4):
    """Polyline given as SVG path data, optionally arrow-headed."""
    m = f' marker-end="url(#{marker})"' if marker else ""
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" '
            f'stroke-linejoin="round"{da}{m}/>')


def dot(x, y, *, color, r=3):
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/>'


def adder(cx, cy, *, color, bg, r=9):
    return [
        f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{bg}" stroke="{color}" stroke-width="1.4"/>',
        line(cx - 4.5, cy, cx + 4.5, cy, color=color, sw=1.3),
        line(cx, cy - 4.5, cx, cy + 4.5, color=color, sw=1.3),
    ]


def tensor(x, y, name, p, *, sub=None, size=12, color=None, anchor="middle"):
    """A monospace ``name : shape`` label, with an optional muted caption."""
    o = [txt(x, y, name, size=size, fill=color or p["ink"], font=MONO, anchor=anchor)]
    if sub:
        o.append(txt(x, y + 16, sub, size=10, fill=p["mut"], anchor=anchor))
    return o


def residual_path(cx, y_top, y_add, x_out, *, color, marker):
    return [
        elbow(f"M {cx} {y_top} H {x_out} V {y_add}", color=color),
        arrow(x_out, y_add, cx - 11, y_add, color=color, marker=marker),
        dot(cx, y_top, color=color),
    ]


def sublayer(cx, y0, main, sub, p, *, accent, box_fill=None, box_w=280, ln_w=220,
             ln_label="LayerNorm   (per token column)"):
    """split -> op -> (+) -> LayerNorm, the residual unit used by the blocks."""
    o = []
    bx, by, bh = cx - box_w / 2, y0 + 14, 40
    o.append(arrow(cx, y0, cx, by - 2, color=p["ink"], marker="a_ink"))
    o += labelled_box(bx, by, box_w, bh, main, sub, stroke=accent,
                      fill=box_fill or p["fill"], ink=p["ink"], mut=p["mut"])
    y_add = y0 + 78
    o.append(arrow(cx, by + bh, cx, y_add - 11, color=p["ink"], marker="a_ink"))
    o += residual_path(cx, y0, y_add, cx - 205, color=p["mut"], marker="a_mut")
    o += adder(cx, y_add, color=p["ink"], bg=p["fill"])
    o.append(arrow(cx, y_add + 9, cx, y0 + 90, color=p["ink"], marker="a_ink"))
    o += labelled_box(cx - ln_w / 2, y0 + 92, ln_w, 32, ln_label, None,
                      stroke=p["rule"], fill=p["fill"], ink=p["ink"], mut=p["mut"],
                      main_size=12)
    return o


# --------------------------------------------------------------------------
# small pictorial helpers
# --------------------------------------------------------------------------
def matrix_grid(x, y, rows, cols, cell, p, *, masked=None, hl_col=None,
                hl_color=None, fill=None, stroke=None):
    """A rows x cols cell grid; ``masked`` cells are greyed, ``hl_col`` outlined."""
    masked = masked or set()
    o = []
    for r in range(rows):
        for c in range(cols):
            cf = p["mask"] if (r, c) in masked else (fill or p["fill"])
            o.append(box(x + c * cell, y + r * cell, cell, cell, rx=1.5,
                         stroke=stroke or p["rule"], fill=cf, sw=0.9))
    if hl_col is not None:
        o.append(box(x + hl_col * cell - 1.5, y - 1.5, cell + 3, rows * cell + 3,
                     rx=3, stroke=hl_color or p["dec"], fill="none", sw=2))
    return o


def banded_column(x, y, w, band_h, labels, p, *, accent):
    """A tall tensor drawn as stacked bands -- one per head."""
    o = []
    for i, lab in enumerate(labels):
        yy = y + i * band_h
        o.append(box(x, yy, w, band_h, rx=2, stroke=accent, fill=p["fill"], sw=1.2))
        o.append(txt(x + w / 2, yy + band_h / 2 + 4, lab, size=10.5,
                     fill=p["ink"], font=MONO))
    return o


def causal_masked(rows, cols):
    """Cells of an lz x lx score matrix hidden by a causal mask (s > t)."""
    return {(r, c) for r in range(rows) for c in range(cols) if r > c}


# --------------------------------------------------------------------------
# document
# --------------------------------------------------------------------------
def defs(p):
    marks = {"a_ink": p["ink"], "a_mut": p["mut"], "a_enc": p["enc"], "a_dec": p["dec"]}
    return "<defs>" + "".join(
        f'<marker id="{i}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" '
        f'markerHeight="6.5" orient="auto-start-reverse">'
        f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{c}"/></marker>'
        for i, c in marks.items()) + "</defs>"


def header(p, title, legend=None, w=1240):
    o = [txt(24, 40, title, size=11, fill=p["mut"], anchor="start", weight="700",
             spacing="1.6")]
    if legend:
        o.append(txt(w - 24, 40, legend, size=10.5, fill=p["mut"], anchor="end"))
    return o


def panel(x0, y0, x1, y1, title, ref, p, *, accent, title_color=None):
    return [
        box(x0, y0, x1 - x0, y1 - y0, rx=10, stroke=accent, fill=p["panel"],
            opacity="0.55"),
        txt(x0 + 20, y0 + 28, title, size=12.5, fill=title_color or accent,
            anchor="start", weight="700", spacing="0.6"),
        txt(x1 - 20, y0 + 28, ref, size=10.5, fill=p["mut"], anchor="end"),
    ]


def document(w, h, aria, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
            f'width="{w}" height="{h}" role="img" aria-label="{esc(aria)}">'
            f"<title>{esc(aria)}</title>" + "".join(body) + "</svg>\n")


def emit(name, builder, w, h, aria, out_dir=None):
    """Render ``builder(palette)`` once per theme into ``_static``."""
    out_dir = Path(out_dir or (Path(__file__).resolve().parent.parent / "_static"))
    out_dir.mkdir(parents=True, exist_ok=True)
    for theme, p in PALETTES.items():
        svg = document(w, h, aria, [defs(p)] + builder(p))
        path = out_dir / f"{name}-{theme}.svg"
        path.write_text(svg, encoding="utf-8")
        print(f"wrote {path}  ({path.stat().st_size} bytes)")
