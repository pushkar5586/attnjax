#!/usr/bin/env python3
r"""Generate the EDTransformer architecture figure for the Sphinx docs.

Emits ``edtransformer-architecture-{light,dark}.svg`` into
``sphinx_docs/_static`` -- one per theme, so the furo toggle can swap them with
its ``only-light`` / ``only-dark`` classes::

    .. image:: /_static/edtransformer-architecture-light.svg
       :class: only-light

    .. image:: /_static/edtransformer-architecture-dark.svg
       :class: only-dark

Run from anywhere::

    python sphinx_docs/diagrams/make_edtransformer_diagram.py

The drawing tracks :class:`attnjax.transformers.edtransformer.EDTransformer`
(Algorithm 8 of Phuong & Hutter, arXiv:2207.09238). If the forward pass
changes, change the coordinates here -- not the SVGs, which are build output.
Shared SVG primitives live in :mod:`svgkit`; the ``core`` figures are built by
``make_core_diagrams.py``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from svgkit import (  # noqa: E402
    MONO, arrow, box, dot, elbow, emit, header, labelled_box, line, panel,
    sublayer, txt,
)

W, H = 1240, 840

ARIA = ("Dataflow of the attnjax encoder-decoder transformer: token ids are "
        "embedded with shared embedding and positional matrices, the context "
        "sequence passes through L_enc encoder blocks, and the primary sequence "
        "passes through L_dec decoder blocks that attend to the encoded context "
        "before an unembedding and a column-wise softmax produce next-token "
        "probabilities. Each block is expanded into its residual sub-layers.")


def edtransformer(p):
    o = []

    # ======================= header =======================================
    o.append(txt(24, 40, "FORWARD PASS", size=11, fill=p["mut"], anchor="start",
                 weight="700", spacing="1.6"))
    o.append(txt(1216, 40,
                 "⊕ = residual add    |    ··· = shared parameters    |    monospace = tensor : shape",
                 size=10.5, fill=p["mut"], anchor="end"))

    # ======================= top band: encoder row =========================
    o.append(txt(74, 108, "z_tokids", size=12, fill=p["ink"], font=MONO))
    o.append(txt(74, 124, "(lz,) context", size=10, fill=p["mut"]))

    o += labelled_box(126, 92, 150, 40, "Embedding", "We[:,z] + Wp[:,t]",
                      stroke=p["rule"], fill=p["fill"], ink=p["ink"], mut=p["mut"])
    o.append(arrow(276, 112, 304, 112, color=p["ink"], marker="a_ink"))
    o.append(txt(352, 116, "Z : d_e × lz", size=12, fill=p["ink"], font=MONO))
    o.append(arrow(400, 112, 426, 112, color=p["ink"], marker="a_ink"))

    o += labelled_box(428, 88, 170, 48, "Encoder block", "× L_enc   (nnx.scan)",
                      stroke=p["enc"], fill=p["enc_fill"], ink=p["ink"], mut=p["mut"],
                      main_size=13.5)
    o.append(arrow(598, 112, 628, 112, color=p["enc"], marker="a_enc"))
    o.append(txt(676, 108, "Z : d_e × lz", size=12, fill=p["ink"], font=MONO))
    o.append(txt(676, 124, "encoded context", size=10, fill=p["mut"]))

    # ======================= top band: decoder row =========================
    o.append(txt(74, 208, "x_tokids", size=12, fill=p["ink"], font=MONO))
    o.append(txt(74, 224, "(lx,) primary", size=10, fill=p["mut"]))

    o += labelled_box(126, 192, 150, 40, "Embedding", "We[:,x] + Wp[:,t]",
                      stroke=p["rule"], fill=p["fill"], ink=p["ink"], mut=p["mut"])
    o.append(line(201, 132, 201, 192, color=p["mut"], dash="3 3", sw=1.2))
    o.append(txt(211, 166, "shared We, Wp", size=10, fill=p["mut"], anchor="start"))

    o.append(arrow(276, 212, 304, 212, color=p["ink"], marker="a_ink"))
    o.append(txt(352, 216, "X : d_e × lx", size=12, fill=p["ink"], font=MONO))
    o.append(arrow(400, 212, 626, 212, color=p["ink"], marker="a_ink"))

    o += labelled_box(628, 188, 170, 48, "Decoder block", "× L_dec   (nnx.scan)",
                      stroke=p["dec"], fill=p["dec_fill"], ink=p["ink"], mut=p["mut"],
                      main_size=13.5)
    # encoded context drops into the decoder stack as cross-attention K, V
    o.append(arrow(676, 132, 676, 186, color=p["enc"], marker="a_enc"))
    o.append(txt(688, 156, "K, V for cross-attention", size=10, fill=p["enc"], anchor="start"))

    o.append(arrow(798, 212, 826, 212, color=p["dec"], marker="a_dec"))
    o += labelled_box(828, 192, 220, 40, "Unembed + softmax", "Wu @ X,  column-wise",
                      stroke=p["rule"], fill=p["fill"], ink=p["ink"], mut=p["mut"])
    o.append(arrow(1048, 212, 1076, 212, color=p["ink"], marker="a_ink"))
    o.append(txt(1148, 208, "P : N_v × lx", size=12, fill=p["ink"], font=MONO))
    o.append(txt(1216, 254, "P[:, t] = p( x[t+1] | x[1:t], z )", size=11,
                 fill=p["mut"], font=MONO, anchor="end"))

    # ======================= panels ========================================
    o.append(line(24, 282, 1216, 282, color=p["rule"], sw=1))

    for x0, x1, title, ref, accent in (
        (24, 610, "Encoder block", "Algorithm 8, lines 5–8", p["enc"]),
        (630, 1216, "Decoder block", "Algorithm 8, lines 14–19", p["dec"]),
    ):
        o.append(f'<rect x="{x0}" y="{300}" width="{x1 - x0}" height="{526}" rx="10" '
                 f'fill="{p["panel"]}" stroke="{accent}" stroke-width="1.4" '
                 f'stroke-opacity="0.55"/>')
        o.append(txt(x0 + 20, 328, title, size=12.5, fill=accent, anchor="start",
                     weight="700", spacing="0.6"))
        o.append(txt(x1 - 20, 328, ref, size=10.5, fill=p["mut"], anchor="end"))

    MLP_SUB = "d_e → d_mlp → d_e,  relu"

    # ---- encoder internals ------------------------------------------------
    cx = 317
    o.append(txt(cx, 354, "Z : d_e × lz", size=12, fill=p["ink"], font=MONO))
    o += sublayer(cx, 368, "Multi-Head Self-Attention",
                  "h heads · Q,K,V from Z · Mask_enc", p, accent=p["enc"],
                  box_fill=p["enc_fill"])
    o.append(arrow(cx, 492, cx, 506, color=p["ink"], marker="a_ink"))
    o += sublayer(cx, 508, "Token-wise MLP", MLP_SUB, p, accent=p["rule"])
    o.append(arrow(cx, 632, cx, 650, color=p["ink"], marker="a_ink"))
    o.append(txt(cx, 666, "Z : d_e × lz", size=12, fill=p["ink"], font=MONO))
    for i, note in enumerate((
        "post-norm:  LayerNorm comes after each residual add, not before it.",
        "tokens are columns, so LayerNorm is vmapped over axis 1.",
        "the MLP acts on each column independently; Wmlp1, Wmlp2 are shared.",
        "a mask entry of 0 becomes -inf in the scores, before the column softmax.",
    )):
        o.append(txt(44, 700 + 22 * i, note, size=10.5, fill=p["mut"], anchor="start"))

    # ---- decoder internals ------------------------------------------------
    cx = 923
    o.append(txt(cx, 354, "X : d_e × lx", size=12, fill=p["ink"], font=MONO))
    o += sublayer(cx, 368, "Multi-Head Self-Attention",
                  "h_sa heads · Mask_dec_sa, usually causal", p, accent=p["dec"],
                  box_fill=p["dec_fill"])
    o.append(arrow(cx, 492, cx, 506, color=p["ink"], marker="a_ink"))
    o += sublayer(cx, 508, "Multi-Head Cross-Attention",
                  "h_ca heads · Mask_dec_ca", p, accent=p["dec"], box_fill=p["dec_fill"])
    # encoder output entering cross-attention from the right
    o.append(f'<circle cx="1212" cy="546" r="3" fill="{p["enc"]}"/>')
    o.append(arrow(1212, 546, 1067, 546, color=p["enc"], marker="a_enc"))
    o.append(txt(1136, 534, "Z : d_e × lz", size=10.5, fill=p["enc"], font=MONO))
    o.append(txt(1136, 568, "Q from X · K,V from Z", size=10, fill=p["mut"]))
    o.append(arrow(cx, 632, cx, 646, color=p["ink"], marker="a_ink"))
    o += sublayer(cx, 648, "Token-wise MLP", MLP_SUB, p, accent=p["rule"])
    o.append(arrow(cx, 772, cx, 790, color=p["ink"], marker="a_ink"))
    o.append(txt(cx, 806, "X : d_e × lx", size=12, fill=p["ink"], font=MONO))

    return o


def main():
    emit("edtransformer-architecture", edtransformer, W, H, ARIA)


if __name__ == "__main__":
    main()
