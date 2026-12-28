#!/usr/bin/env python3
r"""Figures for the blocks in ``attnjax/core``.

Emits, into ``sphinx_docs/_static``, a light and a dark SVG for each of:

* ``attention-head``   -- core.sha.AttentionBase        (Algorithm 4)
* ``multi-head-attention`` -- core.mha.MultiHeadedAttentionBase (Algorithm 5)
* ``layer-norm``       -- core.layer_norm.LayerNorm / RMSNorm   (Algorithm 6)

Run::

    python sphinx_docs/diagrams/make_core_diagrams.py

The drawings track the source. If a forward pass changes, change the
coordinates here -- not the SVGs, which are build output.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from svgkit import (  # noqa: E402
    MONO, arrow, banded_column, box, causal_masked, dot, elbow, emit, header,
    labelled_box, line, matrix_grid, op_box, panel, tensor, txt,
)


# ==========================================================================
# 1. single attention head  --  core/sha.py
# ==========================================================================
AH_W, AH_H = 1240, 800

AH_ARIA = (
    "A single attention head. The primary sequence X is projected to queries Q, "
    "the context sequence Z to keys K and values V. Scores S equal K transpose "
    "times Q, are masked to minus infinity where the attention mask is zero, "
    "scaled by one over the square root of d_attn, and passed through a softmax "
    "down each column to give the attention matrix A. The output is V times A. "
    "Insets show what a masked column softmax means and how self-attention and "
    "cross-attention differ."
)


def attention_head(p):
    o = header(p, "SINGLE ATTENTION HEAD   ·   core.sha.AttentionBase",
               "Algorithm 4   |   monospace = tensor : shape", w=AH_W)

    # ---- inputs ----------------------------------------------------------
    o += tensor(40, 122, "Mask : lz × lx", p, sub="1 = visible, 0 = hidden",
                anchor="start")
    o += tensor(40, 210, "X : d_x × lx", p, sub="primary sequence", anchor="start")
    o += tensor(40, 304, "Z : d_z × lz", p, sub="context sequence", anchor="start")

    # ---- projections -----------------------------------------------------
    o += op_box(180, 186, 130, 40, "Wq @ X + bq", p=p)
    o += op_box(180, 280, 130, 40, "Wk @ Z + bk", p=p)
    o += op_box(180, 358, 130, 40, "Wv @ Z + bv", p=p)

    o.append(arrow(152, 206, 176, 206, color=p["ink"], marker="a_ink"))
    o.append(arrow(152, 300, 176, 300, color=p["ink"], marker="a_ink"))
    o.append(dot(166, 300, color=p["ink"]))
    o.append(elbow("M 166 300 V 378 H 172", color=p["ink"]))
    o.append(arrow(172, 378, 176, 378, color=p["ink"], marker="a_ink"))

    o += tensor(390, 210, "Q : d_attn × lx", p)
    o += tensor(390, 304, "K : d_attn × lz", p)
    o += tensor(385, 386, "V : d_out × lz", p)
    for y in (206, 300, 378):
        o.append(arrow(312, y, 328, y, color=p["ink"], marker="a_ink"))

    # ---- scores ----------------------------------------------------------
    o += labelled_box(480, 186, 120, 134, "S = K.T @ Q", "lz × lx",
                      stroke=p["rule"], fill=p["fill"], ink=p["ink"], mut=p["mut"],
                      main_size=12, main_font=MONO)
    o.append(arrow(452, 206, 476, 206, color=p["ink"], marker="a_ink"))
    o.append(arrow(452, 300, 476, 300, color=p["ink"], marker="a_ink"))

    o.append(arrow(600, 253, 624, 253, color=p["ink"], marker="a_ink"))
    o += op_box(626, 233, 150, 40, "where(M == 0, -inf)", p=p, size=11)
    o.append(elbow("M 152 118 H 701 V 227", color=p["dec"], marker="a_dec"))

    o.append(arrow(776, 253, 800, 253, color=p["ink"], marker="a_ink"))
    o += op_box(802, 233, 110, 40, "/ sqrt(d_attn)", p=p, size=11)

    o.append(arrow(912, 253, 936, 253, color=p["ink"], marker="a_ink"))
    o += labelled_box(938, 231, 160, 44, "softmax", "down each column",
                      stroke=p["dec"], fill=p["dec_fill"], ink=p["ink"], mut=p["mut"])
    o.append(arrow(1098, 253, 1122, 253, color=p["ink"], marker="a_ink"))
    o += tensor(1172, 250, "A : lz × lx", p)

    # ---- value-weighted sum ---------------------------------------------
    o.append(elbow("M 440 382 H 880 V 442 H 920", color=p["ink"], marker="a_ink"))
    o.append(elbow("M 1172 266 V 400 H 1020 V 412", color=p["dec"], marker="a_dec"))
    o += labelled_box(930, 420, 180, 44, "Vtilda = V @ A", "values weighted by A",
                      stroke=p["rule"], fill=p["fill"], ink=p["ink"], mut=p["mut"],
                      main_size=12, main_font=MONO)
    o.append(arrow(1020, 464, 1020, 490, color=p["ink"], marker="a_ink"))
    o += tensor(1020, 508, "Vtilda : d_out × lx", p)

    o.append(txt(180, 418,
                 "or pass V directly (the optional V argument)",
                 size=10, fill=p["mut"], anchor="start"))
    o.append(txt(24, 534,
                 "AttentionBase has no output projection: d_out is the value "
                 "dimension itself. The multi-head version adds Wo.",
                 size=10.5, fill=p["mut"], anchor="start"))

    # ---- inset: masked column softmax ------------------------------------
    o += panel(24, 556, 620, 784, "Masked column softmax",
               "S, A : lz × lx", p, accent=p["rule"], title_color=p["mut"])
    o.append(txt(56, 612, "rows = lz context  ·  cols = lx target",
                 size=9.5, fill=p["mut"], anchor="start"))
    o += matrix_grid(56, 622, 6, 6, 22, p, masked=causal_masked(6, 6), hl_col=3)
    o.append(txt(56, 772, "grey = masked, outlined = one column",
                 size=9.5, fill=p["mut"], anchor="start"))
    for i, (s, font, size) in enumerate((
        ("Mask[s, t] = 0 hides context position s from target t.", None, 10.5),
        ("Masked entries go to -inf, so softmax gives them weight 0.", None, 10.5),
        ("Column t of A is a distribution over the lz positions:", None, 10.5),
        ("Vtilda[:, t] = sum_s A[s, t] * V[:, s]", MONO, 11),
        ("A fully masked column gives 0/0 = NaN.", None, 10.5),
    )):
        y = 630 + 26 * i + (6 if i >= 3 else 0)
        o.append(txt(238, y, s, size=size, fill=p["mut"], anchor="start",
                     font=font or None) if font is None else
                 txt(238, y, s, size=size, fill=p["ink"], anchor="start", font=font))

    # ---- inset: self vs cross -------------------------------------------
    o += panel(640, 556, 1216, 784, "Self- vs cross-attention",
               "thin wrappers over AttentionBase", p, accent=p["rule"],
               title_color=p["mut"])
    for ox, title, sources, caption in (
        (795, "SelfAttention(X, Mask)", [("X", 795, 0), ("X", 795, 1), ("X", 795, 2)],
         "Z = X — one sequence"),
        (1075, "CrossAttention(X, Z, Mask)",
         [("X", 1000, 0), ("Z", 1150, 1), ("Z", 1150, 2)],
         "Q from X, K and V from Z"),
    ):
        o.append(txt(ox, 616, title, size=11, fill=p["ink"], weight="600"))
        seen = {}
        for name, sx, _ in sources:
            if sx in seen:
                continue
            seen[sx] = True
            acc = p["dec"] if name == "X" else p["enc"]
            o += labelled_box(sx - 22, 630, 44, 30, name, None, stroke=acc,
                              fill=p["dec_fill"] if name == "X" else p["enc_fill"],
                              ink=p["ink"], mut=p["mut"], main_size=12,
                              main_font=MONO)
        chips = ["Q", "K", "V"]
        base = ox - 92
        for i, (name, sx, ci) in enumerate(sources):
            tx = base + i * 92
            acc = p["dec"] if name == "X" else p["enc"]
            o.append(arrow(sx, 660, tx, 700, color=acc, marker="a_dec" if name == "X" else "a_enc"))
            o += labelled_box(tx - 20, 702, 40, 28, chips[ci], None, stroke=p["rule"],
                              fill=p["fill"], ink=p["ink"], mut=p["mut"], main_size=12,
                              main_font=MONO)
        o.append(txt(ox, 756, caption, size=10.5, fill=p["mut"]))

    return o


# ==========================================================================
# 2. multi-headed attention  --  core/mha.py
# ==========================================================================
MH_W, MH_H = 1240, 640

MH_ARIA = (
    "Multi-headed attention. The same primary sequence X, context sequence Z and "
    "attention mask feed h independent attention heads. Each head projects with "
    "its own weights, applies a masked scaled softmax, and returns a d_mid by lx "
    "block. The blocks are reshaped into a single d_k by lx matrix, where d_k is "
    "h times d_mid, and projected by Wo to the d_out by lx output. A panel lists "
    "the batched parameter shapes."
)


def multi_head(p):
    o = header(p, "MULTI-HEADED ATTENTION   ·   core.mha.MultiHeadedAttentionBase",
               "Algorithm 5   |   monospace = tensor : shape", w=MH_W)

    o += tensor(40, 184, "X : d_x × lx", p, anchor="start")
    o += tensor(40, 254, "Z : d_z × lz", p, anchor="start")
    o += tensor(40, 324, "Mask : lz × lx", p, sub="one mask, shared by all heads",
                anchor="start")
    mask_x0 = 206

    # the other heads, suggested behind the drawn one
    for i in (2, 1):
        o.append(box(300 + 9 * i, 150 - 9 * i, 420, 220, rx=10, stroke=p["enc"],
                     fill=p["fill"], opacity="0.45"))
    o.append(box(300, 150, 420, 220, rx=10, stroke=p["enc"], fill=p["panel"]))
    o.append(txt(320, 176, "head i", size=12.5, fill=p["enc"], anchor="start",
                 weight="700", spacing="0.6"))
    o.append(txt(700, 176, "i = 1 .. h", size=10.5, fill=p["mut"], anchor="end",
                 font=MONO))

    o += labelled_box(340, 190, 340, 44, "project with head i's weights",
                      "Q[i], K[i], V[i]", stroke=p["rule"], fill=p["fill"],
                      ink=p["ink"], mut=p["mut"])
    o.append(arrow(510, 234, 510, 252, color=p["ink"], marker="a_ink"))
    o += labelled_box(340, 254, 340, 44, "masked, scaled column softmax",
                      "A[i] = softmax(mask(S[i])/sqrt(d_attn))", stroke=p["dec"],
                      fill=p["dec_fill"], ink=p["ink"], mut=p["mut"], sub_size=9.6)
    o.append(arrow(510, 298, 510, 316, color=p["ink"], marker="a_ink"))
    o += labelled_box(340, 318, 340, 40, "weighted sum of values",
                      "Vtilda[i] = V[i] @ A[i]   :  d_mid × lx",
                      stroke=p["rule"], fill=p["fill"], ink=p["ink"], mut=p["mut"],
                      sub_size=9.6)

    for x_from, y, col, mk in ((152, 184, p["ink"], "a_ink"),
                               (152, 254, p["ink"], "a_ink"),
                               (mask_x0, 324, p["dec"], "a_dec")):
        o.append(arrow(x_from, y, 296, y, color=col, marker=mk))

    # ---- stack the heads -------------------------------------------------
    o.append(arrow(744, 260, 776, 260, color=p["ink"], marker="a_ink"))
    o += op_box(778, 240, 86, 40, "reshape", p=p, size=11)
    o.append(arrow(864, 260, 886, 260, color=p["ink"], marker="a_ink"))
    o += banded_column(890, 170, 150, 46,
                       ["Vtilda[1]", "Vtilda[2]", "...", "Vtilda[h]"], p,
                       accent=p["enc"])
    o += tensor(965, 158, "Y : d_k × lx", p)
    o.append(txt(965, 372, "d_k = h * d_mid", size=10, fill=p["mut"], font=MONO))

    o.append(arrow(1042, 260, 1056, 260, color=p["ink"], marker="a_ink"))
    o += op_box(1060, 240, 140, 40, "Wo @ Y + bo", p=p, size=11.5)
    o.append(arrow(1130, 280, 1130, 304, color=p["ink"], marker="a_ink"))
    o += tensor(1130, 322, "Vtilda : d_out × lx", p)

    # ---- parameters panel ------------------------------------------------
    o += panel(24, 408, 1216, 610, "Heads are an array axis, not a loop",
               "core.mha", p, accent=p["rule"], title_color=p["mut"])
    for i, (w, b) in enumerate((
        ("Wq : h × d_attn × d_x", "bq : h × d_attn"),
        ("Wk : h × d_attn × d_z", "bk : h × d_attn"),
        ("Wv : h × d_mid × d_z", "bv : h × d_mid"),
        ("Wo : d_out × d_k", "bo : d_out"),
    )):
        o.append(txt(56, 466 + 25 * i, w, size=11, fill=p["ink"], anchor="start",
                     font=MONO))
        o.append(txt(260, 466 + 25 * i, b, size=11, fill=p["ink"], anchor="start",
                     font=MONO))
    o.append(txt(56, 578, "d_k = h * d_mid", size=11, fill=p["mut"], anchor="start",
                 font=MONO))
    for i, note in enumerate((
        "The leading h axis is mapped by jax.vmap, so every head is computed at once.",
        "in_axes=(0, None) on the masking step: the heads vary, the mask does not.",
        "reshape (h, d_mid, lx) -> (d_k, lx) stacks the heads' rows in head order,",
        "which is the order Wo's columns expect.",
        "MultiHeadedSelfAttention passes Z = X; MultiHeadedCrossAttention keeps Z.",
    )):
        o.append(txt(560, 466 + 24 * i, note, size=10.5, fill=p["mut"], anchor="start"))

    return o


# ==========================================================================
# 3. layer norm  --  core/layer_norm.py
# ==========================================================================
LN_W, LN_H = 1240, 710

LN_ARIA = (
    "Normalisation in attnjax. LayerNorm acts on one token vector of length d_e "
    "and the surrounding blocks apply it to every column of a sequence with "
    "jax.vmap. LayerNorm subtracts the mean, divides by the square root of the "
    "biased variance, then scales by gamma and shifts by beta. RMSNorm "
    "subclasses it, fixes the mean and beta at zero, and divides by the root "
    "mean square, keeping gamma only."
)


def layer_norm(p):
    o = header(p, "NORMALISATION   ·   core.layer_norm",
               "Algorithm 6   |   monospace = tensor : shape", w=LN_W)

    # ---- applied per column ---------------------------------------------
    o += matrix_grid(56, 96, 6, 7, 20, p, hl_col=3)
    o.append(txt(126, 238, "Z : d_e × l", size=11, fill=p["ink"], font=MONO))
    o.append(arrow(206, 156, 240, 156, color=p["ink"], marker="a_ink"))
    o += labelled_box(242, 134, 200, 44, "LayerNorm", "vmap(in_axes=1, out_axes=1)",
                      stroke=p["dec"], fill=p["dec_fill"], ink=p["ink"], mut=p["mut"],
                      sub_size=10)
    o.append(arrow(444, 156, 478, 156, color=p["ink"], marker="a_ink"))
    o += matrix_grid(480, 96, 6, 7, 20, p, hl_col=3)
    o.append(txt(550, 238, "each column normalised on its own", size=10,
                 fill=p["mut"]))

    for i, note in enumerate((
        "Both classes act on a single token vector e of shape (d_e,).",
        "The encoder and decoder blocks call them through jax.vmap over",
        "axis 1, so every column is normalised independently and no",
        "information crosses token positions.",
    )):
        o.append(txt(700, 120 + 24 * i, note, size=11, fill=p["mut"], anchor="start"))
    o.append(txt(700, 222, "Both are nnx.Modules: gamma (and beta) are learned.",
                 size=11, fill=p["mut"], anchor="start"))

    # ---- the two variants ------------------------------------------------
    specs = (
        (24, 610, 317, "LayerNorm", "core.layer_norm.LayerNorm", p["enc"], (
            ("mean over the vector", "m = mean(e)", False),
            ("biased variance", "nu = sum((e - m)**2) / d_e", False),
            ("normalise, scale, shift", "(e - m)/sqrt(nu) * gamma + beta", False),
        ), (
            "parameters: gamma, beta — one (d_e,) vector each.",
            "nu divides by d_e, not d_e - 1, and there is no epsilon:",
            "a constant e gives nu = 0 and e_hat = NaN.",
        )),
        (630, 1216, 923, "RMSNorm", "core.layer_norm.RMSNorm", p["dec"], (
            ("centring dropped", "m = 0", True),
            ("mean square", "nu = sum(e**2) / d_e", False),
            ("normalise and scale", "e/sqrt(nu) * gamma", False),
        ), (
            "parameters: gamma only — m and beta are pinned to 0.",
            "A standalone nnx.Module, not a LayerNorm subclass, but",
            "used the same per-column way. Same NaN at e = 0.",
        )),
    )
    for x0, x1, cx, title, ref, accent, steps, notes in specs:
        o += panel(x0, 280, x1, 690, title, ref, p, accent=accent)
        o.append(txt(cx, 330, "e : (d_e,)", size=12, fill=p["ink"], font=MONO))
        y = 344
        for main, formula, dropped in steps:
            o.append(arrow(cx, y, cx, y + 14, color=p["ink"], marker="a_ink"))
            o += labelled_box(cx - 150, y + 16, 300, 44, main, formula,
                              stroke=p["rule"] if not dropped else p["mut"],
                              fill=p["fill"], ink=p["mut"] if dropped else p["ink"],
                              mut=p["mut"], dash="4 3" if dropped else None)
            y += 76
        o.append(arrow(cx, y, cx, y + 16, color=p["ink"], marker="a_ink"))
        o.append(txt(cx, y + 34, "e_hat : (d_e,)", size=12, fill=p["ink"], font=MONO))
        for i, note in enumerate(notes):
            o.append(txt(x0 + 20, 634 + 19 * i, note, size=10, fill=p["mut"],
                         anchor="start"))

    return o


# ==========================================================================
def main():
    emit("attention-head", attention_head, AH_W, AH_H, AH_ARIA)
    emit("multi-head-attention", multi_head, MH_W, MH_H, MH_ARIA)
    emit("layer-norm", layer_norm, LN_W, LN_H, LN_ARIA)


if __name__ == "__main__":
    main()
