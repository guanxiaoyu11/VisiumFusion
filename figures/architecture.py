from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.colors import to_rgb

plt.rcParams.update(
    {"svg.fonttype": "none", "pdf.fonttype": 42, "font.family": "DejaVu Serif"}
)
fig, ax = plt.subplots(figsize=(20, 13.5))
fig.subplots_adjust(0, 0, 1, 1)
ax.set(xlim=(0, 200), ylim=(135, 0))
ax.axis("off")
g, p, o = "#008974", "#8236BF", "#DA8005"
k = "#171725"


def tint(c, f=0.14):
    return tuple(1 - (1 - n) * f for n in to_rgb(c))


def t(x, y, s, n=14, b=False, col=k):
    ax.text(
        x,
        y,
        s,
        ha="center",
        va="center",
        fontsize=n,
        weight="bold" if b else "normal",
        color=col,
        linespacing=1.13,
    )


def rect(x, y, w, h, c, f=0.09, dash=False):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.03,rounding_size=1.15",
            ec=c,
            fc=tint(c, f),
            lw=1.25,
            ls="--" if dash else "-",
        )
    )


def box(x, y, w, s, c=k, h=4, n=14, f=0.055):
    rect(x - w / 2, y - h / 2, w, h, c, f)
    t(x, y, s, n, True)


def a(x, y, X, Y):
    ax.annotate(
        "",
        (X, Y),
        (x, y),
        arrowprops=dict(
            arrowstyle="-|>", lw=1.3, color=k, mutation_scale=13, shrinkA=0, shrinkB=0
        ),
    )


def path(*pts):
    ax.plot(*zip(*pts[:-1]), color=k, lw=1.25)
    a(*pts[-2], *pts[-1])


def vec(x, y, c, w=14, m=8):
    for j in range(m):
        ax.add_patch(
            Rectangle(
                (x - w / 2 + j * w / m, y - 1),
                w / m,
                2,
                fc=tint(c, 0.22 + 0.08 * (j % 3)),
                ec=c,
                lw=0.9,
            )
        )


def seq(x, y):
    for j, l in enumerate("ACGTGAC"):
        box(x + 3.2 * j, y, 2.9, l, p, 3.1, 13, 0.16)


def trace(x, y, w):
    r = np.random.default_rng(3)
    ax.plot(
        np.linspace(x, x + w, 200),
        y + np.repeat(r.normal(0, 0.48, 25), 8) + r.normal(0, 0.39, 200),
        lw=1.25,
        c=g,
    )


im = Image.open("tissue_hires_image.png").convert("RGB")
W, H = im.size
u, v = int(0.41 * W), int(0.49 * H)
crop = im.crop((u - 16, v - 16, u + 16, v + 16))
im.thumbnail((480, 480))


def photo(img, x, y, w):
    ax.imshow(img, extent=(x, x + w, y + w, y), aspect="auto", zorder=2)


t(100, 2.8, "VisiumFusion for spatial gene expression prediction", 26, True)
for x in [2, 154]:
    ax.plot([x, x + 44], [2.8] * 2, c=k)
for i, (c, l, m, n) in enumerate(
    [
        (g, "POD5\ncurrent", "A   MambaNet", "Read mean"),
        (p, "Verified\ncDNA", "B   DNABERT-2", "Read mean"),
        (o, "Tissue\nimage", "C   UNI2-h", "Projection"),
    ]
):
    y = 10 + i * 10.8
    t(7, y, l, 15, True)
    box(61, y, 24, m, c, 5.5, 16, 0.22)
    a(44, y, 49, y)
    a(73, y, 88, y)
    t(80.5, y - 2.2, n, 12)
    vec(95, y, c)
    t(95, y - 2.4, "32-D", 12, True)
    path((102, y), (104, y), (104, 20.8), (108, 20.8))
    vec(116, 17.4 + i * 3.4, c, 14)
trace(15, 10, 28)
seq(17, 20.8)
t(40, 20.8, "...", 18)
photo(im, 15, 26, 11)
photo(crop, 32, 26, 11)
for Y in [26, 37]:
    ax.plot([19.5, 32], [31.4, Y], ls="--", lw=1, c=g, zorder=3)
rect(108, 15.4, 16, 10.8, k, 0)
for j, c in enumerate([g, p, o]):
    vec(116, 17.4 + j * 3.4, c)
t(116, 13, "H (3 × 32)", 15, True)
path((124, 18), (126, 18), (126, 10), (128, 10))
box(135, 10, 14, "Flatten\n96", h=6)
a(142, 10, 145, 10)
box(154, 10, 18, "Linear\n96 → 3", h=6)
a(163, 10, 166, 10)
box(174, 10, 16, "Softmax", h=6)
a(182, 10, 187, 10)
for j, c in enumerate([g, p, o]):
    box(191, 6.8 + j * 3.2, 8, "α" + str(j + 1), c, 3, 13, 0.17)
path((191, 14.7), (191, 17), (132, 17), (132, 23))
path((124, 23), (125, 23), (125, 25.5), (129.5, 25.5))
box(132, 25.5, 5, "×", h=5, n=19)
a(134.5, 25.5, 137, 25.5)
box(145, 25.5, 16, "Concat\n96", h=6)
a(153, 25.5, 156, 25.5)
box(168, 25.5, 24, "Dropout + LN\n96 → 32 → 3\nSiLU / Softplus", h=10, n=13)
for j, s in enumerate(["Mbp", "Plp1", "Snap25"]):
    y = 20 + j * 5.5
    path((180, 25.5), (183, 25.5), (183, y), (185, y))
    box(192, y, 14, s, p, 4, 14, 0.14)
t(151, 35.5, "Bin-specific weighting and expression regression", 15, True)
for x, c, s in [
    (34, g, "A    MambaNet  ·  trainable"),
    (100, p, "B    DNABERT-2  ·  117M"),
    (166, o, "C    UNI2-h  ·  histology"),
]:
    rect(x - 32, 39, 64, 89, c, 0)
    rect(x - 32, 39, 64, 6, c, 0.24)
    t(x, 42, s, 19, True)


def down(x, y, Y):
    a(x, y, x, Y)


trace(20, 49, 28)
t(34, 52, "Centre ≤ 2,048 samples  ·  z-score", 14)
down(34, 53.5, 55)
box(34, 57, 44, "Patch Conv1D   k = 32, stride = 32", g)
down(34, 59, 61)
vec(34, 62, g, 25)
t(55, 62, "T × 32", 13)
down(34, 63, 65)
box(34, 67, 23, "LayerNorm")
down(34, 69, 71)
box(34, 73, 29, "Linear 32 → 64")
for x in [22, 55]:
    path((34, 75), (34, 77), (x, 77), (x, 79))
box(22, 82, 32, "Causal DWConv (k = 4)\nSiLU", h=6)
box(55, 82, 12, "SiLU", h=6)
down(22, 85, 87)
rect(6, 87, 32, 17, g, 0.075)
t(22, 89.5, "Selective scan", 15, True)
for j, s in enumerate(["Δ", "B", "C"]):
    box(13 + j * 9, 93.5, 7, s, g, 3.3, 13, 0.18)
t(22, 98, "32 channels × 8 states", 13)
t(22, 101.5, "Readout + D × u", 13, True)
a(38, 99, 52.5, 99)
down(55, 85, 96.5)
box(55, 99, 5, "×", h=5, n=18)
path((55, 101.5), (55, 105.5), (34, 105.5), (34, 107))
box(34, 109, 25, "Linear 32 → 32")
down(34, 111, 112.5)
box(34, 114.5, 5, "+", h=4, n=16)
path((21.5, 62), (4, 62), (4, 114.5), (31.5, 114.5))
down(34, 116.5, 118)
box(34, 120, 34, "Temporal mean", g)
down(34, 122, 124)
vec(34, 125, g, 19)
t(49, 125, "32-D")
box(84, 50, 26, "calls.sup.bam", p, 5)
box(116, 50, 28, "Tagged alignment", p, 5)
for x in [84, 116]:
    path((x, 52.5), (x, 54), (100, 54), (100, 56))
box(100, 58, 46, "Parent ID + unique insert match")
down(100, 60, 61.5)
seq(79, 63.2)
t(114, 63.2, "≤ 256 bases", 14)
down(100, 65, 67)
box(100, 69, 38, "BPE  ·  4,096 tokens", p)
down(100, 71, 74)
photo(crop, 138, 48, 11)
a(149, 53.5, 152, 53.5)
box(166, 53.5, 28, "RGB 32 × 32\nResize + normalize", o, 7, 13)
a(180, 53.5, 183, 53.5)
photo(crop.resize((224, 224)), 183, 48, 11)
t(188.5, 60.3, "224 × 224", 12)
down(166, 57, 61)
box(166, 63, 36, "14 × 14 patch projection", o)
down(166, 65, 67)
box(166, 69, 55, "CLS + 8 registers + 256 image tokens", o, 4, 13)
down(166, 71, 74)
for x, c, name, heads, d, ff, pool in [
    (
        100,
        p,
        "DNABERT-2",
        12,
        768,
        "Gated FFN  ·  GELU  ·  3,072",
        "Mean over non-special tokens",
    ),
    (166, o, "UNI2-h", 24, 1536, "SwiGLU feed-forward", "CLS embedding"),
]:
    rect(x - 28, 74, 56, 31, c, 0.055, True)
    t(x, 77, name + "   /   frozen   × " + str(heads), 16, True)
    t(x, 80.5, f"{heads} heads   ·   width {d:,}", 14)
    for j, s in enumerate("QKV"):
        X = x + 14 * (j - 1)
        box(X, 85, 9, s, c, 3.5, 13, 0.18)
        down(X, 86.75, 89)
    box(
        x,
        91,
        43,
        "Self-attention + ALiBi" if x == 100 else "Multi-head self-attention",
        c,
    )
    down(x, 93, 96)
    box(x, 98, 43, ff, c)
    t(x, 102.5, "Residual connections + normalization", 12)
    down(x, 105, 107)
    box(x, 109, 40, pool)
    down(x, 111, 112.5)
    vec(x, 113.5, c, 22)
    t(x + 18, 113.5, str(d) + "-D", 13)
    down(x, 114.5, 117)
    box(x, 119.5, 39, f"Trainable projection {d:,} → 32", c, 5, 14, 0.19)
    down(x, 122, 124)
    vec(x, 125, c, 19)
    t(x + 15, 125, "32-D")
rect(2, 129.5, 196, 5, k, 0.065)
t(
    100,
    132,
    "Training objective     •     Mean squared error over three genes     •     Target: log(1 + counts per 10,000)",
    17,
    True,
)
for ext in ["svg", "pdf", "png"]:
    fig.savefig(Path("Fig1." + ext), dpi=300)
