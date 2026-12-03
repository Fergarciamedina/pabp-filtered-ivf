"""Generate editable SVGs for the PABP architecture and the method-specific flows."""

from dataclasses import dataclass
from html import escape
from pathlib import Path


OUT = Path(__file__).resolve().parent / "figures"
PALETTE = (
    ("#12567c", "#eff7fc"), ("#5a4384", "#f6f1fb"),
    ("#096d60", "#edf8f3"), ("#875928", "#fcf6eb"),
)
INK, MUTED = "#142d3e", "#456072"


@dataclass(frozen=True)
class Stage:
    name: str
    inputs: tuple[str, ...]
    operation: tuple[str, ...]
    outputs: tuple[str, ...]


METHODS = {
    "exact_prefilter_stages": (
        "B1 · Exact pre-filter",
        "Exhaustive filtered search provides the reference for all approximate methods.",
        (
            Stage("Select eligible rows", ("Row metadata and predicate",),
                  ("Resolve the predicate before scoring.",),
                  ("Eligible row IDs E",)),
            Stage("Score every eligible vector", ("E, query q and base vectors",),
                  ("Gather vectors in chunks.", "Compute squared L2 or inner product."),
                  ("One score for each eligible ID",)),
            Stage("Rank and return", ("Scores, IDs and requested k",),
                  ("Rank by metric and break ties by ID.",),
                  ("Up to k exact eligible IDs", "Number of eligible rows scored")),
        ),
        "Example: eligible IDs [2, 5, 9]  →  squared distances [4.2, 0.8, 1.5]  →  top 2 [5, 9]",
        "B1 has no IVF routing. Its scoring work grows with the number of eligible vectors and their dimension.",
    ),
    "ivf_postfilter_stages": (
        "B2 · IVF post-filter",
        "Search without a selector, then apply eligibility to a bounded ranked pool.",
        (
            Stage("Probe IVF", ("Shared IVF, query q and nprobe",),
                  ("Select the nearest coarse lists.",),
                  ("Probed inverted lists",)),
            Stage("Build candidate pool", ("Vectors in probed lists and budget C",),
                  ("Score with the native IVF search.", "Request up to C ranked candidates.",),
                  ("Unfiltered pool; drop sentinel IDs",)),
            Stage("Apply the predicate", ("Ranked pool and Boolean mask",),
                  ("Read the eligibility bit for each ID.",),
                  ("Eligible candidates in rank order",)),
            Stage("Return up to k", ("Eligible candidates and k",),
                  ("Keep the first k eligible IDs.",),
                  ("Filtered IDs plus ID-check count", "The result can have fewer than k hits.")),
        ),
        "Example: unfiltered labels [N, N, S, N]  →  allow only S  →  1 eligible hit for k = 3",
        "B2 checks eligibility after distance computation. Its ID counter measures checks of the returned candidate pool.",
    ),
    "faiss_bitmap_stages": (
        "B3 · FAISS bitmap filtering",
        "Check row membership inside FAISS, before computing the vector score.",
        (
            Stage("Pack eligibility", ("Boolean mask indexed by row ID",),
                  ("Pack little-endian bits in a byte array.", "Keep the array alive for IDSelectorBitmap."),
                  ("Native selector and bitmap",)),
            Stage("Probe and filter the lists", ("Query, IVF, selector and nprobe",),
                  ("FAISS visits IDs in the probed lists.", "A set bit enables distance computation."),
                  ("Eligible scores from the open lists",)),
            Stage("Return native top-k", ("Eligible scores, row IDs and k",),
                  ("FAISS ranks according to the index metric.",),
                  ("Ranked filtered IDs", "Benchmark estimates checks from list lengths.")),
        ),
        "Example: row ID 9  →  use byte 1, bit 1  →  score row 9 only if the bit is set",
        "B3 and PABP probe the same lists. The bitmap has one eligibility bit per indexed row.",
    ),
    "pabp_stages": (
        "B4 · Predicate-Aware Block Pruning",
        "Summarize category presence at build time and rule out impossible blocks at query time.",
        (
            Stage("Build the block words", ("IVF list IDs, category codes and B",),
                  ("Split each list into consecutive blocks.", "Bitwise OR the rows' one-hot codes."),
                  ("One uint64 presence word M per block",)),
            Stage("Prepare the query", ("Query q, nprobe and allowed categories",),
                  ("Probe the nearest IVF lists.", "Encode allowed categories as word A."),
                  ("Selected lists and allowed word A",)),
            Stage("Test block eligibility", ("Block words M in the selected lists",),
                  ("Compute the bitwise intersection M ∧ A.", "Skip a block when the intersection is zero."),
                  ("Only blocks that may contain matches",)),
            Stage("Check and rank survivors", ("Surviving blocks, q, metric and k",),
                  ("Check each remaining row's category.", "Score eligible rows and rank up to k."),
                  ("Ranked eligible IDs and work counters",)),
        ),
        "Example: block words [01, 11, 10]  ∧  allowed word 10  →  [00, 10, 10]  →  skip the first block",
        "A zero intersection proves ineligibility inside a probed list. IVF may still miss neighbours in unopened lists.",
    ),
}


def text(x, y, value, style="body", fill=None, align=None):
    color = f' fill="{fill}"' if fill else ""
    anchor = f' text-anchor="{align}"' if align else ""
    return f'<text x="{x}" y="{y}" class="{style}"{color}{anchor}>{escape(value)}</text>'


def rect(x, y, w, h, fill, stroke="none", radius=10, dash=False):
    pattern = ' stroke-dasharray="6 5"' if dash else ""
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.4"{pattern}/>')


def wire(path, *, dashed=False, plain=False):
    pattern = ' stroke-dasharray="6 4"' if dashed else ""
    arrow = '' if plain else ' marker-end="url(#tip)"'
    return f'<path class="wire" d="{path}"{pattern}{arrow}/>'


def header(width, height, title, subtitle, description):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="desc">{escape(description)}</desc>',
        """<defs>
<linearGradient id="banner"><stop stop-color="#11374f"/><stop offset="1" stop-color="#0d5a73"/></linearGradient>
<marker id="tip" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto" markerUnits="userSpaceOnUse">
<path d="M0 0L8 4 0 8z" fill="#345b70"/></marker>
</defs>
<style>
text{font-family:Arial,Helvetica,sans-serif}
.title{font-size:34px;font-weight:700}.sub{font-size:17px}
.phase{font-size:20px;font-weight:700}.name{font-size:16px;font-weight:700}
.body{font-size:14px}.minor{font-size:12px}.port{font-size:11px;letter-spacing:1.15px;font-weight:700}
.bit{font-family:monospace;font-size:16px;font-weight:700}
.wire{stroke:#345b70;stroke-width:1.7;fill:none;stroke-linecap:round;stroke-linejoin:round}
</style>""",
        rect(0, 0, width, height, "#f8fbfd", radius=0),
        rect(24, 17, width - 48, 90, "url(#banner)", radius=14),
        text(47, 59, title, "title", "white"), text(49, 86, subtitle, "sub", "#dbf1f9"),
    ]


def panel(x, y, w, h, number, title, colors):
    ink, tint = colors
    return [
        rect(x, y, w, h, tint, ink, 14, dash=True),
        f'<circle cx="{x + 25}" cy="{y + 29}" r="13" fill="{ink}"/>',
        text(x + 25, y + 34, str(number), "body", "white", "middle"),
        text(x + 46, y + 36, title, "phase", ink),
    ]


def card(x, y, w, h, title, lines, colors, *, tinted=False):
    ink, tint = colors
    return [
        rect(x, y, w, h, tint if tinted else "white", ink, 8),
        text(x + 12, y + 24, title, "name", ink),
        *[text(x + 12, y + 46 + i * 18, line, "body", INK)
          for i, line in enumerate(lines)],
    ]


def method_svg(title, subtitle, stages, example, note):
    if not stages:
        raise ValueError("A method diagram needs at least one stage")
    count, gap, margin = len(stages), 30, 24
    # Give long diagrams more space while preserving the font size and readable nodes.
    width = max(1260, 2 * margin + count * 307 + (count - 1) * gap)
    column = (width - 2 * margin - (count - 1) * gap) / count
    parts = header(width, 534, title, subtitle, f"{subtitle} {' → '.join(s.name for s in stages)}. {note}")
    for index, stage in enumerate(stages):
        x = margin + index * (column + gap)
        colors = PALETTE[index % len(PALETTE)]
        ink, tint = colors
        parts.extend(panel(x, 133, column, 260, index + 1, stage.name, colors))
        for y, label, lines, fill in (
            (194, "INPUT", stage.inputs, "white"),
            (260, "OPERATION", stage.operation, tint),
            (326, "OUTPUT", stage.outputs, "white"),
        ):
            parts.extend([rect(x + 14, y - 10, column - 28, 62, fill, radius=7),
                          text(x + 23, y + 7, label, "port", ink)])
            parts.extend(text(x + 23, y + 26 + i * 17, line, "body", INK)
                         for i, line in enumerate(lines))
        if index + 1 < count:
            edge = x + column
            parts.append(wire(f"M{edge + 5} 268H{edge + gap - 5}"))
    parts.extend([
        rect(margin, 419, width - 2 * margin, 51, "#e5f4ee", "#78aaa0"),
        text(margin + 15, 451, example, "bit", PALETTE[2][0]),
        text(margin + 2, 502, note, "body", MUTED),
        "</svg>",
    ])
    return "\n".join(parts) + "\n"


def overview_svg():
    blue, purple, green, amber = PALETTE
    parts = header(
        1540, 844, "PABP · Complete System Architecture",
        "Five vector families flow through the same filtered search architecture.",
        "Precomputed vectors feed shared IVF and PABP block summaries. A query probes IVF; "
        "the bitwise AND of block and allowed category words drives the zero-test routing. "
        "Eligible survivors are ranked and evaluated against exhaustive KNN and three filtering baselines.",
    )
    for number, (x, w, title, colors) in enumerate((
        (24, 250, "Vector inputs", blue), (298, 310, "Build the index", purple),
        (632, 584, "Filtered search · PABP", green), (1240, 276, "Ranked results", amber),
    ), 1):
        parts.extend(panel(x, 134, w, 520, number, title, colors))

    for i, (name, desc, dimensions) in enumerate((
        ("SIFT", "Local image features", 128), ("GIST", "Global image descriptors", 960),
        ("Deep", "Learned image features", 96), ("GloVe", "Word embeddings", 100),
        ("Cohere Wikipedia", "Passage embeddings", 1024),
    )):
        top = 202 + i * 43
        parts.extend([
            rect(42, top, 214, 38, "white", "#bfd8e7", 5),
            text(50, top + 15, name, "body", blue[0]),
            text(50, top + 31, desc, "minor", MUTED),
            text(248, top + 17, f"{dimensions:,}D", "minor", MUTED, "end"),
        ])
    parts.extend(card(42, 432, 214, 65, "Base vectors X", ("50k–250k rows per family",), blue))
    parts.extend(card(42, 527, 214, 65, "Query q and predicate",
                      ("Held-out q and category filter",), blue))

    parts.extend(card(321, 215, 264, 104, "Train shared FAISS IVF",
                      ("Fit coarse centroids on X.", "Store row IDs in inverted lists."), purple))
    parts.extend(card(321, 374, 264, 130, "Precompute block words",
                      ("Split consecutive IDs.", "Combine category bits.", "One uint64 S_b per block."), purple))
    parts.extend([
        wire("M509 439H526M509 458H526M570 448H580", plain=True),
        '<path d="M520 427Q550 423 571 448Q550 473 520 469Q537 448 520 427Z" '
        'fill="#ede4f6" stroke="#5a4384" stroke-width="1.7"/>',
        text(546, 452, "OR", "minor", purple[0], "middle"),
    ])
    parts.extend(card(321, 532, 264, 65, "Category codes per row",
                      ("Seeded synthetic benchmark labels",), purple))
    parts.extend([
        wire("M256 455H284V266H321"),
        wire("M450 319V374"),
        wire("M450 532V504"),
        wire("M256 558H277V626H653V456H668"),
        text(371, 622, "Query q and allowed categories", "minor", MUTED),
    ])

    parts.extend(card(654, 215, 221, 72, "Probe IVF lists",
                      ("Open the nearest nprobe lists.",), green))
    parts.extend(card(949, 215, 242, 72, "Read selected block words",
                      ("Read S_b in the open lists.",), green))
    parts.extend(card(668, 416, 149, 79, "Encode filter",
                      ("Allowed word W_A",), green))
    parts.extend(card(1078, 393, 113, 65, "Skip block", ("Next block",), ("#a23a2e", "#fff0eb"), tinted=True))
    parts.extend(card(909, 528, 282, 69, "Check rows and score matches",
                      ("Read rows only in surviving blocks.",), green))
    parts.extend([
        wire("M585 253H654"),
        wire("M585 407H619V261", dashed=True, plain=True),
        wire("M619 245V194H1071V215", dashed=True),
        text(796, 190, "Stored presence words", "minor", MUTED),
        wire("M875 251H949"),
        wire("M665 456V301H770V287"),
        '<circle cx="665" cy="456" r="3" fill="#345b70"/>',
        wire("M1071 287V328H831V399H851"),
        wire("M817 456H851"),
        text(814, 391, "S_b", "bit", green[0]), text(822, 477, "W_A", "bit", green[0]),
        '<path d="M851 373H891A51 51 0 0 1 891 475H851Z" fill="#d9efe6" stroke="#096d60" stroke-width="2"/>',
        text(891, 417, "AND", "name", green[0], "middle"),
        text(897, 438, "S_b & W_A", "minor", green[0], "middle"),
        wire("M942 425H972"),
        '<path d="M1013 387L1054 425 1013 463 972 425Z" fill="white" stroke="#096d60" stroke-width="2"/>',
        text(1013, 430, "= 0?", "bit", green[0], "middle"),
        wire("M1054 425H1078"),
        text(1065, 417, "yes", "minor", MUTED, "middle"),
        wire("M1013 463V528"),
        text(1024, 488, "no", "minor", MUTED),
        wire("M1191 563H1262"),
    ])

    parts.extend(card(1262, 528, 230, 69, "Top-k eligible IDs",
                      ("Rank by the dataset metric.",), amber))
    parts.extend(card(1262, 217, 230, 94, "Application result",
                      ("Scores and ranked row IDs", "Optional external IDs"), amber))
    parts.extend(card(1262, 372, 230, 88, "Benchmark trace",
                      ("Ranked row IDs, query time", "and available work counters"), amber))
    parts.extend([
        wire("M1377 528V460"),
        wire("M1465 528V488H1502V267H1492"),
        wire("M1492 425H1528V761H1492", dashed=True),
        rect(24, 680, 1492, 145, "#f0f4f7", "#55788d", 14, dash=True),
        text(43, 708, "BENCHMARK · same base, held-out queries, metric and eligibility", "name", blue[0]),
    ])
    for x, title, lines in (
        (43, "B0 · Exhaustive KNN", ("Exact filtered reference",)),
        (268, "B1 · Exact pre-filter", ("Score all eligible vectors",)),
        (493, "B2 · IVF post-filter", ("Filter the ranked pool",)),
        (718, "B3 · FAISS bitmap", ("Filter in the native scan",)),
    ):
        parts.extend(card(x, 725, 210, 66, title, lines, blue))
    parts.extend(card(970, 725, 522, 66, "Audit B1–B4 against B0",
                      ("Recall@10, completeness, p50/p95, throughput and pruning work",), amber))
    for center in (148, 373, 598, 823):
        parts.append(wire(f"M{center} 791V804", plain=True))
    parts.append(wire("M148 804H948V758H970"))
    parts.extend(["</svg>"])
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    (OUT / "complete_system_architecture.svg").write_text(overview_svg(), encoding="utf-8")
    for name, figure in METHODS.items():
        (OUT / f"{name}.svg").write_text(method_svg(*figure), encoding="utf-8")
