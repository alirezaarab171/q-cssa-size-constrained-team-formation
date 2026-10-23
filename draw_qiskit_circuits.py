"""Draw circuits DIRECTLY with Qiskit: QuantumCircuit.draw(output="mpl") + an explicit colour map.

Colour code (the same in every figure). Following the journal rule "the lettering should be in black, not
coloured", every gate label is BLACK on a light fill; the colour only marks the role of the gate:
  cost layer U_C(gamma)   RZ, RZZ               light blue  #8DB8E8
  mixer layer U_M(beta)   RX / RXX, RYY         light red   #F2A0A0
  initial state           H / X, CX, CRY        light teal  #A8D8D8
  measurement             measure               light grey  #C8C8C8
Every block is also marked by a labelled barrier (U_C(γk), U_M(βk), measure), so the blocks can be told apart
in grey-scale print. Transpiled circuits (basis rz, sx, x, cx) mix the roles inside the same basis gates, so they
are drawn in black and white and the blocks are identified only by the labelled barriers.

Drawing modes (nothing is ever cut through a gate):
  draw_full      the complete circuit in one figure (vector PDF/SVG/EPS; PNG only if >= 300 dpi is possible);
                 saved with bbox_inches="tight" so header, legend, last gate and measurements are inside the file.
  draw_parts     the complete circuit as consecutive parts; every part is a separate Qiskit drawing of a
                 consecutive range of instructions (split only BETWEEN instructions), PNG at 300 dpi.
  block_circuit  the same circuit with each block (initial state, U_C(γk), U_M(βk)) wrapped into one labelled
                 composite gate; decomposing it gives back exactly the original instructions (checked).
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

BLUE, RED, INIT, MEAS = "#8DB8E8", "#F2A0A0", "#A8D8D8", "#C8C8C8"
BLACK = "#000000"
SERIF = {"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "TeX Gyre Termes", "DejaVu Serif"],
         "mathtext.fontset": "stix"}

LOGICAL_STYLE = {
    "name": "iqp",
    "backgroundcolor": "#FFFFFF",
    "textcolor": BLACK,
    "gatetextcolor": BLACK,
    "subtextcolor": BLACK,
    "linecolor": BLACK,
    "creglinecolor": "#555555",
    "barrierfill": "#EFEFEF",
    "fontsize": 12,
    "subfontsize": 9,
    "displaycolor": {
        "rz": (BLUE, BLACK), "rzz": ("#2E6DB4", BLACK),
        "rx": (RED, BLACK), "rxx": (RED, BLACK), "ryy": (RED, BLACK),
        "h": (INIT, BLACK), "x": (INIT, BLACK), "cx": (INIT, BLACK), "cry": (INIT, BLACK),
        "measure": (MEAS, BLACK),
        "init_block": (INIT, BLACK), "cost_block": (BLUE, BLACK), "mixer_block": (RED, BLACK),
    },
}

TRANSPILED_STYLE = {
    "name": "bw",
    "backgroundcolor": "#FFFFFF",
    "textcolor": BLACK,
    "linecolor": BLACK,
    "barrierfill": "#EFEFEF",
    "fontsize": 12,
    "subfontsize": 9,
}

PNG_PIXEL_LIMIT = 65000          # matplotlib/Agg limit is 2^16 pixels per side


def legend_handles(mixer, logical=True):
    if not logical:
        return [Patch(facecolor="white", edgecolor="black",
                      label="transpiled basis gates (rz, sx, x, cx); blocks shown only by the labelled barriers")]
    init = ("initial state: H on every qubit" if mixer == "x"
            else r"initial state: Dicke $|D^{N}_{K}\rangle$ (X, CX, CRY gates)")
    mix = (r"mixer $U_M(\beta)$: $R_X(2\beta)$" if mixer == "x"
           else r"mixer $U_M(\beta)$: $R_{XX}(\beta)\,R_{YY}(\beta)$ on ring pairs")
    return [Patch(facecolor=BLUE, edgecolor="black", label=r"cost $U_C(\gamma)$: $R_Z(2\gamma h_i)$, $R_{ZZ}(2\gamma J_{ij})$"),
            Patch(facecolor=RED, edgecolor="black", label=mix),
            Patch(facecolor=INIT, edgecolor="black", label=init),
            Patch(facecolor=MEAS, edgecolor="black", label="measurement into classical register c")]


def _figure(qc, header, mixer, logical, scale, legend=True, fontsize=None, text_pt=11, measure_arrows=False, legend_cols=2,
            fold=-1):
    style = dict(LOGICAL_STYLE if logical else TRANSPILED_STYLE)
    if fontsize:
        style["fontsize"], style["subfontsize"] = fontsize, round(fontsize * 0.75)
    with plt.rc_context(SERIF):
        fig = qc.draw(output="mpl", style=style, fold=fold, idle_wires=True, scale=scale, plot_barriers=True,
                      measure_arrows=measure_arrows)
        ax = fig.axes[0]
        # legend directly above the drawing and the header above the legend; bbox_inches="tight" at save time
        # keeps both, the last gate and the last measurement inside the file
        n_leg_rows = (int(math.ceil(4 / legend_cols)) if logical else 1) if legend else 0
        if legend:
            ax.legend(handles=legend_handles(mixer, logical), loc="lower left", bbox_to_anchor=(0.0, 1.0),
                      ncol=legend_cols, frameon=False, fontsize=text_pt, handlelength=1.6, borderaxespad=0.2)
        if header:
            ax.annotate(header, xy=(0.0, 1.0), xycoords="axes fraction", xytext=(4, 6 + n_leg_rows * 1.75 * text_pt),
                        textcoords="offset points", ha="left", va="bottom", fontsize=text_pt + 1, color=BLACK,
                        annotation_clip=False)
    return fig


def _save(fig, prefix, formats, png_dpi):
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    written = []
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    w_in, h_in = bb.width + 0.3, bb.height + 0.3
    for ext in formats:
        f = prefix.with_name(prefix.name + "." + ext)
        if ext == "png":
            dpi = png_dpi
            if max(w_in, h_in) * dpi > PNG_PIXEL_LIMIT:
                written.append((None, f"PNG not written: {w_in:.0f} x {h_in:.0f} in at {dpi} dpi exceeds 2^16 px; "
                                      "use the 300-dpi parts"))
                continue
            fig.savefig(f, dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0.15)
            written.append((str(f), dpi))
        else:
            fig.savefig(f, facecolor="white", bbox_inches="tight", pad_inches=0.15)
            written.append((str(f), None))
    return written, (round(w_in, 2), round(h_in, 2))


def draw(qc, prefix, header, mixer, logical=True, scale=0.7, png_dpi=300, formats=("pdf", "svg", "png"), legend=True,
         fontsize=None, text_pt=11, measure_arrows=False, legend_cols=2, fold=-1):
    """Complete circuit in one figure (kept name for backward compatibility). fold > 0 wraps the complete circuit
    into rows of `fold` layers (Qiskit's own folding; nothing is omitted)."""
    fig = _figure(qc, header, mixer, logical, scale, legend, fontsize, text_pt, measure_arrows, legend_cols, fold)
    written, size = _save(fig, prefix, formats, png_dpi)
    plt.close(fig)
    return written, size


draw_full = draw


# ----------------------------------------------------------------------------- consecutive parts
def _span(inst, qc):
    qs = [qc.find_bit(q).index for q in inst.qubits]
    if inst.operation.name == "barrier":
        return 0, qc.num_qubits - 1
    if inst.operation.name == "measure":
        return min(qs), min(qs)            # drawn without arrows (measure_arrows=False): one box per wire
    return min(qs), max(qs)


def estimate_columns(qc, instructions):
    """Greedy column layering similar to Qiskit's: an operation goes to the first column after the last column
    that already uses any wire inside its vertical span."""
    last = [-1] * (qc.num_qubits + 1)
    ncol = 0
    for inst in instructions:
        a, b = _span(inst, qc)
        col = max(last[a:b + 1]) + 1
        for w in range(a, b + 1):
            last[w] = col
        ncol = max(ncol, col + 1)
    return ncol


def split_instructions(qc, max_columns=26):
    """Consecutive instruction ranges [a, b) whose drawing needs at most `max_columns` columns.
    Splits happen only between instructions, never inside a gate."""
    data = list(qc.data)
    ranges, a = [], 0
    while a < len(data):
        b = a + 1
        while b < len(data) and estimate_columns(qc, data[a:b + 1]) <= max_columns:
            b += 1
        ranges.append((a, b))
        a = b
    return ranges


def window_backward(qc, end, max_columns):
    """Largest instruction range [a, end) that ends at `end` and needs at most `max_columns` columns."""
    data = list(qc.data)
    a = end - 1
    while a > 0 and estimate_columns(qc, data[a - 1:end]) <= max_columns:
        a -= 1
    return a, end


def window_around(qc, center, max_columns):
    """Instruction range of at most `max_columns` columns that contains `center` roughly in its middle."""
    data = list(qc.data)
    a, b = center, center + 1
    while True:
        grown = False
        if a > 0 and estimate_columns(qc, data[a - 1:b]) <= max_columns:
            a -= 1; grown = True
        if b < len(data) and estimate_columns(qc, data[a:b + 1]) <= max_columns:
            b += 1; grown = True
        if not grown:
            return a, b


def sub_circuit(qc, a, b):
    from qiskit import QuantumCircuit
    sub = QuantumCircuit(*qc.qregs, *qc.cregs, name=f"{qc.name}[{a}:{b}]")
    for inst in qc.data[a:b]:
        sub.append(inst.operation, inst.qubits, inst.clbits)
    return sub


def draw_parts(qc, prefix, header, mixer, logical=True, max_columns=26, scale=0.7, png_dpi=300, labels=None,
               ranges=None, formats=("png",), fontsize=None, text_pt=11):
    """The complete circuit as consecutive 300-dpi parts (every instruction appears in exactly one part)."""
    ranges = ranges or split_instructions(qc, max_columns)
    n, total = len(ranges), len(qc.data)
    # parts of an earlier run with a different number of parts would otherwise remain next to the new ones
    prefix_path = Path(prefix)
    for old in prefix_path.parent.glob(prefix_path.name + "_part*of*.*"):
        old.unlink()
    files = []
    for k, (a, b) in enumerate(ranges, start=1):
        sub = sub_circuit(qc, a, b)
        tag = f" ({labels[k - 1]})" if labels else ""
        hdr = f"{header} | part {k} of {n}{tag}: instructions {a + 1}-{b} of {total}"
        fig = _figure(sub, hdr, mixer, logical, scale, True, fontsize, text_pt, False)
        written, size = _save(fig, f"{prefix}_part{k:02d}of{n:02d}", formats, png_dpi)
        plt.close(fig)
        png = [w for w in written if w[1]]
        files.append({"part": k, "of": n, "instructions": [a + 1, b], "file": (png[0][0] if png else written[0][0]),
                      "dpi": (png[0][1] if png else None), "all_files": [w[0] for w in written], "size_in": size})
    if not labels:
        assert sum(b - a for a, b in ranges) == total and ranges[0][0] == 0 and ranges[-1][1] == total
    return files


# ----------------------------------------------------------------------------- block overview
def block_circuit(qc, meta):
    """Wrap the blocks of `qc` (separated by its labelled barriers) into labelled composite gates.

    Returns (block_qc, description). Measurements and barriers are kept as they are."""
    from qiskit import QuantumCircuit
    data = list(qc.data)
    cuts = [k for k, inst in enumerate(data) if inst.operation.name == "barrier"]
    bounds = [0] + cuts + [len(data)]
    out = QuantumCircuit(*qc.qregs, *qc.cregs, name=qc.name + "_blocks")
    desc = []
    for s, e in zip(bounds[:-1], bounds[1:]):
        seg = data[s:e]
        if seg and seg[0].operation.name == "barrier":
            out.append(seg[0].operation, seg[0].qubits, seg[0].clbits)
            label = seg[0].operation.label or ""
            seg = seg[1:]
        else:
            label = "init"
        if not seg:
            continue
        if any(i.operation.name == "measure" for i in seg):
            for i in seg:
                out.append(i.operation, i.qubits, i.clbits)
            desc.append(("measure", {"measure": len(seg)}))
            continue
        sub = QuantumCircuit(qc.num_qubits)
        counts = {}
        for i in seg:
            sub.append(i.operation, [qc.find_bit(q).index for q in i.qubits])
            counts[i.operation.name] = counts.get(i.operation.name, 0) + 1
        txt = ", ".join(f"{v} {k.upper()}" for k, v in counts.items())
        if label.startswith("U_C"):
            name, title = "cost_block", label
        elif label.startswith("U_M"):
            name, title = "mixer_block", label
        else:
            name = "init_block"
            title = "H layer" if meta.get("mixer") == "x" else "Dicke prep."
        g = sub.to_gate(label=title)
        g.name = name
        out.append(g, list(range(qc.num_qubits)))
        desc.append((title, counts, txt))
    return out, desc


def check_block_equivalence(qc, bqc):
    """Statevector of the block circuit (decomposed) equals that of the original (measurements removed)."""
    from qiskit.quantum_info import Statevector
    a = qc.remove_final_measurements(inplace=False)
    b = bqc.remove_final_measurements(inplace=False).decompose()
    if a.parameters:
        return None
    va, vb = Statevector(a), Statevector(b)
    return float(abs(va.inner(vb)) ** 2)
