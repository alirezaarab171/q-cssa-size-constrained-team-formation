"""Circuit figures of the manuscript, drawn by Qiskit from the stored circuit objects (QPY files).

  fig_circuits_tutorial   Figure 8: two 4-qubit TUTORIAL circuits (illustrative weights, not study data)
  fig_circuits_overview   Figure 9: block-level overview of the two real 20-qubit circuits (X and XY mixer, p = 1).
                          Every block (H layer / Dicke preparation, U_C(γ1), U_M(β1)) is a composite gate made of
                          exactly the instructions of the real circuit; decomposing the block circuit reproduces the
                          state of the real circuit (fidelity recorded in circuit_figures_info.json).
  figA1-figA6             Appendix A: gate-level segments (start, middle, end) of the same two circuits, each a
                          consecutive instruction range drawn as its own Qiskit circuit (cut only between
                          instructions; the instruction range is printed on every segment).
The complete gate-level circuits are written by make_circuits.py (vector PDF/SVG/EPS and consecutive 300-dpi PNG
parts) and copied to Figures_final_revised/ by make_figures_package.py.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from PIL import Image
from qiskit import qpy

from common import base_parser, load_config, out_path, rel, write_json
from draw_qiskit_circuits import (block_circuit, check_block_equivalence, draw, split_instructions, sub_circuit,
                                  window_around, window_backward)

Image.MAX_IMAGE_PIXELS = None


def load(cfg, name):
    with open(out_path(cfg, "circuits", name, f"{name}_logical.qpy"), "rb") as f:
        return qpy.load(f)[0]


def compose(panels, out_png, direction="h", gap=60, target_width_cm=17.0):
    """Place PNG panels side by side (h) or on top of each other (v) on a white canvas."""
    ims = [Image.open(p).convert("RGB") for p in panels]
    if direction == "h":
        H = max(i.height for i in ims)
        ims = [i if i.height == H else i.resize((int(i.width * H / i.height), H), Image.LANCZOS) for i in ims]
        W = sum(i.width for i in ims) + gap * (len(ims) - 1)
        canvas = Image.new("RGB", (W, H), "white")
        x = 0
        for i in ims:
            canvas.paste(i, (x, 0)); x += i.width + gap
    else:      # stacked panels keep their natural pixel size (same lettering size), left aligned
        W = max(i.width for i in ims)
        H = sum(i.height for i in ims) + gap * (len(ims) - 1)
        canvas = Image.new("RGB", (W, H), "white")
        y = 0
        for i in ims:
            canvas.paste(i, (0, y)); y += i.height + gap
    dpi = canvas.width / (target_width_cm / 2.54)          # effective resolution at the printed width
    canvas.save(out_png, dpi=(dpi, dpi))
    canvas.save(Path(out_png).with_suffix(".pdf"), resolution=dpi)
    # compressed EPS (PostScript level 3) from the PDF; PIL writes uncompressed EPS of several hundred MB
    subprocess.run(["pdftops", "-eps", "-level3", str(Path(out_png).with_suffix(".pdf")),
                    str(Path(out_png).with_suffix(".eps"))], check=True)
    return {"png": rel(out_png), "pdf": rel(Path(out_png).with_suffix(".pdf")), "eps": rel(Path(out_png).with_suffix(".eps")),
            "pixels": [canvas.width, canvas.height], "effective_dpi_at_print_width": round(dpi)}


def main():
    args = base_parser(__doc__).parse_args()
    cfg = load_config(args)
    fdir = out_path(cfg, "figures", "x").parent
    pdir = fdir / "circuit_panels"
    pdir.mkdir(parents=True, exist_ok=True)
    info = {}
    lam = cfg["lambda_main"]

    # ---------------------------------------------------------------- Figure 8: tutorials
    panels = []
    for tag, mixer, title in [("tutorial_x_4q", "x", "(a) Tutorial example — not an experimental result: X mixer, 4 qubits, K = 2, p = 1"),
                              ("tutorial_xy_4q", "xy_ring", "(b) Tutorial example — not an experimental result: XY mixer, 4 qubits, K = 2, p = 1")]:
        qc = load(cfg, tag)
        files, size = draw(qc, pdir / f"{tag}_panel", title, mixer, fontsize=15, text_pt=14, png_dpi=600,
                           formats=("png", "pdf", "svg", "eps"), fold=(-1 if mixer == "x" else 26))
        panels.append(files[0][0])
        info[tag] = {"files": [rel(f) for f, _ in files if f], "size_in": size}
    info["fig_circuits_tutorial"] = compose(panels, fdir / "fig_circuits_tutorial.png", "v")

    # ---------------------------------------------------------------- Figure 9: block overview of the real circuits
    panels = []
    for tag, mixer, title in [("sci_K5_p1_x", "x", "(a) X mixer, λ = %g" % lam), ("sci_K5_p1_xy_ring", "xy_ring", "(b) XY mixer")]:
        qc = load(cfg, tag)
        bqc, desc = block_circuit(qc, {"mixer": mixer})
        fid = check_block_equivalence(qc, bqc)
        files, size = draw(bqc, pdir / f"{tag}_blocks", title, mixer, fontsize=24, text_pt=20, png_dpi=300,
                           formats=("png", "pdf", "svg", "eps"), legend_cols=1)
        panels.append(files[0][0])
        info[f"{tag}_blocks"] = {"files": [rel(f) for f, _ in files if f], "size_in": size,
                                 "blocks": [{"label": d[0], "gate_counts": d[1]} for d in desc],
                                 "fidelity_block_vs_real_circuit": fid, "instructions_real_circuit": len(qc.data)}
    info["fig_circuits_overview"] = compose(panels, fdir / "fig_circuits_overview.png", "h", gap=120)

    # ---------------------------------------------------------------- Appendix A: start / middle / end segments
    seg_files = {}
    k = 0
    for tag, mixer, lab in [("sci_K5_p1_x", "x", "X-mixer circuit"), ("sci_K5_p1_xy_ring", "xy_ring", "XY-mixer circuit")]:
        qc = load(cfg, tag)
        ranges = split_instructions(qc, max_columns=11)
        total = len(qc.data)
        if mixer == "x":      # middle of the cost layer
            uc = next(i for i, inst in enumerate(qc.data) if inst.operation.name == "barrier"
                      and str(inst.operation.label or "").startswith("U_C"))
            um = next(i for i, inst in enumerate(qc.data) if inst.operation.name == "barrier"
                      and str(inst.operation.label or "").startswith("U_M"))
            mid = window_around(qc, (uc + um) // 2, 11)
        else:   # transition from the Dicke preparation to the cost layer (contains the U_C(γ1) barrier)
            uc = next(i for i, inst in enumerate(qc.data) if inst.operation.name == "barrier"
                      and str(inst.operation.label or "").startswith("U_C"))
            mid = window_around(qc, uc, 11)
        for pos, (a, b) in [("start", ranges[0]), ("middle", mid), ("end", window_backward(qc, total, 11))]:
            k += 1
            sub = sub_circuit(qc, a, b)
            hdr = (f"{lab} (scientific layer, N = 20, K = 5, p = 1), segment '{pos}': instructions {a + 1}-{b} "
                   f"of {total} (not the complete circuit)")
            name = f"figA{k}_{'x' if mixer == 'x' else 'xy'}_segment_{pos}"
            files, size = draw(sub, fdir / name, hdr, mixer, fontsize=19, text_pt=15, png_dpi=600,
                               formats=("png", "pdf", "svg", "eps"))
            seg_files[name] = {"circuit": tag, "position": pos, "instructions": [a + 1, b], "of": total,
                               "segments_available": len(ranges), "files": [rel(f) for f, _ in files if f],
                               "size_in": size}
    info["appendix_segments"] = seg_files
    write_json(fdir / "circuit_figures_info.json", info)
    print(json.dumps({k: v for k, v in info.items() if k.endswith("blocks")}, indent=1, default=str))


if __name__ == "__main__":
    main()
