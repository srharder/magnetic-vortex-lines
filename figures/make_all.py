"""Make the twelve figures of the paper that are included as files (figures 6-14, 16, 17, 19).

Runs the drawing scripts of this folder and the script of figure 8 in
computations/sqed_phase_diagram_20261218/code/, and builds figure 19 with pdflatex. Every figure is drawn in one
pass. Needs pdflatex (with the standalone, tikz and amsmath packages) on the PATH.

Usage:  python make_all.py OUTPUT_FOLDER
Writes the printed figures to OUTPUT_FOLDER (file names as in the paper).
"""
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
FIGURE8 = os.path.normpath(os.path.join(HERE, "..", "computations", "sqed_phase_diagram_20261218", "code", "make_figure.py"))


# Run one drawing script (a file of this folder or a full path) with the same Python, writing into the given folder
def run_script(script, *arguments):
    subprocess.run([sys.executable, os.path.join(HERE, script), *arguments], check=True)


# Compile a LaTeX file of this folder with the given PDFs copied next to it; copy the result to target
def run_latex(tex_name, inputs, target):
    with tempfile.TemporaryDirectory() as build:
        for name, path in inputs.items():
            shutil.copy(path, os.path.join(build, name))
        shutil.copy(os.path.join(HERE, tex_name), build)
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_name],
                       cwd=build, check=True, stdout=subprocess.DEVNULL)
        shutil.copy(os.path.join(build, tex_name.replace(".tex", ".pdf")), target)


def main():
    out = os.path.abspath(sys.argv[1])
    os.makedirs(out, exist_ok=True)

    run_script("make_sqed_flowchart.py", out)                           # figure 6
    run_script("make_qed3_figures.py", out)                             # figures 7, 9, 10, 11
    run_script(FIGURE8, out)                                            # figure 8
    run_script("make_qedgn_figures.py", out)                            # figures 12, 13
    run_script("make_hyqed_phase_diagram.py", out)                      # figure 14
    run_script("make_hyqed_flowchart.py", out)                          # figure 16
    run_script("make_hyqed_le_endpoint.py", out)                        # figure 17
    os.remove(os.path.join(out, "hyqed_le_endpoint.png"))
    # Figure 19
    run_latex("hyqed_mirror_terms.tex", {}, os.path.join(out, "hyqed_mirror_terms.pdf"))
    print("wrote", sorted(name for name in os.listdir(out) if name.endswith(".pdf")))


if __name__ == "__main__":
    main()
