"""Create the vector PDF for the angular study."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np


WORK = Path(__file__).resolve().parent
OUTPUT = WORK / "results" / "NN_Angular_Study.pdf"
R = json.loads((WORK / "results" / "angle_results.json").read_text())
TEST = R["observed"]["test"]
INK, MUTED, TEAL = "#182C3D", "#4B5F70", "#196786"
LINE, WASH = "#C6D3DB", "#EEF4F6"
COLORS = {"higgs": "#B35431", "zz": "#19748B"}
LABELS = {"higgs": "Higgs signal", "zz": "Continuum ZZ"}
plt.rcParams.update({
    "font.family": "Open Sans" if "Open Sans" in font_manager.get_font_names() else "DejaVu Sans",
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": LINE,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
})


def write(fig, text, y, x=0.087, size=10.6, color=INK, weight="normal", ha="left"):
    fig.text(x, y, text, ha=ha, va="top", fontsize=size, color=color,
             weight=weight, linespacing=1.42)


def rule(fig, y):
    fig.add_artist(Line2D([.087, .923], [y, y], transform=fig.transFigure,
                          color=LINE, linewidth=.6))


def page(title, number):
    fig = plt.figure(figsize=(8.5, 11), facecolor="white")
    write(fig, "MIT 8.13  /  HIGGS TO FOUR LEPTONS", .956, size=9, color=TEAL, weight="bold")
    write(fig, title, .924, size=21.5, weight="bold")
    rule(fig, .054)
    write(fig, "NN rejection and decay angles", .044, size=8.8, color=MUTED)
    write(fig, f"{number} / 2", .044, x=.923, size=8.8, color=MUTED, ha="right")
    return fig


def table(fig, y, col_x, header, rows, row_gap=.036, header_gap=.037):
    fig.add_artist(Rectangle((.087, y-header_gap+.010), .836, header_gap+.004,
                             transform=fig.transFigure, facecolor=WASH, edgecolor="none"))
    for x, name in zip(col_x, header):
        write(fig, name, y+.002, x=x, size=9.2, weight="bold")
    for index, row in enumerate(rows):
        top = y - header_gap - row_gap * index
        for i, (x, value) in enumerate(zip(col_x, row)):
            write(fig, value, top, x=x, size=9.75, weight="bold" if i == 0 else "normal")
        rule(fig, top-row_gap+.006)


def delta_ci(difference, se):
    error = 1.96 * se
    return f"{difference:+.1f}  [{difference-error:+.1f}, {difference+error:+.1f}]"


def original_events():
    fig = page("How NN rejection depends on decay angles", 1)
    write(
        fig,
        r"Held-out simulation with the original baseline and $120\leq m_{4\ell}<130$ GeV." "\n"
        r"The frozen NN score cut was $s>0.502627$. After adjusting for the three masses,"
        "\n"
        "average rejection was more clearly related to lepton polar angles than to the plane angle.",
        .874, size=10.6,
    )

    positions = {"higgs": [.148, .467, .326, .292], "zz": [.597, .467, .326, .292]}
    for key, position in positions.items():
        sample = TEST[key]["phi"]
        ax = fig.add_axes(position)
        x = np.arange(4)*22.5 + 11.25
        y = 100 * (1 - np.asarray(sample["adjusted"]))
        yerr = 196 * np.asarray(sample["se"])
        ax.axhline(100*(1-sample["overall"]), color="#80919D", linestyle=(0, (3, 3)), linewidth=1.05)
        ax.errorbar(x, y, yerr=yerr, color=COLORS[key], marker="o" if key == "higgs" else "s",
                    linewidth=1.5, markersize=5.2, capsize=3.4, fmt="-")
        ax.set_xlim(0, 90)
        ax.set_xticks([0, 22.5, 45, 67.5, 90], ["0°", "22.5°", "45°", "67.5°", "90°"])
        ax.set_ylim((14, 29) if key == "higgs" else (30, 65))
        ax.set_yticks([15, 20, 25] if key == "higgs" else [30, 40, 50, 60])
        ax.set_xlabel(r"Folded plane angle $\Phi_{\mathrm{fold}}$", labelpad=7)
        ax.set_ylabel("Rejected by NN (%)", labelpad=5)
        ax.grid(axis="y", color=WASH, linewidth=1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=3.2, width=.65)
        write(fig, LABELS[key], .799, x=position[0], size=11.5, weight="bold", color=COLORS[key])
        write(
            fig, f"{sample['n']:,} candidates  •  four-bin test p = {sample['p']:.2f}",
            .777, x=position[0], size=8.7, color=MUTED,
        )
    write(
        fig,
        "The folded angle runs from 0° for parallel planes to 90° for perpendicular planes.\n"
        "Markers show mass-adjusted rates. Bars show approximate 95% Monte Carlo intervals.\n"
        "Dashed lines show overall rejection. The vertical scales differ between panels.",
        .404, size=9.5, color=MUTED,
    )

    write(fig, "Individual decay angles show clearer changes", .326, size=13.7, weight="bold")
    rows = []
    for process, angle in (("higgs", "theta1"), ("zz", "theta1"), ("higgs", "theta2")):
        s = TEST[process][angle]
        lo, hi = 100 * (1 - np.asarray(s["adjusted"])[[0, -1]])
        letter = angle[-1]
        rows.append((
            LABELS[process] + rf", $|\cos\theta_{letter}|$",
            f"{lo:.1f}% to {hi:.1f}%",
            delta_ci(hi-lo, 100*s["difference_se"]),
        ))
    table(
        fig, .292, [.100, .427, .638],
        ["Sample and angle", "Low to high angle bin", "Change (pp), 95% interval"],
        rows, row_gap=.032, header_gap=.032,
    )
    write(
        fig,
        r"$\theta_i$ is the lepton angle in the $Z_i$ rest frame relative to the $Z_i$ flight axis."
        "\n"
        r"The table compares $|\cos\theta_i|<0.25$ with $|\cos\theta_i|\geq0.75$."
        " The original validation fold"
        "\n"
        r"showed changes in the same direction for these three comparisons. The $ZZ$"
        "\n"
        "production-angle result varied between folds.",
        .152, size=9.5,
    )
    return fig


def rotations():
    fig = page("Rotating a plane changes some NN decisions", 2)
    write(
        fig,
        r"In the $2e2\mu$ channel the SFOS pairing is unique. We rotated the $Z_2$ daughters"
        "\n"
        r"in the four-lepton rest frame to folded angles of $15^\circ$ and $75^\circ$. "
        "Each pair of trials"
        "\n"
        "kept all three masses, both lepton polar angles and the production angle fixed.",
        .870,
    )
    write(
        fig,
        "Both trials had to pass the original baseline. The NN rescored the leptons with\n"
        "their new transverse-momentum order. The table compares the two versions of\n"
        "each candidate in the original lab azimuth.",
        .792,
    )

    rows = []
    for process, s in R["rotated"].items():
        rate_15 = 100*(1-s["keep15"]["estimate"])
        rate_75 = 100*(1-s["keep75"]["estimate"])
        flip = 100*s["flip"]["estimate"]
        err = 196*s["flip"]["se"]
        rows.append((
            LABELS[process], f"{s['n']:,}", f"{rate_15:.1f}% to {rate_75:.1f}%",
            delta_ci(rate_75-rate_15, 100*s["difference"]["se"]),
            f"{flip:.1f}%  [{flip-err:.1f}, {flip+err:.1f}]",
        ))
    table(
        fig, .711, [.101, .271, .367, .553, .743],
        ["Sample", "Paired\ncandidates", "Rejection\n15° to 75°", "Change (pp)\n95% interval", "Decisions changed\n95% interval"],
        rows, row_gap=.041, header_gap=.048,
    )

    averaged = R["azimuth_average"]
    h_switch = 100*averaged["higgs"]["flip"]["estimate"]
    z_switch = 100*averaged["zz"]["flip"]["estimate"]
    write(fig, "The individual changes persist after averaging over azimuth", .548,
          size=13.5, weight="bold")
    write(
        fig,
        "After eight common rotations around the beam axis, the weighted decision-change\n"
        f"rates averaged {h_switch:.1f}% for Higgs and {z_switch:.1f}% for continuum ZZ. "
        "The estimated net change\n"
        "in rejection was below one percentage point in both samples. Some candidates switch\n"
        "from accepted to rejected, and others switch in the opposite direction.",
        .518,
    )

    write(fig, "How the original-event comparison was controlled", .414,
          size=13.5, weight="bold")
    write(
        fig,
        "For each of four angle bins, the rejection rate was standardized to the same\n"
        "mass and category mix using a weighted regression. It included bins and linear\n"
        r"terms in $m_{4\ell}$, $m_{Z_1}$ and $m_{Z_2}$, with year and lepton channel"
        " grouped by stratum.\n"
        "Uncertainties were clustered by simulated event to account for shared candidates.\n"
        "Finer mass bins and an eight-bin signed-angle comparison gave similar conclusions.",
        .385, size=10.3,
    )

    write(fig, "What this means for spin", .271, size=13.5, weight="bold")
    write(
        fig,
        "The NN responds to changes in spin-sensitive geometry, including changes to\n"
        "the angle between planes. Rotating the planes also changes lab-frame lepton\n"
        "momenta. A spin measurement would require comparing explicit spin and parity\n"
        "signal hypotheses passed through the same reconstruction and selection.",
        .242, size=10.45,
    )
    write(
        fig,
        "Inputs and references\n"
        "MITJuniorLab/HiggsTo4L, commit 79a01456. Original NN0 checkpoint, MC weights and split masks.\n"
        "Angular conventions follow Gao et al., Phys. Rev. D 81, 075022 (2010), arXiv:1001.3396.\n"
        "Spin-parity comparisons in the four-lepton channel are described in CMS HIG-14-018.",
        .140, size=8.65, color=MUTED,
    )
    return fig


OUTPUT.parent.mkdir(parents=True, exist_ok=True)
with PdfPages(OUTPUT, metadata={
    "Title": "Higgs to four leptons: NN angular sensitivity",
    "Subject": "Held-out Monte Carlo and paired decay-plane rotations",
}) as pdf:
    for make_page in (original_events, rotations):
        fig = make_page()
        pdf.savefig(fig)
        plt.close(fig)
print(OUTPUT)
