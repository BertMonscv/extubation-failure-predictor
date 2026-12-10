"""Fig. 1: participant flow in both databases (aggregate counts only).

Counts are transcribed from the aggregate output of the SQL scripts: MIMIC-IV from sql/mimic/01_cohort.sql and
02_treatment_limits.sql (9341 -> 9267 -> 7566 -> 7508; tracheostomy 23, unconfirmed 664 -> 6821/158; >=60 min and
comfort-care rules excluded none; 3 deaths without reintubation -> 6818/155) and eICU-CRD from
sql/eicu/09_cardiac_surgery_cohort.sql and 11_flow.sql.

  python fig1_flow.py --out Fig1_flow.png
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

MIMIC = dict(
    title="(a) MIMIC-IV (development)",
    boxes=["ICU stays after cardiac surgery\n(ICD-9-CM / ICD-10-PCS procedure codes)\nn = 9341",
           "First qualifying ICU stay\nper adult patient\nn = 9267",
           "Invasive ventilation beginning\nwithin 12 h of ICU admission\nn = 7508",
           "Confirmed extubation\nn = 6821\n155 reintubations",
           "Primary cohort\n6818 stays\n155 reintubations (2.3%)"],
    excl=["Not the first qualifying stay\nof an adult patient: 74",
          "No invasive ventilation: 1701\nFirst episode began > 12 h\nafter admission: 58",
          "Tracheostomy before extubation: 23\nExtubation not confirmed\nwithin 12 h: 664",
          "Extubated < 60 min after\nICU admission: 0\nComfort care at extubation: 0\nDeath within 48 h without\nreintubation: 3"])
EICU = dict(
    title="(b) eICU-CRD (external validation)",
    boxes=["ICU stays of adults with a\ncardiac-surgery APACHE\nadmission diagnosis\nn = 9760",
           "First cardiac-surgery stay\nper patient\nn = 9630 (78 hospitals)",
           "Invasive ventilation beginning\nwithin 12 h of ICU admission\nn = 5684",
           "Confirmed extubation\nn = 5317\n208 reintubations",
           "Primary cohort\n4518 stays, 54 hospitals\n175 reintubations (3.9%)"],
    excl=["Not the first cardiac-surgery\nstay of the patient: 130",
          "No invasive episode with core\nventilator parameters beginning\nwithin 12 h of admission: 3946",
          "Tracheostomy before extubation: 24\nExtubation not confirmed\nwithin 12 h: 343\nHospital documentation rule: 0",
          "Extubated < 60 min after ICU\nadmission: 778 (33 reintubations)\nComfort care at extubation: 2\nDeath within 48 h without\nreintubation: 19"])


def column(ax, spec, x0, w_main=0.215, w_ex=0.215, gap=0.02):
    ys = [0.885, 0.69, 0.495, 0.30, 0.085]
    h = 0.105
    ax.text(x0 + (w_main + gap + w_ex) / 2, 0.985, spec["title"], ha="center", va="top", fontsize=9.5, fontweight="bold")
    for k, (y, txt) in enumerate(zip(ys, spec["boxes"])):
        last = k == len(ys) - 1
        ax.add_patch(FancyBboxPatch((x0, y - h / 2), w_main, h, boxstyle="round,pad=0.004,rounding_size=0.008",
                                    fc="#e7f1fb" if last else "white", ec="#191919", lw=0.9))
        ax.text(x0 + w_main / 2, y, txt, ha="center", va="center", fontsize=7.2, color="#191919",
                fontweight="bold" if last else "normal")
        if k < len(ys) - 1:
            yn = ys[k + 1]
            ax.annotate("", xy=(x0 + w_main / 2, yn + h / 2 + 0.004), xytext=(x0 + w_main / 2, y - h / 2 - 0.004),
                        arrowprops=dict(arrowstyle="-|>", color="#191919", lw=0.9, mutation_scale=9))
            ym = (y - h / 2 + yn + h / 2) / 2
            ax.plot([x0 + w_main / 2, x0 + w_main + gap], [ym, ym], color="#191919", lw=0.9)
            he = 0.075 if spec["excl"][k].count("\n") < 3 else 0.095
            ax.add_patch(FancyBboxPatch((x0 + w_main + gap, ym - he / 2), w_ex, he,
                                        boxstyle="round,pad=0.004,rounding_size=0.008", fc="#f0efec", ec="#666666", lw=0.7))
            ax.text(x0 + w_main + gap + 0.008, ym, "Excluded\n" + spec["excl"][k], ha="left", va="center",
                    fontsize=6.4, color="#191919")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="Fig1_flow.png")
    a = ap.parse_args()
    fig = plt.figure(figsize=(10, 8.2))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    column(ax, MIMIC, 0.015)
    column(ax, EICU, 0.515)
    ax.plot([0.5, 0.5], [0.02, 0.97], color="#cccccc", lw=0.6)
    fig.savefig(a.out, dpi=300)
    fig.savefig(a.out.rsplit(".", 1)[0] + ".pdf")
    print("written", a.out)


if __name__ == "__main__":
    main()
