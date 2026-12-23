#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt

from consumption import consumption_constant_speed as bat_cons
from consumption import fuel_consumption_constant_speed as rex_cons
from constants import W_TO_KW
from rex_strat import SOC


def plot_constant_speed(vehicle, motor, speed):
    """
    ChatGPT 6.3 Astra-modified plotting function.
    (OpenAI, 2026)
    
    Plot the net battery energy consumption and fuel consumption
    as functions of vehicle speed for the three REX operating modes.
    Display the corresponding values at selected speeds.
    """
    
    
    modes = ["off", "bsfc", "full"]
    s_ticks = [30, 50, 90, 120]

    fig, (ax, ax_tab) = plt.subplots(
        2, 2,
        layout="constrained",
        gridspec_kw={"height_ratios": [1, 0.25]}
    )

    c = dict(off="deepskyblue", bsfc="limegreen", full="crimson")
    l = dict(off="Off", bsfc="Min. BSFC", full="Max. power")

    idx_ticks = [np.argmin(np.abs(speed - s)) for s in s_ticks]

    b_table = []
    r_table = []

    for mode in modes:

        b_cons = bat_cons(vehicle, motor, speed)
        r_cons = rex_cons(vehicle, motor, speed, mode)

        if mode == "bsfc":
            b_cons = b_cons - motor.rex.P_elec_bsfc() * W_TO_KW / speed

        elif mode == "full":
            b_cons = b_cons - motor.rex.P_elec_max() * W_TO_KW / speed
            b_cons = np.where(np.isnan(r_cons), np.nan, b_cons)

        b_cons *= 100 # kWh/100km

        ax[0].plot(speed, b_cons, color=c[mode], label=l[mode])
        ax[1].plot(speed, r_cons, color=c[mode], label=l[mode])

        # Consumption at selected speeds
        b_table.append([
            f"{v:.3f}" if np.isfinite(v) else "--"
            for v in b_cons[idx_ticks]
        ])

        r_table.append([
            f"{v:.2f}" if np.isfinite(v) else "--"
            for v in r_cons[idx_ticks]
        ])

        if mode == "full":

            idx = np.flatnonzero(np.isfinite(r_cons))[-1]

            for a, cons in zip(ax, (b_cons, r_cons)):
                a.plot(
                    speed[idx], cons[idx],
                    marker="x",
                    color="black",
                    markersize=10,
                    markeredgewidth=5,
                    linestyle="none",
                    zorder=5,
                    label=f"Max. speed ({speed[idx]:.1f} km/h)"
                )

    ax[0].set_ylabel("Battery consumption (kWh/100 km)")
    ax[1].set_ylabel("Fuel consumption (L/100 km)")
    ax[1].set_ylim(-0.5, 100)
    ax[1].set_yticks(np.arange(0, 101, 10))

    for a in ax:
        a.set_xlim(0, 150)
        a.set_xlabel("Vehicle speed (km/h)")
        a.grid(True)

        for s in s_ticks:
            a.axvline(s, color="lightgrey", linestyle="--", lw=4, zorder=1)

    # Consumption tables
    units = ["kWh/100 km", "L/100 km"]

    for a, values, unit in zip(ax_tab, (b_table, r_table), units):

        a.axis("off")

        table = a.table(
            cellText=[[l[m]] + row for m, row in zip(modes, values)],
            colLabels=[f"({unit})"] + [f"{s} km/h" for s in s_ticks],
            cellLoc="center",
            colWidths=[0.24, 0.19, 0.19, 0.19, 0.19],
            bbox=[0, 0, 1, 1],
            edges="horizontal"
        )

        table.auto_set_font_size(False)
        table.set_fontsize(19)

        for (i, j), cell in table.get_celld().items():
            cell.set_edgecolor("lightgrey")
            cell.set_linewidth(0.8)

            if i == 0:
                cell.set_text_props(weight="bold")
            elif j == 0:
                cell.set_text_props(color=c[modes[i-1]], weight="bold")

    # Common legend
    handles, labels = ax[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=4,
        title="\nREX mode",
        title_fontproperties={"weight": "bold"},
        frameon=False
    )

    return fig


def plot_battery(cell):
    """
    ChatGPT 6.3 Astra-modified plotting function.
    (OpenAI, 2026)
    
    Plot the open-circuit voltage and internal resistance
    as functions of SOC for charge and discharge.
    """

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(24,10), sharex=True)

    # Open-circuit voltage (V)
    ax1.plot(SOC * 1e2, cell["OCV_C"], color="limegreen", ls="-", label="Charge")
    ax1.plot(SOC * 1e2, cell["OCV_D"], color="#d62728", ls="-", label="Discharge")

    ax1.set_xlabel(r"SOC (%)")
    ax1.set_ylabel(r"OCV (V)")

    # Internal resistance (mΩ)
    R_C = cell["R_C"]
    R_D = cell["R_D"]

    ax2.plot(SOC * 1e2, R_C * 1e3, color="limegreen", ls="-")
    ax2.plot(SOC * 1e2, R_D * 1e3, color="#d62728", ls="-")

    ax2.set_xlabel(r"SOC (%)")
    ax2.set_ylabel(r"$R$ (m$\Omega$)")
    ax2.set_ylim(bottom=0)

    # Common settings
    for ax in (ax1, ax2):
        ax.set_xlim(0, 100)
        ax.grid(True, alpha=0.3)

    # Common legend
    handles, labels = ax1.get_legend_handles_labels()

    fig.legend(handles, labels,
               loc="lower center",
               bbox_to_anchor=(0.5, -0.05),
               ncol=2,
               frameon=False)

    return fig


def plot_cycle(t, speed, P_bat, soc, fuel, i_cell, mode, infeasible,
               title, motor, soc_thr=0.8, phase=None):
    """
    ChatGPT 6.3 Astra-generated plotting function.
    (OpenAI, 2026)
    
    Plot the results of simulate_cycle against time (min).
    Optionally display the WLTP phases.
    """

    n = len(soc)
    x = (t[:n] - t[0]) / 60
    speed = speed[:n]

    # Net battery power (kW)
    P_rex = np.select(
        [mode == "bsfc", mode == "full"],
        [motor.rex.P_elec_bsfc(), motor.rex.P_elec_max()],
        default=0.0
    )

    P_net = (P_bat - P_rex) * 1e-3

    # Figure layout
    ratios = [1.2, 1.2, 1, 1, 1.2, 0.65]

    if phase is not None:
        ratios = [0.18] + ratios

    fig, axes = plt.subplots(
        len(ratios), 1,
        sharex=True,
        layout="constrained",
        gridspec_kw={"height_ratios": ratios}
    )

    fig.suptitle(title, fontweight="bold")

    if phase is not None:
        ax_phase = axes[0]
        ax = axes[1:]
        ax_phase.axis("off")
    else:
        ax = axes

    # WLTP phases
    if phase is not None:

        phase_colors = {
            "LOW": "#2ca02c",
            "MIDDLE": "#ed7d31",
            "HIGH": "#d62728",
            "EXTRA-HIGH": "#9467bd"
        }

        phase = np.asarray(phase[:n], dtype=str)
        phase = np.char.upper(np.char.strip(phase))
        phase = np.char.replace(phase, "MEDIUM", "MIDDLE")
        phase = np.char.replace(phase, "EXTRA HIGH", "EXTRA-HIGH")

        # Indices at which a new phase starts
        changes = np.flatnonzero(phase[1:] != phase[:-1]) + 1
        bounds = np.r_[0, changes, n]

        for start, end in zip(bounds[:-1], bounds[1:]):

            name = phase[start]
            color = phase_colors.get(name, "grey")

            t_start = x[start]
            t_end = x[min(end, n - 1)]
            t_center = (t_start + t_end) / 2

            # Coloured phase header
            ax_phase.axvspan(
                t_start, t_end,
                facecolor=color,
                edgecolor="white",
                linewidth=2
            )

            ax_phase.text(
                t_center, 0.5, name,
                ha="center", va="center",
                color="white",
                fontsize=16,
                fontweight="bold",
                transform=ax_phase.get_xaxis_transform()
            )

            # Transparent background on the speed profile
            ax[0].axvspan(
                t_start, t_end,
                color=color, alpha=0.14,
                linewidth=0, zorder=0
            )

        # Phase boundaries across all plots
        for idx in changes:
            for a in ax:
                a.axvline(
                    x[idx], color="dimgray",
                    linestyle="--", linewidth=1.3,
                    alpha=0.8, zorder=3
                )

    # Vehicle speed
    ax[0].plot(x, speed, color="darkslateblue")
    ax[0].set_ylabel(r"$v$ (km/h)")
    ax[0].set_ylim(-0.5, np.ceil(speed.max() * 1.03 / 10) * 10)

    # Battery power
    ax[1].plot(x, P_net, color="royalblue")
    ax[1].set_ylabel(r"$P_{\mathrm{bat}}^{\mathrm{net}}$ (kW)")

    # State of charge
    ax[2].plot(x, soc * 100, color="darkviolet")
    ax[2].axhline(soc_thr * 100, color="grey", ls="--", lw=1.2)
    ax[2].set_ylabel("SOC (%)")
    ax[2].set_ylim(-0.1, 100.1)
    ax[2].set_yticks(np.arange(0, 101, 20))

    # Fuel tank
    ax[3].plot(x, fuel, color="darkorange")
    ax[3].set_ylabel(r"$V_{\mathrm{fuel}}$ (L)")
    ax[3].set_ylim(-0.1, np.ceil(fuel.max()) + 0.1)
    ax[3].set_yticks(np.arange(0, np.ceil(fuel.max()) + 1, 1))

    if np.any(fuel <= 0):
        t_empty = x[np.flatnonzero(fuel <= 0)[0]]

        ax[3].axvspan(t_empty, x[-1], color="grey", alpha=0.15)
        ax[3].axvline(t_empty, color="grey", ls="--", lw=1.2)

        ax[3].text(
            (t_empty + x[-1]) / 2, 0.5, "Empty tank",
            transform=ax[3].get_xaxis_transform(),
            ha="center", va="center",
            color="dimgray", fontweight="bold"
        )

    # Cell current
    ax[4].plot(x, i_cell, color="teal")
    ax[4].set_ylabel(r"$i_{\mathrm{cell}}$ (A)")

    # Charging and discharging regions
    for a, values in ((ax[1], P_net), (ax[4], i_cell)):

        ymin = min(0, np.floor(values.min() * 1.05 / 10) * 10)
        ymax = max(0, np.ceil(values.max() * 1.05 / 10) * 10)

        a.set_ylim(ymin, ymax)
        a.axhline(0, color="black", lw=1)

        a.axhspan(ymin, 0, color="limegreen", alpha=0.10)
        a.axhspan(0, ymax, color="crimson", alpha=0.07)

        if ymax > 0:
            a.text(
                0.99, 0.94, "Discharge",
                transform=a.transAxes,
                ha="right", va="top",
                color="firebrick", fontsize=14
            )

        if ymin < 0:
            a.text(
                0.99, 0.06, "Charge",
                transform=a.transAxes,
                ha="right", va="bottom",
                color="forestgreen", fontsize=14
            )

    # REX operating mode
    modes = ["off", "bsfc", "full"]
    colors = ["deepskyblue", "limegreen", "crimson"]
    labels = ["Off", "Min. BSFC", "Max. power"]

    for i, (m, color) in enumerate(zip(modes, colors)):

        active = (mode == m).astype(float)

        ax[5].fill_between(
            x, i - 0.35, i - 0.35 + 0.7 * active,
            step="post", color=color, alpha=0.85,
            linewidth=0
        )

    ax[5].set_yticks([0, 1, 2], labels)
    ax[5].set_ylim(-0.5, 2.5)
    ax[5].set_ylabel("REX mode")
    ax[5].set_xlabel(r"Time $t$ (min)")

    # Regular time ticks
    steps = [1, 2, 5, 10, 15, 20, 30, 60, 90, 120]
    step = next((s for s in steps if x[-1] / s <= 12), 120)

    ax[5].set_xticks(np.arange(0, x[-1] + 1e-9, step))
    ax[5].set_xlim(0, x[-1])

    # Common formatting
    for a in ax:
        a.set_axisbelow(True)
        a.grid(True, color="lightgrey", linewidth=0.7, alpha=0.8)

    fig.align_ylabels(ax)

    return fig