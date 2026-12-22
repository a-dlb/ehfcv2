#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec 20 15:54:11 2026

@author: antoinedlbck
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator
from dataclasses import replace

def round_limits(values, n, margin=0.02):
    """
    ChatGPT 6.3 Astra-generated helper to help with the ticks in the ax.twinx()
    (OpenAI, 2026)
    """

    values = np.asarray(values)
    lo, hi = values.min(), values.max()

    if lo == hi:
        delta = abs(lo) * 0.05 or 1.0
        lo, hi = lo - delta, hi + delta

    span = hi - lo

    lo -= margin * span
    hi += margin * span

    raw_step = (hi - lo) / n
    magnitude = 10 ** np.floor(np.log10(raw_step))

    for m in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 15, 20):

        step = m * magnitude

        # Positions admissibles pour la borne inférieure
        k_min = np.ceil(hi / step - n - 1e-10)
        k_max = np.floor(lo / step + 1e-10)

        if k_min > k_max:
            continue

        # Centrer autant que possible les données
        k_center = np.round((lo + hi) / (2 * step) - n / 2)
        k = np.clip(k_center, k_min, k_max)

        bottom = k * step
        top = (k + n) * step

        waste = 1 - span / (top - bottom)

        return bottom, top, waste

    raise ValueError("No suitable tick spacing found")
    

def aligned_limits(values1, values2, n_target=6):
    """
    ChatGPT 6.3 Astra-generated helper to help with the ticks in the ax.twinx()
    (OpenAI, 2026)
    """

    best_score = np.inf

    for n in range(4, 9):

        bottom1, top1, waste1 = round_limits(values1, n)
        bottom2, top2, waste2 = round_limits(values2, n)

        score = (
            waste1
            + waste2
            + 0.02 * abs(n - n_target)
        )

        if score < best_score:
            best_score = score
            best = (bottom1, top1, bottom2, top2, n)

    return best


def plotREXCurves(engine, data=None, approx="power", separate_legend=False):

    fig, (ax, ax_leg) = plt.subplots(
        2, 1,
        gridspec_kw={"height_ratios": [1, 0.12]}
    )

    ax_leg.axis("off")

    rpm = np.linspace(engine.N_min, engine.N_max, 1000)

    power = engine.power(rpm, approx)
    torque = engine.torque(rpm, approx)

    all_power = power
    all_torque = torque

    ax.plot(rpm, power, label="Power (approx.)", color="red")
    ax.set_xlabel("Rotation speed (rpm)")
    ax.set_ylabel("Power (W)")

    ax2 = ax.twinx()
    ax2.plot(rpm, torque, label="Torque (approx.)", color="blue")
    ax2.set_ylabel("Torque (Nm)")

    if data is not None:
        ref_rpm_P, ref_P = data["power"]
        ref_rpm_C, ref_C = data["torque"]

        ax.plot(ref_rpm_P, ref_P, label="Power (ref.)",
                color="lightcoral", marker="o", lw=3, linestyle="--")
        ax2.plot(ref_rpm_C, ref_C, label="Torque (ref.)",
                 color="cornflowerblue", marker="o", lw=3, linestyle="--")

        all_power = np.concatenate([power, ref_P])
        all_torque = np.concatenate([torque, ref_C])

    p_bottom, p_top, c_bottom, c_top, n = aligned_limits(
        all_power, all_torque
    )

    ax.set_ylim(p_bottom, p_top)
    ax2.set_ylim(c_bottom, c_top)
    ax.set_yticks(np.linspace(p_bottom, p_top, n + 1))
    ax2.set_yticks(np.linspace(c_bottom, c_top, n + 1))

    ax2.grid(False)
    
    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    
    legend = plt.figure(figsize=(0.1, 0.1))
    
    if separate_legend:
        handles1, labels1 = ax.get_legend_handles_labels()
        handles2, labels2 = ax2.get_legend_handles_labels()

        legend = plt.figure(figsize=(0.1, 0.1))

        legend.legend(
            handles1 + handles2,
            labels1 + labels2,
            loc="center",
            ncol=2,
            frameon=False
        )

        return fig, legend

    fig.get_layout_engine().set(h_pad=0.15)

    fig.legend(
        loc="outside lower center",
        ncol=2,
        borderaxespad=1.0
    )

    return fig


def plotApprox(engine, results, data, approx, shown):

    fig, ax = plt.subplots(layout="constrained")

    rpm = np.linspace(engine.N_min, engine.N_max, 1000)

    for fit_quantity in ("power", "torque"):
        for errtype in ("LS", "minmax"):

            N_2 = results[(fit_quantity, errtype, approx)]["N_2"]
            err = results[(fit_quantity, errtype, approx)]["err"]
            eng = replace(engine, N_2=N_2)

            if shown == "power":
                y = eng.power(rpm, approx)
            else:
                y = eng.torque(rpm, approx)

            quantity = "P" if fit_quantity == "power" else "C"
            error = r"\mathrm{RMS}" if errtype == "LS" else r"\max"
            linestyle = "-" if errtype == "LS" else ":"
            unit = r"\mathrm{(W)}" if fit_quantity == "power" else r"\mathrm{(Nm)}"

            ax.plot(
                rpm,
                y,
                linestyle=linestyle,
                label=(
                    rf"$\varepsilon_{{{error}}}^{{{quantity}}}"
                    rf" = {err:.4g}\,{unit}$ "
                    rf"($N_2 = {N_2:.0f}$ rpm)"
                ),
            )

    ref_rpm, ref = data[shown]
    ax.plot(ref_rpm, ref, color="black", linestyle="--", label="Reference")

    ax.set_xlabel("Rotation speed (rpm)")
    if shown == "power":
        ax.set_ylabel("Power (W)")
    else:
        ax.set_ylabel("Torque (Nm)")

    handles, labels = ax.get_legend_handles_labels()

    legend = plt.figure(figsize=(0.1, 0.1))

    legend.legend(
        handles,
        labels,
        loc="center",
        ncol=2,
        frameon=False
    )

    plt.close(legend)

    return fig, legend


def plotBSFC(engine, approx="power", n=200, levels=None):
    """
    ChatGPT 6.3 Astra-generated function to plot the BSFC map
    (OpenAI, 2026)
    """

    rpm = np.linspace(engine.N_min, engine.N_max, n)
    t_max = engine.torque(rpm, approx)

    torque = np.linspace(0, t_max.max(), n)
    N, T = np.meshgrid(rpm, torque)

    bsfc = engine.bsfc(N, T)

    # Mask everything beyond the maximum torque curve
    bsfc = np.ma.masked_where(T > t_max[None, :], bsfc)

    if levels is None:
        levels = np.arange(240, 461, 20)

    fig, ax = plt.subplots()
    ax.set_box_aspect(0.7)

    cf = ax.contourf(N, T, bsfc, levels=levels, cmap="jet")
    cs = ax.contour(N, T, bsfc, levels=levels, colors="k", linewidths=1)
    ax.clabel(cs, fmt="%.0f", fontsize=18)

    # Maximum torque curve
    ax.plot(rpm, t_max, color="k")

    cax = ax.inset_axes([1.03, 0, 0.04, 1])
    fig.colorbar(cf, cax=cax, label=r"BSFC (g/kWh)", ticks=levels)

    ax.set_xlabel(r"Engine speed (10$^3$ rpm)")
    ax.set_ylabel("Torque (Nm)")

    ticks = np.arange(engine.N_min, engine.N_max + 1, 500)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda x, _: f"{x/1000:g}")
    )
    ax.yaxis.set_major_locator(MultipleLocator(10))

    return fig


def plotGeneratorEfficiency(engine, approx="power", n=200):
    """
    ChatGPT 6.3 Astra-generated function to plot the efficiency map
    (OpenAI, 2026)
    """

    rpm_engine = np.linspace(engine.N_min, engine.N_max, n)

    # Generator speed and maximum torque
    rpm = rpm_engine * engine.i_gen
    t_max = engine.torque(rpm_engine, approx) / engine.i_gen

    torque = np.linspace(0, t_max.max(), n)
    N, T = np.meshgrid(rpm, torque)

    # Generator efficiency in %
    eta = engine.eta_generator(N, T) * 100

    # Mask everything beyond the maximum torque curve
    eta = np.ma.masked_where(T > t_max[None, :], eta)

    levels = np.arange(85, 97, 1)

    fig, ax = plt.subplots()
    ax.set_box_aspect(0.7)

    cf = ax.contourf(N, T, eta, levels=levels, cmap="jet")
    cs = ax.contour(N, T, eta, levels=levels, colors="k", linewidths=1)
    ax.clabel(cs, fmt="%.0f", fontsize=18)

    # Maximum torque curve
    ax.plot(rpm, t_max, color="k")

    cax = ax.inset_axes([1.03, 0, 0.04, 1])
    fig.colorbar(
        cf,
        cax=cax,
        label=r"$\eta_{\mathrm{gen}}$ (%)",
        ticks=levels,
        extendrect=True
    )

    ax.set_xlabel(r"Generator speed (10$^3$ rpm)")
    ax.set_ylabel("Torque (Nm)")

    ticks = np.arange(rpm.min(), rpm.max() + 1, 1000)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda x, _: f"{x/1000:g}")
    )
    ax.yaxis.set_major_locator(MultipleLocator(5))

    return fig