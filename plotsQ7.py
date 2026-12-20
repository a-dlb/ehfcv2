#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec 20 15:54:11 2026

@author: antoinedlbck
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import LinearLocator
from dataclasses import replace

def round_limits(values, n):
    """
    Claude Sonnet 5.5 generated helper to have nice automatic round ticks
    on twinx axes.
    """
    lo, hi = values.min(), values.max()
    raw_step = (hi - lo) / n
    magnitude = 10 ** np.floor(np.log10(raw_step))

    for m in (1, 2, 2.5, 5, 10):
        step = m * magnitude
        bottom = np.floor(lo / step) * step
        top = bottom + n * step
        if top >= hi:
            return bottom, top

def plotREXCurves(engine, data=None, approx="power"):

    fig, ax = plt.subplots(layout="constrained")

    rpm = np.linspace(engine.N_min, engine.N_max, 1000)

    power = engine.power(rpm, approx)
    torque = engine.torque(rpm, approx)

    all_power = power
    all_torque = torque

    ax.plot(rpm, power, label=f"Power (approx = {approx})", color="red")
    ax.set_xlabel("Rotation speed (rpm)")
    ax.set_ylabel("Power (W)")

    ax2 = ax.twinx()
    ax2.plot(rpm, torque, label=f"Torque (approx = {approx})", color="blue")
    ax2.set_ylabel("Torque (Nm)")

    if data is not None:
        ref_rpm_P, ref_P = data["power"]
        ref_rpm_C, ref_C = data["torque"]

        ax.plot(ref_rpm_P, ref_P, label="Power (reference)",
                color="red", marker="o", lw=3, linestyle="--")
        ax2.plot(ref_rpm_C, ref_C, label="Torque (reference)",
                 color="blue", marker="o", lw=3, linestyle="--")

        all_power = np.concatenate([power, ref_P])
        all_torque = np.concatenate([torque, ref_C])

    n = 6
    p_bottom, p_top = round_limits(all_power, n)
    c_bottom, c_top = round_limits(all_torque, n)

    ax.set_ylim(p_bottom, p_top)
    ax2.set_ylim(c_bottom, c_top)
    ax.set_yticks(np.linspace(p_bottom, p_top, n + 1))
    ax2.set_yticks(np.linspace(c_bottom, c_top, n + 1))

    ax2.grid(False)

    fig.legend(loc="outside lower center", ncol=2)

    return fig


def plotApprox(engine, results, data, approx, shown):

    fig, ax = plt.subplots(layout="constrained")

    rpm = np.linspace(engine.N_min, engine.N_max, 1000)

    for fit_quantity in ("power", "torque"):
        for errtype in ("LS", "minmax"):

            N_2 = results[(fit_quantity, errtype, approx)]["N_2"]
            eng = replace(engine, N_2=N_2)

            if shown == "power":
                y = eng.power(rpm, approx)
            else:
                y = eng.torque(rpm, approx)

            if errtype == "LS":
                linestyle = "-"
            else:
                linestyle = ":"

            ax.plot(
                rpm,
                y,
                linestyle=linestyle,
                label=f"{errtype} on {fit_quantity} (N_2 = {N_2:.0f} rpm)",
            )

    ref_rpm, ref = data[shown]
    ax.plot(ref_rpm, ref, color="black", linestyle="--", label="Reference")

    ax.set_xlabel("Rotation speed (rpm)")
    if shown == "power":
        ax.set_ylabel("Power (W)")
    else:
        ax.set_ylabel("Torque (Nm)")

    fig.legend(loc="outside lower center", ncol=2)

    return fig