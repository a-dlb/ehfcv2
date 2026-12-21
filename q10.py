#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec 21 15:42:37 2026

@author: antoinedlbck
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from consumption import load_wltp, cycle_energy
from rex_strat import load_cell, repeat_cycle, simulate_cycle
from constants import KMH_TO_MS
from vehicle import Vehicle
from motor import Motor
from plot_style import get_style
from plotsQ10 import plot_cycle

VERBOSE = True
PLOT = True
EXPORT = False


def main(VERBOSE, PLOT, EXPORT):

    if EXPORT:
        os.makedirs("Graphs", exist_ok=True)

    vehicle = Vehicle()
    motor = Motor()

    t, speed, phase = load_wltp("WLTP.xlsx")

    n_s, n_p, Q_cell = 96, 1, 60 # (-, -, Ah)
    cell = load_cell("Battery", Q_cell) # folder with 1h, 2h and 4h charge/discharge curves (.csv)

    # Single WLTP cycle
    soc, fuel, mode, i_cell, infeasible, P_bat = simulate_cycle(
        vehicle, motor, t, speed, n_s, n_p, cell, soc0=1.0, soc_thr=0.8)

    d, E_out, E_in = cycle_energy(t, speed, P_bat) # (km, kWh > 0, kWh < 0)
    E_wltp = (E_out + E_in) / d # kWh/km
    C_wltp = (fuel[0] - fuel[-1]) / d # L/km

    if VERBOSE:
        print(f"1 cycle: d = {d:.2f} km, E = {E_wltp * 100:.2f} kWh/100km, " +
              f"{C_wltp * 100:.2f} L/100km, SOC end = {soc[-1]:.3f}")
        print("infeasible time steps (s):", t[infeasible])

    if PLOT:
        with plt.rc_context(get_style("cycle")):
            fig = plot_cycle(t, speed, P_bat, soc, fuel, i_cell, mode, infeasible, "One WLTP cycle")
            if EXPORT:
                fig.savefig("Graphs/WLTP_cycle.pdf", dpi=300)

    # Multiple WLTP cycles (range computation)
    n_cycles = 40
    t_r, speed_r = repeat_cycle(t, speed, n_cycles)

    soc, fuel, mode, i_cell, infeasible, P_bat = simulate_cycle(
        vehicle, motor, t_r, speed_r, n_s, n_p, cell, soc0=1.0, soc_thr=0.8)

    # The simulation stops when the battery and the tank are empty
    n = len(soc)
    t_r, speed_r = t_r[:n], speed_r[:n]
    if VERBOSE and (fuel[-1] > 0 or soc[-1] > 0):
        print("(!) The vehicle never stopped: increase n_cycles")

    # Distance (km) and fuel used (L) at each time step
    dist = 0.5 * (speed_r[:-1] + speed_r[1:]) * KMH_TO_MS * np.diff(t_r) * 1e-3
    used = fuel[:-1] - fuel[1:]

    if VERBOSE:
        print(f"Range: {dist.sum():.1f} km ({dist.sum() / d:.1f} WLTP cycles), "
              f"{used.sum() / dist.sum() * 100:.2f} L/100km")
        for m in ("off", "bsfc", "full"):
            sel = mode[:-1] == m
            print(f"  REX {m:4s}: {dist[sel].sum():6.1f} km, {used[sel].sum():5.2f} L")
        print("infeasible time steps:", infeasible.sum())

    # Plot the whole range
    if PLOT:
        with plt.rc_context(get_style("cycle")):
            fig = plot_cycle(t_r, speed_r, P_bat, soc, fuel, i_cell, mode, infeasible,
                             "WLTP range")
            if EXPORT:
                fig.savefig("Graphs/WLTP_range.pdf", dpi=300)

        plt.show()


if __name__ == "__main__":
    main(VERBOSE, PLOT, EXPORT)
