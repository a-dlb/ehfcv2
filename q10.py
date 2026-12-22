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
from plotsQ10 import plot_cycle, plot_constant_speed

VERBOSE = True
PLOT = True
EXPORT = False


def main(VERBOSE, PLOT, EXPORT):

    if EXPORT:
        os.makedirs("Graphs", exist_ok=True)

    """
    Vehicle and battery
    """

    vehicle = Vehicle()
    motor = Motor()
    
    n_s, n_p, Q_cell = 96, 1, 60 # (-, -, Ah)
    cell = load_cell("Battery", Q_cell) # folder with 1h, 2h and 4h charge/discharge curves (.csv)
    
    
    """
    Constant speed
    """
    
    speed = np.arange(5, 150, 0.1) # km/h
    
    if PLOT:
        
        with plt.rc_context(get_style("2fig")):
            fig = plot_constant_speed(vehicle, motor, speed)
            
        plt.show(fig)
        
        if EXPORT:
            fig.savefig("Graphs/conso_constant_speed.pdf", dpi=300)
    
    
    """
    WLTP cycle
    """
    
    # Load the cycle
    t, speed, phase = load_wltp("WLTP.xlsx")

    # Single WLTP cycle
    soc, fuel, mode, i_cell, infeasible, P_bat = simulate_cycle(
        vehicle, motor, t, speed, n_s, n_p, cell, soc0=1, soc_thr=0.8)

    # Get the consumption results for the whole cycle
    d, E_out, E_in = cycle_energy(t, speed, P_bat) # (km, kWh > 0, kWh < 0)
    E_wltp = (E_out + E_in) / d # kWh/km
    C_wltp = (fuel[0] - fuel[-1]) / d # L/km
    
    # Print the distance, consumptions, end SOC and eventual infeasible time
    # steps
    # /!\ IF THERE IS ONE INFEASIBLE TIME STEP, THE CONSUMPTION RESULTS ARE
    # UNDERESTIMATED (see simulate_cycle to understand why)
    # (Long story short, because we assume the necessary torque or current can
    # be provided BUT we provide the maximum that actually can be). Note that
    # the other options are to stop the cycle (but then we don't know which
    # points are actually infeasible) OR to modify the cycle speeds to 
    # reachable speeds (I don't know if the EU allows that though, and if so
    # there might be a penalty factor or something),
    # (OR maybe to modify the REX strategy so there are no infeasible time steps) 
    # With the chosen strategy, we must have NO INFEASIBLE time steps if we 
    # want meaningful results. 
    if VERBOSE:
        print(5 * "=" + " WLTP " + 5 * "=")
        print(f" 1 cycle: d = {d:.2f} km, E = {E_wltp * 100:.2f} kWh/100km, " +
              f" {C_wltp * 100:.2f} L/100km, SOC end = {soc[-1]:.3f}")
        print(" infeasible time steps (s):", t[infeasible])
        print("\n")

    if PLOT:
        with plt.rc_context(get_style("cycle")):
            fig = plot_cycle(t, speed, P_bat, soc, fuel, i_cell, mode, infeasible, 
                             None, motor, phase=phase)
            if EXPORT:
                fig.savefig("Graphs/WLTP_cycle.pdf", dpi=300)


    """
    Range (multiple WLTP cycles)
    """

    # Multiple WLTP cycles (range computation)
    n_cycles = 40 # the results are clipped when the car stops anyway
    t_r, speed_r = repeat_cycle(t, speed, n_cycles)

    soc, fuel, mode, i_cell, infeasible, P_bat = simulate_cycle(
        vehicle, motor, t_r, speed_r, n_s, n_p, cell, soc0=1, soc_thr=0.8)

    # The simulation stops when the battery and the tank are empty
    # (we must clip t_r and speed_r to n = len(soc), soc is clipped in simulate_cycle())
    n = len(soc)
    t_r, speed_r = t_r[:n], speed_r[:n]
    
    # If the last result is not fuel == 0 or soc == 0 the vehicle hasn't stopped
    # after n_cycles so we must increase n_cycles to get the true range
    if VERBOSE:
        print(5 * "=" + " Range (n_cycles * WLTP) " + 5 * "=")
        if (fuel[-1] > 0 or soc[-1] > 0):
            print("/!\ The vehicle never stopped: increase n_cycles")

    # Distance (km) and fuel used (L) at each time step
    dist = 0.5 * (speed_r[:-1] + speed_r[1:]) * KMH_TO_MS * np.diff(t_r) * 1e-3
    used = fuel[:-1] - fuel[1:]

    # Total distance = sum(dist) (because dist = distance at each time step)
    # Number of WLTP cycles = dist/d (d = distance over 1 cycle)
    # Fuel consumption = sum(used) / sum(dist) (because used = fuel at each time step)
    #                    (multiply by 100 to get L/100km)
    if VERBOSE:
        print(f" Range: {dist.sum():.1f} km ({dist.sum() / d:.1f} WLTP cycles), "
              f" {used.sum() / dist.sum() * 100:.2f} L/100km")
        
        # We can also compute the distance in each REX mode and the corresponding
        # fuel consumption
        for m in ("off", "bsfc", "full"):

            distance_mode = 0
            fuel_mode = 0

            for k in range(len(mode) - 1):
                if mode[k] == m:
                    distance_mode += dist[k]
                    fuel_mode += used[k]

            print(f"  REX {m}: {distance_mode:.1f} km, {fuel_mode:.2f} L")

        # Again, if there are infeasible time steps, the results are not 
        # meaningful.
        print(" infeasible time steps (s):", t_r[infeasible])

    # Plot the whole range (so dist/d * WLTP cycle ; and corresponding state variables)
    if PLOT:
        with plt.rc_context(get_style("cycle")):
            fig = plot_cycle(t_r, speed_r, P_bat, soc, fuel, i_cell, mode, infeasible,
                             None, motor)
            if EXPORT:
                fig.savefig("Graphs/WLTP_range.pdf", dpi=300)

        plt.show()


if __name__ == "__main__":
    main(VERBOSE, PLOT, EXPORT)
