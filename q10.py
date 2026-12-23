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
from plotsQ10 import plot_battery, plot_cycle, plot_constant_speed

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
    motor.rex.N_2 = 3821 # rpm, from Q7
    
    n_s, n_p, Q_cell = 96, 1, 60 # (-, -, Ah)
    cell = load_cell("Battery", Q_cell) # folder with 1h, 2h and 4h charge/discharge curves (.csv)
    
    if PLOT:
        with plt.rc_context(get_style("2fig")):
            fig = plot_battery(cell)

            if EXPORT:
                fig.savefig("Graphs/battery_parameters.pdf", dpi=300, bbox_inches="tight")
    
    """
    Constant speed
    """
    
    speed = np.arange(5, 150, 0.1) # km/h
    
    if PLOT:
        
        with plt.rc_context(get_style("2fig")):
            fig = plot_constant_speed(vehicle, motor, speed)
        
        if EXPORT:
            fig.savefig("Graphs/conso_constant_speed.pdf", dpi=300)
    
     
    """
    WLTP cycle
    """
   
    # Load the cycle
    t, speed, phase = load_wltp("WLTP.xlsx")
    
    # Single WLTP cycle (initial SOC = 0%)
    soc_0, fuel_0, mode_0, i_cell_0, infeasible_0, P_bat_0 = simulate_cycle(
        vehicle, motor, t, speed, n_s, n_p, cell, soc0=0.0, soc_thr=0.8)
    
    # Single WLTP cycle (initial SOC = 80%)
    soc_80, fuel_80, mode_80, i_cell_80, infeasible_80, P_bat_80 = simulate_cycle(
        vehicle, motor, t, speed, n_s, n_p, cell, soc0=0.8, soc_thr=0.8)
    
    # Single WLTP cycle (initial SOC = 100%)
    soc_100, fuel_100, mode_100, i_cell_100, infeasible_100, P_bat_100 = simulate_cycle(
        vehicle, motor, t, speed, n_s, n_p, cell, soc0=1.0, soc_thr=0.8)

    # Single WLTP cycle (initial SOC = 93%)
    soc_93, fuel_93, mode_93, i_cell_93, infeasible_93, P_bat_93 = simulate_cycle(
        vehicle, motor, t, speed, n_s, n_p, cell, soc0=0.93, soc_thr=0.8)
    
    # Get the consumption results for the whole cycle
    # Initial SOC = 0% (Pass the NET power to cycle_energy)
    d, E_out_0, E_in_0 = cycle_energy(t, speed, P_bat_0
                                      - (mode_0 == "bsfc") * motor.rex.P_elec_bsfc()
                                      - (mode_0 == "full") * motor.rex.P_elec_max())
    E_wltp_0 = (E_out_0 + E_in_0) / d # kWh/km
    C_wltp_0 = (fuel_0[0] - fuel_0[-1]) / d # L/km
    
    # Initial SOC = 80%
    d, E_out_80, E_in_80 = cycle_energy(t, speed, P_bat_80
                                        - (mode_80 == "bsfc") * motor.rex.P_elec_bsfc()
                                        - (mode_80 == "full") * motor.rex.P_elec_max())
    E_wltp_80 = (E_out_80 + E_in_80) / d # kWh/km
    C_wltp_80 = (fuel_80[0] - fuel_80[-1]) / d # L/km

    # Initial SOC = 100% (Pass the NET power to cycle_energy)
    d, E_out_100, E_in_100 = cycle_energy(t, speed, P_bat_100
                                          - (mode_100 == "bsfc") * motor.rex.P_elec_bsfc()
                                          - (mode_100 == "full") * motor.rex.P_elec_max())
    E_wltp_100 = (E_out_100 + E_in_100) / d # kWh/km
    C_wltp_100 = (fuel_100[0] - fuel_100[-1]) / d # L/km

    # Initial SOC = 93%
    d, E_out_93, E_in_93 = cycle_energy(t, speed, P_bat_93
                                        - (mode_93 == "bsfc") * motor.rex.P_elec_bsfc()
                                        - (mode_93 == "full") * motor.rex.P_elec_max())
    E_wltp_93 = (E_out_93 + E_in_93) / d # kWh/km
    C_wltp_93 = (fuel_93[0] - fuel_93[-1]) / d # L/km
    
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
        print(5 * "=" + " WLTP (initial SOC = 0%) " + 5 * "=")
        print(f" 1 cycle: d = {d:.2f} km, E = {E_wltp_0 * 100:.2f} kWh/100km, " +
              f" {C_wltp_0 * 100:.2f} L/100km, SOC end = {soc_0[-1]:.3f}")
        print(" infeasible time steps (s):", t[infeasible_0])
        print("\n")
    
        print(5 * "=" + " WLTP (initial SOC = 100%) " + 5 * "=")
        print(f" 1 cycle: d = {d:.2f} km, E = {E_wltp_100 * 100:.2f} kWh/100km, " +
              f" {C_wltp_100 * 100:.2f} L/100km, SOC end = {soc_100[-1]:.3f}")
        print(" infeasible time steps (s):", t[infeasible_100])
        print("\n")
        
        print(5 * "=" + " WLTP (initial SOC = 80%) " + 5 * "=")
        print(f" 1 cycle: d = {d:.2f} km, E = {E_wltp_80 * 100:.2f} kWh/100km, " +
              f" {C_wltp_80 * 100:.2f} L/100km, SOC end = {soc_80[-1]:.3f}")
        print(" infeasible time steps (s):", t[infeasible_80])
        print("\n")

        print(5 * "=" + " WLTP (initial SOC = 93%) " + 5 * "=")
        print(f" 1 cycle: d = {d:.2f} km, E = {E_wltp_93 * 100:.2f} kWh/100km, " +
              f" {C_wltp_93 * 100:.2f} L/100km, SOC end = {soc_93[-1]:.3f}")
        print(" infeasible time steps (s):", t[infeasible_93])
        print("\n")
            
    if PLOT:
        with plt.rc_context(get_style("cycle")):
    
            # Initial SOC = 0%
            fig = plot_cycle(t, speed, P_bat_0, soc_0, fuel_0, i_cell_0,
                             mode_0, infeasible_0, None, motor, phase=phase)
            if EXPORT:
                fig.savefig("Graphs/WLTP_cycle_0.pdf", dpi=300)
                
            # Initial SOC = 80%
            fig = plot_cycle(t, speed, P_bat_80, soc_80, fuel_80, i_cell_80,
                             mode_80, infeasible_80, None, motor, phase=phase)
            if EXPORT:
                fig.savefig("Graphs/WLTP_cycle_80.pdf", dpi=300)
    
            # Initial SOC = 100%
            fig = plot_cycle(t, speed, P_bat_100, soc_100, fuel_100, i_cell_100,
                             mode_100, infeasible_100, None, motor, phase=phase)
            if EXPORT:
                fig.savefig("Graphs/WLTP_cycle_100.pdf", dpi=300)

            # Initial SOC = 93%
            fig = plot_cycle(t, speed, P_bat_93, soc_93, fuel_93, i_cell_93,
                             mode_93, infeasible_93, None, motor, phase=phase)
            if EXPORT:
                fig.savefig("Graphs/WLTP_cycle_93.pdf", dpi=300)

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

    # Net battery power (W)
    P_net = (P_bat
             - (mode == "bsfc") * motor.rex.P_elec_bsfc()
             - (mode == "full") * motor.rex.P_elec_max())

    # Distance (km), fuel used (L) and net battery energy (kWh) at each time step
    dist = 0.5 * (speed_r[:-1] + speed_r[1:]) * KMH_TO_MS * np.diff(t_r) * 1e-3
    used = fuel[:-1] - fuel[1:]
    energy = 0.5 * (P_net[:-1] + P_net[1:]) * np.diff(t_r) / 3.6e6

    # Total distance = sum(dist) (because dist = distance at each time step)
    # Number of WLTP cycles = dist/d (d = distance over 1 cycle)
    # Fuel consumption = sum(used) / sum(dist) (because used = fuel at each time step)
    #                    (multiply by 100 to get L/100km)
    # Electricity consumption = sum(energy) / sum(dist)
    #                           (multiply by 100 to get kWh/100km)
    if VERBOSE:
        print(f" Range: {dist.sum():.1f} km ({dist.sum() / d:.1f} WLTP cycles), "
              f" {energy.sum() / dist.sum() * 100:.2f} kWh/100km, "
              f" {used.sum() / dist.sum() * 100:.2f} L/100km")
        
        # We can also compute the distance in each REX mode and the corresponding
        # fuel and electricity consumption
        for m in ("off", "bsfc", "full"):

            distance_mode = 0
            fuel_mode = 0
            energy_mode = 0

            for k in range(len(mode) - 1):
                if mode[k] == m:
                    distance_mode += dist[k]
                    fuel_mode += used[k]
                    energy_mode += energy[k]

            print(f"  REX {m}: {distance_mode:.1f} km, "
                  f"{energy_mode:.2f} kWh, {fuel_mode:.2f} L")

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
