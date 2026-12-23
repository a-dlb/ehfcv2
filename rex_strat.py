#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec 21 15:34:47 2026

@author: antoinedlbck
"""

import numpy as np
from consumption import battery_power_cycle, cycle_operating_point
from constants import RHO_FUEL, V_TANK, RPM_TO_RADS

# SOC grid for the whole module
SOC = np.linspace(0, 1, 201)

def load_curve(path):
    """
    Load a digitized curve v(SOC) (.csv) and gets the corresponding values
    by interpolation on the SOC grid.

    Parameters
    ----------
    path : string
        Path of the file to load.

    Returns
    -------
    np.ndarray (float)
        v(SOC) on the SOC grid.
    """

    # Note: unpack=True allows to load each column as a single vector so we can
    # have soc, V.
    soc, V = np.loadtxt(path, delimiter=";", unpack=True)
    
    # Ensure they are sorted (which I have normally selected from automeris.io,
    # but you never know...) for np.interp to work. 
    o = np.argsort(soc) 
    
    # Interpolate only within the experimental SOC range
    return np.interp(SOC, soc[o], V[o], left=np.nan, right=np.nan)


def load_cell(folder, Q_cell):
    """
    Load the cell characteristics from the charge/discharge curves V(SOC)
    at three different C-rates (1C, C/2 and C/4).
    Perform a linear regression at each SOC using the available experimental
    data, such that V(SOC, i) = OCV(SOC) - R(SOC) * i, where i > 0 in
    discharge and i < 0 in charge.
    At least two experimental points are required for the regression.
    Outside this range, the parameters are kept constant at their nearest
    identifiable values (this is described in the report).

    Parameters
    ----------
    folder : string
        Folder where the .csv files are located.
    Q_cell : float
        Cell capacity (Ah).

    Returns
    -------
    dict
        Dictionary of the linear regression parameters, with (keys, values):
            Q (float) : Cell capacity (Ah).
            OCV_D (np.ndarray, float) : Open-Circuit Voltage (V) for every value in SOC (discharge).
            R_D (np.ndarray, float) : Equivalent resistance (Ω) for every value in SOC (discharge).
            OCV_C (np.ndarray, float) : Open-Circuit Voltage (V) for every value in SOC (charge).
            R_C (np.ndarray, float) : Equivalent resistance (Ω) for every value in SOC (charge).
    """

    # Discharge curves (on the SOC grid)
    V1_D = load_curve(f"{folder}/1h_D.csv")
    V2_D = load_curve(f"{folder}/2h_D.csv")
    V4_D = load_curve(f"{folder}/4h_D.csv")

    # Charge curves (on the SOC grid)
    V1_C = load_curve(f"{folder}/1h_C.csv")
    V2_C = load_curve(f"{folder}/2h_C.csv")
    V4_C = load_curve(f"{folder}/4h_C.csv")

    # Current values (A) (absolute values)
    currents = np.array([Q_cell, Q_cell / 2, Q_cell / 4])

    # Voltage curves v(SOC, i) for the three current values i
    V_D = np.array([V1_D, V2_D, V4_D])
    V_C = np.array([V1_C, V2_C, V4_C])

    # Initialize the linear regression parameters
    a_D = np.full(len(SOC), np.nan)
    b_D = np.full(len(SOC), np.nan)
    a_C = np.full(len(SOC), np.nan)
    b_C = np.full(len(SOC), np.nan)

    # Linear regression: V(SOC, i) = a * i + b, where a = -R(SOC), b = OCV(SOC)
    # (Campagna et al., Eq. 12).
    for j in range(len(SOC)):

        # Only consider available experimental data at SOC[j]
        valid_D = ~np.isnan(V_D[:, j])
        valid_C = ~np.isnan(V_C[:, j])

        # At least two points are required to identify both OCV and R
        if np.sum(valid_D) >= 2:
            a_D[j], b_D[j] = np.polyfit(currents[valid_D], V_D[valid_D, j], 1)

        # In charging, i < 0 (-currents)
        if np.sum(valid_C) >= 2:
            a_C[j], b_C[j] = np.polyfit(-currents[valid_C], V_C[valid_C, j], 1)

    # Discharge: V_D(SOC) = OCV_D(SOC) - R_D(SOC) * i
    R_D = -a_D
    OCV_D = b_D

    # Charge: V_C(SOC) = OCV_C(SOC) - R_C(SOC) * i
    R_C = -a_C
    OCV_C = b_C

    # At the SOC boundaries, where less than two experimental curves
    # are available, assume that OCV and R remain constant at their
    # nearest identifiable values.
    for param in (OCV_D, R_D, OCV_C, R_C):

        valid = np.flatnonzero(~np.isnan(param))

        # Fill in the extremities with the last valid known param.
        param[:valid[0]] = param[valid[0]]
        param[valid[-1] + 1:] = param[valid[-1]]

    # Return a dictionary with keys "Q", "OCV_D", "R_D", "OCV_C" and "R_C"
    # (with the corresponding values for each SOC on the grid). 
    return dict(Q=Q_cell, OCV_D=OCV_D, R_D=R_D, OCV_C=OCV_C, R_C=R_C)


def current_func(P_cell, soc, cell):
    """
    Gives the intput or output current (A) to receive or achieve P_cell (W) 
    at a given SOC (-).

    Parameters
    ----------
    P_cell : float
        Desired cell power output (W).
    soc : float
        State of charge (-).
    cell : dict
        Dictionary containing the parameters OCV(SOC) and R(SOC), that allow to
        recover V(SOC, i) for the cell (output of load_cell).

    Returns
    -------
    float
        Output current (A) if > 0, or input current (A) if < 0.
    bool
        True if the current is achievable at the current SOC, False otherwise.
    """
    
    # The given soc doesn't necessarily lie on the SOC grid (as it is computed
    # throughout the WLTP cycle). Therefore, we must interpolate between two
    # values on the SOC grid to find the corresponding OCV(soc) and R(soc).
    
    # Discharge
    if P_cell >= 0:
        U, R = np.interp(soc, SOC, cell["OCV_D"]), np.interp(soc, SOC, cell["R_D"])
    
    # Charge
    else:
        U, R = np.interp(soc, SOC, cell["OCV_C"]), np.interp(soc, SOC, cell["R_C"])

    # Solving P_cell = i * V(soc, i) (*) (see report)
    rho = U ** 2 - 4 * R * P_cell
    
    # If rho < 0: no real solution, meaning the output current necessary to 
    # output P_cell cannot be realized at the current soc. 
    # Therefore, we return the max current that can be realized (OCV/2R).
    # We flag the timestep as non achievable (False). 
    if rho < 0:
        return U / (2 * R), False

    # The solution is the smallest root of the quadratic equation (*)
    # (Moura et al., Eq. 16)
    i = (U - np.sqrt(rho)) / (2 * R)

    return i, True


def fuel_rate(rex, N):
    """
    Computes the fuel rate (kg/s) in the REX at a given rotation speed (rpm).

    Parameters
    ----------
    rex : Engine
        REX to be considered.
    N : float
        REX rotation speed (rpm).

    Returns
    -------
    float
        Fuel rate in the REX (kg/s).
    """
    
    if N == rex.N_bsfc:
        C = rex.C_bsfc
        
    else:
        C = rex.torque(N)

    P = C * N * RPM_TO_RADS # W
    bsfc = rex.bsfc(N, C) # g/kWh

    return bsfc * P * (1/3.6) * 1e-9 # kg/s

def repeat_cycle(t, speed, n_cycles):
    """
    Creates a driving cycle with n_cycles copies of a cycle (given by t, speed)

    Parameters
    ----------
    t : np.ndarray (float)
        Time steps of the cycle to loop.
    speed : np.ndarray (float)
        Speed steps of the cycle to loop.
    n_cycles : int
        Number of cycle copies to include (total).

    Returns
    -------
    t_rep : np.ndarray (float)
        Time steps of the created driving cycle (units of t).
    speed_rep : np.ndarray (float)
        Speed steps of the created driving cycle (units of speed).
    """
    
    # Duration of the single cycle
    T = t[-1] - t[0]
    
    # Concatenate n_cycle copies of array t (excluding t = 0 so t[1:]),
    # with increased t values (t[1:] + k * T) with k = 1,...,n_cycles-1
    t_rep = np.concatenate([t] + [t[1:] + k * T for k in range(1, n_cycles)])
    
    # Concatenate n_cycle copies of array speed (excluding speed(0) so speed[1:])
    speed_rep = np.concatenate([speed] + [speed[1:]] * (n_cycles - 1))
    
    return t_rep, speed_rep


def simulate_cycle(vehicle, motor, t, speed, n_s, n_p, cell,
                   soc0=1.0, soc_thr=0.8, slope=0, V_tank=V_TANK):
    """
    Simulates a driving cycle (t, speed) for a given vehicle (vehicle, motor, V_tank),
    battery pack (n_s, n_p, cell, soc0), REX strategy threshold (soc_thr),
    and road slope (slope).

    Parameters
    ----------
    vehicle : Vehicle
        Vehicle to consider.
    motor : Motor
        Motor in the vehicle.
    t : np.ndarray (float)
        Time steps of the cycle (s).
    speed : np.ndarray (float)
        Speed steps of the cycle (km/h).
    n_s : int
        Number of cells in series.
    n_p : int
        Number of cells in parallel.
    cell : dict
        Dictionary containing V(SOC, i) for the cell (output of load_cell).
    soc0 : float, optional
        Initial SOC of the battery, between 0.0 and 1.0. The default is 1.0.
    soc_thr : float, optional
        SOC threshold for the REX activation. The default is 0.8.
    slope : float, optional
        Road slope (%), assumed constant throughout the cycle.
        The default is 0 (flat road).
    V_tank : float, optional
        Fuel tank volume (L). The default is V_TANK (defined in constants).

    Returns soc[:n], fuel[:n], rex_mode[:n], i_cell[:n], infeasible[:n], P_bat[:n]
    -------
    np.ndarray (float)
        Battery state of charge (-) at each time step t.
    np.ndarray (float)
        Fuel tank content (L) at each time step t.
    np.ndarray (string)
        REX mode at each time step t ('off', 'bsfc', 'full').
    np.ndarray (float)
        Cell current (A) at each time step t.
    np.ndarray (bool)
        Feasability flags at each time step t (True = infeasible).
    np.ndarray (float)
        Battery electrical power including traction or regenerative braking,
        and accessories (so BEFORE subtracting the REX electrical power (W)).
    """
    
    # Power in (< 0) or out (> 0) of the battery at each time step of the cycle
    P_bat = battery_power_cycle(vehicle, motor, t, speed, slope, check_torque=False)
    
    # N, C, F_t at each time step of the cycle
    rpm, torque, F_t = cycle_operating_point(vehicle, motor, t, speed, slope)

    rex = motor.rex
    
    # Electrical power generated by the REX in each mode (W) (-> P_rex_of[mode])
    P_rex_of = {"off": 0.0, "bsfc": rex.P_elec_bsfc(), "full": rex.P_elec_max()}
    
    # Fuel rate in the REX at a given mode (-> mdot_of[mode])
    mdot_of = {"off": 0.0, "bsfc": fuel_rate(rex, rex.N_bsfc), "full": fuel_rate(rex, rex.N_1)}

    # Number of steps in the cycle
    n = len(t)
    
    # Initialize the loop arrays
    
    # - State of Charge (SOC) (-)
    soc = np.zeros(n)
    
    # - Fuel capacity (L)
    fuel = np.zeros(n)
    
    # - Cell output current (A)
    i_cell = np.zeros(n)
    
    # - REX mode (dtype required otherwise np.full cuts the strings at 3 chars)
    rex_mode = np.full(n, "off", dtype="<U4")
    
    # - Feasability flags: allows to mark a point as infeasible but continue
    #                      the cycle. The results are wrong if one point is
    #                      infeasible, but this way we know at which time steps
    #                      the issues occur. 
    #                      A point can be flagged as infeasible if the motor
    #                      cannot output enough torque, or if the battery cannot
    #                      output enough current.
    infeasible = np.zeros(n, dtype=bool)
    
    # Set the initial conditions of the loop.
    soc[0] = soc0
    fuel[0] = V_tank

    # At each time step k of the cycle, we are at a SOC[k], so in a given
    # REX mode[k] defined by our strategy.
    # From this SOC[k], we can find SOC[k+1] based on P_bat[k].
    # We work on one cell (because the curves are for one cell) and assume
    # each cell provides/receives an equal proportion of P_bat[k].
    for k in range(n - 1):
        
        # 1) Find the time duration of the current step, dt[k]
        dt = t[k + 1] - t[k]
        
        # 2) Update mode[k] based on SOC[k]
        
        #  a) If the battery is empty AND there is no more fuel, update the 
        #     number of time steps in the cycle (n = k + 1), then break.
        if soc[k] == 0 and fuel[k] == 0:
            n = k + 1
            break

        #  b) If there is any kind of juice left, select mode[k] based on SOC[k]
        #     and fuel[k]
        
        #   i. MODE OFF if there is no more fuel or if SOC > threshold (soc_thr)
        if fuel[k] == 0 or soc[k] > soc_thr:
            mode = "off"
            
        #   ii. MODE FULL REX POWER if there is no more battery (SOC = 0).
        elif soc[k] == 0:
            mode = "full"
            
        #   iii. MODE LOW BSFC otherwise (so if 0 < SOC ≤ soc_thr AND fuel ≠ 0).       
        else:
            mode = "bsfc"
                
        rex_mode[k] = mode
        
        # 3) Check if the motor can output the torque required by the cycle.
        
        #  a) Set the battery state (based on mode)
        battery = "depleted" if mode == "full" else "full"
        
        #  b) If F_t > 0 (traction),
        #     and the required torque[k] > available torque at rpm[k], 
        #     given battery state, then we flag the point as infeasible. 
        #     Note that it's just a flag: we continue as if we could input
        #     the torque, but in reality the car couldn't reach the speed
        #     imposed by the cycle.
        if F_t[k] > 0 and torque[k] > motor.torque(rpm[k], battery=battery):
            infeasible[k] = True

        # 4) Compute the current i_cell[k] (= i_pack[k] if n_p = 1)
        
        #  a) Compute the net power entering (< 0) or leaving (> 0) each cell:
        #     (traction power - recovered braking power + accessory power
        #      - REX electrical power) / (n_s * n_p)
        #
        #     (note that P_bat[k] = traction power - recovered braking power 
        #      + accessory power)
        #
        P_cell = (P_bat[k] - P_rex_of[mode]) / (n_s * n_p)
        
        #  b) Compute the corresponding cell current based on P_cell, soc[k]
        #     (and the cell charge/discharge curves).
        i_cell[k], ok = current_func(P_cell, soc[k], cell)
        
        #  c) If the required current is too high for the current SOC, flag
        #     the point as infeasible. We continue as if the battery could
        #     output the current, but the SOC is updated with i_cell capped
        #     at the maximum output current the battery can provide.
        if not ok:
            infeasible[k] = True

        # 5) Update the next SOC[k+1] and fuel[k+1]
        #  a) Update the SOC 
        #   i. max(SOC, 0) : SOC cannot go below 0%
        #      It is updated by SOC[k+1] = SOC[k] - i∆t/Q (-), where
        #      i > 0 (output) or i < 0 (input) (see current_fun)
        #      Note that factor 3600 convers Q from Ah to As (as [t] = (s)).
        #   ii. min(SOC, 1) : SOC cannot go above 100%.
        soc[k + 1] = min(max(soc[k] - i_cell[k] * dt / (cell["Q"] * 3600), 0.0), 1.0)
        
        #  b) Update the remaining fuel.
        #     fuel[k+1] = fuel[k] - mdot(mode) * ∆t/(rho_fuel) (L)
        #     max(fuel, 0) : fuel capacity cannot go below 0L.
        fuel[k + 1] = max(fuel[k] - mdot_of[mode] * dt / RHO_FUEL, 0.0)

    # Set the last states after the loop ends (or breaks) using their previous values
    if n > 1:
        rex_mode[n - 1] = rex_mode[n - 2]
        i_cell[n - 1] = i_cell[n - 2]
        infeasible[n - 1] = infeasible[n - 2]
    
    return soc[:n], fuel[:n], rex_mode[:n], i_cell[:n], infeasible[:n], P_bat[:n]