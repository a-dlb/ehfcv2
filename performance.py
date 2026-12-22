#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Oct 29 19:42:57 2026

@author: antoinedlbck
"""

from constants import G, RHO_AIR, KMH_TO_MS, RPM_TO_RADS, MS_TO_KMH, RADS_TO_RPM
import numpy as np
from resistive_forces import drag_force, net_force
from scipy.integrate import cumulative_trapezoid, trapezoid


def top_speed(vehicle, motor, power="peak", battery="full", v0=0, tol=1e-2, MaxIter=1000):
    """
    Computes the top speed of the vehicle (km/h).
    Returns theoretical top speed (v_maxmax), 
            actual top speed (v_max),
            what the limitation is for v_max (power or redline)
    (meaning if limitation is "power", max speed v_max = v_maxmax,
     if limitation is "redline", max speed is v_max != v_maxmax)
    """
    
    m = vehicle.total_mass
    f0 = vehicle.tire_rr_f0
    f2 = vehicle.tire_rr_f2 / (KMH_TO_MS ** 2) # f2 is in (km/h)^-2 in the class
    C_x = vehicle.C_x
    S = vehicle.frontal_area
    eta_tr = vehicle.transmission_eff
    R_er = vehicle.tire_effective_radius_rear

    if power == "peak":
        P_1 = motor.power_peak
    elif power == "nom":
        P_1 = motor.power_nominal
    else:
        raise ValueError(f"power must be 'peak' or 'nom', got '{power}'")
        
    if battery not in ("full", "depleted"):
        raise ValueError(f"battery must be 'full' or 'depleted', got '{battery}'")
    
    def P_avail(v):
        """ Maximum motor shaft power (W) at speed v (m/s) """
        if battery == "full":
            return P_1
        # Depleted: power supplied by the REX, P_REX = eta_m * (P_gen - P_acc),
        # with eta_m evaluated at the operating point (depends on the speed)
        rpm = min(v * vehicle.gear_ratio / R_er * RADS_TO_RPM, motor.max_rpm)
        return min(P_1, float(motor.rex_shaft_power(rpm, power)))
    
    A = m * G * f0
    B = m * G * f2 + 0.5 * RHO_AIR * S * C_x
    
    v = [v0]
    
    for k in range(MaxIter - 1):
        
        v_new = np.cbrt( (eta_tr * P_avail(v[-1]) - A * v[-1])/B )
        v.append(v_new)
        
        if np.abs(v[k+1] - v[k]) < tol:
            break
        
    else:
        raise RuntimeError(f"No convergence after {MaxIter} iterations for tol = {tol}. Try increasing MaxIter or tol.")
    
    # v_max^max
    v_power = v[-1]
    
    # v_max (75): speed limited by max_rpm
    v_redline = (motor.max_rpm * RPM_TO_RADS * R_er / vehicle.gear_ratio)
    
    if v_power <= v_redline:
        return v_power * MS_TO_KMH, v_redline * MS_TO_KMH, "power"
    
    else:
        return v_power * MS_TO_KMH, v_redline * MS_TO_KMH, "redline"
    
    
def max_slope(vehicle, motor, power="peak", battery="full", crit="adhesion", starting_speed=0.0, mu=1.0, speed_units="kmh"):
    """
    Computes the max slope the vehicle can overcome for a given speed and mu (rad)
    
     crit: "adhesion" (default) or "traction"
     power: "peak" (default) or "nom"
     speed_units: "kmh" (default) or "ms"
    """
    
    if speed_units == "ms":
        starting_speed *= MS_TO_KMH
    elif speed_units != "kmh":
        raise ValueError(f"speed_units must be 'kmh' or 'ms', not '{speed_units}'")
    
    b = vehicle.b
    L = vehicle.wheelbase
    h = vehicle.height_CG
    m = vehicle.total_mass
    
    if starting_speed > 0:
        v_ms = starting_speed * KMH_TO_MS # m/s
        rpm = (v_ms * vehicle.gear_ratio / vehicle.tire_effective_radius_rear) * RADS_TO_RPM # rpm
    else:
        rpm = 0.0
        
    F_w = vehicle.tractive_force(motor, rpm, power, battery)
    
    f0 = vehicle.tire_rr_f0 
    f2 = vehicle.tire_rr_f2
    f = f0 + f2 * (starting_speed ** 2)
    
    if starting_speed == 0:

        if crit == "traction":
        
            # Tractive forces
            d = F_w/(m * G)
            
            ratio = (d - f * np.sqrt(1 + f ** 2 - d ** 2))/(1 + f ** 2)
            theta_max_traction = np.arcsin(min(ratio, 1.0))
            
            return theta_max_traction
        
        elif crit == "adhesion":
            
            f = vehicle.tire_rr_f0 # low speeds -> f2 negligible
            theta_max_adhesion = np.arctan2(mu * b/L - f, 1 - mu * h/L)
            
            return theta_max_adhesion
        
        else:
            raise ValueError(f"crit must be 'adhesion' or 'traction', not '{crit}'")

    else:
        
        F_drag = drag_force(vehicle, starting_speed)
        
        if crit == "traction":
            
            # Tractive forces
            d = (F_w - F_drag)/(m * G)
            
            ratio = (d - f * np.sqrt(1 + f ** 2 - d ** 2))/(1 + f ** 2)
            theta_max_traction = np.arcsin(min(ratio, 1.0))
            
            return theta_max_traction
        
        elif crit == "adhesion":
            
            # Non slip
            A = m * G * (f - mu * b/L)
            B = m * G * (1 - mu * h/L)
            C = (mu * h/L - 1) * F_drag
            denom = np.sqrt(A ** 2 + B ** 2) 
            
            theta_max_adhesion = np.arcsin(C/denom) - np.arcsin(A/denom)
            
            return theta_max_adhesion
        
        else:
            raise ValueError(f"crit must be 'adhesion' or 'traction', not '{crit}'")
            

def accel_time(vehicle, motor, interval, interval_type="speed", power="peak", battery="full",
               return_speed=False):
    
    if interval_type not in ("speed", "distance"):
        raise ValueError(f"interval_type must be 'speed' or 'distance', not '{interval_type}'")
        
    if power not in ("peak", "nom"):
        raise ValueError(f"power must be 'peak' or 'nom', not '{power}'")
        
    if battery not in ("full", "depleted"):
        raise ValueError(f"battery must be 'full' or 'depleted', not '{battery}'")

    v_min, target = np.asarray(interval)
    m_et = vehicle.total_effective_mass(motor)
    v_cap = vehicle.max_speed # km/h
    
    # If the battery is depleted, the speed is no longer limited to 150 km/h
    # but to the max speed limited by the power. 
    # We can use top_speed with battery = 'depleted' to get it back,
    # and decide on v_lim base on the most limiting speed.
    # Safety margin with * 0.99 ; otherwise, F_net can be equal to 0 and
    # is a problem in inv_F.
    # Safety margin with * 0.999 ; avoid rpm > rpm_max in net_force
    # (could occur with numerical errors).
    if battery == "depleted":
        v_power, v_redline, _ = top_speed(vehicle, motor, power, battery)
        v_lim = min(v_cap, 0.99 * v_power, 0.999 * v_redline)
    else:
        v_lim = v_cap

    if interval_type == "speed":
        
        if target > v_lim:
            raise ValueError(f"Target speed {target} km/h exceeds max_speed {v_lim} km/h")
            
        v_max = target
        
    else:
        v_max = v_lim

    speed = np.linspace(v_min, v_max, 1000) # km/h
    speed_ms = speed * KMH_TO_MS            # m/s

    F_net = net_force(vehicle, motor, speed, slope=0, power=power, battery=battery)
    
    # only problematic in case of a high slope at nom power probably
    if np.any(F_net <= 0):
        raise ValueError("F_net <= 0 in the interval: speed not reachable")
        
    inv_F = 1 / F_net

    if interval_type == "speed":
        return m_et * trapezoid(inv_F, speed_ms)

    # Distance mode
    
    # ∆t = t(v)
    dt = m_et * cumulative_trapezoid(inv_F, speed_ms, initial=0)
    
    # ∆x = x(v)
    dx = m_et * cumulative_trapezoid(speed_ms * inv_F, speed_ms, initial=0)

    # dx[-1] = distance reached when v_max is reached
    # -> if target_∆x <= dx[-1],
    # np.interp finds the position of target in dx, and finds the
    # corresponding value in dt by linear interpolation
    
    if target <= dx[-1]:
        t_target = np.interp(target, dx, dt)
        
        # Speed reached at the end of the distance (km/h), if asked
        if return_speed:
            return t_target, np.interp(target, dx, speed)
        return t_target

    # -> if target_∆x > dx[-1]
    # ∆t = dt[-1] + (target_∆x - dx[-1]) / (v_max in m_s)
    #   where dt[-1] = time to reach v_max 
    #         (target_∆x - dx[-1]) = distance left to cover after that
    #         (target_∆x - dx[-1]) / (v_max in m_s) = time to cover remaining distance
    #                                                 at v_max
    
    else:
        t_target = dt[-1] + (target - dx[-1]) / speed_ms[-1]
        
        # The vehicle reaches v_max before the end of the distance
        if return_speed:
            return t_target, speed[-1]
        return t_target
    