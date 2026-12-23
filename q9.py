#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Question 9: performance of the REX version (same structure as q5.py of Part 1)

Two situations are considered:
  - battery = "full"     : charged battery (Modes 1 and 2 of the EMS), the
                           battery supplies the full motor power
  - battery = "depleted" : depleted battery (Mode 3), the motor is only
                           supplied by the REX

Results: base speed, top speed, maximum slope (from rest and at 80 km/h),
acceleration times (50-90 km/h, 0-100 km/h, 0-400 m).
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from vehicle import Vehicle
from motor import Motor
from performance import top_speed, max_slope, accel_time
from plotsQ9 import plot_topspeed, plot_max_slopes, plot_topspeed_rex
from constants import KMH_TO_MS, RADS_TO_RPM, RPM_TO_RADS, P_ACCESSORIES
from resistive_forces import total_power
from plot_style import get_style
from friction_coeff import MU

PLOT = True
EXPORT = True


# Helper to convert rads to % !
def rad2per(theta):
    return np.tan(theta) * 100

# Simple helper to make the prints clearer :)
def print_section(title):

    print("\n" + "=" * 30)
    print(f"{title.upper()}") #.upper() = change the string into uppercase
    print("=" * 30)

    return


def base_speed(car, motor, regime, battery):
    """
    Speed (km/h) up to which the maximum motor torque is available.
    Charged battery: base speed of the motor (omega_B = P_max / C_max).
    Depleted battery: V* = P_REX / C_max * R_e / i, with P_REX evaluated at
    the operating point (C_max, omega*) -> fixed-point iteration.
    """

    torque_cap = motor.torque_peak
    if regime == "nom":
        torque_cap /= motor.overcharging_factor

    if battery == "full":
        omega = motor.base_speed_rad
    else:
        omega = 100.0 # rad/s, initial guess
        for _ in range(50):
            rpm = omega * RADS_TO_RPM
            omega = float(motor.rex_shaft_power(rpm, regime)) / torque_cap

    return omega * car.tire_effective_radius_rear / car.gear_ratio / KMH_TO_MS


def main():

    car = Vehicle()
    motor = Motor()
    eta_tr = car.transmission_eff
    R_er = car.tire_effective_radius_rear
    gear_ratio = car.gear_ratio
    k_oc = motor.overcharging_factor

    powers = ["peak", "nom"]
    batteries = ["full", "depleted"]


    # Vehicle data (REX version)
    print_section("REX version data")

    print(f"  Total mass m_tot        = {car.total_mass:.0f} (kg)")
    print(f"  gamma                   = {car.gamma(motor):.4f} (-)")
    print(f"  Effective mass m_e,t    = {car.total_effective_mass(motor):.1f} (kg)")
    print(f"  R_e,rear                = {R_er * 1e3:.1f} (mm)")
    print(f"  P_gen (REX, electrical) = {motor.rex.P_elec_max() * 1e-3:.2f} (kW)")

    # Operating point at 80 km/h with a depleted battery
    rpm_80 = (80 * KMH_TO_MS * gear_ratio / R_er) * RADS_TO_RPM
    P_REX_80 = float(motor.rex_shaft_power(rpm_80, "peak"))
    T_80 = P_REX_80 / (rpm_80 * RPM_TO_RADS)
    eta_m_80 = P_REX_80 / (motor.rex.P_elec_max() - P_ACCESSORIES)
    print("\n  Depleted battery, at 80 km/h:")
    print(f"    N = {rpm_80:.1f} (rpm), T = {T_80:.2f} (Nm), "
          f"eta_m = {eta_m_80:.4f}, P_REX = {P_REX_80 * 1e-3:.2f} (kW)")


    # Base speed
    print_section("Base speed")

    for b in batteries:
        for p in powers:
            print(f"  battery {b}, {p} power : V* = {base_speed(car, motor, p, b):.1f} (km/h)")


    # Top speed
    print_section("Top speed")

    v_max = {}

    for b in batteries:
        for p in powers:

            v_power, v_redline, limitation = top_speed(car, motor, power=p, battery=b)
            v = v_power if limitation == "power" else v_redline
            v_max[(b, p)] = v

            print(f"Battery {b}, {p} power: top speed limited by {limitation}")
            print(f"  v_max = {v:.1f} (km/h)")
            if limitation == "redline":
                print(f"  (theoretical greatest speed: v_maxmax = {v_power:.1f} (km/h))")
            print("\n")


    # Max slope
    print_section("Max slope")

    speeds = [0, 80] # km/h

    # Store data for plotting, one dictionary per battery state
    data = {b: {s: ({}, []) for s in speeds} for b in batteries}

    for b in batteries:
        for p in powers:
            for s in speeds:
                
                # Label of the case:
                #  - charged battery: peak or nominal regime of the motor
                #  - depleted battery, from rest: the power of the REX does not
                #    limit, only the motor torque (250 Nm peak, 150 Nm nominal)
                #  - depleted battery, at 80 km/h: the power of the REX limits
                #    in both regimes -> same result, printed only once
                if b == "full":
                    label = f"Power = {p}"
                elif s == 0:
                    label = f"Torque = {p}"
                else:
                    if p == "nom":
                        # Same result as the peak regime: not computed twice
                        continue
                    label = "Power = peak REX"
                
                print(f"From {s} km/h (Battery = {b}, {label})\n")

                theta_max_traction = max_slope(car, motor, power=p, battery=b,
                                               crit="traction", starting_speed=s)
                print(f"  traction max slope (%) : {rad2per(theta_max_traction):.1f}"
                      f" ({np.degrees(theta_max_traction):.2f} deg) \n")

                # Store data for plotting
                data[b][s][0][p] = rad2per(theta_max_traction)

                # The non slip criterion does not depend on the energy source
                print("  adhesion max slopes (%) + conclusion (limiting_factor)")
                for name, values in MU.items():

                    thetas_max_adhesion = [max_slope(car, motor, power=p, battery=b,
                                                     crit="adhesion", starting_speed=s, mu=mu)
                                           for mu in values]

                    # Store data for plotting
                    if p == powers[0]:
                        data[b][s][1].append((name, list(values),
                                              [rad2per(t) for t in thetas_max_adhesion]))

                    print(f"    {name}: " + " - ".join(
                        f"{rad2per(t):.1f}% ({'adhesion' if t < theta_max_traction else 'traction'})"
                        for t in thetas_max_adhesion))
                print("\n")


    # Acceleration times
    print_section("Acceleration times")

    for b in batteries:
        for p in powers:

            print(f"Acceleration times (battery {b}, {p} power)")

            dT1 = accel_time(car, motor, [50, 90], power=p, battery=b)
            print(f"  From 50 to 90 km/h : ∆t = {dT1:.1f} s \n")

            dT2 = accel_time(car, motor, [0, 100], power=p, battery=b)
            print(f"  From 0 to 100 km/h : ∆t = {dT2:.1f} s \n")

            dT3, v_400 = accel_time(car, motor, [0, 400], interval_type="distance", 
                                    power=p, battery=b, return_speed=True)
            print(f"  To cover 400m from rest : ∆t = {dT3:.1f} s "
                  f"(speed reached: {v_400:.1f} km/h)" + "\n" * 2)


    # Plots
    if PLOT:

        if EXPORT:
            os.makedirs("Graphs", exist_ok=True)

        with plt.rc_context(get_style()):

            # Top speed with a charged battery (same plot as in Part 1)
            for regime in powers:

                path = f"Graphs/REX_{regime}_topspeed.pdf" if EXPORT else None

                speed = np.linspace(1e-6, 250, 1000) # km/h
                P_max = motor.power_peak # W
                rpm = ((speed * KMH_TO_MS) * gear_ratio / R_er) * RADS_TO_RPM # rpm
                under_redline = rpm <= motor.max_rpm
                wheel_power = car.tractive_power(motor, rpm[under_redline])
                resistive_power = total_power(car, speed, 0) # slope = 0%

                plot_topspeed(speed, eta_tr, P_max, wheel_power, resistive_power,
                              under_redline, k_oc, v_max[("full", regime)],
                              highlight=regime, export_path=path)

            # Top speed: charged vs depleted battery
            path = "Graphs/REX_topspeed_depleted.pdf" if EXPORT else None
            plot_topspeed_rex(car, motor, export_path=path)

        # Max slopes, one figure per battery state and per speed
        with plt.rc_context(get_style(style="maxslope")):

            # Charged battery: both speeds, both regimes (same as Part 1)
            path = "Graphs/q9_slopes_full.png" if EXPORT else None
            plot_max_slopes(data["full"], powers, export_path=path)
            
            # Depleted battery: only at 80 km/h, since from rest the results
            # are the same as with a charged battery. At 80 km/h, the peak and
            # nominal regimes give the same results (power limited by the REX),
            # so only one regime is shown to keep the figure readable.
            path = "Graphs/q9_slopes_depleted.png" if EXPORT else None
            trac_80, groups_80 = data["depleted"][80]
            plot_max_slopes({80: ({"peak": trac_80["peak"]}, groups_80)}, ["peak"],
                            export_path=path)

    return


if __name__ == "__main__":

    main()
