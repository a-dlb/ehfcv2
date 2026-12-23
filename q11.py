"""
Question 11: once the battery is depleted, the REX version cannot sustain
highway speeds, particularly uphill (V_max ~ 70 km/h). Explanation with the
model.

At constant speed, the tractive power at the wheels supplied by the REX must
balance the resistive power:
    eta_t * eta_m * (P_gen - P_acc) = (F_rr + F_aero + F_grade) * V
The sustainable speed on a given slope is the highest speed satisfying this
balance.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from vehicle import Vehicle
from motor import Motor
from resistive_forces import total_power
from constants import (KMH_TO_MS, RADS_TO_RPM, RPM_TO_RADS, P_ACCESSORIES,
                       P_ACCESSORIES_WINTER, P_ACCESSORIES_SUMMER)
from plot_style import get_style

PLOT = True
EXPORT = True


def print_section(title):

    print("\n" + "=" * 30)
    print(f"{title.upper()}")
    print("=" * 30)

    return


def rex_wheel_power(car, motor, speed, P_acc=P_ACCESSORIES, n_iter=20):
    """
    Maximum tractive power at the wheels (W) with a depleted battery (REX only),
    at the speed(s) speed (km/h), for a given accessories power P_acc (W):
        P_w = eta_t * eta_m(N, T) * (P_gen - P_acc)
    eta_m is evaluated at the operating point (fixed-point iteration, the
    torque being capped by the peak motor torque).
    """

    speed = np.asarray(speed, dtype=float)
    rpm = np.maximum(speed * KMH_TO_MS * car.gear_ratio
                     / car.tire_effective_radius_rear * RADS_TO_RPM, 1e-6)
    omega = rpm * RPM_TO_RADS

    P_in = motor.rex.P_elec_max() - P_acc # electrical power for the motor (W)

    eta = np.full_like(omega, 0.9)
    for _ in range(n_iter):
        T = np.minimum(motor.torque_peak, eta * P_in / omega)
        eta = motor.efficiency(rpm, T)

    return car.transmission_eff * np.minimum(eta * P_in, motor.torque_peak * omega)


def sustainable_speed(car, motor, slope, P_acc=P_ACCESSORIES):
    """
    Highest speed (km/h) that can be sustained on a given slope (%) with a
    depleted battery, i.e. highest speed where P_wheels >= P_resistive.
    Returns 0 if the slope cannot be climbed.
    """

    speed = np.linspace(1, 150, 3000) # km/h
    surplus = rex_wheel_power(car, motor, speed, P_acc) - total_power(car, speed, slope)
    ok = np.where(surplus >= 0)[0]

    if len(ok) == 0:
        return 0.0

    k = ok[-1]
    if k == len(speed) - 1:
        return speed[-1]

    # linear interpolation between the last positive and the first negative point
    return speed[k] - surplus[k] * (speed[k+1] - speed[k]) / (surplus[k+1] - surplus[k])


def slope_for_speed(car, motor, v_target, P_acc=P_ACCESSORIES):
    """
    Maximum slope (%) on which a speed v_target (km/h) can be sustained with a
    depleted battery (bisection on the slope).
    """

    lo, hi = 0.0, 30.0 # %
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if sustainable_speed(car, motor, mid, P_acc) >= v_target:
            lo = mid
        else:
            hi = mid

    return lo


def plot_sustainable_power(car, motor, slopes, export_path=None):
    """
    Tractive power at the wheels with a depleted battery and resistive power
    for different slopes. The intersections give the sustainable speeds.
    """

    speed = np.linspace(1e-6, 150, 1000) # km/h

    fig, ax = plt.subplots()

    P_w = rex_wheel_power(car, motor, speed) * 1e-3 # kW
    ax.plot(speed, P_w, color="tab:red", label="Tractive power (depleted battery, REX only)")

    colors = plt.cm.Greys(np.linspace(0.4, 1.0, len(slopes)))

    for s, color in zip(slopes, colors):

        P_res = total_power(car, speed, s) * 1e-3 # kW
        ax.plot(speed, P_res, color=color, label=f"Resistive power ({s} % slope)")

        v_s = sustainable_speed(car, motor, s)
        if v_s > 0:
            ax.scatter(v_s, np.interp(v_s, speed, P_w), color="tab:red", zorder=4)
            ax.annotate(f"{v_s:.0f} km/h", (v_s, np.interp(v_s, speed, P_w)),
                        textcoords="offset points", xytext=(0, -20), ha="center",
                        va="top", rotation=90,
                        fontsize=plt.rcParams["legend.fontsize"] - 6)

    ax.axvline(120, color="tab:blue", ls="--", label="Highway speed (120 km/h)")

    ax.set_xlabel("Speed (km/h)")
    ax.set_ylabel("Power (kW)")
    ax.set_xlim(0, speed.max())
    ax.set_ylim(0, 40)
    ax.grid(True)

   
    w, h = fig.get_size_inches()
    fs = plt.rcParams["legend.fontsize"] - 4
    fig.legend(loc="outside lower center", ncol=2, fontsize=fs)
    fig.get_layout_engine().set(h_pad=0.2)
    ax.set_box_aspect(h / w)

    if export_path:
        fig.savefig(export_path, dpi=300, bbox_inches="tight")

    return fig


def main():
    
    car = Vehicle()
    motor = Motor()
    
    # Power available at the wheels with a depleted battery 
    print_section("Power at the wheels (depleted battery)")
    speed = np.linspace(20, 150, 500) # km/h (above V*)
    P_w = rex_wheel_power(car, motor, speed) * 1e-3 # kW
    print(f"  P_wheels between {P_w.min():.1f} and {P_w.max():.1f} (kW)")
    
    # Sustainable speed as a function of the slope (values of the figure)
    print_section("Sustainable speed vs slope")
    slopes = [0, 2, 4, 6, 8] # %
    v_flat = sustainable_speed(car, motor, 0)
    print(f"{'Slope (%)':>10}{'V (km/h)':>12}{'Reduction (%)':>16}")
    for s in slopes:
        v_s = sustainable_speed(car, motor, s)
        print(f"{s:>10.0f}{v_s:>12.1f}{(1 - v_s / v_flat) * 1e2:>16.0f}")
    
    # Maximum slope for a given speed
    print_section("Maximum slope for a given speed")
    for v in (70, 90, 120):
        print(f"  V = {v:>3d} km/h sustainable up to a slope of "
              f"{slope_for_speed(car, motor, v):.1f} %")
    
    # Influence of the accessories: top speed on a flat road
    print_section("Influence of the accessories (flat road)")
    weather = {"Ambient (20 °C)": P_ACCESSORIES,
               "Winter (-5 °C)":  P_ACCESSORIES_WINTER,
               "Summer (35 °C)":  P_ACCESSORIES_SUMMER}
    for name, P in weather.items():
        print(f"  {name:>15} (P_acc = {P * 1e-3:.1f} kW): "
              f"V_max = {sustainable_speed(car, motor, 0, P):.1f} km/h")
    
    if PLOT:
        
        if EXPORT:
            os.makedirs("Graphs", exist_ok=True)
        
        with plt.rc_context(get_style()):
            path = "Graphs/q11_sustainable_speed.pdf" if EXPORT else None
            plot_sustainable_power(car, motor, slopes, export_path=path)
        
        plt.show()
    
    return


if __name__ == "__main__":

    main()
