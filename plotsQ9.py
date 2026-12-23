#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plots for Question 9 (performance of the REX version):
  - plot_topspeed     : top speed with a charged battery (same as Part 1)
  - plot_topspeed_rex : tractive power with a charged vs depleted battery
  - plot_max_slopes   : max slope for different mu and both power regimes
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from pathlib import Path
from constants import KMH_TO_MS, RADS_TO_RPM
from resistive_forces import total_power
from performance import top_speed


def plot_topspeed(speed, eta_tr, P_max, wheel_power, resistive_power, under_redline, k_oc, v_max, highlight, export_path=None):
    """
    Plots the resistive and tractive powers as a function of the speed of the vehicle.
    Plots the actual and theoretical greatest top speeds accordingly.
    (!) speeds are expected in (km/h), powers in (W))
    """
    
    
    alpha_peak = 1.0 if highlight == "peak" else 0.3
    alpha_nom = 1.0 if highlight == "nom" else 0.3
    
    fig, ax = plt.subplots()
    ax.grid()
    ax.axhline(eta_tr * P_max * 1e-3, ls="--", color="black", alpha=alpha_peak,
               label=r"Maximum peak tractive power $\eta_t \mathcal{P}_{1, \mathsf{peak}}$")
    ax.axhline(eta_tr * P_max * 1e-3 / k_oc, ls="--", color="black", alpha=alpha_nom,
               label=r"Maximum nominal tractive power $\eta_t \mathcal{P}_{1, \mathsf{nom}}$")
    ax.plot(speed[under_redline], wheel_power * 1e-3, alpha = alpha_peak, 
            label = r"$\mathcal{P}_\mathsf{wheels, peak}$")
    ax.plot(speed[under_redline], wheel_power * 1e-3 / k_oc, alpha = alpha_nom, 
            label = r"$\mathcal{P}_\mathsf{wheels, nom}$")
    ax.plot(speed, resistive_power * 1e-3, 
            label = r"Resistive power $\mathcal{P}_\mathsf{RES}$")

    
    # v_max
    y_limb, y_limt = ax.get_ylim()
    ax.axvline(v_max, ymax=(eta_tr * P_max * 1e-3)/y_limt, ls="dotted", color="red", 
               label=r"$v_\mathsf{{max}}$" if highlight=="peak" else None, alpha=alpha_peak)
    ax.axvline(v_max, ymax=(eta_tr * P_max * 1e-3 / k_oc)/y_limt, ls="dotted", color="red", 
               label=r"$v_\mathsf{{max}}$" if highlight=="nom" else None, alpha=alpha_nom)
    ax.scatter(v_max, eta_tr * P_max * 1e-3, color="red", alpha=alpha_peak, zorder=4)
    ax.scatter(v_max, eta_tr * P_max * 1e-3 / k_oc, color="red", alpha=alpha_nom, zorder=4)
            
    # v_maxmax (peak)
    level = eta_tr * P_max
    i = np.argmin(np.abs(resistive_power - level))
    v_maxmax_peak = speed[i]
    p_maxmax = resistive_power[i] * 1e-3
    ax.scatter(v_maxmax_peak, p_maxmax, color="purple", alpha=alpha_peak, zorder=4)
    ax.axvline(v_maxmax_peak, ls="dotted", color="purple", 
               label=r"$v_\mathsf{{max}}^\mathsf{{max}}$ (peak)",
               alpha=alpha_peak, ymax=p_maxmax/y_limt)
    
    # v_maxmax (nom)
    level = eta_tr * P_max / k_oc
    i = np.argmin(np.abs(resistive_power - level))
    v_maxmax_nom = speed[i]
    p_maxmax = resistive_power[i] * 1e-3
    ax.scatter(v_maxmax_nom, p_maxmax, color="purple", alpha=alpha_nom, zorder=4)
    ax.axvline(v_maxmax_nom, ls="dotted", color="purple", 
               label=r"$v_\mathsf{{max}}^\mathsf{{max}}$ (nom)",
               alpha=alpha_nom, ymax=p_maxmax/y_limt)

    xmax = speed.max()
    v_maxs = [v_max, v_maxmax_peak, v_maxmax_nom]
    
    base = [t for t in ax.get_xticks() if 0 <= t <= xmax]
    xtk = sorted(set(base + v_maxs))
    
    is_special = lambda t: np.isclose(t, v_maxs).any()
    is_near = lambda t: any(abs(t - v) <= 0.1 * xmax for v in v_maxs)
    
    labels = []
    for t in xtk:
        if is_special(t):
            labels.append(f"{t:.1f}")
        elif is_near(t):
            labels.append("")
        else:
            labels.append(f"{t:.0f}")
    
    ax.set_xticks(xtk)
    ax.set_xticklabels(labels)
    
    lw = 6
    
    for tick, t in zip(ax.xaxis.get_major_ticks(), xtk):
        if np.isclose(t, v_max):
            color, alpha = "red", 1.0
        elif np.isclose(t, v_maxmax_peak):
            color, alpha = "purple", alpha_peak
        elif np.isclose(t, v_maxmax_nom):
            color, alpha = "purple", alpha_nom
        else:
            continue
    
        tick.label1.set_color(color)
        tick.label1.set_fontweight("bold")
        tick.label1.set_alpha(alpha)
    
        tick.tick1line.set_marker("o")
        tick.tick1line.set_markersize(lw)
        tick.tick1line.set_markeredgewidth(0)
        tick.tick1line.set_markerfacecolor(color)
        tick.tick1line.set_markeredgecolor(color)
        tick.tick1line.set_alpha(alpha)
                    
    ax.set_xlim(0, speed.max())
    ax.set_xlabel("Speed (km/h)")
    ax.set_ylabel("Power (kW)")
                    
    # We want the axes to have the same size no matter the legend size so 
    # this is required for a little trick after drawing the legend
    w, h = fig.get_size_inches()
    
    fig.legend(loc="outside lower center", ncol=2)
    fig.get_layout_engine().set(h_pad=0.2)
    
    # Now we apply the box aspect given by the style dict
    ax.set_box_aspect(h / w)
    
    if export_path:
        fig.savefig(export_path, dpi=300, bbox_inches="tight")
    
    return fig


def plot_topspeed_rex(vehicle, motor, export_path=None):
    """
    Plots the tractive power at the wheels against the speed, with a charged
    battery (peak and nominal regimes) and with a depleted battery (REX only),
    together with the resistive power on flat road. The top speeds are marked.
    """
    
    i = vehicle.gear_ratio
    R_er = vehicle.tire_effective_radius_rear
    
    speed = np.linspace(1e-6, 160, 1000) # km/h
    rpm = (speed * KMH_TO_MS) * (i / R_er) * RADS_TO_RPM # rpm
    under_redline = rpm <= motor.max_rpm
    
    fig, ax = plt.subplots()
    
    cases = [("peak", "full", "tab:purple", "Charged battery, peak"),
             ("nom", "full", "tab:cyan", "Charged battery, nominal"),
             ("peak", "depleted", "tab:red", "Depleted battery (REX only)")]
    
    for regime, battery, color, label in cases:
        P_w = vehicle.tractive_power(motor, rpm[under_redline], regime, battery) * 1e-3 # kW
        ax.plot(speed[under_redline], P_w, color=color, label=f"Tractive power ({label})")
    
    P_res = total_power(vehicle, speed, 0) * 1e-3 # kW
    ax.plot(speed, P_res, color="black", label="Resistive power (0 % slope)")
    
    # Top speed with a depleted battery (intersection with the resistive power)
    v_power, v_redline, lim = top_speed(vehicle, motor, "peak", "depleted")
    v_max = min(v_power, v_redline)
    P_vmax = np.interp(v_max, speed, P_res)
    ax.scatter(v_max, P_vmax, color="red", zorder=4,
               label=rf"$V_\mathsf{{max}}$ (depleted) = {v_max:.1f} km/h")
    ax.axvline(v_max, color="red", ls="dotted")
    
    # Speed limited by the motor redline (charged battery)
    ax.axvline(v_redline, color="grey", ls="--",
               label=rf"$V_\mathsf{{redline}}$ = {v_redline:.1f} km/h")
    
    ax.set_xlabel("Speed (km/h)")
    ax.set_ylabel("Power (kW)")
    ax.set_xlim(0, speed.max())
    ax.set_ylim(0, 150)
    ax.grid(True)
    
    # Same trick as the other plots to keep the axes size
    w, h = fig.get_size_inches()
    fs = plt.rcParams["legend.fontsize"] - 2
    fig.legend(loc="outside lower center", ncol=2, fontsize=fs)
    fig.get_layout_engine().set(h_pad=0.2)
    ax.set_box_aspect(h / w)
    
    if export_path:
        fig.savefig(export_path, dpi=300, bbox_inches="tight")
    
    return fig


# Function developed with the assistance of Claude Sonnet 5.5
# (Anthropic, 2026).
def plot_max_slopes(data, powers, export_path=None):
    """
    Max slope for different mu and both power regimes
    (this plot code is generated by Claude since it is not the focus of the course
     to handle matplotlib...)
    of course the related computations in the modules are handmade!
    """

    rc = plt.rcParams
    base_fs = float(rc["font.size"])
    tick_fs = float(rc["xtick.labelsize"])
    fs_bar = 0.6 * base_fs
    fs_value = 0.65 * base_fs

    names = {"wet02": "Wet (0.2 mm)", "wet2": "Wet (2 mm)"}
    colors = dict(zip(powers, ["tab:purple", "black"]))

    w_gray = 0.7
    w_thin = 0.08
    label_offset = 0.4
    spacing_minmax = 3.2
    gap_group = 1.6

    def pretty(name):
        return names.get(name, name.replace("_", " ").title())

    ymax = max(
        max(max(a for _, _, adhs in groups for a in adhs), max(trac.values()))
        for trac, groups in data.values()
    ) * 1.15

    n = len(powers)
    gap = (w_gray - n * w_thin) / (n + 1)

    figs = []

    for s, (trac, groups) in data.items():
        fig, ax = plt.subplots()

        x = 0.0
        ticks, tick_labels, group_centers = [], [], []

        for name, values, adhs in groups:
            xs = []
            for j, (mu, adh) in enumerate(zip(values, adhs)):
                ax.bar(x, adh, w_gray, color="lightgray", edgecolor="gray", zorder=2)
                ax.text(x, adh, f"{adh:.1f}%", ha="center", va="bottom",
                        fontsize=fs_value, fontweight="bold", color="dimgray")

                for k, p in enumerate(powers):
                    eff = min(adh, trac[p])
                    lim = "adh" if adh < trac[p] else "trac"
                    c = colors[p]
                    xb = x - w_gray / 2 + gap * (k + 1) + w_thin * (k + 0.5)
                    ax.bar(xb, eff, w_thin, color=c, zorder=3)

                    if k == 0:
                        ax.text(x - w_gray / 2 - label_offset, eff / 2, f"{eff:.1f}%\n({lim})",
                                ha="right", va="center", fontsize=fs_bar,
                                color=c, fontweight="bold", zorder = 10)
                    else:
                        ax.text(x + w_gray / 2 + label_offset, eff / 2, f"{eff:.1f}%\n({lim})",
                                ha="left", va="center", fontsize=fs_bar,
                                color=c, fontweight="bold", zorder = 10)

                mu_txt = rf"$\mu$ = {mu}"
                if len(values) == 1:
                    tick_labels.append(mu_txt)
                else:
                    tick_labels.append(("min" if j == 0 else "max") + "\n" + mu_txt)
                ticks.append(x)
                xs.append(x)
                x += spacing_minmax
            x -= spacing_minmax
            group_centers.append((name, np.mean(xs)))
            x += spacing_minmax + gap_group

        for p in powers:
            ax.axhline(trac[p], color=colors[p], ls="--", zorder=4)

        ax.set_xlim(ticks[0] - 2.0, ticks[-1] + 2.0)
        ax.set_xticks(ticks)
        ax.set_xticklabels(tick_labels)
        
        sec = ax.secondary_xaxis("bottom")
        sec.set_xticks([xc for _, xc in group_centers])
        sec.set_xticklabels([pretty(name) for name, _ in group_centers], fontweight="bold")
        sec.tick_params(length=0, pad=rc["xtick.major.size"] + rc["xtick.major.pad"] + 2.4 * tick_fs)
        sec.spines["bottom"].set_visible(False)

        ax.set_xlabel(" \n ", labelpad=rc["axes.labelpad"])

        ax.set_ylim(0, ymax)
        
        lw = plt.rcParams["lines.linewidth"]
        base = [t for t in ax.get_yticks() if 0 <= t <= ymax]
        ytk = sorted(set(base + list(trac.values())))
        
        is_special = lambda t: np.isclose(t, list(trac.values())).any()
        is_near = lambda t: any(abs(t - v) <= 0.05 * ymax for v in trac.values())
        
        labels = []
        for t in ytk:
            if is_special(t):
                labels.append(f"{t:.1f}")
            elif is_near(t):
                labels.append("")
            else:
                labels.append(f"{t:.1f}")
        
        ax.set_yticks(ytk)
        ax.set_yticklabels(labels)
        
        for tick, t in zip(ax.yaxis.get_major_ticks(), ytk):
            for p, v in trac.items():
                if np.isclose(t, v):
                    tick.label1.set_color(colors[p])
                    tick.label1.set_fontweight("bold")
                    tick.tick1line.set_markeredgecolor(colors[p])
                    tick.tick1line.set_markeredgewidth(lw)

        ax.set_ylabel("Max slope (%)")
        ax.grid(axis="y", alpha=0.3, zorder=0)

        handles = [Patch(facecolor="lightgray", edgecolor="gray",
                         label=r"Max slope limited by adherence $\theta_\mathsf{adh}$")]
        handles += [Patch(facecolor=colors[p], label=rf"Effective max slope $\theta_\mathsf{{max}}$ ({p})")
                    for p in powers]
        handles += [Line2D([0], [0], color=colors[p], ls="--",
                           label=rf"Max slope limited by traction $\theta_\mathsf{{trac}}$ ({p})")
                    for p in powers]
        handles += [Line2D([], [], linestyle="", label="(adh) or (trac) = effective limiting factor")]
        
        fig.legend(handles=handles, loc="outside lower center", ncol=2)
        fig.get_layout_engine().set(h_pad=0.2)

        if export_path:
            path = Path(export_path)
            fig.savefig(path.with_name(f"{path.stem}_{s}kmh{path.suffix}"))

        figs.append(fig)

    plt.show()
    return figs
