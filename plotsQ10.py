#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt

from constants import KMH_TO_MS


def plot_cycle(t, speed, P_bat, soc, fuel, i_cell, mode, infeasible, title):
    """
    Plot the results of simulate_cycle against the distance travelled (km).
    t is in s, speed in km/h and P_bat in W (before the REX contribution).
    """

    # Distance (km) at each time instant
    dist = 0.5 * (speed[:-1] + speed[1:]) * KMH_TO_MS * np.diff(t) * 1e-3
    x = np.concatenate(([0], np.cumsum(dist))) # km
    mode_num = np.select([mode == "off", mode == "bsfc"], [0, 1], 2)

    fig, ax = plt.subplots(5, 1, sharex=True, figsize=(10, 10))

    fig.suptitle(title)
    ax[0].plot(x, P_bat * 1e-3)
    ax[0].set_ylabel("P_bat (kW)")

    ax[1].plot(x, soc)
    ax[1].set_ylabel("SOC (-)")

    ax[2].plot(x, fuel)
    ax[2].set_ylabel("Fuel (L)")

    ax[3].plot(x, i_cell)
    ax[3].set_ylabel("i_cell (A)")

    ax[4].step(x, mode_num, where="post")
    ax[4].plot(x[infeasible], mode_num[infeasible], "rx", label="infeasible")
    ax[4].set_yticks([0, 1, 2], ["off", "bsfc", "full"])
    ax[4].set_ylabel("REX mode")
    ax[4].set_xlabel("Distance (km)")
    ax[4].legend()

    for a in ax:
        a.grid()

    return fig
