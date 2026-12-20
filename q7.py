#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec 20 15:54:20 2026

@author: antoinedlbck
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from engine import Engine
from plotsQ7 import plotREXCurves, plotApprox
from plot_style import get_style

VERBOSE = True
PLOT = True
EXPORT = False

if EXPORT:
    os.make_dir("Graphs", exist_ok=True)

# Instantiate the Engine class for the REX
REX = Engine()

# Import the reference data to fit the best approximation
data_C = np.loadtxt("REX/Torque.csv", delimiter=";")
data_P = np.loadtxt("REX/Power.csv", delimiter=";")

# Make a dictionary {"quantity": (rpm, ref)}
# (where ref = power (W) or torque (Nm))
data = {
        "power": (data_P[:, 0], data_P[:, 1]),
        "torque": (data_C[:, 0], data_C[:, 1]),
        }

# Tuples with the different approximation types and error types
approxs = ("power", "order3", "order4")
errtypes = ("LS", "minmax")

# Get the values of N_2 (and corresponding error functions err, grid, errs; see
# the Engine dataclass for details), for every quantity, approx and errtype.
# Make a dictionary results key = (quantity, errtype, approx), 
#                           value = dict with N_2 and err (floats) 
#                           and grid and errs (arrays).
# Make a dictionary best key = (quantity, errtype)
#                        value = best_approx (string)
results = {}
best = {}

# For every quantity (power or torque)
for quantity, (ref_rpm, ref) in data.items():
    
    # For each errtype, we search for the best approximation (minimum error)
    for errtype in errtypes:

        # Initialize best_err (must be > every err in the loop, so np.inf)
        best_err = np.inf
        # Initialize best_approx (None, replaced by a string in the loop)
        best_approx = None
        
        # For every approx, get and store the results
        for approx in approxs:
            N_2, err, grid, errs = REX.fit_N2(
                ref_rpm,
                ref,
                approx=approx,
                errtype=errtype,
                quantity=quantity,
            )

            results[(quantity, errtype, approx)] = {
                "N_2": N_2,
                "err": err,
                "grid": grid,
                "errs": errs,
            }

            # If the current approx is better (lower err), set as best
            if err < best_err:
                best_err = err
                best_approx = approx

        # Store the best approach for a given quantity and error type
        best[(quantity, errtype)] = best_approx
        
        
# Based on the analysis of the curves detailed in the report,
# the chosen approximation is the power approximation based on the ref. torque
# and with the LS error. Hence, we set the engine N_2 accordingly.
REX.N_2 = results[("torque", "LS", "power")]["N_2"]


if VERBOSE:
    print("Best approximations \n")

    units = {"power": "W", "torque": "Nm"}

    for quantity in data:
        for errtype in errtypes:
            approx = best[(quantity, errtype)]
            N_2 = results[(quantity, errtype, approx)]["N_2"]
            err = results[(quantity, errtype, approx)]["err"]
            print(
                f"  {quantity} ({errtype}): {approx}, "
                f"N_2 = {N_2:.1f} rpm, error = {err:.4g} {units[quantity]}"
            )

if PLOT:
    
    with plt.rc_context(get_style()):
        
        fig1 = plotREXCurves(REX, data, approx="power")

        for approx in approxs:
            
            for shown in ("power", "torque"):
                fig = plotApprox(REX, results, data, approx, shown)

            if EXPORT:
                fig.savefig(f"Graphs/REX_{approx}_{shown}.pdf", dpi=300)
    
    if EXPORT:
        fig1.savefig("Graphs/REX_curves.pdf", dpi=300)
        

# if __name__ == "__main__":
#     main(VERBOSE, PLOT, EXPORT)