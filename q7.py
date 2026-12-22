#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec 20 15:54:20 2026

@author: antoinedlbck
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import replace

from engine import Engine
from plotsQ7 import plotREXCurves, plotApprox, plotBSFC, plotGeneratorEfficiency
from plot_style import get_style

VERBOSE = True
PLOT = True
EXPORT = False

def main(VERBOSE, PLOT, EXPORT):

    if EXPORT:
        os.makedirs("Graphs", exist_ok=True)
    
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
    
    if PLOT:
        
        with plt.rc_context(get_style()):
            
            for approx in approxs:
                
                fig, legend = plotREXCurves(REX, data, approx, separate_legend=True)
                plt.show(fig)
                
                if EXPORT:
                    fig.savefig(f"Graphs/PC_nul_{approx}.pdf", dpi=300, bbox_inches="tight")
            
            if EXPORT:
                legend.savefig("Graphs/PC_nul_legend.pdf", dpi=300, bbox_inches="tight")
    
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
    
    if VERBOSE:
    
        units = {"power": "W", "torque": "Nm"}
        
        print(5 * "=" + " Parameters per approx. " + 5 * "=" + "\n")
    
        # Print the parameters for every approx
        for approx in approxs:
            print(f"  {approx}")
    
            # and every error norm
            for quantity in data:
                for errtype in errtypes:
                    
                    # Obtain the parameters by using replace to use the methods
                    # from the Engine class without rewriting the REX instance
                    # (same idea as in fit_N2 itself actually)
                    N_2 = results[(quantity, errtype, approx)]["N_2"]
                    eng = replace(REX, N_2=N_2)
    
                    # Powewr approximation
                    if approx == "power":
                        a, b = eng._power_approx()
                        params = f"a = {a:.4g}, b = {b:.4g}"
                    
                    # Polynomial approximations
                    else:
                        if approx == "order3":
                            coeffs = eng._order3_approx()
                        elif approx == "order4":
                            coeffs = eng._order4_approx()
                        
                        # Join to get the full string because we have either
                        # 4 or 5 parameters (could have written two different
                        # strings but this makes my CS student friend happy)
                        params = ", ".join(
                            f"a_{i} = {a:.4g}" for i, a in enumerate(coeffs)
                        )

                    print(
                        f"    {quantity} ({errtype}): "
                        f"N_2 = {N_2:.1f} rpm, {params}"
                    )
            
        # Print the best approx. type per error norm.
        print("\n" + 5 * "=" + " Best approx. (per error norm) " + 5 * "=" + "\n")
    
        for quantity in data:
            for errtype in errtypes:
                approx = best[(quantity, errtype)]
                N_2 = results[(quantity, errtype, approx)]["N_2"]
                err = results[(quantity, errtype, approx)]["err"]
                print(
                    f"  {quantity} ({errtype}): {approx}, "
                    f"N_2 = {N_2:.1f} rpm, error = {err:.4g} {units[quantity]}"
                )
                
            
    # Based on the analysis of the curves detailed in the report,
    # the chosen approximation is the power approximation based on the ref. torque
    # and with the LS error. Hence, we set the engine N_2 accordingly.
    REX.N_2 = results[("torque", "LS", "power")]["N_2"]
    
    # Print the electrical power supplied by the REX through the generator for Q8. 
    if VERBOSE:
        print("\n" + 5 * "=" + " REX generated electrical power (mode) " + 5 * "=" + "\n")
        print(f"P_REX_elec (BSFC) = {REX.P_elec_bsfc():.1f} W")
        print(f"P_REX_elec (max) = {REX.P_elec_max():.1f} W")
    
    if PLOT:
        
        with plt.rc_context(get_style()):
            
            fig1 = plotREXCurves(REX, data, approx="power")
            fig2 = plotBSFC(REX)
            fig3 = plotGeneratorEfficiency(REX)
    
            plt.show()
    
            for approx in approxs:
                
                for shown in ("power", "torque"):
                    fig, legend = plotApprox(REX, results, data, approx, shown)
    
                    if EXPORT:
                        fig.savefig(f"Graphs/REX_{approx}_{shown}.pdf", dpi=300, bbox_inches="tight")
                        
                if EXPORT:
                    legend.savefig(
                        f"Graphs/REX_{approx}_legend.pdf", dpi=300, bbox_inches="tight"
                        )
                    
            if EXPORT:
                fig1.savefig("Graphs/REX_curves.pdf", dpi=300, bbox_inches="tight")
                fig2.savefig("Graphs/REX_BSFC.pdf", dpi=300, bbox_inches="tight")
                fig3.savefig("Graphs/REX_gen_eta.pdf", dpi=300, bbox_inches="tight")
        

if __name__ == "__main__":
    main(VERBOSE, PLOT, EXPORT)