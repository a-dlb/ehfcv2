#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Oct 29 15:13:46 2026

@author: antoinedlbck
"""

def get_style(style="default"):
    
    if style == "default":
        
        style_dict = {
            
        "font.family": "sans-serif", 
        "font.sans-serif": "Tahoma",
        "mathtext.fontset": "dejavuserif",
        "xtick.labelsize": 30,  
        "ytick.labelsize": 30,
        "xtick.major.pad": 20,
        "ytick.major.pad": 20,
        'font.size': 35,
        "figure.figsize": (15, 12),
        "lines.linewidth": 6,
        "axes.labelpad": 15,
        "savefig.format": 'pdf',
        "grid.linewidth": 1,
        "xtick.major.size": 10,
        "ytick.major.size": 10,
        "legend.fontsize": 26,
        "figure.constrained_layout.use": True,
        "lines.markersize": 5,
        "axes.grid": True,
        
        }
    
    return style_dict