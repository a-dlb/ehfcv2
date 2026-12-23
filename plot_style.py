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
        "lines.markersize": 20,
        
        }
        
    elif style == "2fig":

        style_dict = {

        "font.family": "sans-serif",
        "font.sans-serif": "Tahoma",
        "mathtext.fontset": "dejavuserif",
        "xtick.labelsize": 24,
        "ytick.labelsize": 24,
        "xtick.major.pad": 12,
        "ytick.major.pad": 12,
        "font.size": 28,
        "figure.figsize": (24, 14),
        "lines.linewidth": 4,
        "axes.labelpad": 12,
        "savefig.format": "pdf",
        "grid.linewidth": 0.8,
        "xtick.major.size": 8,
        "ytick.major.size": 8,
        "legend.fontsize": 24,
        "legend.title_fontsize": 26,
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.wspace": 0.08,
        "figure.constrained_layout.hspace": 0.04,
        "lines.markersize": 5,
        "axes.grid": True,

        }
        
    elif style == "cycle":

        style_dict = {

        "font.family": "sans-serif",
        "font.sans-serif": "Tahoma",
        "mathtext.fontset": "dejavuserif",
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "xtick.major.pad": 8,
        "ytick.major.pad": 8,
        "font.size": 18,
        "figure.figsize": (16, 19),
        "lines.linewidth": 1.5,
        "axes.labelpad": 10,
        "savefig.format": 'pdf',
        "grid.linewidth": 0.6,
        "xtick.major.size": 6,
        "ytick.major.size": 6,
        "legend.fontsize": 14,
        "figure.constrained_layout.use": True,
        "lines.markersize": 7,
        "axes.grid": True,

        }
    
    # other style dictionnary for the max slope bar chart otherwise it's crappy
    elif style == "maxslope":
    
        style_dict = get_style("default")
        style_dict.update({

        "xtick.labelsize": 25,
        "ytick.labelsize": 25,
        "xtick.major.pad": 8,
        "ytick.major.pad": 8,
        "font.size": 28,
        "figure.figsize": (22, 12),
        "lines.linewidth": 4,
        "axes.labelpad": 10,
        "legend.fontsize": 30,

        })
    
    return style_dict