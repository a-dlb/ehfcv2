#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec 20 17:11:53 2026

@author: antoinedlbck
"""

import numpy as np

data_C = np.loadtxt("REX/Torque.csv", delimiter=",")
data_P = np.loadtxt("REX/Power.csv", delimiter=",")

ref_rpm_C = data_C[:,0] # rpm
ref_C = data_C[:,1] # Nm

ref_rpm_P = data_P[:,0 # rpm
ref_P = data_P[:,1] # Nm


