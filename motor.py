#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Oct 29 13:59:44 2026

@author: antoinedlbck
"""

import numpy as np
from dataclasses import dataclass
from constants import RPM_TO_RADS

@dataclass(frozen=True)
class Motor:
    
    power_peak: float = 125e3           # W
    power_nominal: float = 75e3         # W
    torque_peak: float = 250            # Nm
    max_rpm: float = 11400              # rpm
    rotor_mass: float = 14.2            # kg
    rotor_rad_ext: float = 178.6e-3/2   # m 
    rotor_rad_int: float = 130e-3/2     # m
    rotor_inertia: float = 69138e-6     # kg.m^2 
    eff_coeffs: tuple = (8.079e-1,      # C0..C5 of the efficiency map  
                         1.827e-5,      # 1/rpm
                         6.760e-4,      # 1/Nm
                         -1.087e-9,     # 1/rpm^2
                         2.434e-9,      # 1/rpm/Nm
                         -1.864e-6)     # 1/Nm^2
    
    # REX (since it's another object, must use default_factory to initialize)
    rex: Engine = field(default_factory=Engine)
    
    @property
    def overcharging_factor(self):
        """ Overcharging factor (peak_power / nominal_power) (-) """
        return self.power_peak/self.power_nominal
    
    @property
    def base_speed_rad(self):
        """ Base speed (rad/s) """
        return self.power_peak / self.torque_peak
    
    @property
    def base_speed_rpm(self):
        """ Base speed (rpm) """
        return self.base_speed_rad * 60 / (2 * np.pi)
    
    @property
    def rotor_inertia_cylinder(self):
        """ Inertia of the rotor if it was a full cylinder (kg.m^2) """
        return 1/2 * self.rotor_mass * (self.rotor_rad_ext ** 2)
    
    @property
    def rotor_inertia_hollow(self):
        """ Inertia of the rotor if it was a hollow cylinder (kg.m^2) """
        return 1/2 * self.rotor_mass * (self.rotor_rad_ext ** 2 +  self.rotor_rad_int ** 2)
    
    def _check_rpm(self, rpm):
        
        # Copies the rpm tab in place to replace the 0 values by a small value
        rpm = np.array(rpm, dtype=float)
        
        # Raise error if redline is exceeded
        if np.any(rpm > self.max_rpm):
            raise ValueError(f"rpm can't exceed max_rpm = {self.max_rpm} rpm")
        
        # Return the rpm tab with the zeros replaced as 1e-12 (does NOT modify
        # the rpm tab in place).
        return np.where(rpm == 0, 1e-12, rpm)
    
    def torque(self, rpm, regime="peak", battery="full"):
        """ 
        Takes an array of rpm and returns an array of the corresponding torque values
        In:
          rpm (np.array) : motor rotation speed in rpm (< max_rpm)
          regime (string, optional): "peak" or "nom", default is "peak"
          battery (string, optional): "full" or "depleted", default is "full"
    
        Out:
              (np.array) : motor torque in Nm
        """
        
        rpm = self._check_rpm(rpm)
        
        rpm_base = self.base_speed_rpm
        torque_peak = self.torque_peak
        power_peak = self.power_peak
        
        omega = rpm * RPM_TO_RADS
        
        torque = np.where(rpm <= rpm_base, torque_peak, power_peak/omega)
        
        if regime == "nom":
            torque = torque / self.overcharging_factor
            
        elif regime != "peak":
            raise ValueError(f"power must be 'peak' or 'nom', not '{power}'")
            
        if battery == "depleted":
            torque = np.minimum(torque, self.rex.P_elec_max() / omega)
            
        elif battery != "full":
            raise ValueError(f"battery must be 'full' or 'depleted', not '{battery}'")
        
        return torque
    
    def power(self, rpm, regime="peak", battery="full"):
        """ 
        Takes an array of rpm and returns an array of the corresponding power values
        In:
          rpm (np.array) : motor rotation speed in rpm (< max_rpm)
          regime (string, optional): "peak" or "nom", default is "peak"
          battery (string, optional): "full" or "depleted", default is "full"
    
        Out:
              (np.array) : motor power in W
        """
        
        rpm = self._check_rpm(rpm)
        
        rpm_base = self.base_speed_rpm
        torque_peak = self.torque_peak
        power_peak = self.power_peak
        
        omega = rpm * RPM_TO_RADS
        
        power = np.where(rpm <= rpm_base, torque_peak * omega, power_peak)
        
        if regime == "nom":
            power = power / self.overcharging_factor
            
        elif regime != "peak":
            raise ValueError(f"regime must be 'peak' or 'nom', not '{regime}'")
            
        if battery == "depleted":
            power = np.minimum(power, self.rex.P_elec_max())
            
        elif battery != "full":
            raise ValueError(f"battery must be 'full' or 'depleted', not '{battery}'")
        
        return power