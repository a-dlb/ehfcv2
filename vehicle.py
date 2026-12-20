#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Oct 29 13:32:41 2026

@author: antoinedlbck
"""

from constants import G, INCH_TO_M, GEAR_PAIR_EFF, RPM_TO_RADS
from dataclasses import dataclass
import numpy as np
from engine import Engine

# Dataclass for the vehicle, with frozen=True so it can't be changed
# after being declared

@dataclass(frozen=True)
class Vehicle:
    
    vehicle_mass: float = 1390                   # kg
    driver_mass: float = 75                      # kg
    fr_ratio: tuple = (0.44, 0.56)               # - (front, rear) (%)
    tire_width: float = 155e-3                   # m
    tire_aspect_ratio: float = 0.70              # -
    tire_stiffness: float = 160e3                # N/m
    tire_rimsize: float = 19                     # inches
    transmission_eff: float = GEAR_PAIR_EFF ** 2 # -
    gear_ratio: float = 9.665                    # - 
    tire_rr_f0: float = 0.008                    # - 
    tire_rr_f2: float = 0.4e-7                   # (km/h)^-2 
    C_x: float = 0.30                            # -
    frontal_area: float = 2.38                   # m^2 
    wheelbase: float = 2.570                     # m
    height_CG: float = 0.47                      # m
    max_speed: float = 150                       # km/h
    
    
    @property
    def total_mass(self):
        """ Total mass (kg) """
        return self.vehicle_mass + self.driver_mass
    
    @property
    def vertical_force_front(self):
        """ Vertical force on a front tire (N) """
        return self.fr_ratio[0] * self.total_mass * G / 2 
    
    @property
    def vertical_force_rear(self):
        """ Vertical force on a rear tire (N) """
        return self.fr_ratio[1] * self.total_mass * G / 2 
    
    @property
    def tire_unloaded_radius(self):
        """ Unloaded tire radius (m) """
        return 1/2 * (self.tire_rimsize * INCH_TO_M 
                      + 2 * self.tire_width * self.tire_aspect_ratio)
    
    @property
    def tire_effective_radius_front(self):
        """Effective front tire radius (m) """
        
        R_u = self.tire_unloaded_radius
        F_zf = self.vertical_force_front
        k_z = self.tire_stiffness
        
        return R_u - F_zf/(3 * k_z)
    
    @property
    def tire_effective_radius_rear(self):
        """Effective rear tire radius (m) """        
        R_u = self.tire_unloaded_radius
        F_zr = self.vertical_force_rear
        k_z = self.tire_stiffness
        
        return R_u - F_zr/(3 * k_z)
    
    @property
    def b(self):
        """Distance between front of the car and CG (m) """
        return self.wheelbase * self.fr_ratio[1]
    
    @property
    def c(self):
        """Distance between CG and back of the car (m) """
        return self.wheelbase * self.fr_ratio[0]
    
    def gamma(self, motor):
        """ Gamma = ratio between effective mass and empty vehicle mass (-) """
        
        R_e = self.tire_effective_radius_rear
        m = self.vehicle_mass
        J_m = motor.rotor_inertia
        gamma = 1.04 + (J_m/(m * (R_e ** 2))) * (self.gear_ratio ** 2)
        
        return gamma
    
    def total_effective_mass(self, motor):
        """ Total effective mass (m_e + m_d) (kg) """
        
        gamma = self.gamma(motor)
        m = self.vehicle_mass
        m_e = gamma * m
        m_d = self.driver_mass
        
        return m_e + m_d
    
    def _check_rpm(self, rpm):
        
        # Copies the rpm tab in place to replace the 0 values by a small value
        rpm = np.array(rpm, dtype=float)
        
        # Return the rpm tab with the zeros replaced as 1e-12 (does NOT modify
        # the rpm tab in place).
        return np.where(rpm == 0, 1e-12, rpm)
    
    def tractive_force(self, motor, rpm, regime="peak", battery="full"):
        """
        Takes an array of rpm and returns an array of the corresponding tractive force values
        
        In:
          rpm (np.array) : motor rotation speed in rpm (< max_rpm)
          motor (class Motor): specific motor to pass to the method
          regime (string, optional): "peak" or "nom", default is "peak"
          battery (string, optional): "full" or "depleted", default is "full"
        
        Out:
              (np.array) : tractive force in N 
        """
        
        rpm = self._check_rpm(rpm)
        
        C_mot = motor.torque(rpm, regime, battery)
        
        return (self.transmission_eff * C_mot 
                * self.gear_ratio / self.tire_effective_radius_rear)
    
    def tractive_power(self, motor, rpm, regime="peak", battery="full"):
        """
        Takes an array of rpm and returns an array of the corresponding tractive power values
        
        In:
          rpm (np.array) : motor rotation speed in rpm (< max_rpm)
          motor (class Motor): specific motor to pass to the method
          regime (string, optional): "peak" or "nom", default is "peak"
          battery (string, optional): "full" or "depleted", default is "full"
        
        Out:
              (np.array) : tractive power in W
        """
        
        rpm = self._check_rpm(rpm)
        
        F_t = self.tractive_force(motor, rpm, regime, battery)
        R_er = self.tire_effective_radius_rear
        gear_ratio = self.gear_ratio
        omega = rpm * RPM_TO_RADS
        
        return F_t * omega * R_er / gear_ratio