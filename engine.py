#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec 20 14:58:40 2026

@author: antoinedlbck
"""

import numpy as np
from scipy.optimize import minimize_scalar

from dataclasses import dataclass, replace
from constants import RPM_TO_RADS, RADS_TO_RPM

@dataclass
class Engine:
    
    P_1: float = 28e3 # W (peak power)
    N_1: float = 5000 # rpm (rpm at peak power)
    C_2: float = 56 # Nm (peak torque)
    N_2: float = 4500 # rpm (rpm at peak torque)
    N_min: float = 2000 # rpm (stall line, from BMW doc.)
    N_max: float = 5000 # rpm (redline, from Bricknell, BMW doc. and the statement)
    i_gen: float = 2.0 # - (reduction ratio of the generator, from statement)
    N_bsfc: float = 3000 # rpm (minimal bsfc zone, see the bsfc map)
    
    # Golverk coefficients of the bsfc (g/kWh) map (from the statement)
    bsfc_Golverk: tuple = (
        +4.726e2,
        -5.426e-2,
        -7.736e0,
        +9.845e-6,
        +1.308e-4,
        +9.346e-2,
        )
    
    # Golverk coefficients of the efficiency map (from the statement)
    gen_Golverk: tuple = (
        +9.071e-1,
        +1.358e-5,
        +1.149e-3,
        -3.662e-9,
        +6.036e-7,
        -6.612e-5,
        +1.734e-13,
        -1.434e-11,
        -3.817e-9,
        +5.683e-7,
        )
    
    @property
    def P_2(self):
        return self.C_2 * self.N_2 * RPM_TO_RADS
    
    @property
    def omega_1(self):
        return self.N_1 * RPM_TO_RADS        
        
    @property
    def omega_2(self):
        return self.N_2 * RPM_TO_RADS
    
    def _check_rpm(self, rpm):
        
        # Copies the rpm tab in place to replace the 0 values by a small value
        rpm = np.array(rpm, dtype=float)
        
        # Raise error if redline is exceeded
        if np.any(rpm > self.N_max):
            raise ValueError(f"rpm can't exceed N_max = {self.N_max} rpm")
        
        # Return the rpm tab with the zeros replaced as 1e-12 (does NOT modify
        # the rpm tab in place).
        return np.where(rpm == 0, 1e-12, rpm)
        
    def _power_approx(self):
        """
        Generates the coefficients a, b of the power approximation of the power
        curve: P(omega) = P_1 - a.|omega - omega_1|^b

        Returns
        -------
        a : float
            Multiplicative parameter.
        b : float
            Exponential parameter.
        """
        
        # Source: Duysinx (slides of Perfo. & Dyna. of Vehicles, chap. 2)
        omega_1 = self.omega_1
        omega_2 = self.omega_2
        P_1 = self.P_1
        P_2 = self.P_2
        
        b = ((omega_1/omega_2) - 1)/((P_1/P_2)-1)
        a = (P_1 - P_2)/((np.abs(omega_1 - omega_2))**b)
        
        return a, b
    
    def _order3_approx(self):
        """
        Generates the coefficients a_0, a_1, a_2, a_3 of the order 3 polynomial
        approximation of the power curve: P(omega) = P_1 (a_O + a_1 k + a_2 k^2
                                                          + a_3 k^3)
        where k = (omega/omega_1).

        Returns
        -------
        np.ndarray (float)
            Vector (a_0, a_1, a_2, a_3)
        """
        
        # Source: Duysinx (slides of Perfo. & Dyna. of Vehicles, chap. 2)
        omega_1 = self.omega_1
        omega_2 = self.omega_2
        P_1 = self.P_1
        P_2 = self.P_2
        
        A = np.array([[1,0,0,0],
                      [0,1,1,1],
                      [0,omega_2/omega_1,(omega_2/omega_1)**2, (omega_2/omega_1)**3],
                      [0,0,1,2*omega_2/omega_1]])
        
        b = np.array((0,1,P_2/P_1, 0))
        x = np.linalg.solve(A,b)
        
        return x
    
    def _order4_approx(self):
        """
        Generates the coefficients a_0, a_1, a_2, a_3, a_4 of the order 4 
        polynomial approximation of the power curve: 
            P(omega) = P_1 (a_O + a_1 k + a_2 k^2 + a_3 k^3 + a_4 k^4),
        where k = (omega/omega_1).

        Returns
        -------
        np.ndarray (float)
            Vector (a_0, a_1, a_2, a_3, a4)
        """
        
        # Source: Duysinx (slides of Perfo. & Dyna. of Vehicles, chap. 2)
        omega_1 = self.omega_1
        omega_2 = self.omega_2
        P_1 = self.P_1
        P_2 = self.P_2
        
        A = np.array([[1,0,0,0,0],
                      [0,1,1,1,1],
                      [0,1,2,3,4],
                      [0,omega_2/omega_1,(omega_2/omega_1)**2, 
                       (omega_2/omega_1)**3, (omega_2/omega_1)**4],
                      [0,0,1,2*omega_2/omega_1, 3*(omega_2/omega_1)**2]])
        
        b = np.array((0,1,0,P_2/P_1, 0))
        x = np.linalg.solve(A,b)
        return x
    
    
    def _error(self, rpm, ref, approx, errtype, quantity):
        """
        Computes the error between a given approximation and an array of 
        reference values (either on the power or the torque, ref must be
                          given accordingly).

        Parameters
        ----------
        rpm : float or np.ndarray(float)
            Engine rotation speed (rpm).
        ref : float or np.ndarray(float)
            Value(s) of the power (W) or torque (Nm) expected by the reference
            for the given rpm value(s). 
        approx : string
            Approximation to use to construct the power
            curve. Either "power", "order3" or "order4".
        errtype : string
            Error norm type: either "LS" (least-squares error) or "minmax"
            (maximum error).
        quantity : string
            Quantity corresponding to ref: either "power" or "torque".

        Returns
        -------
        float or np.ndarray()
            Error values of the given type at the given rpm values,
            corresponding to power difference (W) or torque difference (Nm),
            depending on the specified values.
        """
        
        if quantity == "power":
            model = self.power(rpm, approx)
            
        elif quantity == "torque":
            model = self.torque(rpm, approx)
            
        else:
            raise ValueError(f"quantity must be 'power' or 'torque', not {quantity}")

        res = model - ref

        # Least-square error
        if errtype == "LS":
            return np.sqrt(np.mean(res ** 2))
        
        # Maximum error
        elif errtype == "minmax":
            return np.max(np.abs(res)) 
        
        else:
            raise ValueError(f"errtype must be 'LS' or 'minmax', not {errtype}")
            
            
    def fit_N2(self, ref_rpm, ref, approx="power", errtype="LS", quantity="power", n_grid=200):
        """
        Finds the N_2 that minimizes a given error type between a reference 
        curve (power or torque), for a given power curve approximation.

        Parameters
        ----------
        ref_rpm : float or np.ndarray (float)
            Engine rotation speed values in the reference curve.
        ref : float or np.ndarray (float)
            Value(s) of the power (W) or torque (Nm) expected by the reference
            for the given rpm value(s). 
        approx : string, optional
            Approximation to use to construct the power
            curve. Either "power", "order3" or "order4". The default is "power".
        errtype : string, optional
            Error norm type: either "LS" (least-squares error) or "minmax"
            (maximum error). Default is "LS".
        quantity : string, optional
            Quantity corresponding to ref: either "power" or "torque".
            Default is "power".
        n_grid : int, optional
            Number of grid points for the first, rough error computation.
            The function finds the local zone where the optimization is
            performed based on where the minimum error is localized among
            n_grid values. 
            The default is 200.

        Returns
        -------
        float
            Optimal N_2 value (minimizing the error).
        float
            Corresponding error (either in power (W) or in torque (Nm)).
        float or np.ndarray (float)
            rpm values at which the rough error computation is conducted.
        float or np.ndarray (float)
            Corresponding error values over the n_grid (allows to show the
                                                        function topology).
        """
        
        # Compute the approximations at the same rpm as in the reference
        rpm = ref_rpm # rpm
    
        # Define the objective function for minimize_scalar: error(N_2)
        def objective(N_2):
            # replace() allows to modify N_2 by making a copy of the object,
            # otherwise we would modify the instance
            return replace(self, N_2=N_2)._error(rpm, ref, approx, errtype, quantity)
    
        # Define the lowest and highest rpm to consider as possible N_2 values
        lo = self.N_min # rpm
        
        # The highest rpm is either N_1 (cannot have N_2 = N_1)
        # or imposed by the condition that P_2 ≤ P_1, i.e. the torque must
        # become maximal before the power; by definition, P_1 is the max. power
        # so P_2 > P_1 would not make sense. 
        # P_2 = C_2 x omega_2 = P_1 in the limit case so the hi bound is
        # N_2 = omega_2 * RADS_TO_RPM = P_1 / C_2 * RADS_TO_RPM.
        # The 0.999 factor is to avoid the exact equality which would give
        # divisions by zero in the approximations.
        hi = min(self.N_1, (self.P_1 / self.C_2) * RADS_TO_RPM) * 0.999 # rpm
    
        # Rough global minimum computation: make a discretized error(N_2) fun.,
        # and find the minimum value over the given array.
        # This allows to find the zone corresponding to the global minimum,
        # hence avoid the algorithm converging to a local minimum.
        grid = np.linspace(lo, hi, n_grid)
        errs = np.array([objective(n) for n in grid])
        i = np.argmin(errs)
    
        # Find the minimum more precisely in the (a,b) zone.
        a = grid[max(i - 1, 0)]
        b = grid[min(i + 1, n_grid - 1)]
        res = minimize_scalar(objective, bounds=(a, b), method="bounded")
    
        return res.x, res.fun, grid, errs
    
    
    def power(self, rpm, approx="power"):
        """
        Power of the engine at a given (set of) rpm, depending on a chosen
        approximation.

        Parameters
        ----------
        rpm : float or np.ndarray (float)
            The engine rotation speed (rpm).
        approx : string, optional
            Approximation to use to construct the power
            curve. Either "power", "order3" or "order4". The default is "power".

        Returns
        -------
        float or np.ndarray (float)
            The engine power in W.
        """
        
        rpm = self._check_rpm(rpm)
        omega = rpm * RPM_TO_RADS
        
        if approx == "power":
            a, b = self._power_approx()
            P = self.P_1 - a * np.abs(omega - self.omega_1) ** b
            return P
            
        elif approx == "order3":
            a0, a1, a2, a3 = self._order3_approx()
            k = omega/self.omega_1
            P = self.P_1 * (a0 + a1 * k + a2 * (k ** 2) + a3 * (k ** 3))
            return P
            
        elif approx == "order4":
            a0, a1, a2, a3, a4 = self._order4_approx()
            k = omega/self.omega_1
            P = self.P_1 * (a0 + a1 * k + a2 * (k ** 2) 
                            + a3 * (k ** 3) + a4 * (k ** 4))
            return P
        
        else:
            raise ValueError(f"approx must be either 'power', 'order3' or 'order4', not {approx}")
    
    
    def torque(self, rpm, approx="power"):
        """
        Torque of the engine at a given (set of) rpm, depending on a chosen
        approximation (of the power curve).

        Parameters
        ----------
        rpm : float or np.ndarray (float)
            The engine rotation speed (rpm).
        approx : string, optional
            Approximation to use to construct the power
            curve. Either "power", "order3" or "order4". The default is "power".

        Returns
        -------
        float or np.nadarray (float)
            The engine torque in Nm.
        """
                
        rpm = self._check_rpm(rpm)
        omega = rpm * RPM_TO_RADS
        
        P = self.power(rpm, approx)
        C = P/omega
            
        return C
    
    
    def eta_generator(self, N, C):
        """
        Computes the generator efficiency from the Golverk approx. of its map.

        Parameters
        ----------
        N : float or np.ndarray (float)
            Generator rotation speed.
        C : float
            Generator torque.

        Returns
        -------
        float or np.ndarray (float)
            Generator efficiency.
        """
        
        # Coefficients C_0 to C_9
        a = self.gen_Golverk
        
        # Polynomial of order 3 (see the statement)
        eta = (
            a[0] + a[1] * N + a[2] * C + a[3] * N**2 + a[4] * N * C 
               + a[5] * C**2 + a[6] * N**3 + a[7] * N**2 * C + a[8] * N * C**2 
               + a[9] * C**3
               )
        
        return eta
    
    
    def bsfc(self, N, C):
        """
        Computes the engine bsfc from the Golverk approx. of its map.

        Parameters
        ----------
        N : float or np.ndarray (float)
            Generator rotation speed.
        C : float
            Generator torque.

        Returns
        -------
        float or np.ndarray (float)
            Engine bsfc (g/kWh).
        """
        
        # Coefficients C_0 to C_5
        a = self.bsfc_Golverk
        
        # Polynomial of order 2 (see the statement)
        bsfc = (
            a[0] + a[1] * N + a[2] * C + a[3] * N**2 + a[4] * N * C + a[5] * C**2
            )
        
        return bsfc
    
    
    def P_elec_max(self, approx="power"):
        """
        Computes the maximum power that is delivered from the REX to the
        battery.

        Parameters
        ----------
        approx : string, optional
            Approximation used to compute the torque corresponding to P_max. 
            The default is "power".

        Returns
        -------
        float
            Maximum power delivered by the generator to the battery (W).
        """
        
        i_gen = self.i_gen
        
        # Torque of the REX at max. power
        C = self.torque(self.N_1, approx)
        
        # P_elec_max = P_1 * eta_gen (N, T) where N = N_1 * i_gen, T = C / i_gen
        return self.P_1 * self.eta_generator(self.N_1 * i_gen, C / i_gen)
    
    
    def P_elec_bsfc(self, approx="power"):
        """
        Computes the power that is delivered from the REX to the battery at
        optimal (lowest) bsfc, set by self.N_bsfc. 

        Parameters
        ----------
        approx : string, optional
            Approximation used to compute the torque corresponding to P_max. 
            The default is "power".

        Returns
        -------
        float
            Power at lowest bsfc delivered by the generator to the battery (W).
        """
        
        i_gen = self.i_gen
        N = self.N_bsfc
        
        # Torque of the REX at N_bsfc
        C = self.torque(self.N_bsfc, approx)
        
        # Power of the REX at N_bsfc
        P = self.power(self.N_bsfc, approx)
        
        # P_elec_bsfc = P * eta_gen (N, T) where N = N_bsfc * i_gen, T = C / i_gen
        return P * self.eta_generator(N * i_gen, C / i_gen)        
        