//! Cubic equations of state (SRK, PR) and their universal constants.
//!
//! [`CubicModel`] tags fitted parameters (alpha parameters, volume translations, and
//! CPA parameters) with the equation of state they were determined for, so their
//! compatibility with the chosen model can be checked.
//! It also computes the model's universal critical constants.
use serde::{Deserialize, Serialize};
use std::f64::consts::SQRT_2;
use std::fmt;

/// The cubic equation of state variant.
///
/// Besides selecting the equation of state, this is used to declare
/// for which model fitted parameters are valid.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum CubicModel {
    /// Soave-Redlich-Kwong
    Srk,
    /// Peng-Robinson
    Pr,
}

impl fmt::Display for CubicModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Srk => write!(f, "SRK"),
            Self::Pr => write!(f, "PR"),
        }
    }
}

impl CubicModel {
    /// The universal parameters $(\delta_1, \delta_2)$ of the model.
    pub fn delta(self) -> (f64, f64) {
        match self {
            Self::Srk => (1.0, 0.0),
            Self::Pr => (1.0 + SQRT_2, 1.0 - SQRT_2),
        }
    }

    /// The universal critical constants of the model.
    pub fn critical_constants(self) -> CriticalConstants {
        let (delta1, delta2) = self.delta();
        CriticalConstants::from_delta(delta1, delta2)
    }
}

/// Universal critical constants of a cubic equation of state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CriticalConstants {
    /// $\Omega_a$
    pub omega_a: f64,
    /// $\Omega_b$
    pub omega_b: f64,
    /// Reduced critical co-volume
    pub eta_c: f64,
    /// Critical compressibility factor
    pub z_c: f64,
}

impl CriticalConstants {
    /// Calculate the critical constants from the universal parameters (Privat and Jaubert).
    fn from_delta(delta1: f64, delta2: f64) -> Self {
        let (r1, r2) = (-delta1, -delta2);
        let eta_c = 1.0
            / (((1.0 - r1) * (1.0 - r2).powi(2)).cbrt()
                + ((1.0 - r2) * (1.0 - r1).powi(2)).cbrt()
                + 1.0);
        let denominator = 3.0 - eta_c * (1.0 + r1 + r2);
        let omega_b = eta_c / denominator;
        let omega_a = (1.0 - eta_c * r1) * (1.0 - eta_c * r2) / (1.0 - eta_c)
            * (2.0 - eta_c * (r1 + r2))
            / denominator.powi(2);
        Self {
            omega_a,
            omega_b,
            eta_c,
            z_c: omega_b / eta_c,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use num_dual::{DualNum, second_derivative};

    fn reduced_pressure<D: DualNum<Primitive = f64> + Copy>(model: CubicModel, v: D) -> D {
        let (delta1, delta2) = model.delta();
        let CriticalConstants {
            omega_a, omega_b, ..
        } = model.critical_constants();
        (v - omega_b).recip() - ((v + delta1 * omega_b) * (v + delta2 * omega_b)).recip() * omega_a
    }

    #[test]
    fn critical_point_conditions() {
        for model in [CubicModel::Srk, CubicModel::Pr] {
            let z_c = model.critical_constants().z_c;
            let (p, dp, d2p) = second_derivative(|v| reduced_pressure(model, v), z_c);
            assert_relative_eq!(p, 1.0, max_relative = 1e-14);
            assert!(dp.abs() < 1e-12, "{model}: dp/dv = {dp}");
            assert!(d2p.abs() < 1e-10, "{model}: d2p/dv2 = {d2p}");
        }
    }

    #[test]
    fn srk_closed_form() {
        let c = CubicModel::Srk.critical_constants();
        let eta_c = 2f64.cbrt() - 1.0;
        assert_relative_eq!(c.eta_c, eta_c, max_relative = 1e-15);
        assert_relative_eq!(c.omega_b, eta_c / 3.0, max_relative = 1e-15);
        assert_relative_eq!(c.omega_a, 1.0 / (9.0 * eta_c), max_relative = 1e-15);
        assert_relative_eq!(c.z_c, 1.0 / 3.0, max_relative = 1e-15);
    }

    #[test]
    fn pr_values() {
        let c = CubicModel::Pr.critical_constants();
        let eta_c = 1.0 / (1.0 + (4.0 - 8f64.sqrt()).cbrt() + (4.0 + 8f64.sqrt()).cbrt());
        assert_relative_eq!(c.eta_c, eta_c, max_relative = 1e-15);
        assert_relative_eq!(c.omega_a, 0.457235528921382, max_relative = 1e-14);
        assert_relative_eq!(c.omega_b, 0.0777960739038885, max_relative = 1e-14);
        assert_relative_eq!(c.z_c, 0.307401308698704, max_relative = 1e-14);
    }
}
