//! Alpha functions: generalized correlations based on the acentric factor and
//! alpha functions with component-specific parameters.
use super::model::CubicModel;
use super::parameters::{AlphaRecords, CubicRecord};
use feos_core::{FeosError, FeosResult};
use num_dual::DualNum;
use std::fmt;

/// Generalized alpha functions that depend only on the acentric factor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeneralizedAlpha {
    /// Soave (1972), valid for SRK.
    Soave1972,
    /// Peng and Robinson (1976), valid for PR.
    PengRobinson1976,
    /// Peng and Robinson (1978), valid for PR.
    PengRobinson1978,
    /// Pina-Martinez et al. (2019), valid for SRK and PR (model-specific coefficients).
    PinaMartinez2019,
    /// Twu et al. (1995), valid for SRK and PR (model-specific coefficients).
    ///
    /// For $\omega>1$, $\alpha$ becomes negative above a reduced temperature that decreases
    /// with $\omega$ (e.g. $\omega=1.2$: $T_r\approx 3.4$ for SRK, $3.6$ for PR), where the
    /// equation of state is not defined (NaN). For $\omega\leq 1$, $\alpha$ is positive.
    GeneralizedTwu,
}

impl fmt::Display for GeneralizedAlpha {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Soave1972 => write!(f, "Soave (1972)"),
            Self::PengRobinson1976 => write!(f, "Peng-Robinson (1976)"),
            Self::PengRobinson1978 => write!(f, "Peng-Robinson (1978)"),
            Self::PinaMartinez2019 => write!(f, "Pina-Martinez (2019)"),
            Self::GeneralizedTwu => write!(f, "generalized Twu (1995)"),
        }
    }
}

impl GeneralizedAlpha {
    /// Returns `true` if the correlation was developed for the given cubic model.
    pub fn is_valid_for(self, model: CubicModel) -> bool {
        use CubicModel::{Pr, Srk};
        matches!(
            (self, model),
            (Self::Soave1972, Srk)
                | (Self::PengRobinson1976 | Self::PengRobinson1978, Pr)
                | (Self::PinaMartinez2019 | Self::GeneralizedTwu, _)
        )
    }

    /// The alpha function of a component with the given acentric factor.
    ///
    /// Returns an error if the correlation is not valid for the cubic model.
    pub fn alpha_function(
        self,
        model: CubicModel,
        acentric_factor: f64,
    ) -> FeosResult<AlphaFunction> {
        if !self.is_valid_for(model) {
            return Err(FeosError::IncompatibleParameters(format!(
                "The {self} alpha function is not valid for the {model} equation of state."
            )));
        }
        let w = acentric_factor;
        let m = match (self, model) {
            (Self::Soave1972, _) => polynomial(&SOAVE_1972, w),
            (Self::PengRobinson1976, _) => polynomial(&PENG_ROBINSON_1976, w),
            (Self::PengRobinson1978, _) if w <= PENG_ROBINSON_1978_OMEGA => {
                polynomial(&PENG_ROBINSON_1976, w)
            }
            (Self::PengRobinson1978, _) => polynomial(&PENG_ROBINSON_1978, w),
            (Self::PinaMartinez2019, CubicModel::Srk) => polynomial(&PINA_MARTINEZ_2019_SRK, w),
            (Self::PinaMartinez2019, CubicModel::Pr) => polynomial(&PINA_MARTINEZ_2019_PR, w),
            (Self::GeneralizedTwu, _) => {
                let constants = match model {
                    CubicModel::Srk => &TWU_1995_SRK,
                    CubicModel::Pr => &TWU_1995_PR,
                };
                return Ok(AlphaFunction::GeneralizedTwu {
                    constants,
                    acentric_factor,
                });
            }
        };
        Ok(AlphaFunction::Soave { m })
    }
}

/// Alpha functions with component-specific parameters.
///
/// The parameters are taken from the [AlphaRecords] of the pure-component records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParameterizedAlpha {
    /// Soave alpha function with a component-specific parameter $m$.
    Soave,
    /// Twu et al. (1991).
    Twu,
    /// Mathias and Copeman (1983), with the form of Holderbaum and Gmehling (1991, PSRK) above
    /// the critical temperature (only $c_1$).
    MathiasCopeman,
}

impl fmt::Display for ParameterizedAlpha {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Soave => write!(f, "Soave"),
            Self::Twu => write!(f, "Twu"),
            Self::MathiasCopeman => write!(f, "Mathias-Copeman"),
        }
    }
}

impl ParameterizedAlpha {
    /// The alpha function of a component with the given component-specific alpha parameters.
    ///
    /// Returns an error if the parameters are missing or were fitted for a different cubic model.
    pub fn alpha_function(
        self,
        model: CubicModel,
        records: &AlphaRecords,
    ) -> FeosResult<AlphaFunction> {
        let (fitted_for, alpha) = match self {
            Self::Soave => records
                .soave
                .map(|r| (r.model, AlphaFunction::Soave { m: r.m })),
            Self::Twu => records.twu.map(|r| {
                (
                    r.model,
                    AlphaFunction::Twu {
                        l: r.l,
                        m: r.m,
                        n: r.n,
                    },
                )
            }),
            Self::MathiasCopeman => records.mathias_copeman.map(|r| {
                (
                    r.model,
                    AlphaFunction::MathiasCopeman {
                        c1: r.c1,
                        c2: r.c2,
                        c3: r.c3,
                    },
                )
            }),
        }
        .ok_or_else(|| {
            FeosError::IncompatibleParameters(format!("No {self} alpha parameters are given."))
        })?;
        if fitted_for != model {
            return Err(FeosError::IncompatibleParameters(format!(
                "The {self} alpha parameters were fitted for {fitted_for}, not for {model}."
            )));
        }
        Ok(alpha)
    }
}

/// The alpha function used for all components of a cubic equation of state.
///
/// Either a generalized correlation (based on the acentric factor) or an alpha
/// function with component-specific parameters, never a mixture of both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Alpha {
    Generalized(GeneralizedAlpha),
    Parameterized(ParameterizedAlpha),
}

impl From<GeneralizedAlpha> for Alpha {
    fn from(alpha: GeneralizedAlpha) -> Self {
        Self::Generalized(alpha)
    }
}

impl From<ParameterizedAlpha> for Alpha {
    fn from(alpha: ParameterizedAlpha) -> Self {
        Self::Parameterized(alpha)
    }
}

impl fmt::Display for Alpha {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Generalized(alpha) => write!(f, "{alpha}"),
            Self::Parameterized(alpha) => write!(f, "{alpha}"),
        }
    }
}

impl Alpha {
    /// The alpha function of a component.
    pub fn alpha_function(
        self,
        model: CubicModel,
        record: &CubicRecord,
    ) -> FeosResult<AlphaFunction> {
        match self {
            Self::Generalized(alpha) => alpha.alpha_function(model, record.acentric_factor),
            Self::Parameterized(alpha) => alpha.alpha_function(model, &record.alpha),
        }
    }
}

/// The alpha function of a single component, ready for evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AlphaFunction {
    /// $\alpha=\left(1+m\left(1-\sqrt{T_r}\right)\right)^2$
    Soave { m: f64 },
    /// $\alpha=T_r^{N(M-1)}\exp\left(L\left(1-T_r^{NM}\right)\right)$
    Twu { l: f64, m: f64, n: f64 },
    /// $\alpha=\left(1+c_1s+c_2s^2+c_3s^3\right)^2$ for $T_r\leq 1$ and
    /// $\alpha=\left(1+c_1s\right)^2$ for $T_r>1$ with $s=1-\sqrt{T_r}$
    MathiasCopeman { c1: f64, c2: f64, c3: f64 },
    /// $\alpha=\alpha^{(0)}+\omega\left(\alpha^{(1)}-\alpha^{(0)}\right)$ with Twu-type
    /// $\alpha^{(0)}$ and $\alpha^{(1)}$ (different constants for $T_r\leq 1$ and $T_r>1$)
    GeneralizedTwu {
        /// The constants of the cubic model
        constants: &'static TwuConstants,
        acentric_factor: f64,
    },
}

impl AlphaFunction {
    /// Evaluate the alpha function at the reduced temperature $T_r=T/T_c$.
    pub fn alpha<D: DualNum<Primitive = f64> + Copy>(&self, reduced_temperature: D) -> D {
        let tr = reduced_temperature;
        match *self {
            Self::Soave { m } => soave_root(D::from(m), tr).powi(2),
            Self::Twu { l, m, n } => {
                twu_ln_alpha(D::from(l), D::from(m), D::from(n), tr.ln()).exp()
            }
            Self::MathiasCopeman { c1, c2, c3 } => {
                mathias_copeman_root(D::from(c1), D::from(c2), D::from(c3), tr).powi(2)
            }
            Self::GeneralizedTwu {
                constants,
                acentric_factor,
            } => generalized_twu(constants, acentric_factor, tr),
        }
    }

    /// Evaluate $\sqrt{\alpha}$ at the reduced temperature $T_r=T/T_c$.
    ///
    /// Except for the generalized Twu alpha function, this needs no square root of $\alpha$:
    /// the Soave and Mathias-Copeman alpha functions are squares, and the Twu alpha function
    /// is an exponential.
    pub fn sqrt_alpha<D: DualNum<Primitive = f64> + Copy>(&self, reduced_temperature: D) -> D {
        let tr = reduced_temperature;
        match *self {
            Self::Soave { m } => abs(soave_root(D::from(m), tr)),
            Self::Twu { l, m, n } => {
                (twu_ln_alpha(D::from(l), D::from(m), D::from(n), tr.ln()) * 0.5).exp()
            }
            Self::MathiasCopeman { c1, c2, c3 } => abs(mathias_copeman_root(
                D::from(c1),
                D::from(c2),
                D::from(c3),
                tr,
            )),
            Self::GeneralizedTwu {
                constants,
                acentric_factor,
            } => generalized_twu(constants, acentric_factor, tr).sqrt(),
        }
    }
}

/// Absolute value, so that $\sqrt{u^2}=|u|$.
fn abs<D: DualNum<Primitive = f64> + Copy>(x: D) -> D {
    if x.re() < 0.0 { -x } else { x }
}

/// Square root of the Soave alpha function up to the sign, $1+m\left(1-\sqrt{T_r}\right)$.
fn soave_root<D: DualNum<Primitive = f64> + Copy>(m: D, tr: D) -> D {
    let s = -tr.sqrt() + 1.0;
    m * s + 1.0
}

/// Logarithm of the Twu alpha function, $\ln\alpha=N(M-1)\ln T_r+L\left(1-T_r^{NM}\right)$.
fn twu_ln_alpha<D: DualNum<Primitive = f64> + Copy>(l: D, m: D, n: D, ln_tr: D) -> D {
    n * (m - 1.0) * ln_tr - l * ((n * m * ln_tr).exp() - 1.0)
}

/// Generalized Twu alpha function $\alpha=\alpha^{(0)}+\omega\left(\alpha^{(1)}-\alpha^{(0)}\right)$.
fn generalized_twu<D: DualNum<Primitive = f64> + Copy>(
    constants: &TwuConstants,
    acentric_factor: f64,
    tr: D,
) -> D {
    let [[l0, m0, n0], [l1, m1, n1]] = if tr.re() <= 1.0 {
        constants[0]
    } else {
        constants[1]
    };
    let ln_tr = tr.ln();
    let alpha0 = twu_ln_alpha(D::from(l0), D::from(m0), D::from(n0), ln_tr).exp();
    let alpha1 = twu_ln_alpha(D::from(l1), D::from(m1), D::from(n1), ln_tr).exp();
    alpha0 + (alpha1 - alpha0) * acentric_factor
}

/// Square root of the Mathias-Copeman alpha function up to the sign. The $c_2$ and $c_3$ terms
/// are only used for $T_r\leq 1$ (Holderbaum and Gmehling, 1991,
/// doi:10.1016/0378-3812(91)85038-V); the original form of Mathias and Copeman (1983) uses them
/// at all temperatures.
fn mathias_copeman_root<D: DualNum<Primitive = f64> + Copy>(c1: D, c2: D, c3: D, tr: D) -> D {
    let s = -tr.sqrt() + 1.0;
    if tr.re() <= 1.0 {
        ((c3 * s + c2) * s + c1) * s + 1.0
    } else {
        c1 * s + 1.0
    }
}

/// Evaluate a polynomial with coefficients in ascending order.
fn polynomial(coefficients: &[f64], x: f64) -> f64 {
    coefficients.iter().rev().fold(0.0, |acc, &c| acc * x + c)
}

/// $m(\omega)$ of Soave (1972), doi:10.1016/0009-2509(72)80096-4.
const SOAVE_1972: [f64; 3] = [0.480, 1.574, -0.176];
/// $m(\omega)$ of Peng and Robinson (1976), doi:10.1021/i160057a011.
const PENG_ROBINSON_1976: [f64; 3] = [0.37464, 1.54226, -0.26992];
/// $m(\omega)$ of Robinson and Peng (1978) for $\omega>0.491$.
const PENG_ROBINSON_1978: [f64; 4] = [0.379642, 1.48503, -0.164423, 0.016666];
/// Upper limit of the acentric factor for which PR (1978) uses the correlation of PR (1976).
const PENG_ROBINSON_1978_OMEGA: f64 = 0.491;
/// $m(\omega)$ of Pina-Martinez et al. (2019) for SRK, doi:10.1016/j.fluid.2018.12.007.
const PINA_MARTINEZ_2019_SRK: [f64; 4] = [0.4810, 1.5963, -0.2963, 0.1223];
/// $m(\omega)$ of Pina-Martinez et al. (2019) for PR, doi:10.1016/j.fluid.2018.12.007.
const PINA_MARTINEZ_2019_PR: [f64; 4] = [0.3919, 1.4996, -0.2721, 0.1063];

/// Constants $L$, $M$, $N$ of the generalized Twu (1995) alpha function of one cubic model:
/// `[subcritical, supercritical][alpha0, alpha1] = [L, M, N]`.
pub type TwuConstants = [[[f64; 3]; 2]; 2];

/// Generalized Twu (1995) constants for SRK, doi:10.1016/0378-3812(94)02602-W.
const TWU_1995_SRK: TwuConstants = [
    [
        [0.141599, 0.919422, 2.496441],
        [0.500315, 0.799457, 3.291790],
    ],
    [[0.441411, 6.500018, -0.2], [0.032580, 1.289098, -8.0]],
];
/// Generalized Twu (1995) constants for PR, doi:10.1016/0378-3812(94)02601-V.
const TWU_1995_PR: TwuConstants = [
    [
        [0.125283, 0.911807, 1.948150],
        [0.511614, 0.784054, 2.812520],
    ],
    [[0.401219, 4.963070, -0.2], [0.024955, 1.248089, -8.0]],
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cubic::parameters::{MathiasCopemanRecord, SoaveRecord, TwuRecord};
    use approx::assert_relative_eq;
    use num_dual::first_derivative;

    const MODELS: [CubicModel; 2] = [CubicModel::Srk, CubicModel::Pr];
    const GENERALIZED: [GeneralizedAlpha; 5] = [
        GeneralizedAlpha::Soave1972,
        GeneralizedAlpha::PengRobinson1976,
        GeneralizedAlpha::PengRobinson1978,
        GeneralizedAlpha::PinaMartinez2019,
        GeneralizedAlpha::GeneralizedTwu,
    ];
    const OMEGAS: [f64; 5] = [0.0, 0.153, 0.45, 0.6, 1.2];

    /// All valid generalized alpha functions for all models and acentric factors.
    fn generalized() -> Vec<AlphaFunction> {
        let mut alphas = Vec::new();
        for model in MODELS {
            for alpha in GENERALIZED.into_iter().filter(|a| a.is_valid_for(model)) {
                for w in OMEGAS {
                    alphas.push(alpha.alpha_function(model, w).unwrap());
                }
            }
        }
        alphas
    }

    fn parameterized() -> Vec<AlphaFunction> {
        vec![
            AlphaFunction::Soave { m: 0.71 },
            AlphaFunction::Twu {
                l: 0.37,
                m: 0.87,
                n: 1.88,
            },
            AlphaFunction::Twu {
                l: 0.40453,
                m: 0.95861,
                n: 0.8396,
            },
            AlphaFunction::MathiasCopeman {
                c1: 0.62,
                c2: -0.19,
                c3: 0.53,
            },
        ]
    }

    #[test]
    fn alpha_is_one_at_critical_temperature() {
        for alpha in generalized().into_iter().chain(parameterized()) {
            assert_relative_eq!(alpha.alpha(1.0), 1.0, max_relative = 1e-15);
        }
    }

    /// `sqrt_alpha` (evaluated without a square root where possible) agrees with the square
    /// root of `alpha` in value and derivative, also where $1+ms<0$ (Soave with m = 0.71 at
    /// $T_r=9$, Mathias-Copeman with $T_r=16$). The generalized Twu alpha function with
    /// $\omega=1.2$ becomes negative above $T_r\approx 3.4$ (SRK) and $3.6$ (PR); at $T_r=9$
    /// and $16$ both are NaN.
    #[test]
    fn sqrt_alpha() {
        for alpha in generalized().into_iter().chain(parameterized()) {
            for tr in [0.3f64, 0.7, 1.0, 1.5, 3.0, 9.0, 16.0] {
                if alpha.alpha(tr) < 0.0 {
                    assert!(matches!(alpha, AlphaFunction::GeneralizedTwu { .. }));
                    assert!(alpha.sqrt_alpha(tr).is_nan());
                    continue;
                }
                let (s, ds) = first_derivative(|tr| alpha.sqrt_alpha(tr), tr);
                let (r, dr) = first_derivative(|tr| alpha.alpha(tr).sqrt(), tr);
                assert_relative_eq!(s, r, max_relative = 1e-14);
                assert_relative_eq!(ds, dr, max_relative = 1e-13, epsilon = 1e-15);
            }
        }
    }

    #[test]
    fn continuity_at_critical_temperature() {
        let eps = 1e-10;
        let switching = generalized()
            .into_iter()
            .chain(parameterized())
            .filter(|a| {
                matches!(
                    a,
                    AlphaFunction::GeneralizedTwu { .. } | AlphaFunction::MathiasCopeman { .. }
                )
            });
        for alpha in switching {
            let (a_lo, da_lo) = first_derivative(|tr| alpha.alpha(tr), 1.0 - eps);
            let (a_hi, da_hi) = first_derivative(|tr| alpha.alpha(tr), 1.0 + eps);
            assert_relative_eq!(a_lo, a_hi, max_relative = 1e-8);
            // the tabulated generalized Twu constants are continuous to about 4e-6
            assert_relative_eq!(da_lo, da_hi, max_relative = 1e-5);
        }
    }

    #[test]
    fn analytic_derivatives() {
        for tr in [0.3, 0.7, 0.95, 1.05, 2.0] {
            let sqrt_tr: f64 = f64::sqrt(tr);
            let s = 1.0 - sqrt_tr;

            let m = 0.71;
            let (a, da) = first_derivative(|t| AlphaFunction::Soave { m }.alpha(t), tr);
            assert_relative_eq!(a, (1.0 + m * s).powi(2), max_relative = 1e-14);
            assert_relative_eq!(da, -m * (1.0 + m * s) / sqrt_tr, max_relative = 1e-13);

            let (l, m, n) = (0.37, 0.87, 1.88);
            let (a, da) = first_derivative(|t| AlphaFunction::Twu { l, m, n }.alpha(t), tr);
            let a_ref = tr.powf(n * (m - 1.0)) * (l * (1.0 - tr.powf(n * m))).exp();
            let da_ref = a_ref * (n * (m - 1.0) / tr - l * n * m * tr.powf(n * m - 1.0));
            assert_relative_eq!(a, a_ref, max_relative = 1e-14);
            assert_relative_eq!(da, da_ref, max_relative = 1e-13);

            let (c1, c2, c3) = (0.62, -0.19, 0.53);
            let mc = AlphaFunction::MathiasCopeman { c1, c2, c3 };
            let (a, da) = first_derivative(|t| mc.alpha(t), tr);
            let (u, du_ds) = if tr <= 1.0 {
                (
                    1.0 + c1 * s + c2 * s * s + c3 * s.powi(3),
                    c1 + 2.0 * c2 * s + 3.0 * c3 * s * s,
                )
            } else {
                (1.0 + c1 * s, c1)
            };
            assert_relative_eq!(a, u * u, max_relative = 1e-14);
            assert_relative_eq!(da, -u * du_ds / sqrt_tr, max_relative = 1e-13);
        }
    }

    /// Transcription check of the Soave-type correlations against the table in section 3.1a.
    #[test]
    fn soave_type_correlations() {
        let m = |alpha: GeneralizedAlpha, model, w| match alpha.alpha_function(model, w).unwrap() {
            AlphaFunction::Soave { m } => m,
            other => panic!("{alpha} resolved to {other:?}"),
        };
        let w: f64 = 0.3;
        let (w2, w3) = (w * w, w.powi(3));
        use CubicModel::{Pr, Srk};
        use GeneralizedAlpha::*;
        assert_eq!(m(Soave1972, Srk, w), 0.480 + 1.574 * w - 0.176 * w2);
        assert_eq!(
            m(PengRobinson1976, Pr, w),
            0.37464 + 1.54226 * w - 0.26992 * w2
        );
        assert_eq!(
            m(PengRobinson1978, Pr, w),
            m(PengRobinson1976, Pr, w),
            "PR78 equals PR76 below the threshold"
        );
        assert_relative_eq!(
            m(PinaMartinez2019, Srk, w),
            0.4810 + 1.5963 * w - 0.2963 * w2 + 0.1223 * w3,
            max_relative = 1e-15
        );
        assert_relative_eq!(
            m(PinaMartinez2019, Pr, w),
            0.3919 + 1.4996 * w - 0.2721 * w2 + 0.1063 * w3,
            max_relative = 1e-15
        );

        // PR78 threshold: omega <= 0.491 uses PR76
        let w = 0.491;
        assert_eq!(m(PengRobinson1978, Pr, w), m(PengRobinson1976, Pr, w));
        let w: f64 = 0.6;
        assert_relative_eq!(
            m(PengRobinson1978, Pr, w),
            0.379642 + 1.48503 * w - 0.164423 * w * w + 0.016666 * w.powi(3),
            max_relative = 1e-15
        );
    }

    #[test]
    fn generalized_validity() {
        use CubicModel::{Pr, Srk};
        use GeneralizedAlpha::*;
        for (alpha, model) in [
            (Soave1972, Pr),
            (PengRobinson1976, Srk),
            (PengRobinson1978, Srk),
        ] {
            assert!(!alpha.is_valid_for(model));
            assert!(alpha.alpha_function(model, 0.1).is_err());
        }
        for model in MODELS {
            assert!(PinaMartinez2019.is_valid_for(model));
            assert!(GeneralizedTwu.is_valid_for(model));
        }
    }

    #[test]
    fn parameterized_alpha_functions() {
        let records = AlphaRecords {
            soave: Some(SoaveRecord {
                model: CubicModel::Srk,
                m: 0.71,
            }),
            twu: Some(TwuRecord {
                model: CubicModel::Pr,
                l: 0.37,
                m: 0.87,
                n: 1.88,
            }),
            mathias_copeman: None,
        };
        assert_eq!(
            ParameterizedAlpha::Soave
                .alpha_function(CubicModel::Srk, &records)
                .unwrap(),
            AlphaFunction::Soave { m: 0.71 }
        );
        assert_eq!(
            ParameterizedAlpha::Twu
                .alpha_function(CubicModel::Pr, &records)
                .unwrap(),
            AlphaFunction::Twu {
                l: 0.37,
                m: 0.87,
                n: 1.88
            }
        );
        // fitted for a different model
        assert!(
            ParameterizedAlpha::Soave
                .alpha_function(CubicModel::Pr, &records)
                .is_err()
        );
        assert!(
            ParameterizedAlpha::Twu
                .alpha_function(CubicModel::Srk, &records)
                .is_err()
        );
        // missing parameters
        assert!(
            ParameterizedAlpha::MathiasCopeman
                .alpha_function(CubicModel::Pr, &records)
                .is_err()
        );
        let records = AlphaRecords {
            mathias_copeman: Some(MathiasCopemanRecord {
                model: CubicModel::Pr,
                c1: 0.62,
                c2: -0.19,
                c3: 0.53,
            }),
            ..Default::default()
        };
        assert!(
            ParameterizedAlpha::MathiasCopeman
                .alpha_function(CubicModel::Pr, &records)
                .is_ok()
        );
    }
}
