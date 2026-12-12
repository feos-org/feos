use super::PyEquationOfState;
use crate::error::PyFeosError;
use crate::ideal_gas::IdealGasModel;
use crate::parameter::PyParameters;
use crate::residual::ResidualModel;
use feos::cubic::cpa::{Cpa, CpaOptions, CrossAssociation, RadialDistribution};
use feos::cubic::{
    Alpha, Cubic, CubicModel, CubicOptions, GeneralizedAlpha, MixingRule, ParameterizedAlpha,
    VolumeTranslation,
};
use feos_core::{EquationOfState, ResidualDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::sync::Arc;

fn invalid(argument: &str, value: &str, options: &str) -> PyErr {
    PyValueError::new_err(format!(
        "invalid {argument} \"{value}\", expected one of {options}"
    ))
}

fn cubic_model(model: &str) -> PyResult<CubicModel> {
    match model {
        "srk" => Ok(CubicModel::Srk),
        "pr" => Ok(CubicModel::Pr),
        _ => Err(invalid("model", model, r#""srk", "pr""#)),
    }
}

fn mixing_rule(mixing: &str) -> PyResult<MixingRule> {
    match mixing {
        "vdw" => Ok(MixingRule::VanDerWaals),
        _ => Err(invalid("mixing", mixing, r#""vdw""#)),
    }
}

fn volume_translation(volume_translation: &str) -> PyResult<VolumeTranslation> {
    match volume_translation {
        "none" => Ok(VolumeTranslation::None),
        "constant" => Ok(VolumeTranslation::Constant),
        _ => Err(invalid(
            "volume_translation",
            volume_translation,
            r#""none", "constant""#,
        )),
    }
}

fn alpha_function(alpha: &str) -> PyResult<Alpha> {
    Ok(match alpha {
        "soave1972" => GeneralizedAlpha::Soave1972.into(),
        "pr76" => GeneralizedAlpha::PengRobinson1976.into(),
        "pr78" => GeneralizedAlpha::PengRobinson1978.into(),
        "pina_martinez2019" => GeneralizedAlpha::PinaMartinez2019.into(),
        "twu1995" => GeneralizedAlpha::GeneralizedTwu.into(),
        "soave" => ParameterizedAlpha::Soave.into(),
        "twu" => ParameterizedAlpha::Twu.into(),
        "mathias_copeman" => ParameterizedAlpha::MathiasCopeman.into(),
        _ => {
            return Err(invalid(
                "alpha",
                alpha,
                r#""soave1972", "pr76", "pr78", "pina_martinez2019", "twu1995", "soave", "twu", "mathias_copeman""#,
            ));
        }
    })
}

#[pymethods]
impl PyEquationOfState {
    /// Cubic equation of state (Soave-Redlich-Kwong or Peng-Robinson).
    ///
    /// All options have to be given explicitly. Invalid parameters and combinations that do
    /// not fit (e.g. an alpha function that was not developed for the model, or
    /// component-specific alpha parameters fitted for a different model) raise an error
    /// that lists all affected components.
    ///
    /// Parameters
    /// ----------
    /// parameters : Parameters
    ///     The parameters of the cubic equation of state (critical temperature, critical
    ///     pressure, acentric factor, optional component-specific alpha parameters and volume
    ///     translations, and binary interaction parameters k_ij and l_ij).
    /// model : "srk" | "pr"
    ///     The cubic equation of state:
    ///
    ///     - ``"srk"``: Soave-Redlich-Kwong
    ///     - ``"pr"``: Peng-Robinson
    /// alpha : str
    ///     The alpha function used for all components. Generalized alpha functions, which
    ///     depend only on the acentric factor:
    ///
    ///     - ``"soave1972"``: Soave (1972), SRK only
    ///     - ``"pr76"``: Peng and Robinson (1976), PR only
    ///     - ``"pr78"``: Peng and Robinson (1978), PR only
    ///     - ``"pina_martinez2019"``: Pina-Martinez et al. (2019), SRK and PR
    ///     - ``"twu1995"``: generalized Twu et al. (1995), SRK and PR
    ///
    ///     Alpha functions with component-specific parameters, which every component has to
    ///     provide for the chosen model:
    ///
    ///     - ``"soave"``: Soave form with parameter m
    ///     - ``"twu"``: Twu et al. (1991) with parameters l, m, n
    ///     - ``"mathias_copeman"``: Mathias and Copeman (1983) with parameters c1, c2, c3
    /// mixing : "vdw"
    ///     The mixing rule:
    ///
    ///     - ``"vdw"``: van der Waals one-fluid mixing rules with k_ij and l_ij
    /// volume_translation : "none" | "constant"
    ///     The volume translation, v = v_EoS - sum_i x_i c_i:
    ///
    ///     - ``"none"``: no volume translation; translations in the records are not used
    ///     - ``"constant"``: constant translation c_i (Péneloux), which every component has to
    ///       provide for the chosen model; phase equilibria are unchanged
    ///
    /// Returns
    /// -------
    /// EquationOfState
    ///     The cubic equation of state that can be used to compute thermodynamic states.
    #[staticmethod]
    #[pyo3(signature = (parameters, *, model, alpha, mixing, volume_translation))]
    pub fn cubic(
        parameters: PyParameters,
        model: &str,
        alpha: &str,
        mixing: &str,
        volume_translation: &str,
    ) -> PyResult<Self> {
        let options = CubicOptions {
            model: cubic_model(model)?,
            alpha: alpha_function(alpha)?,
            mixing: mixing_rule(mixing)?,
            volume_translation: self::volume_translation(volume_translation)?,
        };
        let cubic =
            Cubic::with_options(parameters.try_convert()?, options).map_err(PyFeosError::from)?;
        let residual = ResidualModel::Cubic(cubic);
        let ideal_gas = vec![IdealGasModel::NoModel; residual.components()];
        Ok(Self(Arc::new(EquationOfState::new(ideal_gas, residual))))
    }

    /// Cubic plus association (CPA) equation of state.
    ///
    /// The cubic contribution uses the Soave alpha function with the parameter c1 of every
    /// component. All model options have to be given explicitly. Every pure-component
    /// record declares the cubic model (and, for associating components, the radial
    /// distribution function) its parameters were fitted for; a mismatch with the options
    /// raises an error that lists all affected components.
    ///
    /// Parameters
    /// ----------
    /// parameters : Parameters
    ///     The parameters of the CPA equation of state (critical temperature, a0, b, c1,
    ///     the model the parameters were fitted for, optional volume translations,
    ///     association sites, and binary interaction parameters k_ij, l_ij and binary
    ///     association parameters).
    /// model : "srk" | "pr"
    ///     The cubic equation of state:
    ///
    ///     - ``"srk"``: Soave-Redlich-Kwong
    ///     - ``"pr"``: Peng-Robinson
    /// rdf : "cs" | "scpa"
    ///     The radial distribution function in the association strength:
    ///
    ///     - ``"cs"``: Carnahan-Starling form (original CPA)
    ///     - ``"scpa"``: simplified form 1/(1 - 1.9 eta) (sCPA)
    /// cross_association : "cr1" | "ecr"
    ///     The combining rule for association between sites of different components that
    ///     both have association parameters but no binary association parameters:
    ///
    ///     - ``"cr1"``: CR-1, arithmetic mean of the association energies and geometric mean
    ///       of the association volumes
    ///     - ``"ecr"``: Elliott combining rule, geometric mean of the association strengths
    ///       computed from the parameters of each site
    /// mixing : "vdw"
    ///     The mixing rule of the cubic contribution:
    ///
    ///     - ``"vdw"``: van der Waals one-fluid mixing rules with k_ij and l_ij
    /// volume_translation : "none" | "constant"
    ///     The volume translation, v = v_EoS - sum_i x_i c_i, applied to the whole model:
    ///
    ///     - ``"none"``: no volume translation; translations in the records are not used
    ///     - ``"constant"``: constant translation c_i (Péneloux), which every component has to
    ///       provide; phase equilibria are unchanged
    /// max_iter_cross_assoc : int, optional
    ///     Maximum number of iterations for the fractions of non-bonded sites.
    ///     Defaults to 50.
    /// tol_cross_assoc : float, optional
    ///     Tolerance for the fractions of non-bonded sites. Defaults to 1e-10.
    ///
    /// Returns
    /// -------
    /// EquationOfState
    ///     The CPA equation of state that can be used to compute thermodynamic states.
    #[staticmethod]
    #[pyo3(signature = (parameters, *, model, rdf, cross_association, mixing, volume_translation, max_iter_cross_assoc=50, tol_cross_assoc=1e-10))]
    #[expect(clippy::too_many_arguments)]
    pub fn cpa(
        parameters: PyParameters,
        model: &str,
        rdf: &str,
        cross_association: &str,
        mixing: &str,
        volume_translation: &str,
        max_iter_cross_assoc: usize,
        tol_cross_assoc: f64,
    ) -> PyResult<Self> {
        let rdf = match rdf {
            "cs" => RadialDistribution::CarnahanStarling,
            "scpa" => RadialDistribution::Simplified,
            _ => return Err(invalid("rdf", rdf, r#""cs", "scpa""#)),
        };
        let cross_association = match cross_association {
            "cr1" => CrossAssociation::Cr1,
            "ecr" => CrossAssociation::Ecr,
            _ => {
                return Err(invalid(
                    "cross_association",
                    cross_association,
                    r#""cr1", "ecr""#,
                ));
            }
        };
        let options = CpaOptions {
            mixing: mixing_rule(mixing)?,
            volume_translation: self::volume_translation(volume_translation)?,
            max_iter_cross_assoc,
            tol_cross_assoc,
            ..CpaOptions::new(cubic_model(model)?, rdf).cross_association(cross_association)
        };
        let cpa =
            Cpa::with_options(parameters.try_convert()?, options).map_err(PyFeosError::from)?;
        let residual = ResidualModel::Cpa(cpa);
        let ideal_gas = vec![IdealGasModel::NoModel; residual.components()];
        Ok(Self(Arc::new(EquationOfState::new(ideal_gas, residual))))
    }
}
