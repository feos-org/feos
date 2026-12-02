//! Pure-component, association, and binary records of CPA equations of state.
use crate::cubic::{AlphaFunction, CubicBinaryRecord, CubicModel, GeneralizedAlpha};
use feos_core::parameter::{CombiningRule, Parameters};
use feos_core::{FeosError, FeosResult};
use quantity::{JOULE, KELVIN, MOL, RGAS};
use serde::{Deserialize, Serialize};
use std::fmt;

/// Radial distribution function in the association strength.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum RadialDistribution {
    /// Carnahan-Starling form, $g=\frac{1-\eta/2}{(1-\eta)^3}$ (original CPA)
    #[serde(rename = "cs")]
    CarnahanStarling,
    /// Simplified form, $g=\frac{1}{1-1.9\eta}$ (sCPA)
    #[serde(rename = "scpa")]
    Simplified,
}

impl fmt::Display for RadialDistribution {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CarnahanStarling => write!(f, "CS"),
            Self::Simplified => write!(f, "sCPA"),
        }
    }
}

/// The CPA model the parameters of a component were fitted for.
///
/// The radial distribution function is only relevant for associating components.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CpaModel {
    /// The cubic equation of state variant
    pub cubic: CubicModel,
    /// The radial distribution function (required for associating components)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rdf: Option<RadialDistribution>,
}

impl CpaModel {
    pub fn new(cubic: CubicModel, rdf: Option<RadialDistribution>) -> Self {
        Self { cubic, rdf }
    }
}

impl fmt::Display for CpaModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.rdf {
            Some(rdf) => write!(f, "{}-CPA ({rdf})", self.cubic),
            None => write!(f, "{}", self.cubic),
        }
    }
}

/// Pure-component parameters of CPA equations of state.
///
/// The alpha function is $\alpha=\left(1+c_1\left(1-\sqrt{T/T_c}\right)\right)^2$.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CpaRecord {
    /// Critical temperature in units of K
    pub tc: f64,
    /// Energy parameter in units of Pa·m⁶/mol²
    pub a0: f64,
    /// Co-volume in units of m³/mol
    pub b: f64,
    /// Parameter of the Soave alpha function
    pub c1: f64,
    /// The model the parameters were fitted for
    pub model: CpaModel,
    /// Constant volume translation $c$ in units of m³/mol, $v=v_\mathrm{EoS}-c$
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volume_translation: Option<f64>,
}

impl CpaRecord {
    pub fn new(tc: f64, a0: f64, b: f64, c1: f64, model: CpaModel) -> Self {
        Self {
            tc,
            a0,
            b,
            c1,
            model,
            volume_translation: None,
        }
    }

    /// Add a constant volume translation $c$ in units of m³/mol to the record.
    pub fn with_volume_translation(mut self, c: f64) -> Self {
        self.volume_translation = Some(c);
        self
    }

    /// Parameters of a non-associating component from critical data.
    ///
    /// $a_0=\Omega_aR^2T_c^2/p_c$, $b=\Omega_bRT_c/p_c$, and $c_1=m(\omega)$ from the given
    /// generalized alpha function. Only correlations of Soave form can be used. The record
    /// declares only the cubic model, since the parameters do not depend on the radial
    /// distribution function.
    ///
    /// The conversion is never applied automatically; components without CPA parameters
    /// are an error.
    pub fn from_critical(
        tc: f64,
        pc: f64,
        acentric_factor: f64,
        model: CubicModel,
        alpha: GeneralizedAlpha,
    ) -> FeosResult<Self> {
        if !(tc.is_finite() && tc > 0.0 && pc.is_finite() && pc > 0.0)
            || !acentric_factor.is_finite()
        {
            return Err(FeosError::IncompatibleParameters(format!(
                "Invalid critical data: tc = {tc}, pc = {pc}, acentric factor = {acentric_factor}."
            )));
        }
        let AlphaFunction::Soave { m } = alpha.alpha_function(model, acentric_factor)? else {
            return Err(FeosError::IncompatibleParameters(format!(
                "The {alpha} alpha function is not of Soave form and cannot be used for CPA."
            )));
        };
        let critical = model.critical_constants();
        let r = RGAS.convert_into(JOULE / MOL / KELVIN);
        Ok(Self::new(
            tc,
            critical.omega_a * r * r * tc * tc / pc,
            critical.omega_b * r * tc / pc,
            m,
            CpaModel::new(model, None),
        ))
    }
}

/// Association parameters of CPA equations of state.
///
/// Both parameters have to be finite and non-negative. A value of zero switches the
/// association of the site (or pair) off.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CpaAssociationRecord {
    /// Association energy in units of K
    pub epsilon_k_ab: f64,
    /// Association volume (dimensionless)
    pub beta_ab: f64,
    /// Set if the parameters were obtained from the combining rule instead of a record:
    /// `(epsilon_k_ab, beta_ab)` of the two sites that were combined. Used to replace the
    /// parameters by the ECR at runtime.
    #[serde(skip)]
    combined: Option<[(f64, f64); 2]>,
}

impl CpaAssociationRecord {
    pub fn new(epsilon_k_ab: f64, beta_ab: f64) -> Self {
        Self {
            epsilon_k_ab,
            beta_ab,
            combined: None,
        }
    }

    /// Returns `true` if the parameters were obtained from the CR-1 combining rule.
    pub fn is_combined(&self) -> bool {
        self.combined.is_some()
    }

    /// `(epsilon_k_ab, beta_ab)` of the two sites, if the parameters were obtained from the
    /// combining rule.
    pub(crate) fn combined_sites(&self) -> Option<[(f64, f64); 2]> {
        self.combined
    }
}

/// CR-1: $\varepsilon_{ij}=\frac{\varepsilon_i+\varepsilon_j}{2}$, $\beta_{ij}=\sqrt{\beta_i\beta_j}$.
///
/// Applied by feos-core to all pairs of sites that both have parameters and no binary
/// association record. The parameters of both sites are kept for the ECR.
impl CombiningRule<CpaRecord> for CpaAssociationRecord {
    fn combining_rule(
        _: &CpaRecord,
        _: &CpaRecord,
        parameters_i: &Self,
        parameters_j: &Self,
    ) -> Self {
        Self {
            epsilon_k_ab: 0.5 * (parameters_i.epsilon_k_ab + parameters_j.epsilon_k_ab),
            beta_ab: (parameters_i.beta_ab * parameters_j.beta_ab).sqrt(),
            combined: Some([
                (parameters_i.epsilon_k_ab, parameters_i.beta_ab),
                (parameters_j.epsilon_k_ab, parameters_j.beta_ab),
            ]),
        }
    }
}

/// Binary interaction parameters of CPA equations of state (`k_ij`, `l_ij`).
pub type CpaBinaryRecord = CubicBinaryRecord;

/// Parameter set of CPA equations of state.
pub type CpaParameters = Parameters<CpaRecord, CpaBinaryRecord, CpaAssociationRecord>;

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use feos_core::parameter::{BinaryRecord, Identifier, IdentifierOption, PureRecord};

    type Pure = PureRecord<CpaRecord, CpaAssociationRecord>;
    type Binary = BinaryRecord<Identifier, CpaBinaryRecord, CpaAssociationRecord>;

    const WATER: &str = r#"{
        "identifier": {"name": "water", "cas": "7732-18-5"},
        "molarweight": 18.015,
        "tc": 647.13,
        "a0": 0.12277,
        "b": 1.4515e-5,
        "c1": 0.67359,
        "model": {"cubic": "srk", "rdf": "scpa"},
        "association_sites": [
            {"epsilon_k_ab": 2003.1, "beta_ab": 0.0692, "na": 2, "nb": 2}
        ]
    }"#;

    const METHANOL: &str = r#"{
        "identifier": {"name": "methanol"},
        "molarweight": 32.04,
        "tc": 513.0,
        "a0": 0.40531,
        "b": 3.0978e-5,
        "c1": 0.4310,
        "model": {"cubic": "srk", "rdf": "scpa"},
        "association_sites": [
            {"epsilon_k_ab": 2957.8, "beta_ab": 0.0161, "na": 1, "nb": 1}
        ]
    }"#;

    const METHANE: &str = r#"{
        "identifier": {"name": "methane"},
        "molarweight": 16.043,
        "tc": 190.564,
        "a0": 0.23204,
        "b": 2.91e-5,
        "c1": 0.44718,
        "model": {"cubic": "srk"}
    }"#;

    fn with_model(model: &str) -> String {
        format!(
            r#"{{"identifier": {{"name": "x"}}, "tc": 300.0, "a0": 0.2, "b": 3e-5, "c1": 0.5,
                "model": {model}}}"#
        )
    }

    #[test]
    fn associating_record() {
        let record: Pure = serde_json::from_str(WATER).unwrap();
        let model = CpaModel::new(CubicModel::Srk, Some(RadialDistribution::Simplified));
        assert_eq!(
            record.model_record,
            CpaRecord::new(647.13, 0.12277, 1.4515e-5, 0.67359, model)
        );
        let [site] = record.association_sites.as_slice() else {
            panic!("expected one association site")
        };
        assert_eq!((site.na, site.nb, site.nc), (2.0, 2.0, 0.0));
        let parameters = site.parameters.unwrap();
        assert_eq!(parameters, CpaAssociationRecord::new(2003.1, 0.0692));
        assert!(!parameters.is_combined());
    }

    #[test]
    fn non_associating_record() {
        let record: Pure = serde_json::from_str(METHANE).unwrap();
        assert_eq!(
            record.model_record.model,
            CpaModel::new(CubicModel::Srk, None)
        );
        assert!(record.association_sites.is_empty());
    }

    #[test]
    fn round_trip() {
        for json in [WATER, METHANE] {
            let record: Pure = serde_json::from_str(json).unwrap();
            let serialized = serde_json::to_string(&record).unwrap();
            let deserialized: Pure = serde_json::from_str(&serialized).unwrap();
            assert_eq!(record.model_record, deserialized.model_record);
            assert_eq!(
                record.association_sites.len(),
                deserialized.association_sites.len()
            );
        }
        // no `rdf` is written for non-associating components
        let record: Pure = serde_json::from_str(METHANE).unwrap();
        let value = serde_json::to_value(&record).unwrap();
        assert!(value["model"].get("rdf").is_none());
    }

    #[test]
    fn invalid_model_declarations() {
        for model in [
            r#"{"cubic": "vdw"}"#,
            r#"{"cubic": "srk", "rdf": "kg"}"#,
            r#"{"rdf": "scpa"}"#,
            r#"{"cubic": "srk", "rdf": "scpa", "alpha": "twu"}"#,
            r#""srk""#,
        ] {
            assert!(
                serde_json::from_str::<Pure>(&with_model(model)).is_err(),
                "accepted invalid model declaration: {model}"
            );
        }
        // missing model declaration
        let json = r#"{"identifier": {"name": "x"}, "tc": 300.0, "a0": 0.2, "b": 3e-5, "c1": 0.5}"#;
        assert!(serde_json::from_str::<Pure>(json).is_err());
        // missing parameter
        let json = r#"{"identifier": {"name": "x"}, "tc": 300.0, "a0": 0.2, "b": 3e-5,
                       "model": {"cubic": "srk"}}"#;
        assert!(serde_json::from_str::<Pure>(json).is_err());
    }

    #[test]
    fn cr1_combining_rule() {
        let water: Pure = serde_json::from_str(WATER).unwrap();
        let methanol: Pure = serde_json::from_str(METHANOL).unwrap();
        let (pw, pm) = (
            water.association_sites[0].parameters.unwrap(),
            methanol.association_sites[0].parameters.unwrap(),
        );
        let cross = CpaAssociationRecord::combining_rule(
            &water.model_record,
            &methanol.model_record,
            &pw,
            &pm,
        );
        assert_relative_eq!(cross.epsilon_k_ab, 0.5 * (2003.1 + 2957.8));
        assert_relative_eq!(cross.beta_ab, (0.0692f64 * 0.0161).sqrt());
        assert!(cross.is_combined());
    }

    /// Cross-association parameters: CR-1 for all site pairs without a binary record
    /// (marked as combined), explicit binary records take precedence.
    #[test]
    fn association_parameters() {
        let records: Vec<Pure> = [WATER, METHANOL, METHANE]
            .iter()
            .map(|json| serde_json::from_str(json).unwrap())
            .collect();
        let binary: Binary = serde_json::from_str(
            r#"{"id1": {"name": "water"}, "id2": {"name": "methanol"}, "k_ij": -0.09,
                "association_sites": [{"epsilon_k_ab": 2500.0, "beta_ab": 0.03}]}"#,
        )
        .unwrap();
        let parameters =
            CpaParameters::from_records(records, vec![binary], IdentifierOption::Name).unwrap();
        let a = &parameters.association;
        let sites = |s: &[feos_core::parameter::AssociationSite]| {
            s.iter().map(|s| (s.assoc_comp, s.n)).collect::<Vec<_>>()
        };
        assert_eq!(sites(&a.sites_a), vec![(0, 2.0), (1, 1.0)]);
        assert_eq!(sites(&a.sites_b), vec![(0, 2.0), (1, 1.0)]);
        assert!(a.sites_c.is_empty());

        // all four A-B pairs of water and methanol
        assert_eq!(a.binary_ab.len(), 4);
        for b in &a.binary_ab {
            let (ci, cj) = (a.sites_a[b.id1].assoc_comp, a.sites_b[b.id2].assoc_comp);
            let p = b.model_record;
            if ci == cj {
                // self-association: CR-1 of identical parameters
                let expected = if ci == 0 {
                    (2003.1, 0.0692)
                } else {
                    (2957.8, 0.0161)
                };
                assert_relative_eq!(p.epsilon_k_ab, expected.0, max_relative = 1e-15);
                assert_relative_eq!(p.beta_ab, expected.1, max_relative = 1e-15);
            } else {
                // cross-association from the binary record
                assert_eq!((p.epsilon_k_ab, p.beta_ab), (2500.0, 0.03));
                assert!(!p.is_combined());
            }
        }
        let [k_ij] = parameters.collate_binary(|r| [r.k_ij]);
        assert_eq!(k_ij[(0, 1)], -0.09);
    }

    /// Without a binary record, the cross-association parameters follow from CR-1.
    #[test]
    fn association_parameters_cr1() {
        let records: Vec<Pure> = [WATER, METHANOL]
            .iter()
            .map(|json| serde_json::from_str(json).unwrap())
            .collect();
        let parameters = CpaParameters::new(records, vec![]).unwrap();
        let a = &parameters.association;
        let cross: Vec<_> = a
            .binary_ab
            .iter()
            .filter(|b| a.sites_a[b.id1].assoc_comp != a.sites_b[b.id2].assoc_comp)
            .collect();
        assert_eq!(cross.len(), 2);
        for b in cross {
            assert!(b.model_record.is_combined());
            assert_relative_eq!(b.model_record.epsilon_k_ab, 0.5 * (2003.1 + 2957.8));
            assert_relative_eq!(b.model_record.beta_ab, (0.0692f64 * 0.0161).sqrt());
        }
    }

    #[test]
    fn from_critical() {
        let (tc, pc, w) = (190.564, 4.5992e6, 0.01142);
        let r = 8.31446261815324;
        for (model, alpha, m) in [
            (
                CubicModel::Srk,
                GeneralizedAlpha::Soave1972,
                0.480 + 1.574 * w - 0.176 * w * w,
            ),
            (
                CubicModel::Pr,
                GeneralizedAlpha::PengRobinson1976,
                0.37464 + 1.54226 * w - 0.26992 * w * w,
            ),
        ] {
            let record = CpaRecord::from_critical(tc, pc, w, model, alpha).unwrap();
            let c = model.critical_constants();
            assert_relative_eq!(
                record.a0,
                c.omega_a * r * r * tc * tc / pc,
                max_relative = 1e-14
            );
            assert_relative_eq!(record.b, c.omega_b * r * tc / pc, max_relative = 1e-14);
            assert_relative_eq!(record.c1, m, max_relative = 1e-15);
            assert_eq!(record.tc, tc);
            assert_eq!(record.model, CpaModel::new(model, None));
        }
    }

    #[test]
    fn from_critical_errors() {
        let (tc, pc, w) = (190.564, 4.5992e6, 0.01142);
        // correlation not valid for the model
        let r = CpaRecord::from_critical(tc, pc, w, CubicModel::Pr, GeneralizedAlpha::Soave1972);
        assert!(r.is_err());
        // not of Soave form
        let r =
            CpaRecord::from_critical(tc, pc, w, CubicModel::Srk, GeneralizedAlpha::GeneralizedTwu);
        assert!(r.is_err());
        // invalid critical data
        for (tc, pc, w) in [(0.0, pc, w), (tc, -1.0, w), (tc, pc, f64::NAN)] {
            let r =
                CpaRecord::from_critical(tc, pc, w, CubicModel::Srk, GeneralizedAlpha::Soave1972);
            assert!(r.is_err());
        }
    }
}
