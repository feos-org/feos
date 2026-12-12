//! Pure-component and binary records for cubic equations of state.
//!
//! Build a [`CubicParameters`] set by passing pure-component and binary records
//! to [`CubicParameters::from_records`]. Construct the records directly or
//! deserialize them from JSON with Serde:
//!
//! - For each component, wrap a [`CubicRecord`] in a
//!   [`PureRecord`](feos_core::parameter::PureRecord). The critical temperature
//!   (K), critical pressure (Pa), and acentric factor are required. To add
//!   optional component-specific alpha parameters or a volume translation to a
//!   record, use [`CubicRecord::with_alpha`] or
//!   [`CubicRecord::with_volume_translation`].
//! - For each pair with specified interactions, wrap a [`CubicBinaryRecord`]
//!   in a [`BinaryRecord`](feos_core::parameter::BinaryRecord). In JSON, omitted
//!   `k_ij` and `l_ij` values default to zero.
//!
//! Pass an [`IdentifierOption`](feos_core::parameter::IdentifierOption) to
//! `from_records` to choose how binary records are matched to components
//! (for example, by name). If you have no binary records, pass an empty vector.
//!
//! # Example
//!
//! Build a parameter set for propane and butane, matching their binary
//! interaction record by name.
//!
//! ```rust
//! use feos::cubic::{CubicBinaryRecord, CubicParameters, CubicRecord};
//! use feos_core::parameter::{BinaryRecord, Identifier, IdentifierOption, PureRecord};
//!
//! let propane_id = Identifier::new(None, Some("propane"), None, None, None, None);
//! let butane_id = Identifier::new(None, Some("butane"), None, None, None, None);
//!
//! let propane = PureRecord::new(
//!     propane_id.clone(),
//!     44.0962,
//!     CubicRecord::new(369.96, 4.25e6, 0.153),
//! );
//! let butane = PureRecord::new(
//!     butane_id.clone(),
//!     58.123,
//!     CubicRecord::new(425.12, 3.796e6, 0.2),
//! );
//! let binary = BinaryRecord::new(
//!     propane_id,
//!     butane_id,
//!     CubicBinaryRecord::new(0.03, -0.01).into(),
//! );
//!
//! let parameters = CubicParameters::from_records(
//!     vec![propane, butane],
//!     vec![binary],
//!     IdentifierOption::Name,
//! )
//! .unwrap();
//! ```
use super::model::CubicModel;
use feos_core::parameter::Parameters;
use num_traits::Zero;
use serde::{Deserialize, Serialize};

/// Pure-component parameters of cubic equations of state.
///
/// The critical temperature, critical pressure, and acentric factor are
/// always required. Component-specific alpha parameters and a volume translation
/// are optional. Whether they are used is decided by the options of the equation
/// of state.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CubicRecord {
    /// Critical temperature in units of Kelvin
    pub tc: f64,
    /// Critical pressure in units of Pascal
    pub pc: f64,
    /// Acentric factor
    pub acentric_factor: f64,
    /// Component-specific alpha parameters
    #[serde(default, skip_serializing_if = "AlphaRecords::is_empty")]
    pub alpha: AlphaRecords,
    /// Constant volume translation
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub volume_translation: Option<VolumeTranslationRecord>,
}

impl CubicRecord {
    /// Create a new pure-component record without component-specific alpha parameters.
    pub fn new(tc: f64, pc: f64, acentric_factor: f64) -> Self {
        Self {
            tc,
            pc,
            acentric_factor,
            alpha: AlphaRecords::default(),
            volume_translation: None,
        }
    }

    /// Add component-specific alpha parameters to the record.
    pub fn with_alpha(mut self, alpha: AlphaRecords) -> Self {
        self.alpha = alpha;
        self
    }

    /// Add a constant volume translation to the record.
    pub fn with_volume_translation(mut self, volume_translation: VolumeTranslationRecord) -> Self {
        self.volume_translation = Some(volume_translation);
        self
    }
}

/// Constant volume translation $c$ of a substance, $v=v_\mathrm{EoS}-c$.
///
/// The translation depends on the cubic model and on the alpha function it was
/// determined with (e.g. tc-PR and tc-RK: the saturated liquid volume at $T_r=0.8$).
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct VolumeTranslationRecord {
    /// Cubic model the translation was determined for
    pub model: CubicModel,
    /// Volume translation in units of m³/mol
    pub c: f64,
}

impl VolumeTranslationRecord {
    pub fn new(model: CubicModel, c: f64) -> Self {
        Self { model, c }
    }
}

/// Component-specific alpha parameters of a substance.
///
/// At most one parameter set per alpha function. Each set declares the
/// cubic model it was fitted for.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct AlphaRecords {
    /// Soave alpha function with a component-specific parameter $m$
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub soave: Option<SoaveRecord>,
    /// Twu (1991) alpha function
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub twu: Option<TwuRecord>,
    /// Mathias-Copeman alpha function
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mathias_copeman: Option<MathiasCopemanRecord>,
}

impl AlphaRecords {
    /// Returns `true` if no component-specific alpha parameters are given.
    pub fn is_empty(&self) -> bool {
        self.soave.is_none() && self.twu.is_none() && self.mathias_copeman.is_none()
    }
}

/// Parameters of the Soave alpha function
/// $\alpha=\left(1+m\left(1-\sqrt{T_r}\right)\right)^2$.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SoaveRecord {
    /// Cubic model the parameters were fitted for
    pub model: CubicModel,
    pub m: f64,
}

/// Parameters of the Twu (1991) alpha function
/// $\alpha=T_r^{N(M-1)}\exp\left(L\left(1-T_r^{NM}\right)\right)$.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TwuRecord {
    /// Cubic model the parameters were fitted for
    pub model: CubicModel,
    pub l: f64,
    pub m: f64,
    pub n: f64,
}

/// Parameters of the Mathias-Copeman alpha function
/// $\alpha=\left(1+c_1s+c_2s^2+c_3s^3\right)^2$ with $s=1-\sqrt{T_r}$ for $T_r\leq 1$
/// and $\alpha=\left(1+c_1s\right)^2$ for $T_r>1$ (Holderbaum and Gmehling, 1991). Below the
/// critical temperature, this is the original form of Mathias and Copeman (1983).
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct MathiasCopemanRecord {
    /// Cubic model the parameters were fitted for
    pub model: CubicModel,
    pub c1: f64,
    pub c2: f64,
    pub c3: f64,
}

/// Binary interaction parameters of cubic equations of state.
///
/// $a_{ij}=\sqrt{a_ia_j}\left(1-k_{ij}\right)$ and $b_{ij}=\frac{b_i+b_j}{2}\left(1-l_{ij}\right)$.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CubicBinaryRecord {
    /// Binary interaction parameter of the energy parameter $a$
    #[serde(default, skip_serializing_if = "f64::is_zero")]
    pub k_ij: f64,
    /// Binary interaction parameter of the co-volume $b$
    #[serde(default, skip_serializing_if = "f64::is_zero")]
    pub l_ij: f64,
}

impl CubicBinaryRecord {
    pub fn new(k_ij: f64, l_ij: f64) -> Self {
        Self { k_ij, l_ij }
    }
}

/// Parameter set of cubic equations of state.
pub type CubicParameters = Parameters<CubicRecord, CubicBinaryRecord, ()>;

#[cfg(test)]
mod tests {
    use super::*;
    use feos_core::cubic::{PengRobinsonBinaryRecord, PengRobinsonRecord};
    use feos_core::parameter::{BinaryRecord, Identifier, IdentifierOption, PureRecord};

    type Pure = PureRecord<CubicRecord, ()>;
    type Binary = BinaryRecord<Identifier, CubicBinaryRecord, ()>;

    const PROPANE: &str = r#"{
        "identifier": {"name": "propane", "cas": "74-98-6"},
        "molarweight": 44.0962,
        "tc": 369.96,
        "pc": 4250000.0,
        "acentric_factor": 0.153
    }"#;

    const PROPANE_ALPHA: &str = r#"{
        "identifier": {"name": "propane"},
        "molarweight": 44.0962,
        "tc": 369.96,
        "pc": 4250000.0,
        "acentric_factor": 0.153,
        "alpha": {
            "soave": {"model": "srk", "m": 0.71},
            "twu": {"model": "pr", "l": 0.37, "m": 0.87, "n": 1.88},
            "mathias_copeman": {"model": "pr", "c1": 0.62, "c2": -0.19, "c3": 0.53}
        }
    }"#;

    fn propane_with(alpha: &str) -> String {
        format!(
            r#"{{"identifier": {{"name": "propane"}}, "tc": 369.96, "pc": 4250000.0,
                "acentric_factor": 0.153, "alpha": {alpha}}}"#
        )
    }

    #[test]
    fn record_without_alpha() {
        let record: Pure = serde_json::from_str(PROPANE).unwrap();
        assert_eq!(record.model_record, CubicRecord::new(369.96, 4.25e6, 0.153));
        assert!(record.model_record.alpha.is_empty());
    }

    #[test]
    fn record_with_alpha() {
        let record: Pure = serde_json::from_str(PROPANE_ALPHA).unwrap();
        let alpha = record.model_record.alpha;
        assert_eq!(
            alpha.soave,
            Some(SoaveRecord {
                model: CubicModel::Srk,
                m: 0.71
            })
        );
        assert_eq!(
            alpha.twu,
            Some(TwuRecord {
                model: CubicModel::Pr,
                l: 0.37,
                m: 0.87,
                n: 1.88
            })
        );
        assert_eq!(
            alpha.mathias_copeman,
            Some(MathiasCopemanRecord {
                model: CubicModel::Pr,
                c1: 0.62,
                c2: -0.19,
                c3: 0.53
            })
        );
    }

    #[test]
    fn round_trip() {
        for json in [PROPANE, PROPANE_ALPHA] {
            let record: Pure = serde_json::from_str(json).unwrap();
            let serialized = serde_json::to_string(&record).unwrap();
            let deserialized: Pure = serde_json::from_str(&serialized).unwrap();
            assert_eq!(record.model_record, deserialized.model_record);
        }
        // no empty alpha object is written
        let record: Pure = serde_json::from_str(PROPANE).unwrap();
        let value = serde_json::to_value(&record).unwrap();
        assert!(value.get("alpha").is_none());
    }

    #[test]
    fn legacy_peng_robinson_records() {
        let legacy = PengRobinsonRecord::new(369.96, 4.25e6, 0.153);
        let json = serde_json::to_string(&legacy).unwrap();
        let record: CubicRecord = serde_json::from_str(&json).unwrap();
        assert_eq!(record, CubicRecord::new(369.96, 4.25e6, 0.153));

        let legacy = PengRobinsonBinaryRecord::new(0.03);
        let json = serde_json::to_string(&legacy).unwrap();
        let record: CubicBinaryRecord = serde_json::from_str(&json).unwrap();
        assert_eq!(record, CubicBinaryRecord::new(0.03, 0.0));
    }

    #[test]
    fn missing_acentric_factor() {
        let json = r#"{"identifier": {"name": "propane"}, "tc": 369.96, "pc": 4250000.0}"#;
        assert!(serde_json::from_str::<Pure>(json).is_err());
    }

    #[test]
    #[ignore = "feos-core flattens model records into `PureRecord`, so serde does not reject unknown fields"]
    fn unknown_record_field() {
        let json = r#"{"identifier": {"name": "propane"}, "tc": 369.96, "pc": 4250000.0,
                       "acentric_factor": 0.153, "vc": 0.0002}"#;
        assert!(serde_json::from_str::<Pure>(json).is_err());
    }

    #[test]
    fn invalid_alpha_records() {
        for alpha in [
            // unknown alpha function
            r#"{"twu88": {"model": "pr", "l": 0.37, "m": 0.87, "n": 1.88}}"#,
            // missing model
            r#"{"twu": {"l": 0.37, "m": 0.87, "n": 1.88}}"#,
            // unknown model
            r#"{"twu": {"model": "vdw", "l": 0.37, "m": 0.87, "n": 1.88}}"#,
            // missing parameter
            r#"{"twu": {"model": "pr", "l": 0.37, "m": 0.87}}"#,
            // unknown parameter
            r#"{"soave": {"model": "pr", "m": 0.71, "kappa": 0.1}}"#,
        ] {
            assert!(
                serde_json::from_str::<Pure>(&propane_with(alpha)).is_err(),
                "accepted invalid alpha record: {alpha}"
            );
        }
    }

    #[test]
    fn binary_record() {
        let json = r#"{"id1": {"name": "propane"}, "id2": {"name": "butane"}, "k_ij": 0.03}"#;
        let record: Binary = serde_json::from_str(json).unwrap();
        assert_eq!(record.model_record, Some(CubicBinaryRecord::new(0.03, 0.0)));

        let json = r#"{"id1": {"name": "propane"}, "id2": {"name": "butane"}, "l_ij": -0.01}"#;
        let record: Binary = serde_json::from_str(json).unwrap();
        assert_eq!(
            record.model_record,
            Some(CubicBinaryRecord::new(0.0, -0.01))
        );
    }

    #[test]
    fn parameters_from_records() {
        let propane: Pure = serde_json::from_str(PROPANE).unwrap();
        let butane = PureRecord::new(
            Identifier::new(None, Some("butane"), None, None, None, None),
            58.123,
            CubicRecord::new(425.12, 3.796e6, 0.2),
        );
        let binary: Binary = serde_json::from_str(
            r#"{"id1": {"name": "propane"}, "id2": {"name": "butane"}, "k_ij": 0.03, "l_ij": -0.01}"#,
        )
        .unwrap();
        let parameters = CubicParameters::from_records(
            vec![propane, butane],
            vec![binary],
            IdentifierOption::Name,
        )
        .unwrap();
        let [tc, omega] = parameters.collate(|r| [r.tc, r.acentric_factor]);
        assert_eq!(tc.as_slice(), &[369.96, 425.12]);
        assert_eq!(omega.as_slice(), &[0.153, 0.2]);
        let [k_ij, l_ij] = parameters.collate_binary(|b| [b.k_ij, b.l_ij]);
        assert_eq!(k_ij[(0, 1)], 0.03);
        assert_eq!(k_ij[(1, 0)], 0.03);
        assert_eq!(l_ij[(0, 1)], -0.01);
        assert_eq!(l_ij[(1, 0)], -0.01);
        assert_eq!(k_ij[(0, 0)], 0.0);
    }
}
