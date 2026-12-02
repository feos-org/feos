//! Cubic plus association (CPA) equations of state.
//!
//! The residual Helmholtz energy is the sum of a cubic contribution (SRK or PR with the Soave
//! alpha function) and Wertheim's association contribution
//! ([Kontogeorgis et al., 1996](https://doi.org/10.1021/ie9600203)). The association strength is
//!
//! $$\Delta^{A_iB_j}=g(\eta)\left[\exp\left(\frac{\varepsilon^{A_iB_j}}{k_BT}\right)-1\right]b_{ij}\beta^{A_iB_j},~~~~\eta=\frac{b\rho}{4}$$
//!
//! with the cross co-volume $b_{ij}=\frac{b_i+b_j}{2}\left(1-l_{ij}\right)$ of the mixing rule
//! (the arithmetic mean of the original CPA for $l_{ij}=0$)
//! and either the Carnahan-Starling form of the radial distribution function (original CPA)
//! or the simplified form $g=1/(1-1.9\eta)$ (sCPA,
//! [Kontogeorgis et al., 1999](https://doi.org/10.1016/S0378-3812(99)00060-6)).
//!
//! # Configuration
//!
//! - The pure-component records ([CpaRecord]) hold $T_c$, $a_0$, $b$, $c_1$, and optionally a
//!   volume translation, and declare the [CpaModel] the parameters were fitted for: the cubic
//!   model and, for components with association sites, the [RadialDistribution]. Association
//!   sites use the feos-core association records with [CpaAssociationRecord]
//!   ($\varepsilon/k_B$, $\beta$).
//! - The binary records ([CpaBinaryRecord]) hold $k_{ij}$ and $l_{ij}$, and optionally binary
//!   association records with explicit cross-association parameters, e.g. for induced
//!   association.
//! - The [CpaOptions] hold the cubic model, the radial distribution function, the
//!   [CrossAssociation] rule (CR-1 or Elliott) for pairs of sites that both have association
//!   parameters but no binary association record, and the
//!   [VolumeTranslation](crate::cubic::VolumeTranslation).
//!
//! There are no silent fallbacks: if a record was fitted for a different cubic model or radial
//! distribution function, if a component with association sites does not declare its radial
//! distribution function, if parameters are invalid, or if a selected volume translation is
//! missing or invalid, constructing the equation of state fails and the error lists all
//! affected components. Association sites without a partner in the mixture (e.g. a component
//! with donor sites only) and association parameters of zero are valid; they do not
//! contribute.
//! Components without CPA parameters can be converted explicitly from critical data with
//! [CpaRecord::from_critical].
//!
//! # Example
//!
//! ```
//! # use std::error::Error;
//! use feos::cubic::cpa::{Cpa, CpaParameters, CpaRecord};
//! use feos::cubic::{CubicModel, GeneralizedAlpha};
//! use feos_core::parameter::{Identifier, PureRecord};
//! use feos_core::{Contributions, PhaseEquilibrium};
//! use quantity::{KELVIN, PASCAL};
//!
//! // water (4C) with sCPA parameters
//! let json = r#"{
//!     "identifier": {"name": "water"},
//!     "molarweight": 18.015,
//!     "tc": 647.13,
//!     "a0": 0.12277,
//!     "b": 1.4515e-5,
//!     "c1": 0.67359,
//!     "model": {"cubic": "srk", "rdf": "scpa"},
//!     "association_sites": [{"epsilon_k_ab": 2003.1, "beta_ab": 0.0692, "na": 2, "nb": 2}]
//! }"#;
//! let water: PureRecord<CpaRecord, _> = serde_json::from_str(json)?;
//!
//! // methane, converted explicitly from critical data
//! let record = CpaRecord::from_critical(
//!     190.564,
//!     4.5992e6,
//!     0.01142,
//!     CubicModel::Srk,
//!     GeneralizedAlpha::Soave1972,
//! )?;
//! let identifier = Identifier::new(None, Some("methane"), None, None, None, None);
//! let methane = PureRecord::new(identifier, 16.043, record);
//!
//! let parameters = || CpaParameters::new_binary([water.clone(), methane.clone()], None, vec![]);
//! let mixture = Cpa::srk_scpa(parameters()?)?;
//! println!("{}", mixture.options()); // SRK-CPA (sCPA, CR-1)
//!
//! // The water parameters were fitted for sCPA, so they cannot be used with the original CPA.
//! assert!(Cpa::srk_cpa(parameters()?).is_err());
//!
//! let water = Cpa::srk_scpa(CpaParameters::new_pure(water)?)?;
//! let vle = PhaseEquilibrium::pure(&&water, 373.15 * KELVIN, None, Default::default())?;
//! let p = vle.vapor().pressure(Contributions::Total).convert_into(PASCAL);
//! assert!((p / 101325.0 - 1.0).abs() < 0.03);
//! # Ok::<(), Box<dyn Error>>(())
//! ```

mod association;
mod eos;
mod parameters;

pub use association::CpaAssociation;
pub use eos::{Cpa, CpaOptions, CpaPars, CrossAssociation};
pub use parameters::{
    CpaAssociationRecord, CpaBinaryRecord, CpaModel, CpaParameters, CpaRecord, RadialDistribution,
};
