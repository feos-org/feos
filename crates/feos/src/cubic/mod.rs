//! Cubic equations of state: Soave-Redlich-Kwong (SRK) and Peng-Robinson (PR).
//!
//! The residual Helmholtz energy is written in the generic two-parameter form
//!
//! $$\frac{\beta A^\mathrm{res}}{N}=-\ln\left(1-b\rho\right)-\frac{a(T)}{k_BT\,b\left(\delta_1-\delta_2\right)}\ln\frac{1+\delta_1b\rho}{1+\delta_2b\rho}$$
//!
//! where $\delta_1$ and $\delta_2$ are fixed by the [CubicModel]. The pure-component parameters are
//!
//! $$a_i(T)=\Omega_a\frac{k_B^2T_{c,i}^2}{p_{c,i}}\alpha_i\left(\frac{T}{T_{c,i}}\right),~~~~b_i=\Omega_b\frac{k_BT_{c,i}}{p_{c,i}}$$
//!
//! with $\Omega_a$ and $\Omega_b$ computed exactly from $\delta_1$ and $\delta_2$
//! ([CriticalConstants]), so that every component reproduces its critical temperature and pressure.
//!
//! With a constant [VolumeTranslation] $c$, $b\to b-c$ in the repulsive term and
//! $\delta_kb\to\delta_kb+c$ in the attractive term; phase equilibria are not changed.
//!
//! # Configuration
//!
//! Data and modelling choices are kept separate:
//!
//! - The records ([CubicRecord], [CubicBinaryRecord]) hold data: $T_c$, $p_c$, the acentric
//!   factor (always required), optional component-specific alpha parameters ([AlphaRecords])
//!   and volume translations ([VolumeTranslationRecord]), and the binary interaction
//!   parameters $k_{ij}$ and $l_{ij}$.
//! - The [CubicOptions] hold the choices: the [CubicModel], the [Alpha] function, the
//!   [MixingRule], and the [VolumeTranslation]. There is no default; the presets
//!   [CubicOptions::peng_robinson] and [CubicOptions::soave_redlich_kwong] provide the classic
//!   (untranslated) combinations.
//!
//! The alpha function is used for all components and is either
//!
//! - a [GeneralizedAlpha] that depends only on the acentric factor, or
//! - a [ParameterizedAlpha] (Soave, Twu, Mathias-Copeman) with component-specific parameters
//!   taken from the records. Each parameter set declares the cubic model it was fitted for.
//!
//! There are no silent fallbacks: if a generalized alpha function is not valid for the model,
//! if component-specific alpha parameters or a selected volume translation are missing or were
//! determined for a different model, or if parameters are invalid, constructing the equation of
//! state fails and the error lists all affected components.
//!
//! # Example
//!
//! ```
//! # use std::error::Error;
//! use feos::cubic::{Cubic, CubicOptions, CubicParameters, CubicRecord, ParameterizedAlpha};
//! use feos_core::parameter::PureRecord;
//! use feos_core::{Contributions, PhaseEquilibrium};
//! use quantity::KELVIN;
//!
//! let json = r#"[{
//!     "identifier": {"name": "propane"},
//!     "molarweight": 44.096,
//!     "tc": 369.96,
//!     "pc": 4.25e6,
//!     "acentric_factor": 0.153,
//!     "alpha": {"twu": {"model": "pr", "l": 0.37, "m": 0.87, "n": 1.88}}
//! }]"#;
//! let records: Vec<PureRecord<CubicRecord, ()>> = serde_json::from_str(json)?;
//! let parameters = || CubicParameters::new(records.clone(), vec![]);
//!
//! // Peng-Robinson with the generalized alpha function of Peng and Robinson (1976).
//! let pr = Cubic::peng_robinson(parameters()?)?;
//!
//! // Peng-Robinson with the Twu alpha function and the parameters from the record.
//! let options = CubicOptions::peng_robinson().alpha(ParameterizedAlpha::Twu);
//! let pr_twu = Cubic::with_options(parameters()?, options)?;
//!
//! // The Twu parameters were fitted for PR, so they cannot be used with SRK.
//! let options = CubicOptions::soave_redlich_kwong().alpha(ParameterizedAlpha::Twu);
//! assert!(Cubic::with_options(parameters()?, options).is_err());
//!
//! for eos in [&pr, &pr_twu] {
//!     let vle = PhaseEquilibrium::pure(&eos, 300.0 * KELVIN, None, Default::default())?;
//!     println!("{}", vle.vapor().pressure(Contributions::Total));
//! }
//! # Ok::<(), Box<dyn Error>>(())
//! ```

mod alpha;
pub mod cpa;
mod eos;
mod mixing;
mod model;
mod parameters;

pub use alpha::{Alpha, AlphaFunction, GeneralizedAlpha, ParameterizedAlpha, TwuConstants};
pub use eos::{Cubic, CubicOptions, CubicPars, VolumeTranslation};
pub use mixing::MixingRule;
pub use model::{CriticalConstants, CubicModel};
pub use parameters::{
    AlphaRecords, CubicBinaryRecord, CubicParameters, CubicRecord, MathiasCopemanRecord,
    SoaveRecord, TwuRecord, VolumeTranslationRecord,
};
