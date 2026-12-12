//! The cubic equation of state, its options, and the precomputed runtime parameters.
use super::alpha::{Alpha, AlphaFunction, GeneralizedAlpha};
use super::mixing::MixingRule;
use super::model::CubicModel;
use super::parameters::CubicParameters;
use feos_core::parameter::Identifier;
use feos_core::{FeosError, FeosResult, Molarweight, ResidualDyn, StateHD, Subset};
use nalgebra::{DMatrix, DVector};
use num_dual::DualNum;
use quantity::{ANGSTROM, KB, KELVIN, METER, MOL, MolarWeight, NAV, PASCAL};
use std::fmt;

/// Volume translation of a cubic equation of state, $v=v_\mathrm{EoS}-\sum_ix_ic_i$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VolumeTranslation {
    /// No volume translation. Volume translations in the records are not used.
    None,
    /// Constant, component-specific volume translation $c_i$ (Péneloux et al., 1982), which
    /// every component has to provide. Does not change phase equilibria. At given temperature
    /// and pressure, molar volumes are shifted by $-c$ and enthalpies by $-cp$; internal
    /// energies, entropies, and heat capacities are not changed.
    Constant,
}

impl fmt::Display for VolumeTranslation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => write!(f, "no volume translation"),
            Self::Constant => write!(f, "constant volume translation"),
        }
    }
}

/// Options of a cubic equation of state.
///
/// Use the presets [CubicOptions::peng_robinson] and
/// [CubicOptions::soave_redlich_kwong] for PR and SRK, respectively.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CubicOptions {
    /// The cubic model (SRK or PR)
    pub model: CubicModel,
    /// The alpha function used for all components
    pub alpha: Alpha,
    /// The mixing rule
    pub mixing: MixingRule,
    /// The volume translation
    pub volume_translation: VolumeTranslation,
}

impl CubicOptions {
    /// Peng-Robinson with the alpha function of Peng and Robinson (1976),
    /// van der Waals one-fluid mixing rules, and no volume translation.
    pub fn peng_robinson() -> Self {
        Self {
            model: CubicModel::Pr,
            alpha: GeneralizedAlpha::PengRobinson1976.into(),
            mixing: MixingRule::VanDerWaals,
            volume_translation: VolumeTranslation::None,
        }
    }

    /// Soave-Redlich-Kwong with the alpha function of Soave (1972),
    /// van der Waals one-fluid mixing rules, and no volume translation.
    pub fn soave_redlich_kwong() -> Self {
        Self {
            model: CubicModel::Srk,
            alpha: GeneralizedAlpha::Soave1972.into(),
            mixing: MixingRule::VanDerWaals,
            volume_translation: VolumeTranslation::None,
        }
    }

    /// Replace the alpha function.
    pub fn alpha(mut self, alpha: impl Into<Alpha>) -> Self {
        self.alpha = alpha.into();
        self
    }

    /// Replace the volume translation.
    pub fn volume_translation(mut self, volume_translation: VolumeTranslation) -> Self {
        self.volume_translation = volume_translation;
        self
    }
}

/// Parameters of a cubic equation of state, precomputed from the
/// parameter set and the options.
pub struct CubicPars {
    /// Universal parameter $\delta_1$
    pub delta1: f64,
    /// Universal parameter $\delta_2$
    pub delta2: f64,
    /// Critical temperatures in units of K
    pub tc: DVector<f64>,
    /// Energy parameters $a_{c,i}/k_B$ in units of K*Å³
    pub ac: DVector<f64>,
    /// $\sqrt{a_{c,i}/k_B}$, precomputed for the mixing rule
    pub sqrt_ac: DVector<f64>,
    /// Co-volumes in units of Å³
    pub b: DVector<f64>,
    /// Alpha function of every component
    pub alpha: Vec<AlphaFunction>,
    /// $1-k_{ij}$
    pub one_minus_k_ij: DMatrix<f64>,
    /// Cross co-volumes in units of Å³
    pub b_ij: DMatrix<f64>,
    /// Volume translations in units of Å³ (zero without volume translation)
    pub c: DVector<f64>,
}

impl CubicPars {
    /// Validate the parameters against the options and precompute all model parameters.
    pub fn new(parameters: &CubicParameters, options: &CubicOptions) -> FeosResult<Self> {
        let model = options.model;
        if let Alpha::Generalized(alpha) = options.alpha
            && !alpha.is_valid_for(model)
        {
            return Err(FeosError::IncompatibleParameters(format!(
                "The {alpha} alpha function is not valid for the {model} equation of state."
            )));
        }

        let identifiers = parameters.identifiers();
        let mut errors = Vec::new();
        let mut alpha = Vec::with_capacity(parameters.pure.len());
        for (i, p) in parameters.pure.iter().enumerate() {
            let r = &p.model_record;
            let label = component_label(i, identifiers[i]);
            if !(r.tc.is_finite() && r.tc > 0.0) {
                errors.push(format!("{label}: invalid critical temperature {}", r.tc));
            }
            if !(r.pc.is_finite() && r.pc > 0.0) {
                errors.push(format!("{label}: invalid critical pressure {}", r.pc));
            }
            if !r.acentric_factor.is_finite() {
                errors.push(format!(
                    "{label}: invalid acentric factor {}",
                    r.acentric_factor
                ));
            }
            match options.alpha.alpha_function(model, r) {
                Ok(a) => alpha.push(a),
                Err(e) => errors.push(format!("{label}: {}", message(e))),
            }
            if options.volume_translation == VolumeTranslation::Constant {
                match r.volume_translation {
                    None => errors.push(format!("{label}: no volume translation")),
                    Some(t) if t.model != model => errors.push(format!(
                        "{label}: the volume translation was determined for {}, not for {model}",
                        t.model
                    )),
                    Some(_) => (),
                }
            }
        }
        for b in &parameters.binary {
            let r = &b.model_record;
            if !(r.k_ij.is_finite() && r.l_ij.is_finite()) {
                errors.push(format!(
                    "{} / {}: invalid binary parameters k_ij={}, l_ij={}",
                    component_label(b.id1, identifiers[b.id1]),
                    component_label(b.id2, identifiers[b.id2]),
                    r.k_ij,
                    r.l_ij
                ));
            }
        }
        if !errors.is_empty() {
            return Err(FeosError::IncompatibleParameters(format!(
                "Invalid parameters for the {model} equation of state with the {} alpha function:\n  {}",
                options.alpha,
                errors.join("\n  ")
            )));
        }

        let critical = model.critical_constants();
        // Boltzmann constant in units of Pa·Å³/K
        let kb = KB.convert_into(PASCAL * ANGSTROM.powi::<3>() / KELVIN);
        let [tc, pc] = parameters.collate(|r| [r.tc, r.pc]);
        let ac = tc.zip_map(&pc, |tc, pc| critical.omega_a * kb * tc * tc / pc);
        let b = tc.zip_map(&pc, |tc, pc| critical.omega_b * kb * tc / pc);
        let c = match options.volume_translation {
            VolumeTranslation::None => DVector::zeros(b.len()),
            VolumeTranslation::Constant => {
                // validated above
                let c = DVector::from_iterator(
                    b.len(),
                    parameters
                        .pure
                        .iter()
                        .map(|p| p.model_record.volume_translation.unwrap().c),
                );
                let c = c * volume_per_molecule();
                validate_volume_translation(&c, &b, |i| component_label(i, identifiers[i]))?;
                c
            }
        };
        let [k_ij, l_ij] = parameters.collate_binary(|r| [r.k_ij, r.l_ij]);
        Ok(Self::from_parts(
            model,
            options.mixing,
            tc,
            ac,
            b,
            c,
            alpha,
            &k_ij,
            &l_ij,
        ))
    }

    /// Assemble the parameters from validated pure-component parameters in reduced
    /// units (`ac` in K·Å³, `b` and `c` in Å³) and the binary interaction parameters.
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn from_parts(
        model: CubicModel,
        mixing: MixingRule,
        tc: DVector<f64>,
        ac: DVector<f64>,
        b: DVector<f64>,
        c: DVector<f64>,
        alpha: Vec<AlphaFunction>,
        k_ij: &DMatrix<f64>,
        l_ij: &DMatrix<f64>,
    ) -> Self {
        let (delta1, delta2) = model.delta();
        // Irrefutable while van der Waals is the only mixing rule. Adding a
        // mixing rule turns this into a compile error at the right place.
        let MixingRule::VanDerWaals = mixing;
        let one_minus_k_ij = k_ij.map(|k| 1.0 - k);
        let n = b.len();
        let b_ij = DMatrix::from_fn(n, n, |i, j| 0.5 * (b[i] + b[j]) * (1.0 - l_ij[(i, j)]));
        let sqrt_ac = ac.map(f64::sqrt);
        Self {
            delta1,
            delta2,
            tc,
            ac,
            sqrt_ac,
            b,
            alpha,
            one_minus_k_ij,
            b_ij,
            c,
        }
    }

    /// Returns `true` if any component has a non-zero volume translation.
    pub(crate) fn is_translated(&self) -> bool {
        self.c.iter().any(|&c| c != 0.0)
    }

    /// Volume translation of the mixture.
    pub(crate) fn c_mix<D: DualNum<Primitive = f64> + Copy>(&self, molefracs: &DVector<D>) -> D {
        molefracs
            .iter()
            .zip(self.c.iter())
            .fold(D::zero(), |acc, (&x, &c)| acc + x * c)
    }

    /// Maximum density of the mixture: the maximum density $0.9/b$ of the untranslated model,
    /// shifted by the volume translation, i.e., $1/(b/0.9-c)=0.9/(b-0.9c)$.
    pub(crate) fn max_density<D: DualNum<Primitive = f64> + Copy>(
        &self,
        molefracs: &DVector<D>,
    ) -> D {
        (self.b_mix(molefracs) - self.c_mix(molefracs) * 0.9).recip() * 0.9
    }

    /// Co-volume of the mixture.
    pub(crate) fn b_mix<D: DualNum<Primitive = f64> + Copy>(&self, molefracs: &DVector<D>) -> D {
        let x = molefracs;
        let mut b = D::zero();
        for i in 0..self.b.len() {
            let mut off_diagonal = D::zero();
            for j in i + 1..self.b.len() {
                off_diagonal += x[j] * self.b_ij[(i, j)];
            }
            b += x[i] * (x[i] * self.b_ij[(i, i)] + off_diagonal * 2.0);
        }
        b
    }

    /// Reduced residual Helmholtz energy density of the cubic contribution in units of Å⁻³.
    pub(crate) fn helmholtz_energy_density<D: DualNum<Primitive = f64> + Copy>(
        &self,
        state: &StateHD<D>,
    ) -> D {
        let t = state.temperature;
        let x = &state.molefracs;
        let density = state.partial_density.sum();
        let a = self.a_mix(t, x);
        let b = self.b_mix(x);
        let c = self.c_mix(x);
        helmholtz_energy_density(self.delta1, self.delta2, t, density, a, b, c)
    }

    /// Energy parameter of the mixture.
    fn a_mix<D: DualNum<Primitive = f64> + Copy>(
        &self,
        temperature: D,
        molefracs: &DVector<D>,
    ) -> D {
        let n = self.b.len();
        let x_sqrt_a: Vec<D> = (0..n)
            .map(|i| {
                let sqrt_alpha = self.alpha[i].sqrt_alpha(temperature / self.tc[i]);
                molefracs[i] * sqrt_alpha * self.sqrt_ac[i]
            })
            .collect();
        let mut a = D::zero();
        for i in 0..n {
            let mut off_diagonal = D::zero();
            for j in i + 1..n {
                off_diagonal += x_sqrt_a[j] * self.one_minus_k_ij[(i, j)];
            }
            a += x_sqrt_a[i] * (x_sqrt_a[i] * self.one_minus_k_ij[(i, i)] + off_diagonal * 2.0);
        }
        a
    }
}

/// Reduced residual Helmholtz energy density in units of Å⁻³.
///
/// With the volume translation $c$, this is $A^\mathrm{res}(T,V+C)-nRT\ln\frac{V+C}{V}$ of the
/// untranslated cubic, i.e., $b\to b-c$ in the repulsion and $\delta b\to\delta b+c$ in the
/// attraction. For $c=0$, the operations are exactly those of the untranslated cubic.
fn helmholtz_energy_density<D: DualNum<Primitive = f64> + Copy>(
    delta1: f64,
    delta2: f64,
    temperature: D,
    density: D,
    a: D,
    b: D,
    c: D,
) -> D {
    let b_rho = b * density;
    let c_rho = c * density;
    let repulsion = -density * (-(b_rho - c_rho)).ln_1p();
    let attraction = density * a / (temperature * b * (delta1 - delta2))
        * ((b_rho * delta1 + c_rho).ln_1p() - (b_rho * delta2 + c_rho).ln_1p());
    repulsion - attraction
}

/// Conversion factor of volumes from m³/mol to Å³ per molecule.
pub(crate) fn volume_per_molecule() -> f64 {
    METER.powi::<3>().convert_into(ANGSTROM.powi::<3>()) / NAV.convert_into(1.0 / MOL)
}

/// Volume translations (in Å³) have to be finite and smaller than the co-volume.
pub(crate) fn validate_volume_translation(
    c: &DVector<f64>,
    b: &DVector<f64>,
    label: impl Fn(usize) -> String,
) -> FeosResult<()> {
    let to_si = 1.0 / volume_per_molecule();
    let errors: Vec<_> = c
        .iter()
        .zip(b.iter())
        .enumerate()
        .filter(|&(_, (&c, &b))| !(c.is_finite() && c < b))
        .map(|(i, (&c, &b))| {
            format!(
                "{}: invalid volume translation c={} m³/mol, it has to be smaller than the co-volume b={} m³/mol",
                label(i),
                c * to_si,
                b * to_si
            )
        })
        .collect();
    if errors.is_empty() {
        Ok(())
    } else {
        Err(FeosError::IncompatibleParameters(format!(
            "Invalid volume translation:\n  {}",
            errors.join("\n  ")
        )))
    }
}

/// Cubic equation of state.
pub struct Cubic {
    pub parameters: CubicParameters,
    options: CubicOptions,
    pars: CubicPars,
}

impl Cubic {
    /// Cubic equation of state with the given options.
    ///
    /// Returns an error if the parameters are invalid or incompatible with the options.
    pub fn with_options(parameters: CubicParameters, options: CubicOptions) -> FeosResult<Self> {
        let pars = CubicPars::new(&parameters, &options)?;
        Ok(Self {
            parameters,
            options,
            pars,
        })
    }

    /// Peng-Robinson equation of state with the options of [CubicOptions::peng_robinson].
    pub fn peng_robinson(parameters: CubicParameters) -> FeosResult<Self> {
        Self::with_options(parameters, CubicOptions::peng_robinson())
    }

    /// Soave-Redlich-Kwong equation of state with the options of [CubicOptions::soave_redlich_kwong].
    pub fn soave_redlich_kwong(parameters: CubicParameters) -> FeosResult<Self> {
        Self::with_options(parameters, CubicOptions::soave_redlich_kwong())
    }

    /// The options of the equation of state.
    pub fn options(&self) -> &CubicOptions {
        &self.options
    }

    /// The precomputed parameters of the equation of state.
    pub fn pars(&self) -> &CubicPars {
        &self.pars
    }
}

impl ResidualDyn for Cubic {
    fn components(&self) -> usize {
        self.pars.b.len()
    }

    fn compute_max_density<D: DualNum<Primitive = f64> + Copy>(&self, molefracs: &DVector<D>) -> D {
        self.pars.max_density(molefracs)
    }

    fn for_each_contribution<D: DualNum<Primitive = f64> + Copy>(
        &self,
        state: &StateHD<D>,
        mut f: impl FnMut(&'static str, D),
    ) {
        f("Cubic", self.pars.helmholtz_energy_density(state));
    }
}

impl Subset for Cubic {
    fn subset(&self, component_list: &[usize]) -> Self {
        Self::with_options(self.parameters.subset(component_list), self.options)
            .expect("a subset of valid parameters is always valid")
    }
}

impl Molarweight for Cubic {
    fn molar_weight(&self) -> MolarWeight<DVector<f64>> {
        self.parameters.molar_weight.clone()
    }
}

/// Name (or CAS number) and index of a component for error messages.
pub(crate) fn component_label(index: usize, identifier: &Identifier) -> String {
    match identifier.name.as_deref().or(identifier.cas.as_deref()) {
        Some(name) => format!("{name} (component {index})"),
        None => format!("component {index}"),
    }
}

/// The message of an error without the generic prefix.
pub(crate) fn message(error: FeosError) -> String {
    match error {
        FeosError::IncompatibleParameters(message) => message,
        error => error.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cubic::alpha::ParameterizedAlpha;
    use crate::cubic::parameters::{AlphaRecords, CubicBinaryRecord, CubicRecord, TwuRecord};
    use approx::assert_relative_eq;
    use feos_core::parameter::PureRecord;

    /// Gas constant in J/(mol K) and Avogadro constant in 1/mol (both exact, SI 2019).
    const RGAS: f64 = 8.31446261815324;
    const NAV: f64 = 6.02214076e23;

    fn record(name: &str, tc: f64, pc: f64, w: f64) -> PureRecord<CubicRecord, ()> {
        PureRecord::new(
            Identifier::new(None, Some(name), None, None, None, None),
            1.0,
            CubicRecord::new(tc, pc, w),
        )
    }

    fn with_twu(
        record: PureRecord<CubicRecord, ()>,
        model: CubicModel,
    ) -> PureRecord<CubicRecord, ()> {
        let alpha = AlphaRecords {
            twu: Some(TwuRecord {
                model,
                l: 0.37,
                m: 0.87,
                n: 1.88,
            }),
            ..Default::default()
        };
        PureRecord::new(
            record.identifier,
            record.molarweight,
            record.model_record.with_alpha(alpha),
        )
    }

    fn propane() -> PureRecord<CubicRecord, ()> {
        record("propane", 369.96, 4.25e6, 0.153)
    }

    fn butane() -> PureRecord<CubicRecord, ()> {
        record("butane", 425.12, 3.796e6, 0.2)
    }

    fn pentane() -> PureRecord<CubicRecord, ()> {
        record("pentane", 469.7, 3.37e6, 0.252)
    }

    fn error_message(parameters: &CubicParameters, options: &CubicOptions) -> String {
        match CubicPars::new(parameters, options) {
            Ok(_) => panic!("invalid parameters were accepted"),
            Err(e) => message(e),
        }
    }

    #[test]
    fn presets() {
        let pr = CubicOptions::peng_robinson();
        assert_eq!(pr.model, CubicModel::Pr);
        assert_eq!(
            pr.alpha,
            Alpha::Generalized(GeneralizedAlpha::PengRobinson1976)
        );
        let srk = CubicOptions::soave_redlich_kwong();
        assert_eq!(srk.model, CubicModel::Srk);
        assert_eq!(srk.alpha, Alpha::Generalized(GeneralizedAlpha::Soave1972));
        let twu = pr.alpha(ParameterizedAlpha::Twu);
        assert_eq!(twu.alpha, Alpha::Parameterized(ParameterizedAlpha::Twu));
    }

    /// The pure-component parameters in reduced units agree with the molar
    /// expressions a = Ωa R² Tc² / pc and b = Ωb R Tc / pc.
    #[test]
    fn pure_component_parameters() {
        let parameters = CubicParameters::new_pure(propane()).unwrap();
        for options in [
            CubicOptions::peng_robinson(),
            CubicOptions::soave_redlich_kwong(),
        ] {
            let pars = CubicPars::new(&parameters, &options).unwrap();
            let c = options.model.critical_constants();
            let (tc, pc) = (369.96, 4.25e6);
            let a_molar = pars.ac[0] * (RGAS / NAV) * NAV * NAV * 1e-30;
            let b_molar = pars.b[0] * NAV * 1e-30;
            assert_relative_eq!(
                a_molar,
                c.omega_a * RGAS * RGAS * tc * tc / pc,
                max_relative = 1e-14
            );
            assert_relative_eq!(b_molar, c.omega_b * RGAS * tc / pc, max_relative = 1e-14);
            assert_eq!(pars.tc[0], tc);
            assert_eq!((pars.delta1, pars.delta2), options.model.delta());
        }
    }

    #[test]
    fn alpha_functions() {
        let parameters = CubicParameters::new_binary(
            [
                with_twu(propane(), CubicModel::Pr),
                with_twu(butane(), CubicModel::Pr),
            ],
            None,
            vec![],
        )
        .unwrap();
        let options = CubicOptions::peng_robinson();
        let pars = CubicPars::new(&parameters, &options).unwrap();
        assert!(
            pars.alpha
                .iter()
                .all(|a| matches!(a, AlphaFunction::Soave { .. }))
        );

        let pars = CubicPars::new(&parameters, &options.alpha(ParameterizedAlpha::Twu)).unwrap();
        assert_eq!(
            pars.alpha,
            vec![
                AlphaFunction::Twu {
                    l: 0.37,
                    m: 0.87,
                    n: 1.88
                };
                2
            ]
        );
    }

    #[test]
    fn binary_parameters() {
        let parameters = CubicParameters::new_binary(
            [propane(), butane()],
            Some(CubicBinaryRecord::new(0.03, -0.01)),
            vec![],
        )
        .unwrap();
        let pars = CubicPars::new(&parameters, &CubicOptions::peng_robinson()).unwrap();
        let (b0, b1) = (pars.b[0], pars.b[1]);
        assert_eq!(pars.one_minus_k_ij[(0, 0)], 1.0);
        assert_eq!(pars.one_minus_k_ij[(0, 1)], 0.97);
        assert_eq!(pars.one_minus_k_ij[(1, 0)], 0.97);
        assert_eq!(pars.b_ij[(0, 0)], b0);
        assert_eq!(pars.b_ij[(1, 1)], b1);
        assert_relative_eq!(
            pars.b_ij[(0, 1)],
            0.5 * (b0 + b1) * 1.01,
            max_relative = 1e-15
        );
        assert_eq!(pars.b_ij[(0, 1)], pars.b_ij[(1, 0)]);
    }

    #[test]
    fn generalized_alpha_for_wrong_model() {
        let parameters = CubicParameters::new_pure(propane()).unwrap();
        let options = CubicOptions::peng_robinson().alpha(GeneralizedAlpha::Soave1972);
        let msg = error_message(&parameters, &options);
        assert!(msg.contains("Soave (1972)") && msg.contains("PR"), "{msg}");
    }

    /// All failing components are listed, valid ones are not.
    #[test]
    fn parameterized_alpha_errors() {
        let parameters = CubicParameters::new(
            vec![
                with_twu(propane(), CubicModel::Pr),
                butane(),
                with_twu(pentane(), CubicModel::Srk),
            ],
            vec![],
        )
        .unwrap();
        let options = CubicOptions::peng_robinson().alpha(ParameterizedAlpha::Twu);
        let msg = error_message(&parameters, &options);
        assert!(!msg.contains("propane"), "{msg}");
        assert!(
            msg.contains("butane (component 1): No Twu alpha parameters"),
            "{msg}"
        );
        assert!(
            msg.contains("pentane (component 2): The Twu alpha parameters were fitted for SRK"),
            "{msg}"
        );
    }

    #[test]
    fn invalid_pure_component_parameters() {
        let parameters = CubicParameters::new(
            vec![
                record("a", 0.0, 4.25e6, 0.1),
                record("b", 300.0, -1.0, 0.1),
                record("c", 300.0, 4.25e6, f64::NAN),
            ],
            vec![],
        )
        .unwrap();
        let msg = error_message(&parameters, &CubicOptions::peng_robinson());
        assert!(
            msg.contains("a (component 0): invalid critical temperature"),
            "{msg}"
        );
        assert!(
            msg.contains("b (component 1): invalid critical pressure"),
            "{msg}"
        );
        assert!(
            msg.contains("c (component 2): invalid acentric factor"),
            "{msg}"
        );
    }

    #[test]
    fn invalid_binary_parameters() {
        let parameters = CubicParameters::new_binary(
            [propane(), butane()],
            Some(CubicBinaryRecord::new(f64::NAN, 0.0)),
            vec![],
        )
        .unwrap();
        let msg = error_message(&parameters, &CubicOptions::peng_robinson());
        assert!(
            msg.contains("propane (component 0) / butane (component 1)"),
            "{msg}"
        );
    }
}
