//! Options and precomputed parameters of CPA equations of state.
use super::association::CpaAssociation;
use super::parameters::{CpaParameters, RadialDistribution};
use crate::cubic::eos::{component_label, validate_volume_translation, volume_per_molecule};
use crate::cubic::{AlphaFunction, CubicModel, CubicPars, MixingRule, VolumeTranslation};
use feos_core::parameter::AssociationSite;
use feos_core::{FeosError, FeosResult, Molarweight, ResidualDyn, StateHD, Subset};
use nalgebra::DVector;
use num_dual::DualNum;
use quantity::{ANGSTROM, KB, KELVIN, METER, MOL, MolarWeight, NAV, PASCAL};
use std::fmt;

/// Combining rule for the cross-association between sites of different components.
///
/// Used for pairs of sites that both have association parameters ($\varepsilon_i$, $\beta_i$
/// of the site of component $i$) and no binary association record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CrossAssociation {
    /// CR-1: $\varepsilon_{ij}=\frac{\varepsilon_i+\varepsilon_j}{2}$, $\beta_{ij}=\sqrt{\beta_i\beta_j}$
    Cr1,
    /// Elliott combining rule: $\Delta_{ij}=\sqrt{\Delta_i\Delta_j}$ with the association
    /// strengths $\Delta_i$ computed from the parameters of each site (also for sites without
    /// a partner on the same component, e.g. donor-only components)
    Ecr,
}

impl fmt::Display for CrossAssociation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cr1 => write!(f, "CR-1"),
            Self::Ecr => write!(f, "ECR"),
        }
    }
}

/// Options of a CPA equation of state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CpaOptions {
    /// The cubic model (SRK or PR)
    pub model: CubicModel,
    /// The radial distribution function
    pub rdf: RadialDistribution,
    /// The combining rule for cross-association
    pub cross_association: CrossAssociation,
    /// The mixing rule of the cubic contribution
    pub mixing: MixingRule,
    /// The volume translation
    pub volume_translation: VolumeTranslation,
    /// Maximum number of iterations for the fractions of non-bonded sites
    pub max_iter_cross_assoc: usize,
    /// Tolerance for the fractions of non-bonded sites
    pub tol_cross_assoc: f64,
}

impl CpaOptions {
    /// SRK with the Carnahan-Starling radial distribution function (original CPA) and CR-1.
    pub fn srk_cpa() -> Self {
        Self::new(CubicModel::Srk, RadialDistribution::CarnahanStarling)
    }

    /// SRK with the simplified radial distribution function (sCPA) and CR-1.
    pub fn srk_scpa() -> Self {
        Self::new(CubicModel::Srk, RadialDistribution::Simplified)
    }

    /// The given cubic model and radial distribution function with CR-1 and no volume
    /// translation.
    pub fn new(model: CubicModel, rdf: RadialDistribution) -> Self {
        Self {
            model,
            rdf,
            cross_association: CrossAssociation::Cr1,
            mixing: MixingRule::VanDerWaals,
            volume_translation: VolumeTranslation::None,
            max_iter_cross_assoc: 50,
            tol_cross_assoc: 1e-10,
        }
    }

    /// Replace the combining rule for cross-association.
    pub fn cross_association(mut self, cross_association: CrossAssociation) -> Self {
        self.cross_association = cross_association;
        self
    }

    /// Replace the volume translation.
    pub fn volume_translation(mut self, volume_translation: VolumeTranslation) -> Self {
        self.volume_translation = volume_translation;
        self
    }
}

impl fmt::Display for CpaOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}-CPA ({}, {})",
            self.model, self.rdf, self.cross_association
        )?;
        if self.volume_translation != VolumeTranslation::None {
            write!(f, " with {}", self.volume_translation)?;
        }
        Ok(())
    }
}

/// Parameters of a CPA equation of state, precomputed from the parameter set and the options.
pub struct CpaPars {
    /// Parameters of the cubic contribution in reduced units
    pub cubic: CubicPars,
    /// The radial distribution function
    pub rdf: RadialDistribution,
    /// The combining rule for cross-association
    pub cross_association: CrossAssociation,
    /// The association contribution
    pub association: CpaAssociation,
}

impl CpaPars {
    /// Validate the parameters against the options and precompute all model parameters.
    ///
    /// Every invalid component, binary interaction, and association site is listed in the
    /// returned error.
    ///
    /// Association sites that take part in no association pair are valid: e.g. a pure
    /// component with donor sites only, or a solvating component without its partner. They
    /// do not contribute to the Helmholtz energy.
    pub fn new(parameters: &CpaParameters, options: &CpaOptions) -> FeosResult<Self> {
        let identifiers = parameters.identifiers();
        let assoc = &parameters.association;
        let label = |i: usize| component_label(i, identifiers[i]);
        let mut errors = Vec::new();

        let has_sites = |i: usize| {
            [&assoc.sites_a, &assoc.sites_b, &assoc.sites_c]
                .iter()
                .any(|sites| sites.iter().any(|s| s.assoc_comp == i))
        };
        for (i, p) in parameters.pure.iter().enumerate() {
            let r = &p.model_record;
            if r.model.cubic != options.model {
                errors.push(format!(
                    "{}: the parameters were fitted for {}, not for {}",
                    label(i),
                    r.model.cubic,
                    options.model
                ));
            }
            match (has_sites(i), r.model.rdf) {
                (true, None) => errors.push(format!(
                    "{}: an associating component has to declare the radial distribution function",
                    label(i)
                )),
                (_, Some(rdf)) if rdf != options.rdf => errors.push(format!(
                    "{}: the parameters were fitted for {rdf}, not for {}",
                    label(i),
                    options.rdf
                )),
                _ => (),
            }
            for (name, value) in [("tc", r.tc), ("a0", r.a0), ("b", r.b)] {
                if !(value.is_finite() && value > 0.0) {
                    errors.push(format!("{}: invalid {name} {value}", label(i)));
                }
            }
            if !r.c1.is_finite() {
                errors.push(format!("{}: invalid c1 {}", label(i), r.c1));
            }
            if options.volume_translation == VolumeTranslation::Constant
                && r.volume_translation.is_none()
            {
                errors.push(format!("{}: no volume translation", label(i)));
            }
        }

        for b in &parameters.binary {
            let r = &b.model_record;
            if !(r.k_ij.is_finite() && r.l_ij.is_finite()) {
                errors.push(format!(
                    "{} / {}: invalid binary parameters k_ij={}, l_ij={}",
                    label(b.id1),
                    label(b.id2),
                    r.k_ij,
                    r.l_ij
                ));
            }
        }

        let site_label = |s: &AssociationSite| match s.id.as_str() {
            "" => label(s.assoc_comp),
            id => format!("{}, site {id}", label(s.assoc_comp)),
        };
        let pairs = [
            (&assoc.sites_a, &assoc.sites_b, &assoc.binary_ab),
            (&assoc.sites_c, &assoc.sites_c, &assoc.binary_cc),
        ];
        // association energies and volumes have to be finite and non-negative; for parameters
        // from the combining rule, those of both sites are checked (the ECR uses them directly)
        let valid = |(epsilon_k, beta): (f64, f64)| {
            epsilon_k.is_finite() && epsilon_k >= 0.0 && beta.is_finite() && beta >= 0.0
        };
        let invalid = |label: String, (epsilon_k, beta): (f64, f64)| {
            format!(
                "{label}: invalid association parameters epsilon_k_ab={epsilon_k}, beta_ab={beta}"
            )
        };
        for (sites_1, sites_2, binary) in pairs {
            for p in binary {
                let r = &p.model_record;
                let (site_1, site_2) = (&sites_1[p.id1], &sites_2[p.id2]);
                let checks = match r.combined_sites() {
                    Some([pars_1, pars_2]) => {
                        vec![(site_label(site_1), pars_1), (site_label(site_2), pars_2)]
                    }
                    None => vec![(
                        format!("{} / {}", site_label(site_1), site_label(site_2)),
                        (r.epsilon_k_ab, r.beta_ab),
                    )],
                };
                for (label, pars) in checks {
                    let message = invalid(label, pars);
                    if !valid(pars) && !errors.contains(&message) {
                        errors.push(message);
                    }
                }
            }
        }
        if !errors.is_empty() {
            return Err(FeosError::IncompatibleParameters(format!(
                "Invalid parameters for {options}:\n  {}",
                errors.join("\n  ")
            )));
        }

        // conversion of a0 (Pa·m⁶/mol²) and b (m³/mol) to reduced units per molecule:
        // a/k_B in K·Å³ and b in Å³
        let kb = KB.convert_into(PASCAL * ANGSTROM.powi::<3>() / KELVIN);
        let nav = NAV.convert_into(1.0 / MOL);
        let m3 = METER.powi::<3>().convert_into(ANGSTROM.powi::<3>());
        let [tc, a0, b, c1] = parameters.collate(|r| [r.tc, r.a0, r.b, r.c1]);
        let ac = a0 * (m3 * m3 / (nav * nav * kb));
        let b = b * (m3 / nav);
        let alpha = c1.iter().map(|&m| AlphaFunction::Soave { m }).collect();
        let c = match options.volume_translation {
            VolumeTranslation::None => DVector::zeros(b.len()),
            VolumeTranslation::Constant => {
                // validated above
                let c = DVector::from_iterator(
                    b.len(),
                    parameters
                        .pure
                        .iter()
                        .map(|p| p.model_record.volume_translation.unwrap()),
                );
                let c = c * volume_per_molecule();
                validate_volume_translation(&c, &b, label)?;
                c
            }
        };
        let [k_ij, l_ij] = parameters.collate_binary(|r| [r.k_ij, r.l_ij]);
        let cubic = CubicPars::from_parts(
            options.model,
            options.mixing,
            tc,
            ac,
            b,
            c,
            alpha,
            &k_ij,
            &l_ij,
        );
        let association = CpaAssociation::new(
            assoc,
            options.rdf,
            options.cross_association,
            options.max_iter_cross_assoc,
            options.tol_cross_assoc,
        );
        Ok(Self {
            cubic,
            rdf: options.rdf,
            cross_association: options.cross_association,
            association,
        })
    }
}

/// Cubic plus association (CPA) equation of state.
pub struct Cpa {
    /// The parameter set
    pub parameters: CpaParameters,
    options: CpaOptions,
    pars: CpaPars,
}

impl Cpa {
    /// CPA equation of state with the given options.
    ///
    /// Returns an error if the parameters are invalid or incompatible with the options.
    pub fn with_options(parameters: CpaParameters, options: CpaOptions) -> FeosResult<Self> {
        let pars = CpaPars::new(&parameters, &options)?;
        Ok(Self {
            parameters,
            options,
            pars,
        })
    }

    /// SRK-CPA with the Carnahan-Starling radial distribution function and CR-1
    /// ([CpaOptions::srk_cpa]).
    pub fn srk_cpa(parameters: CpaParameters) -> FeosResult<Self> {
        Self::with_options(parameters, CpaOptions::srk_cpa())
    }

    /// SRK-sCPA with the simplified radial distribution function and CR-1
    /// ([CpaOptions::srk_scpa]).
    pub fn srk_scpa(parameters: CpaParameters) -> FeosResult<Self> {
        Self::with_options(parameters, CpaOptions::srk_scpa())
    }

    /// The options of the equation of state.
    pub fn options(&self) -> &CpaOptions {
        &self.options
    }

    /// The precomputed parameters of the equation of state.
    pub fn pars(&self) -> &CpaPars {
        &self.pars
    }
}

impl ResidualDyn for Cpa {
    fn components(&self) -> usize {
        self.pars.cubic.b.len()
    }

    fn compute_max_density<D: DualNum<Primitive = f64> + Copy>(&self, molefracs: &DVector<D>) -> D {
        self.pars.cubic.max_density(molefracs)
    }

    fn for_each_contribution<D: DualNum<Primitive = f64> + Copy>(
        &self,
        state: &StateHD<D>,
        mut f: impl FnMut(&'static str, D),
    ) {
        f("Cubic", self.pars.cubic.helmholtz_energy_density(state));
        if !self.pars.association.is_empty() {
            f(
                "Association",
                self.pars
                    .association
                    .helmholtz_energy_density(&self.pars.cubic, state),
            );
        }
    }
}

impl Subset for Cpa {
    fn subset(&self, component_list: &[usize]) -> Self {
        let parameters = self.parameters.subset(component_list);
        // A subset of valid parameters is valid.
        let pars = CpaPars::new(&parameters, &self.options)
            .expect("a subset of valid parameters is always valid");
        Self {
            parameters,
            options: self.options,
            pars,
        }
    }
}

impl Molarweight for Cpa {
    fn molar_weight(&self) -> MolarWeight<DVector<f64>> {
        self.parameters.molar_weight.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cubic::cpa::{CpaAssociationRecord, CpaBinaryRecord, CpaModel, CpaRecord};
    use crate::cubic::eos::message;
    use crate::cubic::{CubicOptions, CubicParameters, CubicRecord, GeneralizedAlpha};
    use approx::assert_relative_eq;
    use feos_core::parameter::{
        AssociationRecord, BinaryAssociationRecord, BinaryRecord, Identifier, PureRecord,
    };

    type Pure = PureRecord<CpaRecord, CpaAssociationRecord>;
    type Binary = BinaryRecord<usize, CpaBinaryRecord, CpaAssociationRecord>;

    const SCPA: Option<RadialDistribution> = Some(RadialDistribution::Simplified);

    fn identifier(name: &str) -> Identifier {
        Identifier::new(None, Some(name), None, None, None, None)
    }

    fn water(model: CpaModel, parameters: Option<CpaAssociationRecord>) -> Pure {
        let record = CpaRecord::new(647.13, 0.12277, 1.4515e-5, 0.67359, model);
        let site = AssociationRecord::new(parameters, 2.0, 2.0, 0.0);
        PureRecord::with_association(identifier("water"), 18.015, record, vec![site])
    }

    fn water_srk() -> Pure {
        let parameters = CpaAssociationRecord::new(2003.1, 0.0692);
        water(CpaModel::new(CubicModel::Srk, SCPA), Some(parameters))
    }

    fn methane(model: CpaModel) -> Pure {
        let record = CpaRecord::new(190.564, 0.23204, 2.91e-5, 0.44718, model);
        PureRecord::new(identifier("methane"), 16.043, record)
    }

    fn error_message(parameters: &CpaParameters, options: &CpaOptions) -> String {
        match CpaPars::new(parameters, options) {
            Ok(_) => panic!("invalid parameters were accepted"),
            Err(e) => message(e),
        }
    }

    #[test]
    fn presets() {
        let o = CpaOptions::srk_scpa();
        assert_eq!(
            (o.model, o.rdf, o.cross_association),
            (
                CubicModel::Srk,
                RadialDistribution::Simplified,
                CrossAssociation::Cr1
            )
        );
        let o = CpaOptions::srk_cpa().cross_association(CrossAssociation::Ecr);
        assert_eq!(o.rdf, RadialDistribution::CarnahanStarling);
        assert_eq!(o.cross_association, CrossAssociation::Ecr);
        assert_eq!(o.to_string(), "SRK-CPA (CS, ECR)");
    }

    /// Non-associating components from critical data give the same cubic parameters as
    /// `Cubic` with the same generalized alpha function (checks the unit conversion).
    #[test]
    fn cubic_parameters_from_critical_data() {
        let data = [
            ("methane", 190.564, 4.5992e6, 0.01142),
            ("ethane", 305.32, 4.8722e6, 0.0995),
        ];
        for (model, alpha, options) in [
            (
                CubicModel::Srk,
                GeneralizedAlpha::Soave1972,
                CpaOptions::srk_scpa(),
            ),
            (
                CubicModel::Pr,
                GeneralizedAlpha::PengRobinson1976,
                CpaOptions::new(CubicModel::Pr, RadialDistribution::Simplified),
            ),
        ] {
            let binary = CpaBinaryRecord::new(0.03, -0.01);
            let cpa = data.map(|(name, tc, pc, w)| {
                let record = CpaRecord::from_critical(tc, pc, w, model, alpha).unwrap();
                PureRecord::new(identifier(name), 1.0, record)
            });
            let cpa = CpaParameters::new_binary(cpa, Some(binary), vec![]).unwrap();
            let cpa = CpaPars::new(&cpa, &options).unwrap().cubic;

            let cubic = data.map(|(name, tc, pc, w)| {
                PureRecord::new(identifier(name), 1.0, CubicRecord::new(tc, pc, w))
            });
            let cubic = CubicParameters::new_binary(cubic, Some(binary), vec![]).unwrap();
            let cubic_options = CubicOptions {
                model,
                alpha: alpha.into(),
                mixing: MixingRule::VanDerWaals,
                volume_translation: VolumeTranslation::None,
            };
            let cubic = CubicPars::new(&cubic, &cubic_options).unwrap();

            for i in 0..2 {
                assert_relative_eq!(cpa.ac[i], cubic.ac[i], max_relative = 1e-14);
                assert_relative_eq!(cpa.b[i], cubic.b[i], max_relative = 1e-14);
                assert_eq!(cpa.alpha[i], cubic.alpha[i]);
                for j in 0..2 {
                    assert_relative_eq!(cpa.b_ij[(i, j)], cubic.b_ij[(i, j)], max_relative = 1e-14);
                    assert_eq!(cpa.one_minus_k_ij[(i, j)], cubic.one_minus_k_ij[(i, j)]);
                }
            }
            assert_eq!((cpa.delta1, cpa.delta2), (cubic.delta1, cubic.delta2));
        }
    }

    #[test]
    fn valid_mixture() {
        let records = vec![water_srk(), methane(CpaModel::new(CubicModel::Srk, None))];
        let parameters = CpaParameters::new(records, vec![]).unwrap();
        let pars = CpaPars::new(&parameters, &CpaOptions::srk_scpa()).unwrap();
        assert_eq!(pars.rdf, RadialDistribution::Simplified);
        assert_eq!(pars.cubic.alpha[0], AlphaFunction::Soave { m: 0.67359 });
    }

    #[test]
    fn model_declaration_errors() {
        let records = vec![
            water(
                CpaModel::new(CubicModel::Pr, SCPA),
                Some(CpaAssociationRecord::new(2003.1, 0.0692)),
            ),
            methane(CpaModel::new(
                CubicModel::Srk,
                Some(RadialDistribution::CarnahanStarling),
            )),
        ];
        let parameters = CpaParameters::new(records, vec![]).unwrap();
        let msg = error_message(&parameters, &CpaOptions::srk_scpa());
        assert!(
            msg.contains("water (component 0): the parameters were fitted for PR, not for SRK"),
            "{msg}"
        );
        assert!(
            msg.contains("methane (component 1): the parameters were fitted for CS, not for sCPA"),
            "{msg}"
        );

        // associating component without radial distribution function
        let parameters = CpaParameters::new_pure(water(
            CpaModel::new(CubicModel::Srk, None),
            Some(CpaAssociationRecord::new(2003.1, 0.0692)),
        ))
        .unwrap();
        let msg = error_message(&parameters, &CpaOptions::srk_scpa());
        assert!(
            msg.contains("has to declare the radial distribution function"),
            "{msg}"
        );
    }

    #[test]
    fn invalid_values() {
        let mut bad = methane(CpaModel::new(CubicModel::Srk, None));
        bad.model_record.a0 = -1.0;
        bad.model_record.c1 = f64::NAN;
        let invalid_assoc = CpaAssociationRecord::new(f64::NAN, -0.1);
        let records = vec![
            water(CpaModel::new(CubicModel::Srk, SCPA), Some(invalid_assoc)),
            bad,
        ];
        let binary = vec![Binary::new(
            0,
            1,
            Some(CpaBinaryRecord::new(f64::INFINITY, 0.0)),
        )];
        let parameters = CpaParameters::new(records, binary).unwrap();
        let msg = error_message(&parameters, &CpaOptions::srk_scpa());
        for expected in [
            "methane (component 1): invalid a0 -1",
            "methane (component 1): invalid c1 NaN",
            "water (component 0) / methane (component 1): invalid binary parameters",
            "water (component 0): invalid association parameters epsilon_k_ab=NaN, beta_ab=-0.1",
        ] {
            assert!(msg.contains(expected), "missing '{expected}' in:\n{msg}");
        }
    }

    /// Negative association energies are rejected, both in explicit records and in the site
    /// parameters that the combining rule combines (with a positive mean, here for a
    /// donor-only component). Zero is valid.
    #[test]
    fn negative_association_energy() {
        let water = || {
            water(
                CpaModel::new(CubicModel::Srk, SCPA),
                Some(CpaAssociationRecord::new(2003.1, 0.0692)),
            )
        };
        let donor = |epsilon_k_ab| {
            let record =
                CpaRecord::new(500.0, 0.3, 3e-5, 0.5, CpaModel::new(CubicModel::Srk, SCPA));
            let site = AssociationRecord::new(
                Some(CpaAssociationRecord::new(epsilon_k_ab, 0.02)),
                1.0,
                0.0,
                0.0,
            );
            PureRecord::with_association(identifier("donor"), 1.0, record, vec![site])
        };
        for options in [
            CpaOptions::srk_scpa(),
            CpaOptions::srk_scpa().cross_association(CrossAssociation::Ecr),
        ] {
            let parameters = CpaParameters::new(vec![water(), donor(-100.0)], vec![]).unwrap();
            let msg = error_message(&parameters, &options);
            assert!(msg.contains("donor (component 1): invalid association parameters epsilon_k_ab=-100, beta_ab=0.02"), "{msg}");

            let explicit = BinaryAssociationRecord::new(CpaAssociationRecord::new(-100.0, 0.02));
            let binary = Binary::with_association(0, 1, None, vec![explicit]);
            let parameters =
                CpaParameters::new(vec![water(), donor(1000.0)], vec![binary]).unwrap();
            let msg = error_message(&parameters, &options);
            assert!(msg.contains("donor (component 1) / water (component 0): invalid association parameters epsilon_k_ab=-100"), "{msg}");

            let parameters = CpaParameters::new(vec![water(), donor(0.0)], vec![]).unwrap();
            assert!(CpaPars::new(&parameters, &options).is_ok());
        }
    }
}
