//! Association contribution of CPA equations of state.
//!
//! The association strength of CPA overrides [AssociationStrength::association_strength]: the
//! radial distribution function $g(\eta)$ is evaluated with the co-volume of the mixture, and
//! the ECR combines the association strengths computed from the parameters of each site. The
//! fractions of non-bonded sites are computed by [Association], shared with the SAFT models.
//!
//! Pairs of sites whose association strength vanishes at all states are not evaluated. With a
//! volume translation, the association term is evaluated at the volume of the untranslated
//! model.
use super::eos::CrossAssociation;
use super::parameters::{CpaAssociationRecord, RadialDistribution};
use crate::association::{Association, AssociationStrength};
use crate::cubic::CubicPars;
use crate::hard_sphere::{HardSphereProperties, MonomerShape};
use feos_core::StateHD;
use feos_core::parameter::{AssociationParameters, AssociationSite, BinaryParameters};
use nalgebra::{DMatrix, DVector};
use num_dual::DualNum;
use std::f64::consts::PI;

/// Association contribution of CPA equations of state.
#[derive(Clone)]
pub struct CpaAssociation {
    parameters: AssociationParameters<CpaAssociationRecord>,
    rdf: RadialDistribution,
    cross_association: CrossAssociation,
    solver: Association,
    #[cfg(test)]
    max_iter: usize,
    #[cfg(test)]
    tol: f64,
}

impl CpaAssociation {
    pub(crate) fn new(
        parameters: &AssociationParameters<CpaAssociationRecord>,
        rdf: RadialDistribution,
        cross_association: CrossAssociation,
        max_iter: usize,
        tol: f64,
    ) -> Self {
        // Pairs whose association strength vanishes at all states (epsilon or beta of zero)
        // are dropped, so that they do not enter the solver. Without remaining pairs, the
        // association contribution is not evaluated at all.
        let ecr = cross_association == CrossAssociation::Ecr;
        let mut parameters = parameters.clone();
        let p = &mut parameters;
        let (sites_a, sites_b, sites_c) = (&p.sites_a, &p.sites_b, &p.sites_c);
        p.binary_ab.retain(|b| {
            let comps = (sites_a[b.id1].assoc_comp, sites_b[b.id2].assoc_comp);
            !StrengthParameters::new(&b.model_record, comps, ecr).vanish()
        });
        p.binary_cc.retain(|b| {
            let comps = (sites_c[b.id1].assoc_comp, sites_c[b.id2].assoc_comp);
            !StrengthParameters::new(&b.model_record, comps, ecr).vanish()
        });

        Self {
            parameters,
            rdf,
            cross_association,
            solver: Association::new(max_iter, tol),
            #[cfg(test)]
            max_iter,
            #[cfg(test)]
            tol,
        }
    }

    /// Returns `true` if there are no association pairs with non-vanishing association
    /// strength. The association contribution is then not evaluated.
    pub fn is_empty(&self) -> bool {
        self.parameters.binary_ab.is_empty() && self.parameters.binary_cc.is_empty()
    }

    /// Always use the Newton solver instead of the analytic solutions.
    #[cfg(test)]
    pub(crate) fn force_cross_association(mut self) -> Self {
        self.solver = Association::new_cross_association(self.max_iter, self.tol);
        self
    }

    fn strength<'a>(&'a self, cubic: &'a CubicPars) -> CpaAssociationStrength<'a> {
        CpaAssociationStrength {
            cubic,
            rdf: self.rdf,
            ecr: self.cross_association == CrossAssociation::Ecr,
        }
    }

    /// Association strengths (in units of Å³) of all A-B and C-C pairs.
    #[cfg(test)]
    fn association_strength<D: DualNum<Primitive = f64> + Copy>(
        &self,
        cubic: &CubicPars,
        state: &StateHD<D>,
    ) -> (DMatrix<D>, DMatrix<D>) {
        let strength = self.strength(cubic);
        let diameter = strength.hs_diameter(state.temperature);
        let p = &self.parameters;
        (
            strength.association_strength(state, &diameter, (&p.sites_a, &p.sites_b), &p.binary_ab),
            strength.association_strength(state, &diameter, (&p.sites_c, &p.sites_c), &p.binary_cc),
        )
    }

    /// Reduced Helmholtz energy density of the association contribution in units of Å⁻³.
    ///
    /// With a volume translation $c$, the association term of the untranslated model is
    /// evaluated at the volume $V+C$.
    pub fn helmholtz_energy_density<D: DualNum<Primitive = f64> + Copy>(
        &self,
        cubic: &CubicPars,
        state: &StateHD<D>,
    ) -> D {
        if self.is_empty() {
            return D::zero();
        }
        let strength = self.strength(cubic);
        let diameter = strength.hs_diameter(state.temperature);
        if !cubic.is_translated() {
            return self.solver.helmholtz_energy_density(
                &strength,
                &self.parameters,
                state,
                &diameter,
            );
        }
        // With volume translation, the association term is evaluated at the volume V + C of
        // the untranslated model, i.e., at the partial densities rho_i / (1 + c rho).
        let factor = cubic.c_mix(&state.molefracs) * state.partial_density.sum() + 1.0;
        let untranslated = StateHD::new_density(
            state.temperature,
            state.partial_density.map(|rho| rho / factor),
        );
        self.solver
            .helmholtz_energy_density(&strength, &self.parameters, &untranslated, &diameter)
            * factor
    }
}

/// The parameters `(epsilon_k_ab, beta_ab)` that determine the association strength of a pair.
enum StrengthParameters {
    /// The parameters of the pair (from a record or from CR-1).
    Pair((f64, f64)),
    /// ECR, for parameters from the combining rule between different components: the
    /// parameters of both sites (geometric mean of the association strengths computed from
    /// the parameters of each site).
    Ecr([(f64, f64); 2]),
}

impl StrengthParameters {
    fn new(record: &CpaAssociationRecord, (comp_i, comp_j): (usize, usize), ecr: bool) -> Self {
        match record.combined_sites() {
            Some(sites) if ecr && comp_i != comp_j => Self::Ecr(sites),
            _ => Self::Pair((record.epsilon_k_ab, record.beta_ab)),
        }
    }

    /// Returns `true` if the association strength is zero at all states.
    fn vanish(&self) -> bool {
        let zero = |&(epsilon_k, beta): &(f64, f64)| epsilon_k == 0.0 || beta == 0.0;
        match self {
            Self::Pair(pair) => zero(pair),
            Self::Ecr(sites) => sites.iter().any(zero),
        }
    }
}

/// The CPA association strength, evaluated with the parameters of the cubic contribution.
struct CpaAssociationStrength<'a> {
    cubic: &'a CubicPars,
    rdf: RadialDistribution,
    ecr: bool,
}

impl CpaAssociationStrength<'_> {
    /// Radial distribution function at the reduced density $\eta=b\rho/4$.
    fn rdf<D: DualNum<Primitive = f64> + Copy>(&self, eta: D) -> D {
        match self.rdf {
            RadialDistribution::CarnahanStarling => (-eta * 0.5 + 1.0) / (-eta + 1.0).powi(3),
            RadialDistribution::Simplified => (-eta * 1.9 + 1.0).recip(),
        }
    }
}

/// Required by [AssociationStrength]. The diameters $d_i=(3b_i/2\pi)^{1/3}$ give
/// $\pi d_i^3\rho/6=b_i\rho/4$, i.e., the reduced density of CPA for pure components. They are
/// not used by the CPA association strength, which uses $\eta=b\rho/4$ of the mixture.
impl HardSphereProperties for CpaAssociationStrength<'_> {
    fn monomer_shape<D: DualNum<Primitive = f64> + Copy>(&self, _: D) -> MonomerShape<'_, D> {
        MonomerShape::Spherical(self.cubic.b.len())
    }

    fn hs_diameter<D: DualNum<Primitive = f64> + Copy>(&self, _: D) -> DVector<D> {
        self.cubic.b.map(|b| D::from((3.0 * b / (2.0 * PI)).cbrt()))
    }
}

impl AssociationStrength for CpaAssociationStrength<'_> {
    type Record = CpaAssociationRecord;

    /// $\left[\exp\left(\frac{\varepsilon^{A_iB_j}}{k_BT}\right)-1\right]b_{ij}\beta^{A_iB_j}$,
    /// or with the ECR, for parameters from the combining rule between different components,
    /// the geometric mean of the association strengths computed from the parameters of each
    /// site.
    fn association_strength_ij<D: DualNum<Primitive = f64> + Copy>(
        &self,
        temperature: D,
        comp_i: usize,
        comp_j: usize,
        assoc_ij: &CpaAssociationRecord,
    ) -> D {
        let t_inv = temperature.recip();
        let b = &self.cubic.b_ij;
        let strength =
            |(epsilon_k, beta): (f64, f64), b: f64| (t_inv * epsilon_k).exp_m1() * (b * beta);
        match StrengthParameters::new(assoc_ij, (comp_i, comp_j), self.ecr) {
            StrengthParameters::Pair(pair) => strength(pair, b[(comp_i, comp_j)]),
            StrengthParameters::Ecr([site_i, site_j]) => (strength(site_i, b[(comp_i, comp_i)])
                * strength(site_j, b[(comp_j, comp_j)]))
            .sqrt(),
        }
    }

    /// $\Delta^{A_iB_j}=g(\eta)\left[\exp\left(\frac{\varepsilon^{A_iB_j}}{k_BT}\right)-1\right]b_{ij}\beta^{A_iB_j}$
    /// with $\eta=b\rho/4$ of the mixture, for all pairs of sites.
    fn association_strength<D: DualNum<Primitive = f64> + Copy>(
        &self,
        state: &StateHD<D>,
        _: &DVector<D>,
        (sites1, sites2): (&[AssociationSite], &[AssociationSite]),
        association_parameters: &[BinaryParameters<CpaAssociationRecord, ()>],
    ) -> DMatrix<D> {
        let mut delta = DMatrix::zeros(sites1.len(), sites2.len());
        if association_parameters.is_empty() {
            return delta;
        }
        let eta = self.cubic.b_mix(&state.molefracs) * state.partial_density.sum() * 0.25;
        let g = self.rdf(eta);
        for b in association_parameters {
            let (comp_i, comp_j) = (sites1[b.id1].assoc_comp, sites2[b.id2].assoc_comp);
            delta[(b.id1, b.id2)] = g * self.association_strength_ij(
                state.temperature,
                comp_i,
                comp_j,
                &b.model_record,
            );
        }
        delta
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cubic::CubicModel;
    use crate::cubic::cpa::{
        CpaAssociationRecord, CpaModel, CpaOptions, CpaParameters, CpaPars, CpaRecord,
    };
    use approx::assert_relative_eq;
    use feos_core::parameter::{
        AssociationRecord, BinaryAssociationRecord, BinaryRecord, Identifier, PureRecord,
    };
    use nalgebra::dvector;
    use num_dual::{Dual64, first_derivative};

    type Pure = PureRecord<CpaRecord, CpaAssociationRecord>;

    fn record(
        name: &str,
        (tc, a0, b, c1): (f64, f64, f64, f64),
        site: Option<(f64, f64, f64, f64, f64)>,
    ) -> Pure {
        let rdf = site.map(|_| RadialDistribution::Simplified);
        let record = CpaRecord::new(tc, a0, b, c1, CpaModel::new(CubicModel::Srk, rdf));
        let sites = site
            .map(|(eps, beta, na, nb, nc)| {
                let parameters = CpaAssociationRecord::new(eps, beta);
                vec![AssociationRecord::new(Some(parameters), na, nb, nc)]
            })
            .unwrap_or_default();
        let identifier = Identifier::new(None, Some(name), None, None, None, None);
        PureRecord::with_association(identifier, 1.0, record, sites)
    }

    fn water() -> Pure {
        record(
            "water",
            (647.13, 0.12277, 1.4515e-5, 0.67359),
            Some((2003.1, 0.0692, 2.0, 2.0, 0.0)),
        )
    }

    /// Illustrative 2B parameters (not reference data).
    fn methanol() -> Pure {
        record(
            "methanol",
            (513.0, 0.40531, 3.0978e-5, 0.4310),
            Some((2957.8, 0.0161, 1.0, 1.0, 0.0)),
        )
    }

    fn methane() -> Pure {
        record("methane", (190.564, 0.23204, 2.91e-5, 0.44718), None)
    }

    fn pars(records: Vec<Pure>, options: CpaOptions) -> CpaPars {
        CpaPars::new(&CpaParameters::new(records, vec![]).unwrap(), &options).unwrap()
    }

    /// Liquid-like state at 300 K, partial densities in Å⁻³.
    fn state<D: DualNum<Primitive = f64> + Copy>(x: &[f64], density: D) -> StateHD<D> {
        let partial_density = DVector::from_iterator(x.len(), x.iter().map(|&x| density * x));
        StateHD::new_density(D::from(300.0), partial_density)
    }

    const DENSITY: f64 = 0.03;

    #[test]
    fn association_strength() {
        for (options, g) in [
            (
                CpaOptions::srk_scpa(),
                (|eta: f64| 1.0 / (1.0 - 1.9 * eta)) as fn(f64) -> f64,
            ),
            (CpaOptions::srk_cpa(), |eta: f64| {
                (1.0 - 0.5 * eta) / (1.0 - eta).powi(3)
            }),
        ] {
            let mut water = water();
            water.model_record.model.rdf = Some(options.rdf);
            let pars = pars(vec![water], options);
            let state = state(&[1.0], DENSITY);
            let (delta_ab, delta_cc) = pars.association.association_strength(&pars.cubic, &state);
            let b = pars.cubic.b[0];
            let eta = b * DENSITY / 4.0;
            let expected = g(eta) * ((2003.1f64 / 300.0).exp() - 1.0) * b * 0.0692;
            assert_relative_eq!(delta_ab[(0, 0)], expected, max_relative = 1e-14);
            assert_eq!(delta_cc.len(), 0);
        }
    }

    /// The analytic solutions agree with the Newton solver.
    #[test]
    fn analytic_and_newton() {
        let c_site = record(
            "c",
            (500.0, 0.3, 3e-5, 0.5),
            Some((2500.0, 0.02, 0.0, 0.0, 1.0)),
        );
        for (records, x) in [
            (vec![water()], vec![1.0]),
            (vec![water(), methane()], vec![0.7, 0.3]),
            (vec![c_site.clone()], vec![1.0]),
            (vec![water(), c_site], vec![0.5, 0.5]),
        ] {
            let pars = pars(records, CpaOptions::srk_scpa());
            let state = state(&x, DENSITY);
            let analytic = pars
                .association
                .helmholtz_energy_density(&pars.cubic, &state);
            let newton = pars
                .association
                .clone()
                .force_cross_association()
                .helmholtz_energy_density(&pars.cubic, &state);
            assert!(analytic < 0.0);
            assert_relative_eq!(analytic, newton, max_relative = 1e-10);
        }
    }

    #[test]
    fn vanishing_association() {
        let water = record(
            "water",
            (647.13, 0.12277, 1.4515e-5, 0.67359),
            Some((2003.1, 0.0, 2.0, 2.0, 0.0)),
        );
        let pars = pars(vec![water], CpaOptions::srk_scpa());
        assert!(pars.association.is_empty());
        let f = pars
            .association
            .helmholtz_energy_density(&pars.cubic, &state(&[1.0], DENSITY));
        assert_eq!(f, 0.0);
        let pars = self::pars(vec![methane()], CpaOptions::srk_scpa());
        assert!(pars.association.is_empty());
    }

    #[test]
    fn ecr() {
        let cr1 = pars(vec![water(), methanol()], CpaOptions::srk_scpa());
        let ecr = pars(
            vec![water(), methanol()],
            CpaOptions::srk_scpa().cross_association(CrossAssociation::Ecr),
        );
        let state = state(&[0.5, 0.5], DENSITY);
        let (d_cr1, _) = cr1.association.association_strength(&cr1.cubic, &state);
        let (d_ecr, _) = ecr.association.association_strength(&ecr.cubic, &state);
        // sites: A = [water, methanol], B = [water, methanol]
        for i in 0..2 {
            assert_eq!(d_ecr[(i, i)], d_cr1[(i, i)]);
        }
        for (i, j) in [(0, 1), (1, 0)] {
            let expected = (d_cr1[(0, 0)] * d_cr1[(1, 1)]).sqrt();
            assert_relative_eq!(d_ecr[(i, j)], expected, max_relative = 1e-14);
            assert!(
                (d_cr1[(i, j)] / expected - 1.0).abs() > 1e-3,
                "CR-1 should differ"
            );
        }

        // explicit binary association parameters are not replaced
        let explicit = BinaryAssociationRecord::new(CpaAssociationRecord::new(2500.0, 0.03));
        let binary = BinaryRecord::with_association(0, 1, None, vec![explicit]);
        let parameters = CpaParameters::new(vec![water(), methanol()], vec![binary]).unwrap();
        let options = CpaOptions::srk_scpa().cross_association(CrossAssociation::Ecr);
        let explicit = CpaPars::new(&parameters, &options).unwrap();
        let (d, _) = explicit
            .association
            .association_strength(&explicit.cubic, &state);
        let g_term = d_cr1[(0, 0)] / ((2003.1f64 / 300.0).exp_m1() * 0.0692 * cr1.cubic.b[0]);
        let expected = g_term * (2500.0f64 / 300.0).exp_m1() * 0.03 * cr1.cubic.b_ij[(0, 1)];
        assert_relative_eq!(d[(0, 1)], expected, max_relative = 1e-12);
    }

    /// The ECR finds the self-association pairs also for named sites (different identifiers
    /// on the two components).
    #[test]
    fn ecr_named_sites() {
        let named = |mut record: Pure, id: &str| {
            record.association_sites[0].id = id.into();
            record
        };
        let options = CpaOptions::srk_scpa().cross_association(CrossAssociation::Ecr);
        let unnamed = pars(vec![water(), methanol()], options);
        let named = pars(vec![named(water(), "w"), named(methanol(), "m")], options);
        let state = state(&[0.5, 0.5], DENSITY);
        let (d_unnamed, _) = unnamed
            .association
            .association_strength(&unnamed.cubic, &state);
        let (d_named, _) = named.association.association_strength(&named.cubic, &state);
        assert_eq!(d_named, d_unnamed);
    }

    /// The ECR uses the parameters of both sites, also for sites without self-association
    /// (here a donor-only component).
    #[test]
    fn ecr_without_self_association() {
        let donor = record(
            "donor",
            (500.0, 0.3, 3e-5, 0.5),
            Some((2500.0, 0.02, 1.0, 0.0, 0.0)),
        );
        let options = CpaOptions::srk_scpa().cross_association(CrossAssociation::Ecr);
        let pars = pars(vec![water(), donor], options);
        let state = state(&[0.5, 0.5], DENSITY);
        let (delta, _) = pars.association.association_strength(&pars.cubic, &state);
        // sites: A = [water, donor], B = [water]
        let b = &pars.cubic.b_ij;
        let g_term = delta[(0, 0)] / ((2003.1f64 / 300.0).exp_m1() * 0.0692 * b[(0, 0)]);
        let donor_self = g_term * (2500.0f64 / 300.0).exp_m1() * 0.02 * b[(1, 1)];
        let expected = (delta[(0, 0)] * donor_self).sqrt();
        assert_relative_eq!(delta[(1, 0)], expected, max_relative = 1e-14);
    }

    /// Derivatives through the analytic solution and the Newton solver agree with
    /// central finite differences.
    #[test]
    fn density_derivative() {
        let pars = pars(vec![water(), methanol()], CpaOptions::srk_scpa());
        for association in [
            pars.association.clone(),
            pars.association.clone().force_cross_association(),
        ] {
            let f = |rho: f64| {
                association.helmholtz_energy_density(&pars.cubic, &state(&[0.4, 0.6], rho))
            };
            let (_, df) = first_derivative(
                |rho: Dual64| {
                    association.helmholtz_energy_density(&pars.cubic, &state(&[0.4, 0.6], rho))
                },
                DENSITY,
            );
            let h = 1e-6 * DENSITY;
            let fd = (f(DENSITY + h) - f(DENSITY - h)) / (2.0 * h);
            assert_relative_eq!(df, fd, max_relative = 1e-7);
        }
    }

    #[test]
    fn zero_density() {
        let pars = pars(vec![water(), methanol()], CpaOptions::srk_scpa());
        let state = StateHD::new_density(300.0, dvector![0.0, 0.0]);
        let association = pars.association.clone().force_cross_association();
        assert_eq!(
            association.helmholtz_energy_density(&pars.cubic, &state),
            0.0
        );
    }
}
