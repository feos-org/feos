//! Adsorption profiles and isotherms.
use super::functional::HelmholtzEnergyFunctional;
use super::geometry::Grid;
use super::solver::DFTSolver;
use feos_core::DensityInitialization::{Liquid, Vapor};
use feos_core::{
    Composition, Contributions, DensityInitialization, FeosError, FeosResult, ReferenceSystem,
    SolverOptions, State,
};
use nalgebra::{DMatrix, DVector, Dyn};
use ndarray::{Array, Array1, Array2, Dimension, Ix1, Ix3, RemoveAxis};
use quantity::{Energy, MolarEnergy, Moles, Pressure, Temperature};
use std::iter;

mod external_potential;
mod pore;
pub use external_potential::{ExternalPotential, FluidParameters};
pub use pore::{HenryCoefficient, Pore1D, PoreProfile, PoreSpecification};

const MAX_ITER_ADSORPTION_EQUILIBRIUM: usize = 50;
const TOL_ADSORPTION_EQUILIBRIUM: f64 = 1e-8;

/// Container structure for the calculation of adsorption isotherms.
pub struct Adsorption<D: Dimension, F> {
    components: usize,
    pub profiles: Vec<FeosResult<PoreProfile<D, F>>>,
}

/// Container structure for adsorption isotherms in 1D pores.
pub type Adsorption1D<F> = Adsorption<Ix1, F>;
/// Container structure for adsorption isotherms in 3D pores.
pub type Adsorption3D<F> = Adsorption<Ix3, F>;

impl<D: Dimension + RemoveAxis + 'static, F: HelmholtzEnergyFunctional + FluidParameters>
    Adsorption<D, F>
where
    D::Larger: Dimension<Smaller = D>,
    D::Smaller: Dimension<Larger = D>,
    <D::Larger as Dimension>::Larger: Dimension<Smaller = D::Larger>,
{
    fn new(functional: &F, profiles: Vec<FeosResult<PoreProfile<D, F>>>) -> Self {
        Self {
            components: functional.components(),
            profiles,
        }
    }

    /// Calculate an adsorption isotherm (starting at low pressure)
    pub fn adsorption_isotherm<X: Composition<f64, Dyn> + Clone>(
        functional: &F,
        temperature: Temperature,
        pressure: &Pressure<Array1<f64>>,
        grid: &Grid,
        external_potential: &Energy<Array<f64, <D::Larger as Dimension>::Larger>>,
        composition: X,
        solver: Option<&DFTSolver>,
    ) -> FeosResult<Adsorption<D, F>> {
        Self::isotherm(
            functional,
            temperature,
            pressure,
            grid,
            external_potential,
            composition,
            DensityInitialization::Vapor,
            solver,
        )
    }

    /// Calculate an desorption isotherm (starting at high pressure)
    pub fn desorption_isotherm<X: Composition<f64, Dyn> + Clone>(
        functional: &F,
        temperature: Temperature,
        pressure: &Pressure<Array1<f64>>,
        grid: &Grid,
        external_potential: &Energy<Array<f64, <D::Larger as Dimension>::Larger>>,
        composition: X,
        solver: Option<&DFTSolver>,
    ) -> FeosResult<Adsorption<D, F>> {
        let pressure = pressure.into_iter().rev().collect();
        let isotherm = Self::isotherm(
            functional,
            temperature,
            &pressure,
            grid,
            external_potential,
            composition,
            DensityInitialization::Liquid,
            solver,
        )?;
        Ok(Adsorption::new(
            functional,
            isotherm.profiles.into_iter().rev().collect(),
        ))
    }

    /// Calculate an equilibrium isotherm
    pub fn equilibrium_isotherm<X: Composition<f64, Dyn> + Clone>(
        functional: &F,
        temperature: Temperature,
        pressure: &Pressure<Array1<f64>>,
        grid: &Grid,
        external_potential: &Energy<Array<f64, <D::Larger as Dimension>::Larger>>,
        composition: X,
        solver: Option<&DFTSolver>,
    ) -> FeosResult<Adsorption<D, F>> {
        let (p_min, p_max) = (pressure.get(0), pressure.get(pressure.len() - 1));
        let equilibrium = Self::phase_equilibrium(
            functional,
            temperature,
            p_min,
            p_max,
            grid,
            external_potential,
            composition.clone(),
            solver,
            SolverOptions::default(),
        );
        if let Ok(equilibrium) = equilibrium {
            let p_eq = equilibrium.pressure().get(0);
            let p_ads = pressure
                .into_iter()
                .filter(|&p| p <= p_eq)
                .chain(iter::once(p_eq))
                .collect();
            let p_des = iter::once(p_eq)
                .chain(pressure.into_iter().filter(|&p| p > p_eq))
                .collect();
            let adsorption = Self::adsorption_isotherm(
                functional,
                temperature,
                &p_ads,
                grid,
                external_potential,
                composition.clone(),
                solver,
            )?
            .profiles;
            let desorption = Self::desorption_isotherm(
                functional,
                temperature,
                &p_des,
                grid,
                external_potential,
                composition,
                solver,
            )?
            .profiles;
            Ok(Adsorption {
                profiles: adsorption.into_iter().chain(desorption).collect(),
                components: functional.components(),
            })
        } else {
            let adsorption = Self::adsorption_isotherm(
                functional,
                temperature,
                pressure,
                grid,
                external_potential,
                composition.clone(),
                solver,
            )?;
            let desorption = Self::desorption_isotherm(
                functional,
                temperature,
                pressure,
                grid,
                external_potential,
                composition,
                solver,
            )?;
            let omega_a = adsorption.grand_potential();
            let omega_d = desorption.grand_potential();
            let is_ads = Array1::from_shape_fn(adsorption.profiles.len(), |i| {
                omega_d.get(i).is_nan() || omega_a.get(i) < omega_d.get(i)
            });
            let profiles = is_ads
                .into_iter()
                .zip(adsorption.profiles)
                .zip(desorption.profiles)
                .map(|((is_ads, a), d)| if is_ads { a } else { d })
                .collect();
            Ok(Adsorption::new(functional, profiles))
        }
    }

    #[expect(clippy::too_many_arguments)]
    fn isotherm<X: Composition<f64, Dyn> + Clone>(
        functional: &F,
        temperature: Temperature,
        pressure: &Pressure<Array1<f64>>,
        grid: &Grid,
        external_potential: &Energy<Array<f64, <D::Larger as Dimension>::Larger>>,
        composition: X,
        density_initialization: DensityInitialization,
        solver: Option<&DFTSolver>,
    ) -> FeosResult<Adsorption<D, F>> {
        let mut profiles: Vec<FeosResult<PoreProfile<D, F>>> = Vec::with_capacity(pressure.len());

        // On the first iteration, initialize the density profile according to the direction
        // and calculate the external potential once.
        let mut bulk = State::new_npt(
            functional,
            temperature,
            pressure.get(0),
            composition.clone(),
            Some(density_initialization),
        )?;
        if functional.components() > 1 && !bulk.is_stable(SolverOptions::default())? {
            let vle = bulk.tp_flash(None, SolverOptions::default(), None)?;
            bulk = match density_initialization {
                DensityInitialization::Liquid => vle.liquid().clone(),
                DensityInitialization::Vapor => vle.vapor().clone(),
                _ => unreachable!(),
            };
        }
        let mut old_profile = Some(
            PoreProfile::<D, _>::new(
                grid.clone(),
                &bulk,
                external_potential,
                None,
                PoreSpecification::ChemicalPotential,
            )
            .solve(solver)?,
        );

        for i in 0..pressure.len() {
            let mut bulk = State::new_npt(
                functional,
                temperature,
                pressure.get(i),
                composition.clone(),
                None,
            )?;
            if functional.components() > 1 && !bulk.is_stable(SolverOptions::default())? {
                bulk = bulk
                    .tp_flash(None, SolverOptions::default(), None)?
                    .vapor()
                    .clone();
            }

            // continue from the previous profile (density, fractions of non-bonded sites, and
            // convolvers), the profile initialized from the bulk is only created if needed
            let new_profile = || {
                PoreProfile::new(
                    grid.clone(),
                    &bulk,
                    external_potential,
                    None,
                    PoreSpecification::ChemicalPotential,
                )
            };
            let p = old_profile.map_or_else(new_profile, |p| p.update_bulk(&bulk));
            profiles.push(p.solve(solver).or_else(|_| new_profile().solve(solver)));

            old_profile = profiles.last().and_then(|p| p.as_ref().ok()).cloned();
        }

        Ok(Adsorption::new(functional, profiles))
    }

    /// Calculate the phase transition from an empty to a filled pore.
    #[expect(clippy::too_many_arguments)]
    pub fn phase_equilibrium<X: Composition<f64, Dyn> + Clone>(
        functional: &F,
        temperature: Temperature,
        p_min: Pressure,
        p_max: Pressure,
        grid: &Grid,
        external_potential: &Energy<Array<f64, <D::Larger as Dimension>::Larger>>,
        composition: X,
        solver: Option<&DFTSolver>,
        options: SolverOptions,
    ) -> FeosResult<Adsorption<D, F>> {
        let x = composition;
        // calculate density profiles for the minimum and maximum pressure
        let vapor_bulk = State::new_npt(functional, temperature, p_min, x.clone(), Some(Vapor))?;
        let bulk_init = State::new_npt(functional, temperature, p_max, x.clone(), Some(Liquid))?;
        let liquid_bulk = State::new_npt(functional, temperature, p_max, x.clone(), Some(Vapor))?;

        let mut vapor = PoreProfile::new(
            grid.clone(),
            &vapor_bulk,
            external_potential,
            None,
            PoreSpecification::ChemicalPotential,
        )
        .solve(solver)?;
        let mut liquid = PoreProfile::new(
            grid.clone(),
            &bulk_init,
            external_potential,
            None,
            PoreSpecification::ChemicalPotential,
        )
        .solve(solver)?;

        // calculate initial value for bulk density
        let n_dp_drho_v = (vapor.profile.moles() * vapor_bulk.dp_drho(Contributions::Total)).sum();
        let n_dp_drho_l =
            (liquid.profile.moles() * liquid_bulk.dp_drho(Contributions::Total)).sum();
        let mut rho = (vapor.grand_potential.unwrap() + n_dp_drho_v
            - (liquid.grand_potential.unwrap() + n_dp_drho_l))
            / (n_dp_drho_v / vapor_bulk.density - n_dp_drho_l / liquid_bulk.density);

        // update filled pore with limited step size
        let mut bulk = State::new_npt(functional, temperature, p_max, x.clone(), Some(Vapor))?;
        let rho0 = liquid_bulk.density;
        let steps = (10.0 * (rho - rho0) / rho0).into_value().abs().ceil() as usize;
        let delta_rho = (rho - rho0) / steps as f64;
        for i in 1..=steps {
            let rho_i = rho0 + i as f64 * delta_rho;
            bulk = State::new(functional, temperature, rho_i, x.clone())?;
            liquid = liquid.update_bulk(&bulk).solve(solver)?;
        }

        for _ in 0..options.max_iter.unwrap_or(MAX_ITER_ADSORPTION_EQUILIBRIUM) {
            // update empty pore
            vapor = vapor.update_bulk(&bulk).solve(solver)?;

            // update filled pore
            liquid = liquid.update_bulk(&bulk).solve(solver)?;

            // calculate moles
            let n_dp_drho = ((liquid.profile.moles() - vapor.profile.moles())
                * bulk.dp_drho(Contributions::Total))
            .sum();

            // Newton step
            let delta_rho = (liquid.grand_potential.unwrap() - vapor.grand_potential.unwrap())
                / n_dp_drho
                * bulk.density;
            if delta_rho.to_reduced().abs() < options.tol.unwrap_or(TOL_ADSORPTION_EQUILIBRIUM) {
                return Ok(Adsorption::new(functional, vec![Ok(vapor), Ok(liquid)]));
            }
            rho += delta_rho;

            // update bulk phase
            bulk = State::new(functional, temperature, rho, x.clone())?;
        }
        Err(FeosError::NotConverged(
            "Adsorption::phase_equilibrium".into(),
        ))
    }

    pub fn pressure(&self) -> Pressure<Array1<f64>> {
        Pressure::from_shape_fn(self.profiles.len(), |i| match &self.profiles[i] {
            Ok(p) => {
                if p.profile.functional.components() > 1
                    && !p.bulk.is_stable(SolverOptions::default()).unwrap()
                {
                    p.bulk
                        .tp_flash(None, SolverOptions::default(), None)
                        .unwrap()
                        .vapor()
                        .pressure(Contributions::Total)
                } else {
                    p.bulk.pressure(Contributions::Total)
                }
            }
            Err(_) => Pressure::from_reduced(f64::NAN),
        })
    }

    pub fn adsorption(&self) -> Moles<Array2<f64>> {
        Moles::from_shape_fn(
            (self.components, self.profiles.len()),
            |(j, i)| match &self.profiles[i] {
                Ok(p) => p.profile.moles().get(j),
                Err(_) => Moles::from_reduced(f64::NAN),
            },
        )
    }

    pub fn total_adsorption(&self) -> Moles<Array1<f64>> {
        Moles::from_shape_fn(self.profiles.len(), |i| match &self.profiles[i] {
            Ok(p) => p.profile.total_moles(),
            Err(_) => Moles::from_reduced(f64::NAN),
        })
    }

    pub fn grand_potential(&self) -> Energy<Array1<f64>> {
        Energy::from_shape_fn(self.profiles.len(), |i| match &self.profiles[i] {
            Ok(p) => p.grand_potential.unwrap(),
            Err(_) => Energy::from_reduced(f64::NAN),
        })
    }

    pub fn partial_molar_enthalpy_of_adsorption(&mut self) -> MolarEnergy<DMatrix<f64>> {
        let h_ads: Vec<_> = self
            .profiles
            .iter_mut()
            .map(|p| {
                match p
                    .as_mut()
                    .ok()
                    .and_then(|p| p.partial_molar_enthalpy_of_adsorption().ok())
                {
                    Some(p) => p,
                    None => {
                        MolarEnergy::from_reduced(DVector::from_element(self.components, f64::NAN))
                    }
                }
            })
            .collect();
        MolarEnergy::from_fn(self.components, self.profiles.len(), |j, i| h_ads[i].get(j))
    }

    pub fn enthalpy_of_adsorption(&mut self) -> MolarEnergy<Array1<f64>> {
        MolarEnergy::from_shape_fn(self.profiles.len(), |i| {
            match self.profiles[i]
                .as_mut()
                .ok()
                .and_then(|p| p.enthalpy_of_adsorption().ok())
            {
                Some(p) => p,
                None => MolarEnergy::from_reduced(f64::NAN),
            }
        })
    }
}
