use ndarray::ArrayD;
use pyo3::IntoPyObject;
use quantity::Length;

/// The grid points of a profile: a single axis or one array per dimension.
#[derive(IntoPyObject)]
pub(crate) enum GridPoints {
    Axis(Length<ArrayD<f64>>),
    Mesh(Vec<Length<ArrayD<f64>>>),
}

macro_rules! impl_profile {
    ($struct:ident) => {
        #[pymethods]
        impl $struct {
            /// Calculate the residual for the given profile.
            ///
            /// Parameters
            /// ----------
            /// log: bool, optional
            ///     calculate the logarithmic residual (default: False).
            ///
            /// Returns
            /// -------
            /// (numpy.ndarray[float], numpy.ndarray[float])
            ///
            #[pyo3(signature = (log=false))]
            fn residual<'py>(
                &mut self,
                log: bool,
                py: Python<'py>,
            ) -> PyResult<(Bound<'py, PyArrayDyn<f64>>, f64)> {
                let (res_rho, res_norm) = self.0.profile.residual(log).map_err(PyFeosError::from)?;
                Ok((res_rho.view().into_dyn().to_pyarray(py), res_norm))
            }

            /// Solve the profile in-place. A non-default solver can be provided
            /// optionally.
            ///
            /// Parameters
            /// ----------
            /// solver : DFTSolver, optional
            ///     The solver used to solve the profile.
            /// debug: bool, optional
            ///     If True, do not check for convergence.
            ///
            /// Returns
            /// -------
            /// $struct
            ///
            #[pyo3(signature = (solver=None, debug=false))]
            fn solve(slf: Bound<'_, Self>, solver: Option<PyDFTSolver>, debug: bool) -> PyResult<Bound<'_, Self>> {
                slf.borrow_mut()
                    .0
                    .solve_inplace(solver.map(|s| s.0).as_ref(), debug).map_err(PyFeosError::from)?;
                Ok(slf)
            }

            #[getter]
            fn get_axes(&self) -> Vec<Length<Array1<f64>>>{
                self.0.profile.axes()
            }

            #[getter]
            fn get_edges(&self) -> Vec<Length<Array1<f64>>> {
                self.0.profile.edges()
            }

            #[getter]
            fn get_grid(&self) -> crate::dft::profile::GridPoints {
                let mut grid = self.0.profile.grid.mesh();
                if grid.len() == 1 {
                    crate::dft::profile::GridPoints::Axis(grid.pop().unwrap())
                } else {
                    crate::dft::profile::GridPoints::Mesh(grid)
                }
            }

            #[getter]
            fn get_temperature(&self) -> Temperature {
                self.0.profile.temperature
            }

            #[getter]
            fn get_density(&self) -> Density<ArrayD<f64>> {
                self.0.profile.density.clone().into_dyn()
            }

            #[getter]
            fn get_non_bonded_fractions<'py>(&self, py: Python<'py>) -> Bound<'py, PyArrayDyn<f64>> {
                self.0.profile.non_bonded_fractions.view().into_dyn().to_pyarray(py)
            }

            #[getter]
            fn get_moles(&self) -> Moles<DVector<f64>> {
                self.0.profile.moles()
            }

            #[getter]
            fn get_total_moles(&self) -> Moles {
                self.0.profile.total_moles()
            }

            #[getter]
            fn get_external_potential(&self) -> Energy<ArrayD<f64>> {
                self.0.profile.external_potential().clone().into_dyn()
            }

            /// Temperature derivative of the external potential (None: temperature-independent).
            ///
            /// Set it if the external potential depends on temperature (e.g., a free energy
            /// averaged over orientations); it then enters all temperature derivatives,
            /// e.g., the enthalpy of adsorption. Same shape as `external_potential`.
            #[getter]
            fn get_external_potential_dt(&self) -> Option<Entropy<ArrayD<f64>>> {
                self.0.profile.external_potential_dt().map(|d| d.into_dyn())
            }

            #[setter]
            fn set_external_potential_dt(&mut self, dv_dt: Option<Entropy<ArrayD<f64>>>) -> PyResult<()> {
                use feos_core::ReferenceSystem as _;
                let dv_dt = dv_dt
                    .map(|d| d.into_reduced().into_dimensionality().map(Entropy::from_reduced))
                    .transpose()
                    .map_err(|e| PyFeosError::from(feos_core::FeosError::Error(e.to_string())))?;
                Ok(self.0.profile.set_external_potential_dt(dv_dt.as_ref()).map_err(PyFeosError::from)?)
            }

            #[getter]
            fn get_solver_log(&self) -> PyDFTSolverLog {
                PyDFTSolverLog(self.0.profile.solver_log.clone())
            }

            #[getter]
            fn get_weighted_densities<'py>(
                &self,
                py: Python<'py>,
            ) -> PyResult<Vec<Bound<'py, PyArrayDyn<f64>>>> {
                let n = self.0.profile.weighted_densities().map_err(PyFeosError::from)?;
                Ok(n.into_iter().map(|n| n.view().into_dyn().to_pyarray(py)).collect())
            }

            #[getter]
            fn get_functional_derivative<'py>(
                &self,
                py: Python<'py>,
            ) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
                Ok(self.0.profile.functional_derivative().map_err(PyFeosError::from)?.1.view().into_dyn().to_pyarray(py))
            }

            /// Calculate the entropy density of the inhomogeneous system.
            ///
            /// Parameters
            /// ----------
            /// contributions: Contributions, optional
            ///     the contributions of the helmholtz energy.
            ///     Defaults to Contributions.Total.
            ///
            /// Returns
            /// -------
            /// SIArray
            #[pyo3(signature = (contributions=PyContributions::Total))]
            fn entropy_density(
                &mut self,
                contributions: PyContributions,
            ) -> PyResult<<Entropy<ArrayD<f64>> as std::ops::Div<Volume>>::Output> {
                Ok(self.0.profile.entropy_density(contributions.into()).map_err(PyFeosError::from)?.into_dyn())
            }

            /// Calculate the entropy of the inhomogeneous system.
            ///
            /// Parameters
            /// ----------
            /// contributions: Contributions, optional
            ///     the contributions of the helmholtz energy.
            ///     Defaults to Contributions.Total.
            ///
            /// Returns
            /// -------
            /// SINumber
            #[pyo3(signature = (contributions=PyContributions::Total))]
            fn entropy(
                &mut self,
                contributions: PyContributions,
            ) -> PyResult<Entropy> {
                Ok(self.0.profile.entropy(contributions.into()).map_err(PyFeosError::from)?)
            }

            /// Calculate the internal energy of the inhomogeneous system.
            ///
            /// Parameters
            /// ----------
            /// contributions: Contributions, optional
            ///     the contributions of the helmholtz energy.
            ///     Defaults to Contributions.Total.
            ///
            /// Returns
            /// -------
            /// SINumber
            #[pyo3(signature = (contributions=PyContributions::Total))]
            fn internal_energy(
                &mut self,
                contributions: PyContributions,
            ) -> PyResult<Energy> {
                Ok(self.0.profile.internal_energy(contributions.into()).map_err(PyFeosError::from)?)
            }

            #[getter]
            fn get_grand_potential_density(&self) -> PyResult<Pressure<ArrayD<f64>>> {
                Ok(self.0.profile.grand_potential_density().map_err(PyFeosError::from)?.into_dyn())
            }

            #[getter]
            fn get_drho_dmu(&mut self) -> PyResult<<Density<ArrayD<f64>> as std::ops::Div<MolarEnergy>>::Output> {
                Ok(self.0.profile.drho_dmu().map_err(PyFeosError::from)?.into_dyn())
            }

            #[getter]
            fn get_dn_dmu(&mut self) -> PyResult<<Moles<DMatrix<f64>> as std::ops::Div<MolarEnergy>>::Output> {
                Ok(self.0.profile.dn_dmu().map_err(PyFeosError::from)?)
            }

            /// Calculate the partial derivatives of the density profiles w.r.t. the bulk pressure
            /// at constant temperature and bulk composition.
            ///
            /// Parameters
            /// ----------
            /// bulk : State
            ///     The bulk state in equilibrium with the inhomogeneous system.
            ///
            /// Returns
            /// -------
            /// SIArray
            fn drho_dp(&mut self, bulk: &PyState) -> PyResult<<Density<ArrayD<f64>> as std::ops::Div<Pressure>>::Output> {
                Ok(self.0.profile.drho_dp(&bulk.0).map_err(PyFeosError::from)?.into_dyn())
            }

            /// Calculate the partial derivatives of the number of moles w.r.t. the bulk pressure
            /// at constant temperature and bulk composition.
            ///
            /// Parameters
            /// ----------
            /// bulk : State
            ///     The bulk state in equilibrium with the inhomogeneous system.
            ///
            /// Returns
            /// -------
            /// SIArray1
            fn dn_dp(&mut self, bulk: &PyState) -> PyResult<<Moles<DVector<f64>> as std::ops::Div<Pressure>>::Output> {
                Ok(self.0.profile.dn_dp(&bulk.0).map_err(PyFeosError::from)?)
            }

            /// Calculate the partial derivatives of the density profiles w.r.t. the temperature
            /// at constant bulk pressure and composition.
            ///
            /// Parameters
            /// ----------
            /// bulk : State
            ///     The bulk state in equilibrium with the inhomogeneous system.
            ///
            /// Returns
            /// -------
            /// SIArray
            fn drho_dt_p(&mut self, bulk: &PyState) -> PyResult<<Density<ArrayD<f64>> as std::ops::Div<Temperature>>::Output> {
                Ok(self.0.profile.drho_dt_p(&bulk.0).map_err(PyFeosError::from)?.into_dyn())
            }

            /// Calculate the partial derivatives of the number of moles w.r.t. the temperature
            /// at constant bulk pressure and composition.
            ///
            /// Parameters
            /// ----------
            /// bulk : State
            ///     The bulk state in equilibrium with the inhomogeneous system.
            ///
            /// Returns
            /// -------
            /// SIArray1
            fn dn_dt_p(&mut self, bulk: &PyState) -> PyResult<<Moles<DVector<f64>> as std::ops::Div<Temperature>>::Output> {
                Ok(self.0.profile.dn_dt_p(&bulk.0).map_err(PyFeosError::from)?)
            }

            #[getter]
            fn get_drho_dn(&mut self) -> PyResult<<Density<ArrayD<f64>> as std::ops::Div<Moles>>::Output> {
                Ok(self.0.profile.drho_dn().map_err(PyFeosError::from)?.into_dyn())
            }

            #[getter]
            fn get_drho_dt_n(&mut self) -> PyResult<<Density<ArrayD<f64>> as std::ops::Div<Temperature>>::Output> {
                Ok(self.0.profile.drho_dt_n().map_err(PyFeosError::from)?.into_dyn())
            }
        }
    };
}

pub(crate) use impl_profile;
