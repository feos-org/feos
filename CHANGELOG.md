# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]
### Fixed
- Corrected the ideal gas heat capacities of 3-methylpentane, cis-2-butene, trans-2-butene, and trideuteroammonia in `parameters/ideal_gas/poling2000.json`, and the names of five dimethylpyridines and cycloheptane that did not belong to their CAS numbers. [#421](https://github.com/feos-org/feos/pull/421)

## [0.12.0](https://github.com/feos-org/feos/releases/tag/v0.12.0) - 2026-12-23
### Added
- Added cubic equations of state (SRK and PR) behind the `cubic` feature. The constants Ωa and Ωb are computed exactly from the model parameters. Alpha functions are either generalized correlations or use component-specific parameters. [#415](https://github.com/feos-org/feos/pull/415)
- Added cubic plus association (CPA) equations of state behind the `cubic` feature: SRK or PR with the Soave alpha function and Wertheim's association term, using the Carnahan-Starling (original CPA) or simplified (sCPA) radial distribution function. [#415](https://github.com/feos-org/feos/pull/415)
- Added tc-PR and tc-RK parameters for 1770 and 1768 substances (Piña-Martinez et al., 2022) in `parameters/cubic`. [#415](https://github.com/feos-org/feos/pull/415)
- Added `EquationOfState.cubic` and `EquationOfState.cpa` to Python. All model options (cubic model, alpha function, mixing rule, volume translation, radial distribution function, cross-association rule) have to be given explicitly. [#415](https://github.com/feos-org/feos/pull/415)

### Changed
- Rebuilt the ideal gas parameters of Burkhardt et al. (2025) in `parameters/ideal_gas/burkhardt2025.json` with the gas constant used in FeOs (heat capacities change by a relative 1.6e-5) and with corrected, consistent identifiers. Names, SMILES, and InChIs of some substances changed. [#413](https://github.com/feos-org/feos/pull/413)

### Removed
- Removed `EquationOfState.peng_robinson` from Python. Use `EquationOfState.cubic(parameters, model="pr", alpha="pr76", mixing="vdw", volume_translation="none")`, which accepts the same parameter files (results differ by about 1e-5 because Ωa and Ωb are no longer rounded). [#415](https://github.com/feos-org/feos/pull/415)

### Fixed
- `Parameters::subset` keeps explicit binary association records instead of silently replacing them with the combining rule. This affected Henry's law constants in mixed solvents (`State::henrys_law_constant`) and all other uses of subsets with more than one component. [#419](https://github.com/feos-org/feos/pull/419)

### Packaging
- Updated `itertools` dependency to 0.16 and `rusqlite` dependency to 0.44. [#419](https://github.com/feos-org/feos/pull/419)

## [0.11.1](https://github.com/feos-org/feos/releases/tag/v0.11.1) - 2026-12-22
### Fixed
- Changed the default association functional back to `YuWu` to be compatible with older releases.

## [0.11.0](https://github.com/feos-org/feos/releases/tag/v0.11.0) - 2026-11-18
### Added
- Added `PoreSpecification` enum to specify the state of the fluid in the pore (currently chemical potential or moles). [#371](https://github.com/feos-org/feos/pull/371)
- Added the `Grid` and `PoreProfile` classes as entry points to DFT in various coordinate systems in Python. [#376](https://github.com/feos-org/feos/pull/376)
- `PoreProfile.solver_log` now stores a timing profile of the different solver steps. [#385](https://github.com/feos-org/feos/pull/385)
- Added `Interface::curved` to calculate cylindrical and spherical interfaces from a planar interface. [#387](https://github.com/feos-org/feos/pull/387)
- Added `drho_dn` and `drho_dt_n` to DFT profiles to calculate derivatives of density profiles at constant number of particles. [#403](https://github.com/feos-org/feos/pull/403)
- Added the association functionals of Yu and Wu, WDA, and iSAFT with the fractions of non-bonded sites as additional variables of the density profile. The version is selected with `AssociationVersion` (default iSAFT). [#403](https://github.com/feos-org/feos/pull/403)
- Added `non_bonded_fractions` to DFT profiles to access the fractions of non-bonded association sites. [#403](https://github.com/feos-org/feos/pull/403)
- Added the `experimental-inspect` feature to `py-feos`, which embeds introspection data for automatic type stub generation (e.g. via `pyo3-introspection` or `maturin generate-stubs`). [#410](https://github.com/feos-org/feos/pull/410)
- Exported the `ThreePhaseEquilibrium` class (returned by `PhaseEquilibrium.heteroazeotrope`) from the Python module. [#410](https://github.com/feos-org/feos/pull/410)

### Changed
- Removed most heap allocations from the evaluation of the residual Helmholtz energy of PC-SAFT. [#397](https://github.com/feos-org/feos/pull/397)
- `ResidualDyn::for_each_contribution` and `Residual::for_each_contribution`, which pass each Helmholtz energy contribution to a closure, are now the only methods a model has to implement to evaluate the Helmholtz energy. `Residual::reduced_residual_helmholtz_energy_density` and `Residual::reduced_helmholtz_energy_density_contributions` are provided methods built on top of it, and both methods were removed from `ResidualDyn`. [#397](https://github.com/feos-org/feos/pull/397)
- `HelmholtzEnergyFunctional::evaluate_bulk` passes each contribution to a closure instead of returning a `Vec`. [#397](https://github.com/feos-org/feos/pull/397)
- `MonomerShape::NonSpherical` holds a reference `&DVector<f64>` to the segment numbers instead of an owned `DVector<D>`. [#397](https://github.com/feos-org/feos/pull/397)
- `StateHD::new_density` takes the partial densities by value. [#397](https://github.com/feos-org/feos/pull/397)
- Changed data type of initial temperatures or pressure for phase equilibrium calculations (`TemperatureOrPressure::Other`) from `D` to `f64`. [#369](https://github.com/feos-org/feos/pull/369)
- Reworked DFT solution algorithms slightly for the cases in which additional specifications are given. [#371](https://github.com/feos-org/feos/pull/371)
- External potentials are passed and returned as quantities (energies) instead of reduced units. [#372](https://github.com/feos-org/feos/pull/372)
- Merged the `Adsorption1D` and `Adsorption3D` classes in Python into `Adsorption` using dynamically dimensioned arrays. [#376](https://github.com/feos-org/feos/pull/376)
- If the `rayon` feature is activated (default for the released Python wheels), the evaluation of the helmholtz energy density and its derivatives will now be run in parallel. The number of CPUs can be set via the global rayon threadpool (see changelog for `0.9.5`) [#385](https://github.com/feos-org/feos/pull/385)
- Renamed `PlanarInterface` to `Interface` and its constructors `from_tanh` and `from_pdgt` to `planar_from_tanh` and `planar_from_pdgt`. [#387](https://github.com/feos-org/feos/pull/387)
- Replaced `PlanarInterface.from_density_profile` in Python with the `Interface(grid, vle, density)` constructor in analogy to `PoreProfile`. [#387](https://github.com/feos-org/feos/pull/387)
- `drho_dp`, `dn_dp`, `drho_dt`, and `dn_dt` of DFT profiles now take the bulk state as an argument (methods instead of properties in Python). [#387](https://github.com/feos-org/feos/pull/387)
- Renamed `drho_dt` and `dn_dt` of DFT profiles to `drho_dt_p` and `dn_dt_p` (derivatives at constant pressure and bulk composition). [#403](https://github.com/feos-org/feos/pull/403)
- The candidates of the stability analysis are sorted by their tangent plane distance. Trial phases whose minimization fails are skipped (or kept, if their tangent plane distance is already negative) instead of aborting the stability analysis. [#405](https://github.com/feos-org/feos/pull/405)
- Anderson mixing stores the scalar products of earlier residuals instead of recalculating them in every iteration. [#408](https://github.com/feos-org/feos/pull/408)
- The Newton solver is now the default solver for DFT (previously Anderson mixing). It always iterates the logarithms of the density profiles (and of the fractions of non-bonded sites), so the `log` argument of `DFTSolver.newton` is removed. Jacobian-vector products are calculated exactly from the linearized residual, and the step size is controlled by a line search. [#403](https://github.com/feos-org/feos/pull/403)
- Renamed `Verbosity::None` to `Verbosity::Silent` (`Verbosity.None` to `Verbosity.Silent` in Python), because `None` is not a valid attribute name in Python syntax or type stubs, and is easily confused with `Option::None` in Rust. [#410](https://github.com/feos-org/feos/pull/410)
- Declared the Python module as an inline Rust module (required for stub generation) and removed the hand-written `text_signature`s, which were partly outdated, in favor of the signatures generated by PyO3. [#410](https://github.com/feos-org/feos/pull/410)
- `State.critical_point_binary` raises a `ValueError` instead of a `RuntimeError` if `temperature_or_pressure` has the wrong units, consistent with all other functions that accept a temperature or a pressure. [#410](https://github.com/feos-org/feos/pull/410)
- Arguments that accept several Python types (compositions, temperatures or pressures, ...) are typed, so that they are properly annotated in the generated type stubs. [#410](https://github.com/feos-org/feos/pull/410)

### Removed
- Removed the `DFTSpecification` trait in favor of only using the `DFTSpecification` enum (renamed from `DFTSpecifications`). [#371](https://github.com/feos-org/feos/pull/371)
- Removed the `Pore2D` and `Pore3D` interfaces including the (limited) calculation of external potentials for complex pore grometries. [#376](https://github.com/feos-org/feos/pull/376)
- Removed the free energy-averaged external (FEA) potential. [#376](https://github.com/feos-org/feos/pull/376)
- Removed predictive density gradient theory (pDGT) including `Interface::planar_from_pdgt`. Interfaces are initialized with `Interface::planar_from_tanh`. [#403](https://github.com/feos-org/feos/pull/403)
- Removed the association functional of Yu and Wu as functional contribution (`YuWuAssociationFunctional`). Association in DFT is now handled by `SaftAssociationFunctional` with the fractions of non-bonded sites as additional variables. [#403](https://github.com/feos-org/feos/pull/403)

### Fixed
- The Newton solver for cDFT now correctly handles specifications other than the chemical potential. [#384](https://github.com/feos-org/feos/pull/384)

### Packaging
- Removed the `gauss-quad` dependency which was only used in the FEA potential calculation. [#376](https://github.com/feos-org/feos/pull/376)
- Updated `pyo3`, `pythonize` and `numpy` dependencies to 0.30. [#410](https://github.com/feos-org/feos/pull/410)
- Updated `quantity` and `num-dual` dependencies to 0.16. [#380](https://github.com/feos-org/feos/pull/380), [#410](https://github.com/feos-org/feos/pull/410)
- Removed the unused `conv` dependency of `py-feos`. [#411](https://github.com/feos-org/feos/pull/411)
- Made `csv` an optional dependency of `feos-core` that is only activated with the `ndarray` feature (required for the `ad::dataset` module). [#411](https://github.com/feos-org/feos/pull/411)
- Updated `rusqlite` dependency to 0.43. [#411](https://github.com/feos-org/feos/pull/411)

## [0.10.5](https://github.com/feos-org/feos/releases/tag/v0.10.5) - 2026-10-24
### Fixed
- Fixed `State::critical_point_binary` at fixed pressure, which evaluated the pressure at the wrong volume and never converged. [#402](https://github.com/feos-org/feos/pull/402)
- Fixed `PhaseEquilibrium::tp_flash` with an initial state returning the previous phase split if only the feed composition changes. [#402](https://github.com/feos-org/feos/pull/402)
- Fixed implicit derivatives in `State::new_nph`, `new_nps`, `new_nth`, `new_nts`, and `new_nvu` being lost if the initial guess is already converged.
- Fixed `State::residual_chemical_potential_contributions` passing the temperature as molar volume. [#402](https://github.com/feos-org/feos/pull/402)
- Fixed duplicate point in `PhaseDiagram::dew_point_line`. [#402](https://github.com/feos-org/feos/pull/402)

## [0.10.4](https://github.com/feos-org/feos/releases/tag/v0.10.4) - 2026-10-21
### Fixed
- Fixed bug in `_density_iteration` which used the residual Helmholtz energy as the pressure and the pressure as derivative. [#396](https://github.com/feos-org/feos/pull/396)
- Fixed missing mole fraction factor in `State::thermodynamic_factor`. [#400](https://github.com/feos-org/feos/pull/400)
- Fixed `State::henrys_law_constant` for mixed solvents. [#400](https://github.com/feos-org/feos/pull/400)
- Fixed the acceleration in `PhaseEquilibrium::tp_flash` (Gibbs energy acceptance criterion not weighted by phase fractions and incomplete K-value history). [#400](https://github.com/feos-org/feos/pull/400)

## [0.10.3](https://github.com/feos-org/feos/releases/tag/v0.10.3) - 2026-10-14
### Fixed
- Fixed numerical roundoff errors in the analytic solution of association site fractions for asymmetric association schemes. [#393](https://github.com/feos-org/feos/pull/393),[#394](https://github.com/feos-org/feos/pull/394)

## [0.10.2](https://github.com/feos-org/feos/releases/tag/v0.10.2) - 2026-10-12
### Fixed
- Fixed off-by-one error for the convergence-check in `_density_iteration`. [#386](https://github.com/feos-org/feos/pull/386)
- Fixed erroneously transposed jacobian layout in binary association of `PcSaftBinary`. [#386](https://github.com/feos-org/feos/pull/386)
- Fixed parsing of binary group/group interaction parameters in gc-PC-SAFT. [#389](https://github.com/feos-org/feos/pull/389)
- Fixed analytic solution of association site fractions for mixture DFT. [#391](https://github.com/feos-org/feos/pull/391)

## [0.10.1](https://github.com/feos-org/feos/releases/tag/v0.10.1) - 2026-07-24
### Fixed
- Fixed some `unwrap`s in VLE routines. [#367](https://github.com/feos-org/feos/pull/367)

### Packaging
- Updated github action workflows to include pyodide/emscripten wheels. [#368](https://github.com/feos-org/feos/pull/368)

## [0.10.0](https://github.com/feos-org/feos/releases/tag/v0.10.0) - 2026-07-15
### Added
- Extended tp-flash algorithm to static numbers of components and enabled automatic differentiation for binary systems. [#336](https://github.com/feos-org/feos/pull/336)
- Rewrote `PhaseEquilibrium::pure_p` to mirror `pure_t` and enabled automatic differentiation. [#337](https://github.com/feos-org/feos/pull/337)
- Added `boiling_temperature` to the list of properties for parallel evaluations of gradients. [#337](https://github.com/feos-org/feos/pull/337)
- Added the `Composition` trait to allow more flexibility in the creation of states and phase equilibria. [#330](https://github.com/feos-org/feos/pull/330)
- Added `PhaseEquilibrium::ph_flash` and `PhaseEquilibrium::ps_flash`. [#338](https://github.com/feos-org/feos/pull/338)
- Added getters for `vapor_phase_fraction`, `molar_enthalpy`, `molar_entropy`, `total_moles`, `enthalpy`, and `entropy` to `PhaseEquilibrium`. [#338](https://github.com/feos-org/feos/pull/338)
- Added `PropertyAD` trait in `feos_core::ad` with one struct per property for uniform evaluation with or without parameter derivatives, including parallel variants. [#358](https://github.com/feos-org/feos/pull/358)
- Added `feos_core::ad::dataset` module with `PureDataset` and `BinaryDataset` types, constructible from records, CSV files, or readers, for use in parameter fits. [#358](https://github.com/feos-org/feos/pull/358)
- Exposed `Property`, `PureDataset`, and `BinaryDataset` in `py-feos`. [#358](https://github.com/feos-org/feos/pull/358)
- Implemented `IdealGasAD<D>` for `Dippr`. [#357](https://github.com/feos-org/feos/pull/357)
- Added `PhaseEquilibrium::binary_azeotrope` that quickly finds azeotropes in binary mixtures for a given temperature or pressure. [#365](https://github.com/feos-org/feos/pull/365)

### Changed
- Removed any assumptions about the total number of moles in a `State` or `PhaseEquilibrium`. Evaluating extensive properties now returns a `Result`. [#330](https://github.com/feos-org/feos/pull/330)
- Redesigned the `IdealGas` trait and added `IdealGasAD` in analogy to `ResidualDyn` and `Residual`. [#330](https://github.com/feos-org/feos/pull/330)
- Replaced the `PropertiesAD` blanket-impl trait with per-property `PropertyAD` types. [#358](https://github.com/feos-org/feos/pull/358)
- Replaced `ParametersAD::named_derivatives` with a `build` constructor and `seed_derivatives(&values, names)`. [#358](https://github.com/feos-org/feos/pull/358)
- Removed the per-property `*_derivatives` free functions in Python in favour of static methods on the new `Property` class. [#358](https://github.com/feos-org/feos/pull/358)

### Removed
- Removed the `StateBuilder` struct, because it is mostly obsolete with the addition of the `Composition` trait. [#330](https://github.com/feos-org/feos/pull/330)

### Packaging
- Updated `quantity` dependency to 0.13 and removed the `typenum` dependency. [#328](https://github.com/feos-org/feos/pull/328)
- Added `csv` as a `feos-core` dependency for the new dataset module. [#358](https://github.com/feos-org/feos/pull/358)
- Updated `pyo3`, `pythonize` and `numpy` dependencies to 0.29. [#360](https://github.com/feos-org/feos/pull/360)
- Updated `quantity` and `num-dual` dependencies to 0.14. [#360](https://github.com/feos-org/feos/pull/360)
- Updated `nalgebra` dependency to 0.35. [#360](https://github.com/feos-org/feos/pull/360)
- Updated `gauss-quad` dependency to 0.3. [#360](https://github.com/feos-org/feos/pull/360)
- Update `itertools` dependency to 0.15.

## [0.9.6](https://github.com/feos-org/feos/releases/tag/v0.9.6) - 2026-07-03
### Added
- Added parameter import from SQL using the `rusqlite` dependency. [#352](https://github.com/feos-org/feos/pull/352)

### Fixed 
- Fixed `PhaseDiagram.binary_vle()` panicking during search for VLLE (tried to access unallocated element). [#362](https://github.com/feos-org/feos/pull/362)
- Fixed reading binary association parameters from JSON. [#363](https://github.com/feos-org/feos/pull/363)

## [0.9.5](https://github.com/feos-org/feos/releases/tag/v0.9.5) - 2026-04-14
### Added
- Add Rayon global thread pool control via `FEOS_MAX_THREADS` and `set_num_threads()`/ `get_num_threads()` to Python. [#346](https://github.com/feos-org/feos/pull/346)
- Added DIPPR107 parameterization for ideal gas heat capacities of Burkhardt et al. [#344](https://github.com/feos-org/feos/pull/344)

### Fixed
- Fixed the calculation of temperature and pressure derivatives of dew and bubble points. [#347](https://github.com/feos-org/feos/pull/347)
- Fixed the implementation of binary interaction parameters in ePC-SAFT. [#353](https://github.com/feos-org/feos/pull/353)

## [0.9.4](https://github.com/feos-org/feos/releases/tag/v0.9.4) - 2026-03-09
### Changed
- Automatically detect VLLEs in `BinaryPhaseDiagram`. [#341](https://github.com/feos-org/feos/pull/341)

### Fixed
- Fixed the sign of the isothermal compressibility. [#342](https://github.com/feos-org/feos/pull/342)

## [0.9.3](https://github.com/feos-org/feos/releases/tag/v0.9.3) - 2026-01-26
### Added
- Added `py-feos` tests to GitHub Actions and moved `pyo3/extension-module` feature to `pyproject.toml`. [#334](https://github.com/feos-org/feos/pull/334)

### Fixed
- Fixed `None` transformation when binary parameters are provided to `PyParameters` to properly raise errors. [#334](https://github.com/feos-org/feos/pull/334)
- Fixed the calculation of critical points and tp-flashes when one or more of the mixture components have zero composition. [#331](https://github.com/feos-org/feos/pull/331)

## [0.9.2](https://github.com/feos-org/feos/releases/tag/v0.9.2) - 2025-12-11
### Fixed
- Fixed calculation of enthalpies of adsorption for mixtures. [#329](https://github.com/feos-org/feos/pull/329)
- Updated to `ndarray` 0.17 and `num-dual`0.13 to fix a broken dependency resolution. [#327](https://github.com/feos-org/feos/pull/327)
- Fixed calculation of parameter combination in entropy scaling for mixtures in `viscosity_correlation`, `diffusion_correlation`, `thermal_conductivity_correlation`. [#323](https://github.com/feos-org/feos/pull/323)

## [0.9.1](https://github.com/feos-org/feos/releases/tag/v0.9.1) - 2025-11-24
### Fixed
- Fixed a wrong Jacobian entry in `heteroazeotrope_t`. (Thanks to @ImagineBaggins for reporting the issue) [#320](https://github.com/feos-org/feos/pull/320)

## [0.9.0](https://github.com/feos-org/feos/releases/tag/v0.9.0) - 2025-11-08
### Added
- Integrated the functionalities of [`feos-ad`](https://github.com/feos-org/feos-ad). [#289](https://github.com/feos-org/feos/pull/289)
    - In Rust: Full access to arbitrary derivatives of properties and phase equilibria with respect to model parameters. See, e.g., [`feos-campd`](https://github.com/feos-org/feos-campd) for an application to molecular design.
    - In Python: Specialized functions for the parallel evaluation of relevant properties (vapor pressure, liquid density, bubble/dew point pressure) including the gradients with respect to model parameters for parameter estimations or the inclusion in backpropagation frameworks.
- Implement pure-component multiparameter equations of state from CoolProp. [#301](https://github.com/feos-org/feos/pull/301)

### Changed
- :warning: Changed the format of parameter files. The contents of the old `model_record` field are now flattened into the `PureRecord`/`SegmentRecord`. [#233](https://github.com/feos-org/feos/pull/233)
- Generalized the implementation of association to allow for arbitrarily many association sites per molecule or group and full control over each interaction. [#233](https://github.com/feos-org/feos/pull/233) [#290](https://github.com/feos-org/feos/pull/290)
- Reimplemented the Python interface to avoid the necessity of having multiple classes with the same name.
    - `feos.eos.State` and `feos.dft.State` (and analogous classes) are combined into `feos.State`. [#274](https://github.com/feos-org/feos/pull/274)
    - All `feos.<model>.PureRecord` (and similar classes) are combined into `feos.PureRecord`. [#271](https://github.com/feos-org/feos/pull/271)
- All Python classes are exported at the package root. [#309](https://github.com/feos-org/feos/pull/309)
- Add initial density as optional argument to critical point algorithms. [#300](https://github.com/feos-org/feos/pull/300)

### Packaging
- Updated `quantity` dependency to 0.12.
- Updated `num-dual` dependency to 0.12.
- Updated `numpy`, `PyO3` and `pythonize` dependencies to 0.27.
- Updated `nalgebra` dependency to 0.34.

## [0.8.0](https://github.com/feos-org/feos/releases/tag/v0.8.0) - 2024-12-28
### Fixed
- Fixed the handling of association records in combination with induced association in PC-SAFT [#264](https://github.com/feos-org/feos/pull/264)

### Packaging
- Updated `quantity` dependency to 0.10. [#262](https://github.com/feos-org/feos/pull/262)
- Updated `num-dual` dependency to 0.11. [#262](https://github.com/feos-org/feos/pull/262)
- Updated `numpy` and `PyO3` dependencies to 0.23. [#262](https://github.com/feos-org/feos/pull/262)

## [0.7.0](https://github.com/feos-org/feos/releases/tag/v0.7.0) - 2024-05-21
### Added
- Added SAFT-VR Mie equation of state. [#237](https://github.com/feos-org/feos/pull/237)
- Added ePC-SAFT equation of state. [#229](https://github.com/feos-org/feos/pull/229)

### Changed
- Updated model implementations to account for the removal of trait objects for Helmholtz energy contributions and the de Broglie in `feos-core`. [#226](https://github.com/feos-org/feos/pull/226)
- Changed Helmholtz energy functions in `PcSaft` contributions so that the temperature-dependent diameter is re-used across different contributions. [#226](https://github.com/feos-org/feos/pull/226)
- Renamed structs in `uvtheory` module in accordance with names in other models (`UV...` to `UVTheory...`). [#226](https://github.com/feos-org/feos/pull/226)
- Restructured `uvtheory` module: added modules for BH and WCA. [#226](https://github.com/feos-org/feos/pull/226)
- Updated github action versions for CI/CD. [#226](https://github.com/feos-org/feos/pull/226)
- Added `codegen-units = 1` to `release-lto` profile. [#226](https://github.com/feos-org/feos/pull/226)

### Removed
- Removed `VirialOrder` from `uvtheory` module. Orders are now variants of the existing `Perturbation` enum. [#226](https://github.com/feos-org/feos/pull/226)

### Packaging
- Updated `quantity` dependency to 0.8. [#238](https://github.com/feos-org/feos/pull/238)
- Updated `num-dual` dependency to 0.9. [#238](https://github.com/feos-org/feos/pull/238)
- Updated `numpy` and `PyO3` dependencies to 0.21. [#238](https://github.com/feos-org/feos/pull/238)

## [0.6.1](https://github.com/feos-org/feos/releases/tag/v0.6.1) - 2024-01-11
- Python only: Release the changes introduced in `feos-core` 0.6.1.

## [0.6.0](https://github.com/feos-org/feos/releases/tag/v0.6.0) - 2023-12-19
### Added
- Added `EquationOfState.ideal_gas()` to initialize an equation of state that only consists of an ideal gas contribution. [#204](https://github.com/feos-org/feos/pull/204)
- Added `PureRecord`, `SegmentRecord`, `Identifier`, and `IdentifierOption` to `feos.ideal_gas`. [#205](https://github.com/feos-org/feos/pull/205)
- Added implementation of the Joback ideal gas model that was previously part of `feos-core`. [#204](https://github.com/feos-org/feos/pull/204)
- Added an implementation of the ideal gas heat capacity based on DIPPR equations. [#204](https://github.com/feos-org/feos/pull/204)
- Added re-exports for the members of `feos-core` and `feos-dft` in the new modules `feos::core` and `feos::dft`. [#212](https://github.com/feos-org/feos/pull/212)

### Changed
- Split `feos.ideal_gas` into `feos.joback` and `feos.dippr`. [#204](https://github.com/feos-org/feos/pull/204)

## [0.5.1](https://github.com/feos-org/feos/releases/tag/v0.5.1) - 2023-11-23
- Python only: Release the changes introduced in `feos-core` 0.5.1.

## [0.5.0](https://github.com/feos-org/feos/releases/tag/v0.5.0) - 2023-10-20
### Added
- Added `IdealGasModel` enum that collects all implementors of the `IdealGas` trait. [#158](https://github.com/feos-org/feos/pull/158)
- Added `feos.ideal_gas` module in Python from which (currently) `Joback` and `JobackParameters` are available. [#158](https://github.com/feos-org/feos/pull/158)
- Added binary association parameters to PC-SAFT. [#167](https://github.com/feos-org/feos/pull/167)
- Added derive for `EntropyScaling` for SAFT-VRQ Mie to `ResidualModel` and adjusted parameter initialization. [#179](https://github.com/feos-org/feos/pull/179)

### Changed
- Changed the internal implementation of the association contribution to accomodate more general association schemes. [#150](https://github.com/feos-org/feos/pull/150)
- To comply with the new association implementation, the default values of `na` and `nb` are now `0` rather than `1`. Parameter files have been adapted accordingly. [#150](https://github.com/feos-org/feos/pull/150)
- Added the possibility to specify a pure component correction parameter `phi` for the heterosegmented gc PC-SAFT equation of state. [#157](https://github.com/feos-org/feos/pull/157)
- Adjusted all models' implementation of the `Parameter` trait which now requires `Result`s in some methods. [#161](https://github.com/feos-org/feos/pull/161)
- Renamed `EosVariant` to `ResidualModel`. [#158](https://github.com/feos-org/feos/pull/158)
- Added methods to add an ideal gas contribution to an initialized equation of state object in Python.  [#158](https://github.com/feos-org/feos/pull/158)
- Moved `molar_weight` impls to `Residual` due to removal of `MolarWeight` trait. [#177](https://github.com/feos-org/feos/pull/158)

### Packaging
- Updated `quantity` dependency to 0.7.
- Updated `num-dual` dependency to 0.8. [#137](https://github.com/feos-org/feos/pull/137)
- Updated `numpy` and `PyO3` dependencies to 0.20.

## [0.4.3](https://github.com/feos-org/feos/releases/tag/v0.4.3) - 2023-03-20
- Python only: Release the changes introduced in `feos-core` 0.4.2.

## [0.4.2](https://github.com/feos-org/feos/releases/tag/v0.4.2) - 2023-03-20
- Python only: Release the changes introduced in `feos-core` 0.4.1 and `feos-dft` 0.4.1.

## [0.4.1](https://github.com/feos-org/feos/releases/tag/v0.4.1) - 2023-01-28
### Changed
- Replaced some slow array operations to make calculations with multiple associating molecules significantly faster. [#129](https://github.com/feos-org/feos/pull/129)

### Fixed
- Fixed a regression introduced in [#108](https://github.com/feos-org/feos/pull/108) that lead to incorrect results for the 3B association scheme. [#129](https://github.com/feos-org/feos/pull/129)

## [0.4.0](https://github.com/feos-org/feos/releases/tag/v0.4.0) - 2023-01-27
### Added
- Added SAFT-VRQ Mie equation of state and Helmholtz energy functional for first order Feynman-Hibbs corrected Mie fluids. [#79](https://github.com/feos-org/feos/pull/79)
- Added `estimator` module to documentation. [#86](https://github.com/feos-org/feos/pull/86)
- Added benchmarks for the evaluation of the Helmholtz energy and some properties of the `State` object for PC-SAFT. [#89](https://github.com/feos-org/feos/pull/89)
- The Python class `StateVec` is exposed in both the `feos.eos` and `feos.dft` module. [#113](https://github.com/feos-org/feos/pull/113)
- Added uv-B3-theory and additional optional argument `virial_order` to uvtheory constructor to enable uv-B3. [#98](https://github.com/feos-org/feos/pull/98)

### Changed
- Export `EosVariant` and `FunctionalVariant` directly in the crate root instead of their own modules. [#62](https://github.com/feos-org/feos/pull/62)
- Changed constructors `VaporPressure::new` and `DataSet.vapor_pressure` (Python) to take a new optional argument `critical_temperature`. [#86](https://github.com/feos-org/feos/pull/86)
- The limitations of the homo gc method for PC-SAFT are enforced more strictly. [#88](https://github.com/feos-org/feos/pull/88)
- Removed generics for units in all structs and traits in favor of static SI units. [#115](https://github.com/feos-org/feos/pull/115)

### Packaging
- Updated `pyo3` and `numpy` dependencies to 0.18. [#119](https://github.com/feos-org/feos/pull/119)
- Updated `quantity` dependency to 0.6. [#119](https://github.com/feos-org/feos/pull/119)
- Updated `num-dual` dependency to 0.6. [#119](https://github.com/feos-org/feos/pull/119)


### Fixed
- Fixed incorrect indexing that lead to panics in the polar contribution of gc-PC-SAFT. [#104](https://github.com/feos-org/feos/pull/104)
- `VaporPressure` now returns an empty array instead of crashing. [#124](https://github.com/feos-org/feos/pull/124)

## [0.3.0](https://github.com/feos-org/feos/releases/tag/v0.3.0) - 2022-09-14
- Major restructuring of the entire `feos` project. All individual models are reunited in the `feos` crate. `feos-core` and `feos-dft` still live as individual crates within the `feos` workspace.

## [0.2.1](https://github.com/feos-org/feos/releases/tag/v0.2.1) - 2022-05-13
### Fixed
- Fixed a bug due to which the default ideal gas contribution was used for every equation of state. [#17](https://github.com/feos-org/feos/pull/17)

## [0.2.0](https://github.com/feos-org/feos/releases/tag/v0.2.0) - 2022-05-10
### Added
- Added [gc-PC-SAFT](https://github.com/feos-org/feos-gc-pcsaft) equation of state and Helmholtz energy functional.
- Added [PeTS](https://github.com/feos-org/feos-pets) equation of state and Helmholtz energy functional.
- Added [UV-Theory](https://github.com/feos-org/feos-uvtheory) equation of state for Mie fluids.

### Changed
- Combined all equations of state into a single Python class `EquationOfState` and all Helmholtz energy functionals into the Python class `HelmholtzEnergyFunctional`. [#11](https://github.com/feos-org/feos/pull/11)

### Packaging
- Updated [`quantity`](https://github.com/itt-ustutt/quantity/blob/master/CHANGELOG.md) to 0.5.0.
- Updated [`feos-core`](https://github.com/feos-org/feos-core/blob/main/CHANGELOG.md) to 0.2.0.
- Updated [`feos-dft`](https://github.com/feos-org/feos-dft/blob/main/CHANGELOG.md) to 0.2.0.
- Updated [`feos-pcsaft`](https://github.com/feos-org/feos-pcsaft/blob/main/CHANGELOG.md) to 0.2.0.

## [0.1.1](https://github.com/feos-org/feos/releases/tag/v0.1.1) - 2022-02-23
### Added
- Added `pyproject.toml`. [#8](https://github.com/feos-org/feos/pull/8)
- Fixed modules of `SI` classes to make them pickleable. [#8](https://github.com/feos-org/feos/pull/8)

### Packaging
- Updated [`feos-core`](https://github.com/feos-org/feos-core/blob/main/CHANGELOG.md) to 0.1.5.
- Updated [`feos-dft`](https://github.com/feos-org/feos-dft/blob/main/CHANGELOG.md) to 0.1.3.

## [0.1.0](https://github.com/feos-org/feos/releases/tag/v0.1.0) - 2022-01-14
### Added
- Initial release
