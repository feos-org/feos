# Cubic equations of state

$\text{FeO}_\text{s}$ provides the Soave-Redlich-Kwong (SRK) and Peng-Robinson (PR) equations of state with a choice of alpha functions, van der Waals one-fluid mixing rules, and an optional constant volume translation. In Python, it is constructed with `EquationOfState.cubic`; in Rust, it requires the feature `cubic`. The tables below give the option names in Python and in Rust.

## Helmholtz energy

Both models are written in the generic two-parameter form of the residual Helmholtz energy

$$\frac{\beta A^\mathrm{res}}{N}=-\ln\left(1-b\rho\right)-\frac{a(T)}{k_BT\,b\left(\delta_1-\delta_2\right)}\ln\frac{1+\delta_1b\rho}{1+\delta_2b\rho}$$

with the universal parameters $\delta_1$ and $\delta_2$ of the model. The pure-component parameters follow from the critical temperature $T_c$, the critical pressure $p_c$, and the alpha function $\alpha$

$$a_i(T)=\Omega_a\frac{k_B^2T_{c,i}^2}{p_{c,i}}\alpha_i\left(\frac{T}{T_{c,i}}\right),~~~~~~~~b_i=\Omega_b\frac{k_BT_{c,i}}{p_{c,i}}$$

The constants $\Omega_a$ and $\Omega_b$ are not rounded values but are computed from $\delta_1$ and $\delta_2$ (Privat and Jaubert). With $r_1=-\delta_1$ and $r_2=-\delta_2$

$$\eta_c=\left[\sqrt[3]{(1-r_1)(1-r_2)^2}+\sqrt[3]{(1-r_2)(1-r_1)^2}+1\right]^{-1}$$

$$\Omega_b=\frac{\eta_c}{3-\eta_c(1+r_1+r_2)},~~~~~~~~\Omega_a=\frac{(1-\eta_cr_1)(1-\eta_cr_2)}{1-\eta_c}\frac{2-\eta_c(r_1+r_2)}{\left(3-\eta_c(1+r_1+r_2)\right)^2},~~~~~~~~Z_c=\frac{\Omega_b}{\eta_c}$$

|model|$\delta_1$|$\delta_2$|$\Omega_a$|$\Omega_b$|$Z_c$|
|-|:-:|:-:|:-:|:-:|:-:|
|SRK|$1$|$0$|$0.427480233540$|$0.086640349965$|$1/3$|
|PR|$1+\sqrt{2}$|$1-\sqrt{2}$|$0.457235528921$|$0.077796073904$|$0.307401308699$|

## Alpha functions

The same type of alpha function is used for all components. It is either a generalized correlation, which only depends on the acentric factor $\omega$, or an alpha function with component-specific parameters. With $T_r=T/T_c$ and $s=1-\sqrt{T_r}$:

### Generalized alpha functions

|Python|Rust|$\alpha(T_r)$|valid for|reference|
|-|-|-|:-:|-|
|`"soave1972"`|`Soave1972`|$(1+ms)^2$, $m=0.480+1.574\omega-0.176\omega^2$|SRK|[Soave, 1972](https://doi.org/10.1016/0009-2509(72)80096-4)|
|`"pr76"`|`PengRobinson1976`|$(1+ms)^2$, $m=0.37464+1.54226\omega-0.26992\omega^2$|PR|[Peng and Robinson, 1976](https://doi.org/10.1021/i160057a011)|
|`"pr78"`|`PengRobinson1978`|as `PengRobinson1976` for $\omega\leq 0.491$, otherwise $m=0.379642+1.48503\omega-0.164423\omega^2+0.016666\omega^3$|PR|Robinson and Peng, 1978, as given by [Privat et al., 2008](https://doi.org/10.1021/ie071524b)|
|`"pina_martinez2019"`|`PinaMartinez2019`|$(1+ms)^2$, SRK: $m=0.4810+1.5963\omega-0.2963\omega^2+0.1223\omega^3$, PR: $m=0.3919+1.4996\omega-0.2721\omega^2+0.1063\omega^3$|SRK, PR|[Pina-Martinez et al., 2019](https://doi.org/10.1016/j.fluid.2018.12.007)|
|`"twu1995"`|`GeneralizedTwu`|$\alpha^{(0)}+\omega\left(\alpha^{(1)}-\alpha^{(0)}\right)$, Twu form with model-specific constants for $T_r\leq 1$ and $T_r>1$|SRK, PR|Twu et al., 1995 ([PR](https://doi.org/10.1016/0378-3812(94)02601-V), [SRK](https://doi.org/10.1016/0378-3812(94)02602-W))|

Using a generalized alpha function with a model it was not developed for is an error.

For $\omega>1$, the generalized Twu alpha function becomes negative above a reduced temperature that decreases with increasing $\omega$, and the equation of state is not defined there (the results are NaN). For $\omega\leq 1$, $\alpha$ stays positive.

|$\omega$|SRK: $\alpha<0$ for|PR: $\alpha<0$ for|
|:-:|:-:|:-:|
|1.2|$T_r>3.37$|$T_r>3.60$|
|1.5|$T_r>2.04$|$T_r>2.15$|

### Alpha functions with component-specific parameters

|Python|Rust|$\alpha(T_r)$|parameters|reference|
|-|-|-|-|-|
|`"soave"`|`Soave`|$(1+ms)^2$|`m`||
|`"twu"`|`Twu`|$T_r^{N(M-1)}\exp\left[L\left(1-T_r^{NM}\right)\right]$|`l`, `m`, `n`|[Twu et al., 1991](https://doi.org/10.1016/0378-3812(91)90024-2)|
|`"mathias_copeman"`|`MathiasCopeman`|$(1+c_1s+c_2s^2+c_3s^3)^2$ for $T_r\leq 1$, $(1+c_1s)^2$ for $T_r>1$|`c1`, `c2`, `c3`|[Mathias and Copeman, 1983](https://doi.org/10.1016/0378-3812(83)80084-3); form for $T_r>1$: [Holderbaum and Gmehling, 1991](https://doi.org/10.1016/0378-3812(91)85038-V)|

Mathias and Copeman (1983) use the full polynomial at all temperatures. $\text{FeO}_\text{s}$ uses the form of the PSRK equation of state (Holderbaum and Gmehling, 1991), which keeps only $c_1$ above the critical temperature, where the parameters are not fitted. Both forms are identical for $T_r\leq 1$.

Component-specific alpha parameters are only valid for the model (and the critical data) they were fitted with. Therefore, each parameter set declares its model, and every component must provide parameters for the chosen alpha function. Missing parameters are an error; there is no fallback to a generalized alpha function.

## Mixing rules

The van der Waals one-fluid mixing rules are used with the combining rules

$$a=\sum_i\sum_jx_ix_j\sqrt{a_ia_j}\left(1-k_{ij}\right),~~~~~~~~b=\sum_i\sum_jx_ix_j\frac{b_i+b_j}{2}\left(1-l_{ij}\right)$$

## Volume translation

Optionally, the volume is translated by a constant, component-specific $c_i$ ([Péneloux et al., 1982](https://doi.org/10.1016/0378-3812(82)80002-2)), $v=v_\mathrm{EoS}-c$ with $c=\sum_ix_ic_i$. The residual Helmholtz energy is that of the untranslated equation of state at the volume $V+C$,

$$A^\mathrm{res}(T,V,N)=A^\mathrm{res}_\mathrm{EoS}(T,V+C,N)-Nk_BT\ln\frac{V+C}{V}$$

i.e., the generic form above with $b\to b-c$ in the repulsive term and $\delta_kb\to\delta_kb+c$ in the attractive term:

$$\frac{\beta A^\mathrm{res}}{N}=-\ln\left(1-(b-c)\rho\right)-\frac{a(T)}{k_BT\,b\left(\delta_1-\delta_2\right)}\ln\frac{1+(\delta_1b+c)\rho}{1+(\delta_2b+c)\rho}$$

A constant translation does not change vapor pressures, phase compositions, or the critical temperature and pressure. At given temperature and pressure, it shifts molar volumes by $-c$, enthalpies by $-cp$, and the logarithmic fugacity coefficients by $-c_ip/k_BT$; internal energies, entropies, heat capacities, and enthalpies of vaporization are not changed. The translated models tc-PR and tc-RK ([Le Guennec et al., 2016](https://doi.org/10.1016/j.fluid.2016.09.003)) are PR and SRK with the Twu alpha function and a constant translation that reproduces the saturated liquid volume at $T_r=0.8$. Their Twu parameters are fitted to vapor pressures, enthalpies of vaporization, and saturated liquid heat capacities, which the translation does not change, so they can also be used without translation. The translation itself is determined with the untranslated equation of state and its alpha function, so it belongs to both the model and the alpha function. Parameters for tc-PR and tc-RK are provided in the `parameters/cubic` folder of the repository.

## Parameters

Pure-component records contain the critical temperature in K, the critical pressure in Pa, the acentric factor (always required), and optionally component-specific alpha parameters and a volume translation:

```json
{
  "identifier": {"name": "propane", "cas": "74-98-6"},
  "molarweight": 44.0962,
  "tc": 369.96,
  "pc": 4250000.0,
  "acentric_factor": 0.153,
  "alpha": {
    "twu": {"model": "pr", "l": 0.37, "m": 0.87, "n": 1.88},
    "mathias_copeman": {"model": "pr", "c1": 0.62, "c2": -0.19, "c3": 0.53}
  }
}
```

A constant volume translation in m³/mol is given together with the model it was determined for, e.g. `"volume_translation": {"model": "pr", "c": -3.56e-6}`. With volume translation, every component has to provide one for the chosen model, and it has to be smaller than the co-volume $b$.

Which alpha function and whether a volume translation is used is decided by the options of the equation of state, never by the presence of the data. Binary records contain the optional interaction parameters `k_ij` and `l_ij` (default 0).
