# Cubic plus association (CPA)

The CPA equation of state ([Kontogeorgis et al., 1996](https://doi.org/10.1021/ie9600203)) adds Wertheim's association term to a cubic equation of state. $\text{FeO}_\text{s}$ provides CPA based on SRK and PR, with the original (Carnahan-Starling) and the simplified (sCPA) radial distribution function. In Python, it is constructed with `EquationOfState.cpa`; in Rust, it requires the feature `cubic`.

## Helmholtz energy

The residual Helmholtz energy is the sum of the cubic and the association contribution

$$A^\mathrm{res}=A^\mathrm{cubic}+A^\mathrm{assoc}$$

The cubic contribution and the van der Waals one-fluid mixing rules (including $k_{ij}$ and $l_{ij}$) are those of the [cubic equations of state](cubic.md). Unlike there, the pure-component parameters $a_{0,i}$, $b_i$ and $c_{1,i}$ are fitted together with the association parameters, and the Soave alpha function is used for all components and at all temperatures

$$a_i(T)=a_{0,i}\left[1+c_{1,i}\left(1-\sqrt{\frac{T}{T_{c,i}}}\right)\right]^2$$

The association contribution and the fractions of non-bonded sites $X_\alpha$ are described in the section on [association](association.md). In CPA, the association strength between site $A$ of component $i$ and site $B$ of component $j$ is

$$\Delta^{A_iB_j}=g(\eta)\left[\exp\left(\frac{\varepsilon^{A_iB_j}}{k_BT}\right)-1\right]b_{ij}\beta^{A_iB_j},~~~~~~~~\eta=\frac{b\rho}{4}$$

with the co-volume $b$ of the mixture, the cross co-volume $b_{ij}=\frac{b_i+b_j}{2}\left(1-l_{ij}\right)$ of the mixing rule, the association energy $\varepsilon$ and the dimensionless association volume $\beta$. For $l_{ij}=0$, $b_{ij}$ is the arithmetic mean of the original CPA. The radial distribution function is either

|Python|Rust|$g(\eta)$|reference|
|-|-|-|-|
|`"cs"` (CPA)|`CarnahanStarling`|$\frac{1-\eta/2}{(1-\eta)^3}$|[Kontogeorgis et al., 1996](https://doi.org/10.1021/ie9600203)|
|`"scpa"` (sCPA)|`Simplified`|$\frac{1}{1-1.9\eta}$|[Kontogeorgis et al., 1999](https://doi.org/10.1016/S0378-3812(99)00060-6)|

The association schemes (e.g. 4C for water, 2B for alcohols, [Huang and Radosz, 1990](https://doi.org/10.1021/ie00107a014)) are given by the numbers of sites `na`, `nb` and `nc` of the association records.

## Cross-association

Parameters between sites of different components are taken from binary association records if they are given. Otherwise, if both sites have parameters ($\varepsilon_i$, $\beta_i$ of the site of component $i$), they follow from a combining rule:

|Python|Rust|rule|reference|
|-|-|-|-|
|`"cr1"`|`Cr1`|$\varepsilon^{A_iB_j}=\frac{\varepsilon_i+\varepsilon_j}{2}$, $\beta^{A_iB_j}=\sqrt{\beta_i\beta_j}$|[Derawi et al., 2003](https://doi.org/10.1021/ie0206103)|
|`"ecr"`|`Ecr`|$\Delta^{A_iB_j}=\sqrt{\Delta_i\Delta_j}$, $\Delta_i=g(\eta)\left[\exp\left(\frac{\varepsilon_i}{k_BT}\right)-1\right]b_i\beta_i$|[Elliott et al., 1990](https://doi.org/10.1021/ie00103a057)|

As for the other models in $\text{FeO}_\text{s}$, combining rules apply to all pairs of sites that both have parameters. Induced association (solvation), e.g. between water and CO₂ or aromatics, can therefore be described in two equivalent ways:

- The site of the solvated component $j$ has parameters with $\varepsilon_j=0$. CR-1 then yields $\varepsilon^{A_iB_j}=\varepsilon_i/2$ (modified CR-1) and $\beta^{A_iB_j}=\sqrt{\beta_i\beta_j}$.
- The site of the solvated component has no parameters, and a binary association record gives $\varepsilon^{A_iB_j}$ and $\beta^{A_iB_j}$.

With the ECR, only the second way is possible: with $\varepsilon_j=0$, the association strength $\Delta_j$ of the solvated site, and with it the geometric mean, vanishes.

For the ECR, $\Delta_i$ is computed from the parameters of the site, also for components that only have sites of one type (e.g. donor-only components). Pairs of sites whose association strength vanishes at all states ($\varepsilon=0$ or $\beta=0$, with the ECR for either site) are not evaluated; if no pair remains, the association contribution is omitted.

## Parameters

Pure-component records contain the critical temperature in K, $a_0$ in Pa·m⁶/mol², $b$ in m³/mol, $c_1$, and the model the parameters were fitted for. Association parameters are given per site, with $\varepsilon/k_B$ in K and $\beta$:

```json
{
  "identifier": {"name": "water", "cas": "7732-18-5"},
  "molarweight": 18.015,
  "tc": 647.13,
  "a0": 0.12277,
  "b": 1.4515e-5,
  "c1": 0.67359,
  "model": {"cubic": "srk", "rdf": "scpa"},
  "association_sites": [
    {"epsilon_k_ab": 2003.1, "beta_ab": 0.0692, "na": 2, "nb": 2}
  ]
}
```

The literature mostly uses bar·L²/mol² for $a_0$, L/mol for $b$ and bar·L/mol for $\varepsilon$, which have to be converted.

Optionally, records contain a constant volume translation $c$ in m³/mol (`"volume_translation": 2.0e-6`), used if the volume translation is selected (then for every component). As for the [cubic equations of state](cubic.md), the whole model, including the association term, is evaluated at the volume $V+C$, so phase equilibria are unchanged and molar volumes are shifted by $-c$.

The parameters of associating components depend on the cubic model and on the radial distribution function, so both are declared in `model` and have to match the options of the equation of state. Non-associating components only declare the cubic model. Their parameters either come from a CPA parameterization or are converted explicitly from critical data (in Rust, with `CpaRecord::from_critical`): $a_0=\Omega_aR^2T_c^2/p_c$, $b=\Omega_bRT_c/p_c$ and $c_1=m(\omega)$ from a generalized alpha function of Soave form. Components without CPA parameters are never converted automatically.

Binary records contain `k_ij` and `l_ij` (default 0) and optionally binary association records with $\varepsilon/k_B$ and $\beta$ between sites of the two components.

Constructing the equation of state fails, listing all affected components, if a record was fitted for a different cubic model or radial distribution function, if a component with association sites does not declare its radial distribution function, if $T_c$, $a_0$, or $b$ are not finite and positive or $c_1$ is not finite, if association energies $\varepsilon$ or volumes $\beta$ are not finite or negative (for combined pairs, those of both sites), or if a selected volume translation is missing, not finite, or not smaller than $b$. Zero is valid and switches the respective association off. Association sites without a partner in the mixture, e.g. a component with donor sites only, are valid and do not contribute to the Helmholtz energy.
