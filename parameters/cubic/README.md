# Parameters for cubic equations of state

This directory contains files with parameters for cubic equations of state.
The files named according to the pattern `NameYear.json` correspond to published parameters. The corresponding publications are provided in the [`literature.bib`](literature.bib) file.

Publications usually identify substances by name only. The other identifiers (CAS number, SMILES, InChI) and the molar masses were added from other sources and checked for consistency, but errors cannot be ruled out. **Please check identifiers and parameters carefully before you use them.**

## Configuring cubic equations of state

Each parameter set was published for a combination of options of `EquationOfState.cubic`, given in the table below. For example, tc-PR:

```python
from feos import EquationOfState, Parameters

parameters = Parameters.from_json(["methane", "ethane"], "pinamartinez2022_tcpr.json")
eos = EquationOfState.cubic(
    parameters,
    model="pr",
    alpha="twu",
    mixing="vdw",
    volume_translation="constant"
)
```

## Parameter sets

|name|file|`model`|`alpha`|`mixing`|`volume_translation`|substances|publication(s)|
|-|-|-|-|-|-|-:|:-:|
|tc-PR|[`pinamartinez2022_tcpr.json`](pinamartinez2022_tcpr.json)|`"pr"`|`"twu"`|`"vdw"`|`"constant"`|1770|[&#128279;](https://doi.org/10.1002/aic.17518)|
|tc-RK|[`pinamartinez2022_tcrk.json`](pinamartinez2022_tcrk.json)|`"srk"`|`"twu"`|`"vdw"`|`"constant"`|1768|[&#128279;](https://doi.org/10.1002/aic.17518)|

## Notes

- **tc-PR, tc-RK** ([Le Guennec et al.](https://doi.org/10.1016/j.fluid.2016.09.003)): The Twu parameters were fitted to vapor pressures, enthalpies of vaporization, and saturated liquid heat capacities, which the volume translation does not change, so they can also be used with `volume_translation="none"`. Critical data, Twu parameters, and volume translations are taken from Table S3, acentric factors from Table S4 of the supporting information of Piña-Martinez et al. (critical data and acentric factors from the DIPPR database, as published there). Names are those of the publication in lower case.
