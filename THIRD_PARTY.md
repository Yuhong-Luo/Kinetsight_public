# Software and comparison methods

KinetSight uses [ASE](https://ase-lib.org/) for atomic structures and fixed atoms. The GP coordinate selector reads public FixAtoms indices and excludes the three Cartesian coordinates of each fixed atom. The implementation in code/ does not require the external ML-NEB comparison package. See [software records](code/environments.md) for ASE, BoTorch, GPyTorch, MACE and other dependencies.

## External ML-NEB comparison

MLNEB, ML-NEB and Original ML-NEB denote the comparison method of [Garrido Torres et al.](https://doi.org/10.1103/PhysRevLett.122.156001). Its comparison drivers under data/ts_search import [CatLearn](https://github.com/SUNCAT-Center/CatLearn) separately. The recorded environment used version 0.6.2. The ZSM-5 driver requires a modified MLNEB2 implementation that is absent from that release. Neither package is bundled. The external software is licensed separately by its authors under [GNU GPL v3](https://github.com/SUNCAT-Center/CatLearn/blob/master/LICENSE). See also [Hansen et al.](https://arxiv.org/abs/1904.00904).

VASP, PAW datasets and MACE weights are not included. Use your own licensed installations and obtain model weights separately.
