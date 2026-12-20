# Software records

Use requirements.txt for analysis and the example. This is the environment used for archive verification, not a lockfile for historical production. The original Figure 6 export used Matplotlib 3.11.0. Arial and Times New Roman were available locally. Fonts are not redistributed.

The Young installation inspected during packaging used Python 3.9, ASE 3.24.0, MACE (mace-torch) 0.3.12, torch 2.4.0+cpu, e3nn 0.4.4, GPyTorch 1.13, linear_operator 0.5.3, BoTorch 0.7.0, the external ML-NEB package 0.6.2, NumPy 1.26.4, SciPy 1.13.1 and pandas 2.2.3. These observed packages are not guaranteed to resolve together in a new environment. KinetSight has a GPyTorch fallback for unavailable BoTorch interfaces. MLNEB2 requires a modified installation (see THIRD_PARTY.md).

Local MACE-only bands used Python 3.9, ASE 3.26.0, mace-torch 0.3.16 and torch 2.8.0. Model: MACE-MPA-0 medium, mace-mpa-0-medium.model, evaluated with float32. Local weights SHA256 75428afe3a1d7d8062e19bcaabd5c433623cabf308242ec9fb493e38604fb638. Obtain the model separately under its own terms and set MACE_MODEL_PATH to the file. The four local bands used CPU. Device choices for other runs are recorded in their drivers.

VASP and PAW datasets are external licensed dependencies. MACE-path single points use VASP 6.4.1 and ICHARG=2. Use the run-specific input files, PAW_titles.txt and the appropriate licensed vdW kernel. Set ASE_VASP_COMMAND and VASP_PP_PATH locally. Production runs need site-specific resources. Exact historical package versions for every cloud and cluster job were not recoverable.
