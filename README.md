# KinetSight | JCTC research archive

[Software · GPL-3.0-only](LICENSE)  |  [Research data · CC BY 4.0](LICENSES/CC-BY-4.0.txt)  |  [Scope](#licensing)

This deposit accompanies the KinetSight study of transition-state searches and geometry optimisation. The numbered image references follow the supplied manuscript and Supporting Information (SI). File paths below are relative to this directory. The calculations used several installations. Preserve the method, starting geometry and electronic settings when making comparisons.

## Minimal example

From this directory, use Python 3.13 with the analysis packages in [requirements.txt](code/requirements.txt). The example reads 16 nine-image bands, compares the maximum energy relative to the initial image with Table S3 and tests the uncertainty-to-UCB acquisition rule. It requires neither VASP nor model weights.

~~~sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r code/requirements.txt
python -B code/example.py
~~~

The direct CI-NEB column should read 0.7948, 0.5085, 1.0974 and 0.5285 eV. Verify the unpacked files before running scripts with **shasum -a 256 -c SHA256SUMS** on macOS or **sha256sum -c SHA256SUMS** on Linux.

## Implementation and environments

The five archived implementations include post-run changes. The GP coordinate selector in optimize/gp_coordinates.py uses ASE FixAtoms.get_indices(). It accepts unconstrained structures or one or more FixAtoms constraints. Other constraint types raise NotImplementedError. Run `python -B code/test_free_dofs.py` for a short check. Iteration logs now print one line per step. The first interior query uses integer arithmetic for the same one-third rule. See [software and comparison methods](THIRD_PARTY.md).

The numerical results are unchanged. Historical paths and machine names have been removed or mapped to archive locations. Logs and method labels have been edited for distribution. Blank source paths indicate that the exact historical file is unavailable. Original hashes in four-path-data/source_hashes.csv refer to pre-edit files. Use SHA256SUMS for this edition.

* [code/KinetSight](code/KinetSight/) contains the main KinetSight implementation. See optimize/mlneb.py for the band search and charge-density reuse, optimize/acquisitions.py for query rules, regression/gaussian_process.py for GP regression and optimize/mace_calc.py for the baseline calculator.
* code/young contains the installed Young snapshot. code/ew3 contains the EW 3× input package. code/ew_control corresponds to the earlier Young spring tests. Use the appropriate parent directory on PYTHONPATH, one snapshot at a time. Job drivers and input settings live with the data. The snapshots do not establish a unique historical commit or environment for every job, particularly the cloud EW 10× runs.
* [code/geometry](code/geometry/) contains the MLP–GP CG driver run_gp_delta_relax_vasp_inputs.py, trial_v6_mic_20260912.py, gp_delta_active_utils.py, its accompanying package and run_ase_vasp_fire.py.
* [Software records](code/environments.md) distinguish the verification environment from the production installations. Local MACE-only bands used Python 3.9, ASE 3.26.0, mace-torch 0.3.16, torch 2.8.0 and MACE-MPA-0 medium in float32. Install code/requirements-mace.txt separately and set MACE_MODEL_PATH to the independently obtained model. From an empty work directory run **python /path/to/code/mace_run.py I** for I, II or III, changing the argument accordingly. For IV use **python /path/to/code/mace_staged.py IV** for ordinary NEB followed by climbing-image relaxation.
* For production calculations work on fresh copies. Replace sanitised machine paths, configure ASE_VASP_COMMAND and VASP_PP_PATH, supply licensed potentials in species order and obtain any required vdW kernel. Check each driver's restart behaviour. No VASP executable, PAW datasets, kernel, pretrained weights, charge densities or wavefunctions are distributed. [PAW_titles.txt](PAW_titles.txt) gives available titles or header identifications. Original ZSM-5 titles were absent. Some comparison drivers require a modified MLNEB2 installation.

## Transition-state searches

[Data](data/ts_search/) use the following reaction keys. Legacy folder names reflect the original jobs.

|Key|Reaction|Legacy identifier|
|---|---|---|
|I|C–C coupling on Ni(111)|CH_diffusion|
|II|Cu migration on Ni(111)|Cu_migration|
|III|C–H activation on NiCu|Ni_coupling|
|IV|CH + CH forming C₂H₂ on RhCu|RhCu|

Each reaction includes uniform, EW10, MLNEB and direct calculations. The initial and final endpoint files are distinct from the whole band in ML-NEB.traj. For direct CI-NEB use final_band.traj, the last nine structures with endpoint energies restored from separate calculations. The original trajectory records successive bands. Available query histories, training sets, inputs and logs accompany the runs. gamma_profiles.csv and four-path-data contain the profile and observation data. The uniform training counts including endpoints are 17, 7, 20 and 23. Figure 6 uses EW 10×, including 81 calls for IV at seven images.

The sweeps folders hold available mesh and image-count runs. EW3_inputs provides configurations with tabulated results elsewhere, without full per-job trajectories. EW_Young holds earlier controls, incomplete for III and IV. Do not substitute these for EW10. Each frequency folder contains the geometry, electronic inputs and signed modes.csv extracted from the VASP frequency calculation. Each saddle has one imaginary frequency.

[mace_only_neb](data/ts_search/mace_only_neb/) contains final.traj, profile.csv and dft_sp/img0 through img8 per reaction. All 36 VASP 6.4.1 single-point E0 values were checked against dft_on_mace_path.csv using the corresponding initial reference. Inputs used ICHARG=2. Follow image order even if projected coordinates reverse. A zero maximum above the initial state on the sampled MACE band does not establish a barrierless DFT reaction. ZSM5 contains both 14-image KinetSight and MLNEB2 paths and energies.csv.

## Geometry optimisation

[Data](data/geometry_optimization/) include VASP_CG, mlp_gp_cg_runs and FIRE. Each has original and mace (MACE-preoptimised) starts, POSCAR, CONTCAR, INCAR and KPOINTS. Read fig_opt_eight_v3.csv and fire_baseline.csv for evaluations and energies, and kmesh and fig_opt_kmesh_v3.csv for the mesh study.

|No.|Run prefix|System|
|---|---|---|
|1|01|Graphene monovacancy|
|2|02|Graphene epoxide|
|3|03|SrTiO₃ oxygen vacancy|
|4|05|Tilted CsPbBr₃|
|5|06|CO₂ on Cu(100)|
|6|13|Benzene on Ag(111)|
|7|17|Thiophene on MoS₂|
|8|12|CH₃ + CH on Cu(111), no Rh|

For systems 1, 2, 5, 6 and 7 the VASP-CG starting structures and inputs were reconstructed from the first ionic configuration and settings in the XML records. Systems 3 and 4 have differing electronic settings across methods. System 8 uses the matched 3×3×1 reference with 216 and 47 VASP-CG calls. The 473-call FIRE run includes three segments of 201, 201 and 71. Use Table S18 for the matched FIRE subset.

## Figure index

Manuscript image exports and the optional logo are excluded. To redraw, work on a copy and run e.g. **MPLBACKEND=Agg python -B figures/main/fig_profiles_v4.py**. Fonts and rendering libraries can change rasterisation. Scripts may write beside their inputs.

|Main figure|Source and purpose|
|---|---|
|1 and 3|Workflow artwork omitted. There is no underlying numerical series.|
|2|figures/Fig2/compose_abc_v6.py, nicu9_acquisition.csv and nicu9_ucb_rounds.csv. Panel c uses the saved panel_C artwork. map_source contains projection code and trajectories. The historical version of the direct trajectory cannot be independently established. Regenerating the acquisition CSVs from scratch requires additional path_history.traj files, which are absent. Redraw using the supplied CSVs.|
|4|figures/main/fig_relax_trace_v3.py, benzene_ag111_trajectory.csv and system 13 history|
|5|figures/main/fig_profiles_v4.py, neb_plot_111_four_systems_source.csv, four-path-data and mace_only_neb|
|6|figures/main/fig_cost_combined_v4.py, benchmark_calls_converged_source.csv and source_data.csv|
|7|figures/main/fig_opt_eight_v3.py, fig_opt_eight_v2.csv converted to meV and the eight final structures|

SI scripts are in [figures/SI](figures/SI/). The shared driver is make_figures.py. Its input tables are under source_data and the relevant data folders.

|SI figure|Script or shared driver input|
|---|---|
|S1|structures/make_figure.py, local XYZ structures and saved xyzrender tiles. The embedded image is resized.|
|S2|Shared driver, illustrative rollback schematic|
|S3|Shared driver, peak checks and barrier errors|
|S4|plot_mace_path_dft.py, DFT energies along MACE bands|
|S5|Shared driver, direct band traces and conventional acquisitions|
|S6|fig_queries.py, DFT queries|
|S7|Shared driver, NiCu acquisition history and candidate scores|
|S8|Shared driver, barrier sweeps|
|S9|series_S9.py, ci_ew10x_ew3x_calls_source.csv|
|S10|Shared driver, spring ablation|
|S11|Shared driver, RhCu resolution|
|S12|Shared driver, paired charge-density runs|
|S13|fig_zsm5.py, zsm5_profiles.csv|
|S14|Shared driver, geometry mesh comparison|

**Figure S9 correction.** The uniform NiCu runs converged after restart with 30 DFT calls at seven images and 29 at 23 images, including both endpoints. Restart logs 157391 and 157392 and the training trajectories confirm Table S11. The S9 plotting data replace the earlier NC labels. This correction concerns DFT counts only. The MLP counts for these rows are partial and remain unreported in Table S12.

## SI tables

Table_S1.csv through Table_S19.csv are plain-text exports of the supplied SI tables. Mathematical formatting is flattened and merged cells may be blank.

* code/ holds S1 GP parameters, S2 acquisition scores and S15 CG settings.
* data/ts_search/ holds S3 barriers, S4 peak validation, S5 bare MACE, S6 DFT on MACE paths, S7 vibrations, S8 NiCu rounds, S9 barrier sweeps, S10 mesh calls, S11 image-count calls, S12 model evaluations, S13 spring ablation and S14 charge-density reuse.
* data/geometry_optimization/ holds S16 electronic settings, S17 both starts, S18 matched FIRE comparison and S19 mesh dependence.

## Acknowledgements

We thank Rui Liu, Weitian Li, and Michail Stamatakis for their contributions to KinetSight.

## Licensing

### Software

The KinetSight authors license their software under the [GNU General Public License, version 3 only](LICENSE) (`GPL-3.0-only`). This covers the authors' source code, tests, calculation drivers and plotting scripts throughout the archive, including Python files under `data/` and `figures/`. The software comes without warranty, as detailed in the licence.

### Research data

The authors license their research data under [Creative Commons Attribution 4.0 International](LICENSES/CC-BY-4.0.txt) (`CC-BY-4.0`). This covers the authors' numerical results, structures, trajectories, simulation inputs, measurements in run logs and figure source tables, including supplementary tables in `code/`. It applies only to rights the authors hold.

When sharing or adapting the data, credit the creators, retain supplied attribution and notices, link to the [licence](https://creativecommons.org/licenses/by/4.0/) and indicate any changes. A suggested credit is “KinetSight contributors, KinetSight research data, CC BY 4.0”. Include the source URL or DOI when available.

### Other material

Third-party software, notices, logos and third-party content in logs retain their respective terms. The licences above do not cover separately supplied artwork or rendered images, including `panel_C` and the structure rendering panels. See [external software and comparison methods](THIRD_PARTY.md).
