# KinetSight | Research archive

[Software · GPL-3.0-only](LICENSE)  |  [Research data · CC BY 4.0](LICENSES/CC-BY-4.0.txt)  |  [Scope](#licensing)

This repository accompanies the KinetSight paper on transition-state searches and geometry optimisation. Figure and table numbers follow the final main text and Supporting Information (SI). File paths below are relative to this directory. The calculations used several installations. Preserve the method, starting geometry and electronic settings when making comparisons.

## What is included

The inputs, trajectories and logs needed to repeat and check the calculations are provided, with gaps stated in the data notes below. Not included are the VASP POTCAR files and the van der Waals kernel file (vdw_kernel.bindat, used for reactions III and IV and the optB86b-vdW optimisations). They are part of VASP and cannot be redistributed under its licence. [PAW_titles.txt](PAW_titles.txt) lists the title of every PAW potential, so that VASP licence holders can assemble the same POTCAR files. Wavefunctions and charge densities are not provided. The MACE-MPA-0 model is publicly available and is not copied here.

## Minimal example

From this directory, use Python 3.13 with the analysis packages in [requirements.txt](code/requirements.txt). The example reads 16 nine-image bands, compares the maximum energy relative to the initial image with Table S3 and tests the uncertainty-to-UCB acquisition rule. It requires neither VASP nor model weights.

~~~sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r code/requirements.txt
python -B code/example.py
~~~

The direct CI-NEB column should read 0.7948, 0.5085, 1.0974 and 0.5285 eV.

## Implementation and environments

The five archived implementations include post-run changes. The GP coordinate selector in optimize/gp_coordinates.py uses ASE FixAtoms.get_indices(). It accepts unconstrained structures or one or more FixAtoms constraints. Other constraint types raise NotImplementedError. Run `python -B code/test_free_dofs.py` for a short check. Iteration logs now print one line per step. The first interior query uses integer arithmetic for the same one-third rule. See [software records](code/environments.md) for package versions.

The numerical results are unchanged. Historical paths and machine names have been removed or mapped to archive locations. Logs and method labels have been edited for distribution. Blank source paths indicate that the exact historical file is unavailable. Original hashes in four-path-data/source_hashes.csv refer to pre-edit files.

* [code/KinetSight](code/KinetSight/) contains the main KinetSight implementation. See optimize/mlneb.py for the band search and charge-density reuse, optimize/acquisitions.py for query rules, regression/gaussian_process.py for GP regression and optimize/mace_calc.py for the baseline calculator.
* code/young contains the installed Young snapshot. code/ew3 contains the EW 3× input package. code/ew_control corresponds to the earlier Young spring tests. Use the appropriate parent directory on PYTHONPATH, one snapshot at a time. Job drivers and input settings live with the data. The snapshots do not establish a unique historical commit or environment for every job, particularly the cloud EW 10× runs.
* [code/geometry](code/geometry/) contains the MLP–GP CG driver run_gp_delta_relax_vasp_inputs.py, trial_v6_mic_20260912.py, gp_delta_active_utils.py, its accompanying package and run_ase_vasp_fire.py.
* [Software records](code/environments.md) distinguish the verification environment from the production installations. Local MACE-only bands used Python 3.9, ASE 3.26.0, mace-torch 0.3.16, torch 2.8.0 and MACE-MPA-0 medium in float32. Install code/requirements-mace.txt separately and set MACE_MODEL_PATH to the independently obtained model. From an empty work directory run **python /path/to/code/mace_run.py I** for I, II or III, changing the argument accordingly. For IV use **python /path/to/code/mace_staged.py IV** for ordinary NEB followed by climbing-image relaxation.
* For production calculations work on fresh copies. Replace sanitised machine paths, configure ASE_VASP_COMMAND and VASP_PP_PATH, supply licensed potentials in species order and obtain any required vdW kernel. Check each driver's restart behaviour. No VASP executable, PAW datasets, kernel, pretrained weights, charge densities or wavefunctions are distributed. The potentials are listed in [PAW_titles.txt](PAW_titles.txt).

## Transition-state searches

[Data](data/ts_search/) use the following reaction keys. Legacy folder names reflect the original jobs.

|Key|Reaction|Legacy identifier|
|---|---|---|
|I|C–C coupling on Ni(111)|CH_diffusion|
|II|Cu migration on Ni(111)|Cu_migration|
|III|C–H activation on NiCu|Ni_coupling|
|IV|CH + CH forming C2H2 on RhCu|RhCu|

Each reaction includes uniform, EW10, MLNEB and direct calculations. MLNEB (method ML-NEB in the tables) is the CatLearn ML-NEB reference. The initial and final endpoint files are distinct from the whole band in ML-NEB.traj. For direct CI-NEB use final_band.traj, the last nine structures with endpoint energies restored from separate calculations. The original trajectory records successive bands. Query histories, training sets, inputs and logs accompany the runs. The 28 EW10 runs also have path_history.traj, the surrogate band of every round. gamma_profiles.csv and four-path-data contain the profile and observation data. The uniform training counts including endpoints are 17, 7, 20 and 23. Figure 6 uses EW 10×, including 81 calls for IV at seven images.

The sweeps folders hold the mesh and image-count runs. sweeps/direct holds the direct CI-NEB runs with 7, 15 and 23 images. The seven runs marked Cloud CI in barriers.csv include the full trajectory of successive bands. The others include the log and final band, and their electronic settings are those of the direct folder of the same reaction. The settings of the 23-image run for IV are those of its 15-image run. The 7-image run for IV starts from seed_n7.traj, which make_seed_n7.py resampled from the 15-image band. EW3 holds the 28 runs of the EW 3× series, with inputs, logs, training sets, path histories and final bands. ew3_barriers.csv lists their barriers and call counts. The run for I on the 9×9×1 mesh did not converge and has no final band. IV/sweeps/spring_range holds the uniform, 2×, 3× and 5× runs of Table S13, and the 10× run is IV/sweeps/EW10/111_n7. In both sets the MACE model path in the driver is read from MACE_MODEL_PATH, and the account-specific directory prefix was removed from two warning lines of each log. Searches that did not converge are listed in barriers.csv without a band. These are several direct CI-NEB runs at the Γ point, the CatLearn run for III on the 7×7×1 mesh, and the uniform KinetSight run for IV with 23 images. The uniform run for IV with 15 images had stopped at a time limit and was continued from its 19 stored DFT structures. It converged after 33 DFT calls. The files with continue or continued in the name belong to this last part, and training_set.traj covers the whole search. Its MACE evaluation count is not reported in Table S12. The CatLearn run for I with seven images was repeated with EDIFF = 1e-7, the setting of the other runs for I. The CatLearn runs for I with 15 and 23 images still use EDIFF = 1e-5. The seven-image log ends with an error from the plotting call after the search had converged and its results were saved. I/sweeps/new_endpoint holds EW 3× and EW 10× runs on the 3×3×1 mesh that start from a final state relaxed further, to a maximum force of 0.042 eV Å⁻¹. Their barriers are 0.7597 and 0.7580 eV with 16 and 14 DFT calls. The tables still list the earlier 3×3×1 runs, so that all methods in a row share the same endpoints. charge_density_timing holds the CatLearn timing test of Figure S12a without (off) and with (on) charge-density reuse, including endpoints, evaluated structures and final bands. In the on folder, KPOINTS and the kpts line of run.py are not the original files. The archived copies had been changed to 1×1×1 after the run, and both were restored to the 4×5×1 mesh recorded in the VASP output of that run. EW_Young holds earlier controls, incomplete for III and IV. Do not substitute these for EW10. Each frequency folder contains the geometry, electronic inputs and signed modes.csv extracted from the VASP frequency calculation. Each saddle has one imaginary frequency.

[mace_only_neb](data/ts_search/mace_only_neb/) contains final.traj, profile.csv and dft_sp/img0 through img8 per reaction. All 36 VASP 6.4.1 single-point E0 values were checked against dft_on_mace_path.csv using the corresponding initial reference. Inputs used ICHARG=2. Follow image order even if projected coordinates reverse. A zero maximum above the initial state on the sampled MACE band does not establish a barrierless DFT reaction.

[charge_density_reuse](data/ts_search/charge_density_reuse/) holds the paired KinetSight searches of Table S14 and Figure S12b. For each reaction, on and off contain result.json and dft_calls.jsonl, with one record per DFT call, together with the final band, training set and path history. run_path.py is the driver.

ZSM5 is an earlier test that is not part of the paper.

## Geometry optimisation

[Data](data/geometry_optimization/) include VASP_CG, mlp_gp_cg_runs and FIRE. Each has original and mace (MACE-preoptimised) starts, POSCAR, CONTCAR, INCAR and KPOINTS. Read fig_opt_eight_v3.csv and fire_baseline.csv for evaluations and energies, and kmesh and fig_opt_kmesh_v3.csv for the mesh study.

|No.|Run prefix|System|
|---|---|---|
|1|01|Graphene monovacancy|
|2|02|Graphene epoxide|
|3|03|SrTiO₃ oxygen vacancy|
|4|05|Tilted CsPbBr3|
|5|06|CO₂ on Cu(100)|
|6|13|Benzene on Ag(111)|
|7|17|Thiophene on MoS2|
|8|12|CH3 + CH on Cu(111), no Rh|

For systems 1, 2, 5, 6 and 7 the VASP-CG starting structures and inputs were reconstructed from the first ionic configuration and settings in the XML records. Systems 3 and 4 have differing electronic settings across methods. System 8 uses the matched 3×3×1 reference with 216 and 47 VASP-CG calls. The 473-call FIRE run includes three segments of 201, 201 and 71. Use Table S18 for the matched FIRE subset. The earlier VASP-CG pair for system 8, with a 400 eV cutoff, 0.10 eV smearing and a dipole correction (238 and 49 calls), is in VASP_CG/12_ch3_ch_cu_k3/original_400eV and mace_400eV. For systems 3 and 4, mlp_gp_cg_runs/*/mace_matched holds the MACE-started MLP–GP CG runs with the same electronic settings as VASP_CG/*/mace. These give the −0.5 and −3.0 meV differences quoted in Section S9.3, from energies extrapolated to zero smearing. The six calls for SrTiO3 are the three in true_path.traj before the fallback and the three in dft_fallback.traj.

## Figure index

To redraw a figure, install [requirements.txt](code/requirements.txt), work on a copy and run a script from its own folder, e.g. **cd figures/main && MPLBACKEND=Agg python -B fig_profiles_v5.py**. Times New Roman is needed for identical lettering. Scripts write beside their inputs. Rendered figures are not stored here, except figures/Fig2/fig2.png.

|Main figure|Script and data|
|---|---|
|1 and 3|Workflow diagrams without numerical data|
|2|figures/Fig2/fig2.py. Rows a and b use nicu9_acquisition.csv and nicu9_ucb_rounds.csv, extracted from data/ts_search/III/EW10. In row a the MACE and MACE + GP energies belong to the same KinetSight path. Row b shows the UCB scores and uncertainties of four rounds. Row c uses landscape.py and surface/. The script writes a vector PDF and, with pdftoppm, the PNG|
|4|figures/main/fig_relax_trace_v4.py, benzene_ag111_trajectory.csv and system 13 history|
|5|figures/main/fig_profiles_v5.py, gamma_profiles.csv (KinetSight, EW 10×), neb_plot_111_four_systems_source.csv, four-path-data and mace_only_neb|
|6|figures/main/fig_cost_combined_v4.py, benchmark_calls_converged_source.csv and source_data.csv|
|7|figures/main/fig_opt_eight_v3.py, fig_opt_eight_v2.csv converted to meV and the eight final structures|
|Table of contents graphic|figures/TOC/toc.py. The energy surface and curves are schematic|

For Figure 2c, surface/structures.traj holds the 579 DFT structures of reaction I with energies and forces, and model_predictions.csv holds their MACE + GP energies, uncertainties and force residuals. collect_structures.py gathers the structures from data/ts_search/I. predict.py recomputes the predictions with the model in model.py, trained on the 17 structures of the uniform run. It needs mace-torch and MACE_MODEL_PATH. The BoTorch logo in panel a is not distributed and is skipped when absent.

SI scripts are in [figures/SI](figures/SI/). The shared driver is make_figures.py. Its input tables are under source_data and the relevant data folders.

|SI figure|Script or shared driver input|
|---|---|
|S1|structures/make_figure.py, local XYZ structures and saved xyzrender tiles|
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
|S12|Shared driver, charge_density_timing (a) and charge_density_reuse (b)|
|S13|Shared driver, geometry mesh comparison|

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

Third-party software, notices, logos and third-party content in logs retain their respective terms. The licences above do not cover separately supplied artwork or rendered images, including the structure rendering panels.

The comparison method is the ML-NEB of [Garrido Torres et al.](https://doi.org/10.1103/PhysRevLett.122.156001) as implemented in [CatLearn](https://github.com/SUNCAT-Center/CatLearn) 0.6.2 (GNU GPL v3). Its drivers under data/ts_search import CatLearn, which is not bundled.
