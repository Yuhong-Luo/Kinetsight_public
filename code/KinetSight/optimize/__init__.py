"""
@Date    : 2026-05-03
@Version : 0.4

"""

try:
    from .mlneb import MLNEB, ASECalc
except ModuleNotFoundError as exc:  # pragma: no cover - optional ASE runtime
    if exc.name != "ase":
        raise
    MLNEB = None  # type: ignore
    ASECalc = None  # type: ignore

try:
    from .basin_mlneb import BasinBasedMLNEB
except ModuleNotFoundError as exc:  # pragma: no cover - optional ASE runtime
    if exc.name != "ase":
        raise
    BasinBasedMLNEB = None  # type: ignore

try:
    from .file_mlp_calc import FileMLPCalculator
except ModuleNotFoundError as exc:  # pragma: no cover - optional ASE runtime
    if exc.name != "ase":
        raise
    FileMLPCalculator = None  # type: ignore

try:
    from .mace_calc import MACEBaselineCalculator
except ModuleNotFoundError as exc:  # pragma: no cover - optional ASE runtime
    if exc.name != "ase":
        raise
    MACEBaselineCalculator = None  # type: ignore

try:
    from .gaussian_calc import GaussianTemplateCalculator
except ModuleNotFoundError as exc:  # pragma: no cover - optional ASE runtime
    if exc.name != "ase":
        raise
    GaussianTemplateCalculator = None  # type: ignore

from .mlneb_electro import (
    CPMLNEBVaspSinglePoint,
    ElectroMLNEBResult,
    electro_path_vectors,
    mlneb_electro,
)

try:
    from .ssneb_gp import (
        CellAwareGPSurrogateCalculator,
        SSNEBGPDataset,
        SSNEBGPFit,
        atoms_to_gp_dataset,
        atoms_to_gp_gradient,
        atoms_to_gp_vector,
        cell_force_from_stress,
        to_tsase_lower_triangular,
        train_cell_aware_gp,
        tsase_lower_triangular_fixstrain,
    )
except ModuleNotFoundError as exc:  # pragma: no cover - optional ASE runtime
    if exc.name != "ase":
        raise
    CellAwareGPSurrogateCalculator = None  # type: ignore
    SSNEBGPDataset = None  # type: ignore
    SSNEBGPFit = None  # type: ignore
    atoms_to_gp_dataset = None  # type: ignore
    atoms_to_gp_gradient = None  # type: ignore
    atoms_to_gp_vector = None  # type: ignore
    cell_force_from_stress = None  # type: ignore
    to_tsase_lower_triangular = None  # type: ignore
    train_cell_aware_gp = None  # type: ignore
    tsase_lower_triangular_fixstrain = None  # type: ignore

try:
    from .tsase_ssneb_active import (
        TSASESSNEBActiveLearner,
        TSASESSNEBIterationResult,
        build_tsase_ssneb_band,
        evaluate_ssneb_image,
        relax_tsase_ssneb_band,
        select_ssneb_candidate,
    )
except ModuleNotFoundError as exc:  # pragma: no cover - optional ASE runtime
    if exc.name != "ase":
        raise
    TSASESSNEBActiveLearner = None  # type: ignore
    TSASESSNEBIterationResult = None  # type: ignore
    build_tsase_ssneb_band = None  # type: ignore
    evaluate_ssneb_image = None  # type: ignore
    relax_tsase_ssneb_band = None  # type: ignore
    select_ssneb_candidate = None  # type: ignore

from .constant_potential import (
    ArrayAtoms,
    CapacitanceEstimate,
    ChargeBranchDiagnostic,
    ConstantPotentialActiveLearner,
    ConstantPotentialActiveLearningConfig,
    ConstantPotentialGPSurrogate,
    ConstantPotentialObjectiveConfig,
    ConstantPotentialOptimizationResult,
    ConstantPotentialOptimizer,
    ConstantPotentialPrediction,
    ConstantPotentialRunResult,
    ConstantPotentialSample,
    ConstantPotentialTrainingSet,
    ConstraintReport,
    DampedPotentiostatConfig,
    DampedPotentiostatController,
    LocalChargeQuadraticModel,
    PhysicalConstraintConfig,
    PotentiostatReplayReport,
    PotentiostatStepProposal,
    PotentialReference,
    ProgressiveVoltageSweepStep,
    VaspGPGeometryProposalConfig,
    VaspRestartPreparation,
    VaspRestartPreparationConfig,
    VoltageSweepAcquisitionConfig,
    VoltageSweepCandidate,
    VoltageSweepPrior,
    VoltageSweepTarget,
    VaspAccelerationAudit,
    VaspConstantPotentialLoopScript,
    VaspConstantPotentialLoopState,
    VaspConstantPotentialRecord,
    VaspConstantPotentialRunDecision,
    VaspConstantPotentialWorkflowResult,
    VaspRuntimeBenchmarkCase,
    VaspRuntimeBenchmarkReport,
    VaspRuntimeBenchmarkSuite,
    VaspRuntimeMetrics,
    VaspVoltageSweepLoopPreparation,
    VaspVoltageSweepLoopStatusCase,
    VaspVoltageSweepLoopStatusReport,
    VaspVoltageSweepPreparation,
    advance_vasp_constant_potential_loop,
    append_vasp_singlepoint_traj_record,
    audit_vasp_constant_potential_acceleration,
    collect_vasp_runtime_benchmark_suite,
    collect_vasp_batch_loop_runtime_benchmark_suite,
    collect_vasp_voltage_sweep_loop_status,
    compare_vasp_runtime_metrics,
    compare_vasp_runtime_outcars,
    diagnose_charge_branch,
    decide_vasp_constant_potential_restart,
    estimate_capacitance_from_records,
    estimate_constrained_capacitance,
    generate_voltage_scan_targets,
    generate_voltage_sweep_initial_candidates,
    initialize_vasp_constant_potential_loop,
    parse_vasp_constant_potential_outcar,
    parse_vasp_constant_potential_outcar_text,
    parse_vasp_runtime_metrics_outcar,
    parse_vasp_runtime_metrics_singlepoint_traj,
    parse_vasp_runtime_metrics_outcar_text,
    plan_progressive_voltage_sweep_targets,
    prepare_damped_potentiostat_restart,
    prepare_transfer_learning_voltage_sweep_loops,
    prepare_transfer_learning_voltage_sweep_restarts,
    prepare_vasp_constant_potential_next_step,
    prepare_voltage_transfer_restart,
    prepare_voltage_sweep_restarts,
    propose_next_electron_number,
    propose_nelect_for_target_efermi_ref,
    propose_nelectron_from_quadratic,
    rank_voltage_sweep_candidates,
    replay_potentiostat_history,
    set_incar_efermi_ref_text,
    set_incar_nelect_text,
    update_incar_tag_text,
    run_constant_potential_active_learning,
    validate_vasp_record,
    write_vasp_constant_potential_loop_script,
    write_vasp_constant_potential_simple_loop_script,
    write_vasp_voltage_sweep_rerun_driver,
)
from .early_stopping import (
    EarlyStopper,
    MaxUncertaintyStopper,
    EnergyAboveMaxStopper,
)

__all__ = [
    "MLNEB",
    "ASECalc",
    "BasinBasedMLNEB",
    "FileMLPCalculator",
    "MACEBaselineCalculator",
    "GaussianTemplateCalculator",
    "CPMLNEBVaspSinglePoint",
    "ElectroMLNEBResult",
    "electro_path_vectors",
    "mlneb_electro",
    "CellAwareGPSurrogateCalculator",
    "SSNEBGPDataset",
    "SSNEBGPFit",
    "atoms_to_gp_dataset",
    "atoms_to_gp_gradient",
    "atoms_to_gp_vector",
    "cell_force_from_stress",
    "to_tsase_lower_triangular",
    "train_cell_aware_gp",
    "tsase_lower_triangular_fixstrain",
    "TSASESSNEBActiveLearner",
    "TSASESSNEBIterationResult",
    "build_tsase_ssneb_band",
    "evaluate_ssneb_image",
    "relax_tsase_ssneb_band",
    "select_ssneb_candidate",
    "EarlyStopper",
    "MaxUncertaintyStopper",
    "EnergyAboveMaxStopper",
    "ConstantPotentialActiveLearner",
    "ConstantPotentialActiveLearningConfig",
    "ConstantPotentialGPSurrogate",
    "ConstantPotentialObjectiveConfig",
    "ConstantPotentialOptimizationResult",
    "ConstantPotentialOptimizer",
    "ConstantPotentialPrediction",
    "ConstantPotentialRunResult",
    "ConstantPotentialSample",
    "ConstantPotentialTrainingSet",
    "ConstraintReport",
    "DampedPotentiostatConfig",
    "DampedPotentiostatController",
    "PhysicalConstraintConfig",
    "PotentiostatReplayReport",
    "PotentiostatStepProposal",
    "CapacitanceEstimate",
    "LocalChargeQuadraticModel",
    "ChargeBranchDiagnostic",
    "PotentialReference",
    "ProgressiveVoltageSweepStep",
    "VaspGPGeometryProposalConfig",
    "VaspRestartPreparation",
    "VaspRestartPreparationConfig",
    "VoltageSweepAcquisitionConfig",
    "VoltageSweepCandidate",
    "VoltageSweepPrior",
    "VoltageSweepTarget",
    "ArrayAtoms",
    "VaspAccelerationAudit",
    "VaspConstantPotentialLoopScript",
    "VaspConstantPotentialLoopState",
    "VaspConstantPotentialRecord",
    "VaspConstantPotentialRunDecision",
    "VaspConstantPotentialWorkflowResult",
    "VaspRuntimeBenchmarkCase",
    "VaspRuntimeBenchmarkReport",
    "VaspRuntimeBenchmarkSuite",
    "VaspRuntimeMetrics",
    "VaspVoltageSweepLoopPreparation",
    "VaspVoltageSweepLoopStatusCase",
    "VaspVoltageSweepLoopStatusReport",
    "VaspVoltageSweepPreparation",
    "advance_vasp_constant_potential_loop",
    "append_vasp_singlepoint_traj_record",
    "audit_vasp_constant_potential_acceleration",
    "collect_vasp_runtime_benchmark_suite",
    "collect_vasp_batch_loop_runtime_benchmark_suite",
    "collect_vasp_voltage_sweep_loop_status",
    "compare_vasp_runtime_metrics",
    "compare_vasp_runtime_outcars",
    "diagnose_charge_branch",
    "decide_vasp_constant_potential_restart",
    "estimate_capacitance_from_records",
    "estimate_constrained_capacitance",
    "generate_voltage_scan_targets",
    "generate_voltage_sweep_initial_candidates",
    "initialize_vasp_constant_potential_loop",
    "parse_vasp_constant_potential_outcar",
    "parse_vasp_constant_potential_outcar_text",
    "parse_vasp_runtime_metrics_outcar",
    "parse_vasp_runtime_metrics_singlepoint_traj",
    "parse_vasp_runtime_metrics_outcar_text",
    "plan_progressive_voltage_sweep_targets",
    "prepare_damped_potentiostat_restart",
    "prepare_transfer_learning_voltage_sweep_loops",
    "prepare_transfer_learning_voltage_sweep_restarts",
    "prepare_vasp_constant_potential_next_step",
    "prepare_voltage_transfer_restart",
    "prepare_voltage_sweep_restarts",
    "propose_next_electron_number",
    "propose_nelect_for_target_efermi_ref",
    "propose_nelectron_from_quadratic",
    "rank_voltage_sweep_candidates",
    "replay_potentiostat_history",
    "set_incar_efermi_ref_text",
    "set_incar_nelect_text",
    "update_incar_tag_text",
    "run_constant_potential_active_learning",
    "validate_vasp_record",
    "write_vasp_constant_potential_loop_script",
    "write_vasp_constant_potential_simple_loop_script",
    "write_vasp_voltage_sweep_rerun_driver",
]
