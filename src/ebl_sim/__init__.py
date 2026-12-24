"""EBL-Sim: Clean-room open-source EBL exposure physics, 3D Mack resist model, GDSII I/O, and literature PEC baselines."""
from .core.fracture import FracturedRect, fracture_dose_map, quantize_dose_array
from .core.layout import Grid, line_space, rectangle
from .core.psf import DoubleGaussian, MultiScalePSF, PowerGaussianPSF, TabulatedRadialPSF, TripleGaussian
from .core.resist import MackResist3DConfig, PhysicalProcessOracle, ProcessOracleEvaluation, Resist
from .core.simulate import MultiScaleOperator, OpenConvolutionOperator, absorbed_energy, open_absorbed_energy
from .evaluation.benchmark import (
    BenchmarkCase,
    BenchmarkRecord,
    build_standard_cases,
    default_solver_registry,
    run_benchmark,
    run_grid_convergence_check,
)
from .evaluation.metrics import (
    ContourMetrics,
    evaluate_contour_metrics,
    extract_isocontour_points_nm,
    has_printed_contour,
    subpixel_width_nm,
    target_interface_points_nm,
)
from .io.gds_io import (
    GdsExportResult,
    GdsRasterLayout,
    export_pec_gds,
    merge_quantized_rects,
    rasterize_polygons,
    read_gds_target,
    reconstruct_dose_map,
)
from .solvers.baselines import (
    PECResult,
    solve_ebl_sim_v0,
    solve_evodose_ea,
    solve_hnu_pesa,
    solve_parikh_spectre,
    solve_pecebl_wiener,
    solve_uncorrected,
    solve_urpec_richardson,
    solve_yao_pesa_binary,
)
from .solvers.correct import dose_pec

__version__ = "0.5.2"
