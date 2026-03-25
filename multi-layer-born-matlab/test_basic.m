%% Basic test for multi-layer-born MATLAB toolbox

clear; close all; clc;

fprintf('=== Basic Test for Multi-layer Born MATLAB Toolbox ===\n\n');

%% Test 1: Settings
fprintf('Test 1: Settings... ');
try
    s = opticaltomography.settings();
    assert(isstruct(s));
    fprintf('PASSED\n');
catch ME
    fprintf('FAILED: %s\n', ME.message);
end

%% Test 2: Optics utilities
fprintf('Test 2: Optics utilities... ');
try
    util = opticaltomography.opticsutil();
    assert(isstruct(util));
    grid = util.genGrid(64, 0.1, true);
    assert(length(grid) == 64);
    pupil = util.genPupil([64, 64], 0.1, 0.65, 0.514);
    assert(size(pupil, 1) == 64);
    fprintf('PASSED\n');
catch ME
    fprintf('FAILED: %s\n', ME.message);
end

%% Test 3: AlgorithmConfigs
fprintf('Test 3: AlgorithmConfigs... ');
try
    alg = opticaltomography.opticsalg();
    configs = alg.AlgorithmConfigs();
    assert(isstruct(configs));
    fprintf('PASSED\n');
catch ME
    fprintf('FAILED: %s\n', ME.message);
end

%% Test 4: PhaseObject3D
fprintf('Test 4: PhaseObject3D... ');
try
    shape = [64, 64, 5];
    voxel_size = [0.1, 0.1, 0.3];
    RI_obj = ones(shape, 'single') * 1.0;
    phase_obj = alg.PhaseObject3D(shape, voxel_size, 'RI_obj', RI_obj, 'RI', 1.0);
    assert(isstruct(phase_obj));
    fprintf('PASSED\n');
catch ME
    fprintf('FAILED: %s\n', ME.message);
end

%% Test 5: Regularizers
fprintf('Test 5: Regularizers... ');
try
    regs = opticaltomography.regularizers();
    assert(isstruct(regs));
    configs = alg.AlgorithmConfigs();
    reg_obj = regs.Regularizer(configs, false);
    assert(isstruct(reg_obj));
    fprintf('PASSED\n');
catch ME
    fprintf('FAILED: %s\n', ME.message);
end

%% Test 6: Optics Model - Aperture
fprintf('Test 6: Optics Model - Aperture... ');
try
    models = opticaltomography.opticsmodel();
    assert(isstruct(models));
    aperture = models.Aperture([64, 64], 0.1, 0.65);
    assert(isstruct(aperture));
    fprintf('PASSED\n');
catch ME
    fprintf('FAILED: %s\n', ME.message);
end

%% Test 7: TomographySolver
fprintf('Test 7: TomographySolver... ');
try
    shape = [64, 64, 5];
    voxel_size = [0.1, 0.1, 0.3];
    RI_obj = ones(shape, 'single') * 1.0;
    phase_obj = alg.PhaseObject3D(shape, voxel_size, 'RI_obj', RI_obj, 'RI', 1.0);
    solver_params = struct();
    solver_params.wavelength = 0.514;
    solver_params.na = 0.65;
    solver_params.RI_measure = 1.0;
    solver_params.sigma = 2 * pi * 0.3 / 0.514;
    solver_params.fx_illu_list = [0.0];
    solver_params.fy_illu_list = [0.0];
    solver_params.pad = true;
    solver_params.pad_size = [10, 10];
    solver = alg.TomographySolver(phase_obj, solver_params);
    assert(isstruct(solver));
    fprintf('PASSED\n');
catch ME
    fprintf('FAILED: %s\n', ME.message);
end

%% Test 8: MultiBorn Model
fprintf('Test 8: MultiBorn Model... ');
try
    models = opticaltomography.opticsmodel();
    shape = [64, 64, 5];
    voxel_size = [0.1, 0.1, 0.3];
    RI_obj = ones(shape, 'single') * 1.0;
    phase_obj = alg.PhaseObject3D(shape, voxel_size, 'RI_obj', RI_obj, 'RI', 1.0);
    mb_model = models.MultiBorn(phase_obj, 0.514);
    assert(isstruct(mb_model));
    fprintf('PASSED\n');
catch ME
    fprintf('FAILED: %s\n', ME.message);
end

fprintf('\n=== Test Summary ===\n');
fprintf('All basic tests completed.\n');
