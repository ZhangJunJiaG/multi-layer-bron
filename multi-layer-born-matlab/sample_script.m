%% Multi-layer Born scattering model for 3D phase contrast optical diffraction tomography
% MATLAB implementation
%
% This script demonstrates:
% 1. Creating a 3D phantom object
% 2. Performing forward simulation using MultiBorn scattering model
% 3. Reconstructing the object from simulated measurements
%
% Reference:
% Chen et al., "Multi-layer Born multiple-scattering model for 3D phase microscopy"
% Optica, vol. 7, no. 5, pp. 394-403, 2020.

clear; close all; clc;

%% Add toolbox to path
% The +opticaltomography folder should be in the current directory or added to path
if ~exist('+opticaltomography', 'dir')
    error('Please run this script from the directory containing +opticaltomography folder');
end

%% Specify parameters
% Units in microns
wavelength = 0.514;
n_measure = 1.0;
n_b = 1.0;
magnification = 80.0;
dx = 6.5 / magnification;
dy = 6.5 / magnification;
dz = 3 * dx;
na = 0.65;

fprintf('Parameters:\n');
fprintf('  Wavelength: %.3f microns\n', wavelength);
fprintf('  Pixel size: %.4f microns\n', dx);
fprintf('  NA: %.2f\n', na);

%% Load illumination angles (or use on-axis only)
% For this example, we use on-axis illumination
fx_illu_list = [0.0]; % On-axis
fy_illu_list = [0.0];

%% Create phantom object
phantom_size = [256, 256, 10]; % [y, x, z]
phantom = ones(phantom_size, 'single') * n_b;

fprintf('\nCreated phantom of size: [%d, %d, %d]\n', phantom_size(1), phantom_size(2), phantom_size(3));

%% Add features to phantom
% Create a spherical inclusion
[x, y] = meshgrid(linspace(-1, 1, phantom_size(2)), linspace(-1, 1, phantom_size(1)));
r2 = x.^2 + y.^2;

% Add sphere at layer 5
phantom(:, :, 5) = phantom(:, :, 5) + single((r2 < 0.25^2)) * 0.1 / (2 * pi * dz / wavelength);

% Optional: Add more features
% phantom(:, :, 3) = phantom(:, :, 3) + single((r2 < 0.15^2)) * 0.05 / (2 * pi * dz / wavelength);

fprintf('Phantom created with spherical inclusion.\n');

%% Visualize phantom
figure('Name', 'Phantom Object');
for i = 1:phantom_size(3)
    subplot(2, 5, i);
    imagesc(real(phantom(:, :, i)));
    axis image;
    title(sprintf('Layer %d', i));
    colorbar;
end
colormap('hot');
sgtitle('Phantom Object (Real Part)');

%% Setup solver objects
% Create PhaseObject3D
voxel_size = [dy, dx, dz];
phase_obj_3d = opticaltomography.opticsalg().PhaseObject3D(phantom_size, voxel_size, ...
    'RI_obj', phantom, 'RI', n_b);

% Create solver parameters
solver_params = struct();
solver_params.wavelength = wavelength;
solver_params.na = na;
solver_params.RI_measure = n_measure;
solver_params.sigma = 2 * pi * dz / wavelength;
solver_params.fx_illu_list = fx_illu_list;
solver_params.fy_illu_list = fy_illu_list;
solver_params.pad = true;
solver_params.pad_size = [25, 25];

% Create TomographySolver
solver_obj = opticaltomography.opticsalg().TomographySolver(phase_obj_3d, solver_params);

fprintf('\nSolver initialized.\n');

%% Set scattering method
% Options: 'MultiTrans', 'MultiPhaseContrast', 'MultiBorn'
scattering_method = 'MultiBorn';
solver_obj = solver_obj.setScatteringMethod(scattering_method);
fprintf('Scattering method: %s\n', scattering_method);

%% Generate forward prediction
fprintf('\nGenerating forward prediction...\n');
forward_field = solver_obj.forwardPredict(false); % false = amplitude, true = field
fprintf('Forward prediction shape: [%d, %d, %d]\n', size(forward_field, 1), size(forward_field, 2), size(forward_field, 3));

%% Visualize forward prediction
figure('Name', 'Forward Prediction');
for i = 1:size(forward_field, 3)
    subplot(2, ceil(size(forward_field, 3)/2), i);
    imagesc(forward_field(:, :, i));
    axis image;
    title(sprintf('Defocus %d', i));
    colorbar;
end
colormap('gray');
sgtitle('Forward Prediction (Amplitude)');

%% Add noise to measurements (optional)
noise_level = 0.0; % Set to 0 for noise-free
if noise_level > 0
    noisy_measurements = forward_field + noise_level * randn(size(forward_field), 'single');
    noisy_measurements = max(noisy_measurements, 0); % Ensure non-negative
else
    noisy_measurements = forward_field;
end

%% Setup inverse problem
fprintf('\n--- Inverse Problem ---\n');

% Create algorithm configurations
configs = opticaltomography.opticsalg().AlgorithmConfigs();
configs.batch_size = 1;
configs.method = 'FISTA';
configs.restart = true;
configs.max_iter = 10;

% Step size (adjust based on scattering method)
if strcmp(scattering_method, 'MultiBorn')
    configs.stepsize = 10;
elseif strcmp(scattering_method, 'MultiTrans')
    configs.stepsize = 2e-4;
else
    configs.stepsize = 1e-2;
end

configs.error = [];

% Regularization options (uncomment as needed)
% configs.pure_phase = true;      % Pure phase object
% configs.pure_amplitude = true;  % Pure amplitude object
% configs.positivity_real = {true, 'larger'};  % Positive real part
% configs.total_variation = true;  % TV regularization
% configs.reg_tv = 1.0;
% configs.max_iter_tv = 15;

fprintf('Algorithm: %s\n', configs.method);
fprintf('Max iterations: %d\n', configs.max_iter);
fprintf('Step size: %f\n', configs.stepsize);

%% Solve inverse problem
fprintf('\nSolving inverse problem...\n');

% Initial guess (zeros or ones depending on model)
if strcmp(scattering_method, 'MultiTrans')
    x_init = ones(phantom_size, 'single');
else
    x_init = zeros(phantom_size, 'single');
end

% Run reconstruction
reconstructed = solver_obj.solve(configs, noisy_measurements, ...
    x_init, [], [], [], true, []);

fprintf('Reconstruction completed.\n');

%% Visualize reconstruction
figure('Name', 'Reconstruction');
for i = 1:phantom_size(3)
    subplot(2, 5, i);
    imagesc(real(reconstructed(:, :, i)));
    axis image;
    title(sprintf('Layer %d', i));
    colorbar;
end
colormap('hot');
sgtitle('Reconstructed Object (Real Part)');

%% Compare original and reconstructed
figure('Name', 'Comparison');
for i = 1:phantom_size(3)
    subplot(2, phantom_size(3), i);
    imagesc(real(phantom(:, :, i)));
    axis image;
    title(sprintf('Original Layer %d', i));
    colorbar;
    
    subplot(2, phantom_size(3), i + phantom_size(3));
    imagesc(real(reconstructed(:, :, i)));
    axis image;
    title(sprintf('Reconstructed Layer %d', i));
    colorbar;
end
colormap('hot');
sgtitle('Original (Top) vs Reconstructed (Bottom)');

%% Plot convergence
figure('Name', 'Convergence');
semilogy(1:length(configs.error), configs.error, 'b-o', 'LineWidth', 2);
xlabel('Iteration');
ylabel('Error');
title('Convergence');
grid on;

%% Compute reconstruction error
reconstruction_error = norm(real(phantom(:)) - real(reconstructed(:))) / norm(real(phantom(:)));
fprintf('\nRelative reconstruction error: %.4f\n', reconstruction_error);
fprintf('Total elapsed time: %.2f seconds\n', configs.time_elapsed);

%% Optional: Save results
% save('reconstruction.mat', 'reconstructed', 'phantom', 'configs', 'forward_field');
% fprintf('Results saved to reconstruction.mat\n');

fprintf('\nScript completed successfully!\n');
