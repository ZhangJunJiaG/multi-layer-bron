# Multi-layer Born scattering model for 3D phase contrast optical diffraction tomography (MATLAB Version)

This is a MATLAB implementation of the multi-layer Born multiple-scattering model for 3D phase microscopy, originally developed in Python using ArrayFire.

## Citation

Please cite the following paper when using the code:

[Chen et al., "Multi-layer Born multiple-scattering model for 3D phase microscopy", Optica, vol. 7, no. 5, pp. 394-403, 2020.](https://www.osapublishing.org/optica/abstract.cfm?uri=optica-7-5-394)

## Contents

1. [Requirements](#requirements)
2. [Installation](#installation)
3. [Usage](#usage)
4. [Features](#features)
5. [API Reference](#api-reference)

## Requirements

- MATLAB R2018a or later (with Image Processing Toolbox)
- Sufficient memory for 3D arrays (recommend 8GB+ RAM)

## Installation

1. Clone this repository or download the source code:
```bash
git clone https://github.com/your-repo/multi-layer-born-matlab.git
```

2. Add the toolbox to your MATLAB path:
```matlab
addpath('/path/to/multi-layer-born-matlab');
```

## Usage

Run the example script:
```matlab
run sample_script.m
```

This script demonstrates:
1. Creating a 3D phantom object with spherical inclusions
2. Performing forward simulation using MultiBorn scattering model
3. Reconstructing the object using FISTA algorithm

### Basic Example

```matlab
% Add toolbox to path
addpath('path/to/multi-layer-born-matlab');

% Create phantom object
phantom_size = [256, 256, 10];
voxel_size = [0.1, 0.1, 0.3];
phantom = ones(phantom_size, 'single') * 1.0;

% Add features (spherical inclusion)
[x, y] = meshgrid(linspace(-1, 1, phantom_size(2)), linspace(-1, 1, phantom_size(1)));
r2 = x.^2 + y.^2;
phantom(:, :, 5) = phantom(:, :, 5) + single((r2 < 0.25^2)) * 0.1;

% Create 3D phase object
phase_obj_3d = opticaltomography.opticsalg().PhaseObject3D(phantom_size, voxel_size, ...
    'RI_obj', phantom, 'RI', 1.0);

% Setup solver
solver_params = struct();
solver_params.wavelength = 0.514;
solver_params.na = 0.65;
solver_params.RI_measure = 1.0;
solver_params.fx_illu_list = [0.0];
solver_params.fy_illu_list = [0.0];
solver_params.pad = true;

solver_obj = opticaltomography.opticsalg().TomographySolver(phase_obj_3d, solver_params);

% Set scattering method: 'MultiTrans', 'MultiPhaseContrast', or 'MultiBorn'
solver_obj = solver_obj.setScatteringMethod('MultiBorn');

% Forward simulation
forward_field = solver_obj.forwardPredict(false);

% Setup reconstruction algorithm
configs = opticaltomography.opticsalg().AlgorithmConfigs();
configs.method = 'FISTA';
configs.max_iter = 10;
configs.stepsize = 10;
configs.restart = true;

% Reconstruct
reconstructed = solver_obj.solve(configs, forward_field);

% Visualize
figure;
for i = 1:10
    subplot(2, 5, i);
    imagesc(real(reconstructed(:, :, i)));
    title(sprintf('Layer %d', i));
end
```

## Features

### Scattering Models

1. **MultiTrans** - Multi-slice transmittance model
2. **MultiPhaseContrast** - Multi-slice phase contrast model
3. **MultiBorn** - Multi-layer Born approximation model (recommended)

### Reconstruction Algorithms

1. **FISTA** - Fast Iterative Shrinkage-Thresholding Algorithm (with restart option)
2. **GradientDescent** - Standard gradient descent

### Regularizers

- **Total Variation (TV)** - Edge-preserving regularization
- **LASSO (L1)** - Sparse reconstruction
- **Positivity/Negativity** - Enforce positive/negative values
- **Pure Real/Imaginary** - Enforce pure real or imaginary objects
- **Pure Amplitude/Phase** - Enforce pure amplitude or phase objects

## API Reference

### Classes

#### PhaseObject3D
```matlab
phase_obj_3d = opticaltomography.opticsalg().PhaseObject3D(shape, voxel_size, ...)
```
Creates a 3D phase object.

**Parameters:**
- `shape` - [y, x, z] dimensions
- `voxel_size` - [dy, dx, dz] voxel sizes in microns
- `RI_obj` - (optional) Refractive index distribution
- `RI` - Background refractive index (default: 1.0)
- `slice_separation` - (optional) Separation between slices

#### TomographySolver
```matlab
solver = opticaltomography.opticsalg().TomographySolver(phase_obj_3d, ...)
```
Main solver class for tomography problems.

**Methods:**
- `setScatteringMethod(model)` - Set scattering model ('MultiTrans', 'MultiPhaseContrast', 'MultiBorn')
- `forwardPredict(field)` - Generate forward prediction
- `solve(configs, measurements, ...)` - Run reconstruction

#### AlgorithmConfigs
```matlab
configs = opticaltomography.opticsalg().AlgorithmConfigs()
```
Configuration class for reconstruction algorithms.

**Properties:**
- `method` - 'FISTA' or 'GradientDescent'
- `stepsize` - Gradient step size
- `max_iter` - Maximum iterations
- `restart` - Enable FISTA restart
- `total_variation` - Enable TV regularization
- `reg_tv` - TV regularization parameter
- `pure_phase` / `pure_amplitude` - Object constraints

### Utility Functions

#### Visualization
```matlab
util = opticaltomography.opticsutil();
util.show3DStack(image_3d);        % Interactive 3D viewer
util.compare3DStack(stack1, stack2); % Compare two 3D stacks
```

#### Grid Generation
```matlab
fx = util.genGrid(size, dx, flag_shift);
pupil = util.genPupil(shape, pixel_size, NA, wavelength);
kernel = util.propKernel(shape, pixel_size, wavelength, distance, NA, RI);
```

## Differences from Python Version

1. **GPU Acceleration** - The Python version uses ArrayFire for GPU acceleration. The MATLAB version uses standard MATLAB functions which can automatically utilize GPU if `gpuArray` is used.

2. **Data Types** - MATLAB uses single-precision ('single') by default for memory efficiency, but can be easily changed to double.

3. **Syntax** - MATLAB uses different syntax for FFT (`fft2` vs `af.fft2`) and array operations.

## Performance Tips

1. **Use smaller arrays** for initial testing (e.g., 128x128x10 instead of 512x512x100)
2. **Reduce iterations** for faster convergence testing
3. **Enable GPU** in MATLAB by converting arrays to `gpuArray`:
   ```matlab
   phantom = gpuArray(phantom);
   ```

## Troubleshooting

### Out of Memory
- Reduce the object size
- Reduce the number of defocus planes
- Use single precision (default)

### Slow Convergence
- Increase step size (with caution)
- Enable FISTA restart
- Use better initialization

### Artifacts in Reconstruction
- Increase regularization parameter
- Enable TV regularization
- Check illumination angles

## License

This MATLAB implementation follows the same license as the original Python version.

## Acknowledgments

This MATLAB implementation is based on the Python code by:
- Michael Chen (mchen0405@berkeley.edu)
- David Ren (david.ren@berkeley.edu)

Original paper: Chen et al., Optica 7, 394-403 (2020)
