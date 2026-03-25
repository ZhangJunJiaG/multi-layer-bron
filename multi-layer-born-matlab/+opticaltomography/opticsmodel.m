function models = opticsmodel()
%OPTICSMODEL Optical scattering models
    models = struct();
    models.Aperture = @Aperture;
    models.Aberration = @Aberration;
    models.Defocus = @Defocus;
    models.ScatteringModels = @ScatteringModels;
    models.MultiTransmittance = @MultiTransmittance;
    models.MultiPhaseContrast = @MultiPhaseContrast;
    models.MultiBorn = @MultiBorn;
end

function obj = Aperture(shape, pixel_size, na, varargin)
    obj = struct();
    obj.shape = shape;
    obj.pixel_size = pixel_size;
    obj.na = na;
    obj.forward = @(field) field;
    obj.adjoint = @(field) field;
end

function obj = Aberration(shape, pixel_size, wavelength, na, varargin)
    p = inputParser;
    addParameter(p, 'flag_update', false);
    addParameter(p, 'pupil_step_size', 1.0);
    addParameter(p, 'update_method', 'gradient');
    parse(p, varargin{:});
    obj = struct();
    obj.shape = shape;
    obj.pixel_size = pixel_size;
    obj.na = na;
    obj.wavelength = wavelength;
    obj.pupil = genPupil(shape, pixel_size, na, wavelength);
    obj.pupil_support = obj.pupil;
    obj.pupil_step_size = p.Results.pupil_step_size;
    obj.flag_update = p.Results.flag_update;
    obj.update_method = p.Results.update_method;
    obj.field_f = [];
    obj.pupil_gradient_phase = zeros(shape, 'single');
    obj.measure_count = 0;
    obj.measurement_num = 1;
    obj.approx_hessian = zeros(shape, 'single');
    obj.gaussian_kernel = fspecial('gaussian', [5 5], 1);
    obj.forward = @(field) aberration_forward(obj, field);
    obj.adjoint = @(field) aberration_adjoint(obj, field);
    obj.getPupil = @() obj.pupil;
end

function field_out = aberration_forward(obj, field)
    obj.field_f = fft2(field);
    if obj.flag_update && strcmp(obj.update_method, 'GaussNewton')
        obj.approx_hessian = obj.approx_hessian + obj.field_f .* conj(obj.field_f);
    end
    field_out = ifft2(obj.pupil .* obj.field_f);
end

function field_out = aberration_adjoint(obj, field)
    field_adj_f = fft2(field);
    field_pupil_adj = ifft2(conj(obj.pupil) .* field_adj_f);
    if obj.flag_update
        aberration_update(obj, field_adj_f);
    end
    field_out = field_pupil_adj;
end

function aberration_update(obj, field_adj_f)
    obj.pupil_gradient_phase = obj.pupil_gradient_phase + conj(obj.field_f) .* field_adj_f;
    obj.measure_count = obj.measure_count + 1;
    if obj.measure_count == obj.measurement_num
        if strcmp(obj.update_method, 'gradient')
            obj.pupil = obj.pupil - obj.pupil_step_size * obj.pupil_gradient_phase .* obj.pupil_support;
        elseif strcmp(obj.update_method, 'GaussNewton')
            obj.pupil = obj.pupil - obj.pupil_step_size * abs(obj.field_f) .* obj.pupil_gradient_phase .* obj.pupil_support ./ ((obj.approx_hessian + 1e-3) * max(abs(obj.field_f(:))));
            obj.approx_hessian = zeros(obj.shape, 'single');
        else
            error('there is no update_method "%s"!', obj.update_method);
        end
        obj.pupil_gradient_phase = zeros(obj.shape, 'single');
        obj.measure_count = 0;
    end
end

function obj = Defocus(shape, pixel_size, wavelength, na, varargin)
    p = inputParser;
    addParameter(p, 'RI_measure', 1.0);
    parse(p, varargin{:});
    obj = struct();
    obj.shape = shape;
    obj.pixel_size = pixel_size;
    obj.na = na;
    obj.wavelength = wavelength;
    obj.RI_measure = p.Results.RI_measure;
    fxlin = genGrid(shape(2), 1.0/pixel_size/shape(2), true);
    fylin = genGrid(shape(1), 1.0/pixel_size/shape(1), true);
    [fxgrid, fygrid] = meshgrid(fxlin, fylin);
    obj.pupil_support = genPupil(shape, pixel_size, na, wavelength);
    obj.prop_kernel_phase = 1.0j * 2.0 * pi * obj.pupil_support .* sqrt((obj.RI_measure/wavelength)^2 - fxgrid.^2 - fygrid.^2);
    obj.forward = @(field, propagation_distances) defocus_forward(obj, field, propagation_distances);
    obj.adjoint = @(residual, propagation_distances) defocus_adjoint(obj, residual, propagation_distances);
end

function field_defocus = defocus_forward(obj, field, propagation_distances)
    field_defocus_f = obj.pupil_support .* fft2(field);
    num_defocus = length(propagation_distances);
    field_defocus = zeros([obj.shape, num_defocus], 'single');
    for z_idx = 1:num_defocus
        propagation_kernel = exp(obj.prop_kernel_phase * propagation_distances(z_idx));
        field_defocus(:, :, z_idx) = ifft2(field_defocus_f .* propagation_kernel);
    end
end

function field_focus = defocus_adjoint(obj, residual, propagation_distances)
    field_focus_f = zeros(obj.shape, 'single');
    for z_idx = 1:length(propagation_distances)
        propagation_kernel_conj = exp(-1.0 * obj.prop_kernel_phase * propagation_distances(z_idx));
        field_focus_f = field_focus_f + propagation_kernel_conj .* fft2(residual(:, :, z_idx));
    end
    field_focus_f = field_focus_f .* obj.pupil_support;
    field_focus = ifft2(field_focus_f);
end

function obj = ScatteringModels(phase_obj_3d, wavelength, varargin)
    p = inputParser;
    addParameter(p, 'slice_binning_factor', 1);
    parse(p, varargin{:});
    obj = struct();
    obj.slice_binning_factor = p.Results.slice_binning_factor;
    obj.shape_full = phase_obj_3d.shape;
    obj.shape = [phase_obj_3d.shape(1:2), ceil(phase_obj_3d.shape(3)/obj.slice_binning_factor)];
    obj.RI = phase_obj_3d.RI;
    obj.wavelength = wavelength;
    obj.pixel_size = phase_obj_3d.pixel_size;
    obj.pixel_size_z = phase_obj_3d.pixel_size_z * obj.slice_binning_factor;
    obj.back_scatter = false;
    [fxlin, fylin] = genFrequencyGrid(obj.shape, obj.pixel_size);
    obj.fzlin = sqrt((obj.RI/obj.wavelength)^2 - fxlin.^2 - fylin.^2);
    obj.prop_kernel_phase = 1.0j * 2.0 * pi * obj.fzlin;
    obj.forward = @(varargin) [];
    obj.adjoint = @(varargin) [];
end

function [xlin, ylin] = genRealGrid(shape, pixel_size)
    xlin_vec = genGrid(shape(2), pixel_size, false);
    ylin_vec = genGrid(shape(1), pixel_size, false);
    [xlin, ylin] = meshgrid(xlin_vec, ylin_vec);
end

function [fxlin, fylin] = genFrequencyGrid(shape, pixel_size)
    fxlin_vec = genGrid(shape(2), 1.0/pixel_size/shape(2), true);
    fylin_vec = genGrid(shape(1), 1.0/pixel_size/shape(1), true);
    [fxlin, fylin] = meshgrid(fxlin_vec, fylin_vec);
end

function [illumination_xy, fx_illu_out, fy_illu_out, fz_illu] = genIllumination(obj, fx_illu, fy_illu)
    [fx_illu_out, fy_illu_out] = setIlluminationOnGrid(obj, fx_illu, fy_illu);
    [xlin, ylin] = genRealGrid(obj.shape, obj.pixel_size);
    fz_illu = sqrt((obj.RI/obj.wavelength)^2 - fx_illu_out^2 - fy_illu_out^2);
    illumination_xy = exp(1.0j * 2.0 * pi * (fx_illu_out * xlin + fy_illu_out * ylin));
end

function [fx_illu_on_grid, fy_illu_on_grid] = setIlluminationOnGrid(obj, fx_illu, fy_illu)
    dfx = 1.0/obj.pixel_size/obj.shape(2);
    dfy = 1.0/obj.pixel_size/obj.shape(1);
    fx_illu_on_grid = round(fx_illu/dfx) * dfx;
    fy_illu_on_grid = round(fy_illu/dfy) * dfy;
end

function obj_out = binObject(obj, obj_data, adjoint_flag)
    if obj.slice_binning_factor == 1
        obj_out = obj_data;
        return;
    end
    assert(obj.shape(3) >= 1);
    if adjoint_flag
        obj_out = zeros(obj.shape_full, 'single');
        for idx = obj.slice_binning_factor:obj.slice_binning_factor:(obj.shape(3)*obj.slice_binning_factor)
            idx_slice = idx:min(obj.shape_full(3), idx+obj.slice_binning_factor-1);
            obj_out(:, :, idx_slice) = repmat(obj_data(:, :, idx/obj.slice_binning_factor), [1, 1, length(idx_slice)]);
        end
    else
        obj_out = zeros([obj.shape(1:2), obj.shape(3)], 'single');
        for idx = 1:obj.slice_binning_factor:size(obj_data, 3)
            idx_slice = idx:min(size(obj_data, 3), idx+obj.slice_binning_factor-1);
            obj_out(:, :, ceil(idx/obj.slice_binning_factor)) = sum(obj_data(:, :, idx_slice), 3);
        end
    end
end

function obj_out = meanObject(obj, obj_data, adjoint_flag)
    if obj.slice_binning_factor == 1
        obj_out = obj_data;
        return;
    end
    assert(obj.shape(3) >= 1);
    if adjoint_flag
        obj_out = zeros(obj.shape_full, 'single');
        for idx = obj.slice_binning_factor:obj.slice_binning_factor:(obj.shape(3)*obj.slice_binning_factor)
            idx_slice = idx:min(obj.shape_full(3), idx+obj.slice_binning_factor-1);
            obj_out(:, :, idx_slice) = repmat(obj_data(:, :, idx/obj.slice_binning_factor), [1, 1, length(idx_slice)]);
        end
    else
        obj_out = zeros([obj.shape(1:2), obj.shape(3)], 'single');
        for idx = 1:obj.slice_binning_factor:size(obj_data, 3)
            idx_slice = idx:min(size(obj_data, 3), idx+obj.slice_binning_factor-1);
            obj_out(:, :, ceil(idx/obj.slice_binning_factor)) = mean(obj_data(:, :, idx_slice), 3);
        end
    end
end

function field = propagationInplace(obj, field, propagation_distance, adjoint_flag, in_real)
    if nargin < 5, in_real = true; end
    if in_real
        field = fft2(field);
    end
    if adjoint_flag
        field = field .* conj(exp(obj.prop_kernel_phase * propagation_distance));
    else
        field = field .* exp(obj.prop_kernel_phase * propagation_distance);
    end
    if in_real
        field = ifft2(field);
    end
end

function obj = MultiTransmittance(phase_obj_3d, wavelength, varargin)
    obj = ScatteringModels(phase_obj_3d, wavelength, varargin{:});
    slice_separation_full = phase_obj_3d.slice_separation;
    obj.slice_separation = zeros(1, obj.shape(3));
    idx_out = 1;
    for x = 1:obj.slice_binning_factor:length(slice_separation_full)
        end_idx = min(x+obj.slice_binning_factor-1, length(slice_separation_full));
        obj.slice_separation(idx_out) = sum(slice_separation_full(x:end_idx));
        idx_out = idx_out + 1;
    end
    total_prop_distance = sum(obj.slice_separation(1:obj.shape(3)-1));
    obj.distance_end_to_center = total_prop_distance/2;
    if abs(mean(obj.slice_separation) - obj.pixel_size_z) < 1e-6 || obj.slice_binning_factor > 1
        obj.focus_at_center = true;
        obj.initial_z_position = -1 * ((obj.shape(3)-1)/2) * obj.pixel_size_z;
    else
        obj.focus_at_center = false;
        obj.initial_z_position = 0.0;
    end
    obj.forward = @(trans_obj, fx_illu, fy_illu) multiTrans_forward(obj, trans_obj, fx_illu, fy_illu);
    obj.adjoint = @(residual, cache) multiTrans_adjoint(obj, residual, cache);
end

function result = multiTrans_forward(obj, trans_obj, fx_illu, fy_illu)
    if obj.slice_binning_factor > 1
        error('Slicing is not implemented for MultiTransmittance algorithm!');
    end
    [field, fx_illu_out, fy_illu_out, fz_illu] = genIllumination(obj, fx_illu, fy_illu);
    field = field * exp(1.0j * 2.0 * pi * fz_illu * obj.initial_z_position);
    field_layer_conj = zeros([obj.shape(1:2), obj.shape(3)], 'single');
    trans_obj_single = single(trans_obj);
    flag_gpu_inout = false;
    for layer = 1:obj.shape(3)
        field_layer_conj(:, :, layer) = conj(field);
        field = field .* trans_obj_single(:, :, layer);
        if layer < obj.shape(3)
            field = propagationInplace(obj, field, obj.slice_separation(layer), false, true);
        end
    end
    cache = {trans_obj_single, field_layer_conj, flag_gpu_inout};
    if obj.focus_at_center
        field = propagationInplace(obj, field, obj.distance_end_to_center, true, true);
    end
    result.forward_scattered_field = field;
    result.cache = cache;
end

function result = multiTrans_adjoint(obj, residual, cache)
    trans_obj_af = cache{1};
    field_layer_conj_or_grad = cache{2};
    flag_gpu_inout = cache{3};
    field_bp = residual;
    if obj.focus_at_center
        field_bp = propagationInplace(obj, field_bp, obj.distance_end_to_center, false, true);
    end
    for layer = obj.shape(3):-1:1
        field_layer_conj_or_grad(:, :, layer) = field_bp .* field_layer_conj_or_grad(:, :, layer);
        if layer > 1
            field_bp = field_bp .* conj(trans_obj_af(:, :, layer));
            field_bp = propagationInplace(obj, field_bp, obj.slice_separation(layer-1), true, true);
        end
    end
    result.gradient = field_layer_conj_or_grad;
end

function obj = MultiPhaseContrast(phase_obj_3d, wavelength, varargin)
    p = inputParser;
    addParameter(p, 'sigma', 1);
    parse(p, varargin{:});
    obj = MultiTransmittance(phase_obj_3d, wavelength, varargin{:});
    obj.sigma = p.Results.sigma;
    obj.forward = @(contrast_obj, fx_illu, fy_illu) multiPhase_forward(obj, contrast_obj, fx_illu, fy_illu);
    obj.adjoint = @(residual, cache) multiPhase_adjoint(obj, residual, cache);
end

function result = multiPhase_forward(obj, contrast_obj, fx_illu, fy_illu)
    [field, fx_illu_out, fy_illu_out, fz_illu] = genIllumination(obj, fx_illu, fy_illu);
    field = field * exp(1.0j * 2.0 * pi * fz_illu * obj.initial_z_position);
    field_layer_conj = zeros([obj.shape(1:2), obj.shape(3)], 'single');
    phasecontrast_obj_single = single(contrast_obj);
    flag_gpu_inout = false;
    obj_af = binObject(obj, phasecontrast_obj_single, false);
    obj_af = exp(1.0j * obj.sigma * obj_af);
    for layer = 1:obj.shape(3)
        field_layer_conj(:, :, layer) = conj(field);
        field = field .* obj_af(:, :, layer);
        if layer < obj.shape(3)
            field = propagationInplace(obj, field, obj.slice_separation(layer), false, true);
        end
    end
    cache = {obj_af, field_layer_conj, flag_gpu_inout};
    if obj.focus_at_center
        field = propagationInplace(obj, field, obj.distance_end_to_center, true, true);
    end
    result.forward_scattered_field = field;
    result.cache = cache;
end

function result = multiPhase_adjoint(obj, residual, cache)
    phasecontrast_obj_af = cache{1};
    field_layer_conj_or_grad = cache{2};
    flag_gpu_inout = cache{3};
    trans_obj_af_conj = conj(phasecontrast_obj_af);
    field_bp = residual;
    if obj.focus_at_center
        field_bp = propagationInplace(obj, field_bp, obj.distance_end_to_center, false, true);
    end
    for layer = obj.shape(3):-1:1
        field_layer_conj_or_grad(:, :, layer) = field_bp .* field_layer_conj_or_grad(:, :, layer) .* (-1.0j) .* obj.sigma .* trans_obj_af_conj(:, :, layer);
        if layer > 1
            field_bp = field_bp .* trans_obj_af_conj(:, :, layer);
            field_bp = propagationInplace(obj, field_bp, obj.slice_separation(layer-1), true, true);
        end
    end
    grad = binObject(obj, field_layer_conj_or_grad, true);
    result.gradient = grad;
end

function obj = MultiBorn(phase_obj_3d, wavelength, varargin)
    obj = ScatteringModels(phase_obj_3d, wavelength, varargin{:});
    slice_separation_full = [phase_obj_3d.slice_separation, phase_obj_3d.slice_separation(end)];
    obj.slice_separation = zeros(1, obj.shape(3));
    idx_out = 1;
    for x = 1:obj.slice_binning_factor:length(slice_separation_full)
        end_idx = min(x+obj.slice_binning_factor-1, length(slice_separation_full));
        obj.slice_separation(idx_out) = sum(slice_separation_full(x:end_idx));
        idx_out = idx_out + 1;
    end
    if length(obj.slice_separation) ~= obj.shape(3)
        error('Number of slices does not match with number of separations!');
    end
    obj.distance_end_to_center = sum(phase_obj_3d.slice_separation)/2 + phase_obj_3d.slice_separation(end);
    obj.distance_beginning_to_center = sum(phase_obj_3d.slice_separation)/2;
    [fxlin, fylin] = genFrequencyGrid(obj.shape, obj.pixel_size);
    kernel_mask = (obj.RI/obj.wavelength)^2 > 1.01 * (abs(fxlin).^2 + abs(fylin).^2);
    obj.green_kernel_2d = -0.25j * exp(2.0j * pi * obj.fzlin * obj.pixel_size_z) / pi ./ obj.fzlin;
    obj.green_kernel_2d = obj.green_kernel_2d .* kernel_mask;
    obj.green_kernel_2d(isnan(obj.green_kernel_2d)) = 0.0;
    obj.forward = @(V_obj, fx_illu, fy_illu) multiBorn_forward(obj, V_obj, fx_illu, fy_illu);
    obj.adjoint = @(residual, cache) multiBorn_adjoint(obj, residual, cache);
end

function result = multiBorn_forward(obj, V_obj, fx_illu, fy_illu)
    V_obj_single = single(V_obj);
    flag_gpu_inout = false;
    obj_af = meanObject(obj, V_obj_single, false);
    [field, fx_illu_out, fy_illu_out, fz_illu] = genIllumination(obj, fx_illu, fy_illu);
    field = field * exp(1.0j * 2.0 * pi * fz_illu * obj.initial_z_position);
    field_layer_in = zeros([obj.shape(1:2), obj.shape(3)], 'single');
    for layer = 1:obj.shape(3)
        field_layer_in(:, :, layer) = field;
        field = propagationInplace(obj, field, obj.slice_separation(layer), false, true);
        field_scat = ifft2(fft2(field_layer_in(:, :, layer) .* obj_af(:, :, layer)) .* obj.green_kernel_2d) * obj.pixel_size_z;
        field = field + field_scat;
    end
    cache = {obj_af, field_layer_in, flag_gpu_inout};
    if obj.focus_at_center
        field = propagationInplace(obj, field, obj.distance_end_to_center, true, true);
    end
    result.forward_scattered_field = field;
    result.cache = cache;
end

function result = multiBorn_adjoint(obj, residual, cache)
    V_obj_af = cache{1};
    field_layer_in_or_grad = cache{2};
    flag_gpu_inout = cache{3};
    field_bp = residual;
    if obj.focus_at_center
        field_bp = propagationInplace(obj, field_bp, obj.distance_end_to_center, false, true);
    end
    for layer = obj.shape(3):-1:1
        field_bp_1 = ifft2(fft2(field_bp) .* conj(obj.green_kernel_2d)) * obj.pixel_size_z;
        if layer > 1
            field_bp = propagationInplace(obj, field_bp, obj.slice_separation(layer), true, true);
            field_bp = field_bp + field_bp_1 .* conj(V_obj_af(:, :, layer));
        end
        field_layer_in_or_grad(:, :, layer) = field_bp_1 .* conj(field_layer_in_or_grad(:, :, layer));
    end
    grad = meanObject(obj, field_layer_in_or_grad, true);
    result.gradient = grad;
end

function pupil = genPupil(shape, pixel_size, NA, wavelength)
    fxlin = genGrid(shape(2), 1/pixel_size/shape(2), true);
    fylin = genGrid(shape(1), 1/pixel_size/shape(1), true);
    [fxgrid, fygrid] = meshgrid(fxlin, fylin);
    pupil_radius = NA/wavelength;
    pupil = single((fxgrid.^2 + fygrid.^2) <= pupil_radius^2);
end

function xlin = genGrid(size_arr, dx, flag_shift)
    if nargin < 3, flag_shift = false; end
    xlin = (single(0:size_arr-1) - floor(size_arr/2)) * dx;
    if flag_shift
        xlin = circshift(xlin, [0, -floor(size_arr/2)]);
    end
end
