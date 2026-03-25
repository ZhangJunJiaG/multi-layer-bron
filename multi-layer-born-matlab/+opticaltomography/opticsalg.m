function alg = opticsalg()
%OPTICSALG Optical tomography algorithms
    alg = struct();
    alg.AlgorithmConfigs = @AlgorithmConfigs;
    alg.PhaseObject3D = @PhaseObject3D;
    alg.TomographySolver = @TomographySolver;
end

function configs = AlgorithmConfigs()
    configs = struct();
    configs.method = 'FISTA';
    configs.stepsize = 1e-2;
    configs.max_iter = 20;
    configs.error = [];
    configs.reg_term = 0.0;
    configs.fista_global_update = false;
    configs.restart = false;
    configs.total_variation = false;
    configs.reg_tv = 1.0;
    configs.max_iter_tv = 15;
    configs.order_tv = 1;
    configs.total_variation_gpu = false;
    configs.total_variation_anisotropic = false;
    configs.lasso = false;
    configs.reg_lasso = 1.0;
    configs.positivity_real = {false, 'larger'};
    configs.positivity_imag = {false, 'larger'};
    configs.pure_real = false;
    configs.pure_imag = false;
    configs.pure_amplitude = false;
    configs.pure_phase = false;
    configs.batch_size = 1;
    configs.random_order = false;
    configs.recon_from_field = false;
    configs.cost_criterion = 'amplitude';
    configs.pupil = [];
    configs.pupil_support = [];
end

function obj = PhaseObject3D(shape, voxel_size, varargin)
    p = inputParser;
    addParameter(p, 'RI_obj', []);
    addParameter(p, 'RI', 1.0);
    addParameter(p, 'slice_separation', []);
    parse(p, varargin{:});
    assert(length(shape) == 3, 'shape should be 3 dimensional!');
    obj = struct();
    obj.shape = shape;
    obj.RI = p.Results.RI;
    obj.pixel_size = voxel_size(1);
    obj.pixel_size_z = voxel_size(3);
    if isempty(p.Results.RI_obj)
        obj.RI_obj = ones(shape, 'single') * obj.RI;
    else
        obj.RI_obj = single(p.Results.RI_obj);
    end
    fprintf('RI max: %f\n', max(abs(obj.RI_obj(:))));
    if ~isempty(p.Results.slice_separation)
        assert(length(p.Results.slice_separation) == shape(3)-1, 'number of separations should match with number of layers!');
        obj.slice_separation = single(p.Results.slice_separation);
    else
        obj.slice_separation = obj.pixel_size_z * ones(1, shape(3)-1, 'single');
    end
end

function obj = TomographySolver(phase_obj_3d, varargin)
    p = inputParser;
    addParameter(p, 'fx_illu_list', [0]);
    addParameter(p, 'fy_illu_list', [0]);
    addParameter(p, 'propagation_distance_list', [0]);
    addParameter(p, 'wavelength', 0.514);
    addParameter(p, 'na', 0.65);
    addParameter(p, 'RI_measure', 1.0);
    addParameter(p, 'sigma', 1.0);
    addParameter(p, 'pad', true);
    addParameter(p, 'pad_size', []);
    parse(p, varargin{:});
    obj = struct();
    obj.phase_obj_3d = phase_obj_3d;
    obj.wavelength = p.Results.wavelength;
    obj.na = p.Results.na;
    obj.fx_illu_list = p.Results.fx_illu_list;
    obj.fy_illu_list = p.Results.fy_illu_list;
    obj.number_illum = length(obj.fx_illu_list);
    obj.prop_distances = p.Results.propagation_distance_list;
    obj.number_defocus = length(obj.prop_distances);
    models = opticaltomography.opticsmodel();
    obj._aberration_obj = models.Aberration(phase_obj_3d.shape(1:2), phase_obj_3d.pixel_size, obj.wavelength, obj.na);
    obj._defocus_obj = models.Defocus(phase_obj_3d.shape(1:2), phase_obj_3d.pixel_size, obj.wavelength, obj.na, 'RI_measure', p.Results.RI_measure);
    obj._crop_obj = opticaltomography.opticsutil().ImageCrop(phase_obj_3d.shape(1:2), p.Results.pad, p.Results.pad_size);
    obj._opticsmodel = struct();
    obj._opticsmodel.MultiTrans = models.MultiTransmittance;
    obj._opticsmodel.MultiPhaseContrast = models.MultiPhaseContrast;
    obj._opticsmodel.MultiBorn = models.MultiBorn;
    obj.scat_model_args = struct();
    obj.scat_model_args.wavelength = obj.wavelength;
    obj.scat_model_args.na = obj.na;
    obj.scat_model_args.RI_measure = p.Results.RI_measure;
    obj.scat_model_args.sigma = p.Results.sigma;
    obj.scat_model_args.slice_binning_factor = 1;
    obj._x = [];
    obj.configs = [];
    obj.scat_model = '';
    obj._scattering_obj = [];
    obj.obj_support = [];
    obj._regularizer_obj = [];
end

function obj = setScatteringMethod(obj, model)
    if ~isempty(obj._scattering_obj)
        obj._scattering_obj = [];
    end
    if strcmp(model, 'MultiTrans')
        k0 = 2.0 * pi / obj.wavelength;
        obj.phase_obj_3d.trans_obj = exp(1.0j * k0 * (obj.phase_obj_3d.RI_obj - obj.phase_obj_3d.RI) * obj.phase_obj_3d.pixel_size_z);
        obj._x = obj.phase_obj_3d.trans_obj;
    elseif strcmp(model, 'MultiPhaseContrast')
        obj.phase_obj_3d.contrast_obj = obj.phase_obj_3d.RI_obj - obj.phase_obj_3d.RI;
        obj._x = obj.phase_obj_3d.contrast_obj;
    else
        k0 = 2.0 * pi / obj.wavelength;
        obj.phase_obj_3d.V_obj = k0^2 * (obj.phase_obj_3d.RI^2 - obj.phase_obj_3d.RI_obj.^2);
        obj._x = obj.phase_obj_3d.V_obj;
    end
    obj._scattering_obj = obj._opticsmodel.(model)(obj.phase_obj_3d, obj.scat_model_args);
    obj = initialization(obj, struct(), obj._x, [], [], [], true);
    obj.scat_model = model;
end

function forward_scattered_predict = forwardPredict(obj, field_flag)
    if nargin < 2, field_flag = false; end
    obj_gpu = obj._x;
    forward_scattered_predict = {};
    fprintf('Forward prediction start...\n');
    tic;
    for illu_idx = 1:obj.number_illum
        fx_illu = obj.fx_illu_list(illu_idx);
        fy_illu = obj.fy_illu_list(illu_idx);
        fields = forwardMeasure(obj, fx_illu, fy_illu, obj_gpu);
        if field_flag
            forward_scattered_predict{illu_idx} = fields.forward_scattered_field;
        else
            forward_scattered_predict{illu_idx} = abs(fields.forward_scattered_field);
        end
        if obj.number_illum > 1
            fprintf('illumination %03d/%03d.\r', illu_idx, obj.number_illum);
        end
    end
    elapsed = toc;
    fprintf('\nForward prediction completed in %.2f seconds.\n', elapsed);
    if ~isempty(forward_scattered_predict)
        if ndims(forward_scattered_predict{1}) == 2
            temp = cat(3, forward_scattered_predict{:});
            forward_scattered_predict = permute(temp, [1, 2, 3]);
        end
    end
end

function fields = forwardMeasure(obj, fx_illu, fy_illu, obj_data)
    if nargin < 4 || isempty(obj_data)
        fields = obj._scattering_obj.forward(obj._x, fx_illu, fy_illu);
    else
        fields = obj._scattering_obj.forward(obj_data, fx_illu, fy_illu);
    end
    field_scattered = obj._defocus_obj.forward(fields.forward_scattered_field, obj.prop_distances);
    field_scattered = obj._aberration_obj.forward(field_scattered);
    field_scattered = obj._crop_obj.forward(field_scattered);
    fields.forward_scattered_field = field_scattered;
end

function gradient = computeGradient(obj, fields, measurement)
    cache = fields.cache;
    field_predict = fields.forward_scattered_field;
    if obj.configs.recon_from_field
        field_bp = field_predict - measurement;
    else
        if strcmp(obj.configs.cost_criterion, 'intensity')
            field_bp = 2 * field_predict .* (abs(field_predict).^2 - abs(measurement).^2);
        elseif strcmp(obj.configs.cost_criterion, 'amplitude')
            field_bp = field_predict - measurement .* exp(1.0j * angle(field_predict));
        end
    end
    field_bp = obj._crop_obj.adjoint(field_bp);
    field_bp = obj._aberration_obj.adjoint(field_bp);
    field_bp = obj._defocus_obj.adjoint(field_bp, obj.prop_distances);
    gradient_struct = obj._scattering_obj.adjoint(field_bp, cache);
    gradient = gradient_struct.gradient;
end

function obj = initialization(obj, configs, x_init, obj_support, pupil, pupil_support, verbose)
    obj.configs = configs;
    if ~isempty(pupil)
        obj.configs.pupil = pupil;
    end
    if ~isempty(pupil_support)
        obj.configs.pupil_support = pupil_support;
    end
    if isempty(x_init)
        if strcmp(obj.scat_model, 'MultiTrans')
            obj._x = ones(obj.phase_obj_3d.shape, 'single');
        else
            obj._x = zeros(obj.phase_obj_3d.shape, 'single');
        end
    else
        obj._x = x_init;
    end
    obj.obj_support = obj_support;
    regs = opticaltomography.regularizers();
    obj._regularizer_obj = regs.Regularizer(obj.configs, verbose);
end

function x = solve(obj, configs, measurements, x_init, obj_support, pupil, pupil_support, verbose, callback)
    if nargin < 4, x_init = []; end
    if nargin < 5, obj_support = []; end
    if nargin < 6, pupil = []; end
    if nargin < 7, pupil_support = []; end
    if nargin < 8, verbose = true; end
    if nargin < 9, callback = []; end
    if obj.number_defocus < 2
        measurements = reshape(measurements, [size(measurements, 1), size(measurements, 2), 1, size(measurements, 3)]);
    end
    if obj.number_illum < 2
        measurements = reshape(measurements, [size(measurements, 1), size(measurements, 2), size(measurements, 3), 1]);
    end
    obj = initialization(obj, configs, x_init, obj_support, pupil, pupil_support, verbose);
    x = solveFirstOrderGradient(obj, measurements, verbose, callback);
end

function x = solveFirstOrderGradient(obj, measurements, verbose, callback)
    flag_FISTA = strcmp(obj.configs.method, 'FISTA');
    batch_update = false;
    if obj.configs.fista_global_update || obj.configs.batch_size ~= 1
        gradient_batch = zeros(obj.phase_obj_3d.shape, 'single');
        batch_update = true;
        if obj.configs.fista_global_update
            obj.configs.batch_size = 0;
        end
    end
    if obj.configs.batch_size == 0
        num_batch = 1;
    else
        num_batch = floor(obj.number_illum / obj.configs.batch_size);
    end
    stepsize = obj.configs.stepsize;
    max_iter = obj.configs.max_iter;
    reg_term = obj.configs.reg_term;
    obj.configs.error = [];
    obj_gpu = zeros(obj.phase_obj_3d.shape, 'single');
    if flag_FISTA
        restart = obj.configs.restart;
        y_k = obj._x;
        t_k = 1.0;
    end
    run_callback = ~isempty(callback);
    fprintf('---- Start of the %5s algorithm ----\n', obj.scat_model);
    tic;
    for iteration = 1:max_iter
        illu_counter = 0;
        cost = 0.0;
        obj_gpu = single(obj._x);
        if obj.configs.random_order
            illu_order = randperm(obj.number_illum);
        else
            illu_order = 1:obj.number_illum;
        end
        for batch_idx = 1:num_batch
            if batch_update
                gradient_batch = gradient_batch * 0;
            end
            if obj.configs.batch_size == 0
                illu_indices = illu_order;
            else
                start_idx = (batch_idx - 1) * obj.configs.batch_size + 1;
                end_idx = min(batch_idx * obj.configs.batch_size, obj.number_illum);
                illu_indices = illu_order(start_idx:end_idx);
            end
            for illu_idx = illu_indices
                fx_illu = obj.fx_illu_list(illu_idx);
                fy_illu = obj.fy_illu_list(illu_idx);
                fields = forwardMeasure(obj, fx_illu, fy_illu, obj_gpu);
                measurement = single(measurements(:, :, :, illu_idx));
                if obj.configs.recon_from_field
                    residual = fields.forward_scattered_field - measurement;
                else
                    if strcmp(obj.configs.cost_criterion, 'intensity')
                        residual = abs(fields.forward_scattered_field).^2 - measurement.^2;
                    elseif strcmp(obj.configs.cost_criterion, 'amplitude')
                        residual = abs(fields.forward_scattered_field) - measurement;
                    end
                end
                cost = cost + sum(residual .* conj(residual), 'all');
                if batch_update
                    gradient_batch = gradient_batch + computeGradient(obj, fields, measurement);
                else
                    gradient = computeGradient(obj, fields, measurement);
                    obj_gpu = obj_gpu - stepsize * gradient;
                end
                if verbose && obj.number_illum > 1
                    fprintf('gradient update of illumination %03d/%03d.\r', illu_counter, obj.number_illum);
                    illu_counter = illu_counter + 1;
                end
            end
            if batch_update
                obj_gpu = obj_gpu - stepsize * gradient_batch;
            end
        end
        if sum(isnan(obj_gpu(:))) > 0
            stepsize = stepsize * 0.1;
            obj.configs.time_elapsed = toc;
            fprintf('WARNING: Gradient update diverges! Resetting stepsize to %3.2f\n', stepsize);
            t_k = 1.0;
            continue;
        end
        obj_gpu = obj_gpu - stepsize * reg_term * obj_gpu;
        obj.configs.error(iteration) = cost + reg_term * sum(obj_gpu .* conj(obj_gpu), 'all');
        obj_gpu = obj._regularizer_obj.applyRegularizer(obj_gpu);
        if flag_FISTA
            if iteration > 1 && obj.configs.error(iteration) > obj.configs.error(iteration-1)
                if restart
                    t_k = 1.0;
                    obj._x = y_k;
                    fprintf('WARNING: FISTA Restart! Error: %5.5f\n', log10(obj.configs.error(iteration)));
                    if run_callback
                        callback(obj._x, obj.configs);
                    end
                    continue;
                else
                    fprintf('WARNING: Error increased! Error: %5.5f\n', log10(obj.configs.error(iteration)));
                end
            end
            y_k1 = obj_gpu;
            if ndims(y_k1) < 3
                y_k1 = reshape(y_k1, [size(y_k1, 1), size(y_k1, 2), 1]);
            end
            t_k1 = 0.5 * (1.0 + sqrt(1.0 + 4.0 * t_k^2));
            beta = (t_k - 1.0) / t_k1;
            obj._x = y_k1 + beta * (y_k1 - y_k);
            t_k = t_k1;
            y_k = y_k1;
        else
            temp = obj_gpu;
            if ndims(temp) < 3
                temp = reshape(temp, [size(temp, 1), size(temp, 2), 1]);
            end
            obj._x = temp;
            if iteration > 1 && obj.configs.error(iteration) > obj.configs.error(iteration-1)
                fprintf('WARNING: Error increased! Error: %5.5f\n', log10(obj.configs.error(iteration)));
                stepsize = stepsize * 0.8;
            end
        end
        if verbose
            fprintf('iteration: %d/%d, error: %5.5f, elapsed time: %5.2f seconds\n', ...
                iteration, max_iter, log10(obj.configs.error(iteration)), toc);
        end
        if run_callback
            callback(obj._x, obj.configs);
        end
    end
    obj.configs.time_elapsed = toc;
    x = obj._x;
end
