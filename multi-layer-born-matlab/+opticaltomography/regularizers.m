function regs = regularizers()
%REGULARIZERS Regularizers collection
    regs = struct();
    regs.Regularizer = @Regularizer;
    regs.ProximalOperator = @ProximalOperator;
    regs.TotalVariationGPU = @TotalVariationGPU;
    regs.TotalVariationCPU = @TotalVariationCPU;
    regs.Positivity = @Positivity;
    regs.Negativity = @Negativity;
    regs.PureReal = @PureReal;
    regs.PureImag = @PureImag;
    regs.Lasso = @Lasso;
    regs.PureAmplitude = @PureAmplitude;
    regs.PurePhase = @PurePhase;
end

function obj = Regularizer(configs, verbose)
    if nargin < 2, verbose = true; end
    obj = struct();
    obj.prox_list = {};
    reg_params = parseConfigs(configs);
    if reg_params.pure_real
        obj.prox_list{end+1} = PureReal();
    end
    if reg_params.pure_imag
        obj.prox_list{end+1} = PureImag();
    end
    if reg_params.pure_amplitude
        obj.prox_list{end+1} = PureAmplitude();
    end
    if reg_params.pure_phase
        obj.prox_list{end+1} = PurePhase();
    end
    if reg_params.total_variation
        if reg_params.total_variation_gpu
            obj.prox_list{end+1} = TotalVariationGPU(reg_params);
        else
            obj.prox_list{end+1} = TotalVariationCPU(reg_params);
        end
    end
    if reg_params.lasso
        obj.prox_list{end+1} = Lasso(reg_params.lasso_parameter);
    end
    if ~reg_params.total_variation && ~reg_params.lasso
        positivity_real = reg_params.positivity_real;
        positivity_imag = reg_params.positivity_imag;
        negativity_real = reg_params.negativity_real;
        negativity_imag = reg_params.negativity_imag;
        if positivity_real || positivity_imag
            obj.prox_list{end+1} = Positivity(positivity_real, positivity_imag);
        end
        if negativity_real || negativity_imag
            obj.prox_list{end+1} = Negativity(negativity_real, negativity_imag);
        end
    end
    if verbose
        for i = 1:length(obj.prox_list)
            fprintf('Regularizer - %s\n', obj.prox_list{i}.proximal_name);
        end
    end
    obj.computeCost = @(x) computeCost(obj, x);
    obj.applyRegularizer = @(x) applyRegularizer(obj, x);
end

function cost = computeCost(obj, x)
    cost = 0.0;
    for i = 1:length(obj.prox_list)
        cost_temp = obj.prox_list{i}.computeCost(x);
        if ~isempty(cost_temp)
            cost = cost + cost_temp;
        end
    end
end

function x = applyRegularizer(obj, x)
    for i = 1:length(obj.prox_list)
        x = obj.prox_list{i}.computeProx(x);
    end
end

function params = parseConfigs(configs)
    params = struct();
    params.pure_real = configs.pure_real;
    params.pure_imag = configs.pure_imag;
    params.total_variation = configs.total_variation;
    params.total_variation_gpu = configs.total_variation_gpu;
    params.total_variation_maxitr = configs.max_iter_tv;
    params.total_variation_order = configs.order_tv;
    params.total_variation_parameter = configs.reg_tv;
    params.lasso = configs.lasso;
    params.lasso_parameter = configs.reg_lasso;
    params.pure_amplitude = configs.pure_amplitude;
    params.pure_phase = configs.pure_phase;
    params.positivity_real = false;
    params.negativity_real = false;
    params.positivity_imag = false;
    params.negativity_imag = false;
    if configs.positivity_real{1}
        if strcmp(configs.positivity_real{2}, 'larger')
            params.positivity_real = true;
        elseif strcmp(configs.positivity_real{2}, 'smaller')
            params.negativity_real = true;
        end
    end
    if configs.positivity_imag{1}
        if strcmp(configs.positivity_imag{2}, 'larger')
            params.positivity_imag = true;
        elseif strcmp(configs.positivity_imag{2}, 'smaller')
            params.negativity_imag = true;
        end
    end
end

function obj = ProximalOperator(proximal_name)
    obj = struct();
    obj.proximal_name = proximal_name;
    obj.computeCost = @(x) [];
    obj.computeProx = @(x) x;
    obj.setParameter = @(parameter) [];
    obj._boundRealValue = @(x, value, flag_project) boundRealValue(x, value, flag_project);
end

function x = boundRealValue(x, value, flag_project)
    if flag_project
        x(x < value) = value;
    end
end

function obj = TotalVariationGPU(params)
    proximal_name = 'Total Variation';
    parameter = params.total_variation_parameter;
    maxitr = params.total_variation_maxitr;
    obj = struct();
    obj.proximal_name = proximal_name;
    obj.parameter = parameter;
    obj.maxitr = maxitr;
    obj.order = params.total_variation_order;
    obj.pure_real = params.pure_real;
    obj.pure_imag = params.pure_imag;
    obj.pure_amplitude = params.pure_amplitude;
    obj.pure_phase = params.pure_phase;
    if params.positivity_real
        obj.realProjector = @(x) boundRealValue(x, 0, true);
        obj.proximal_name = sprintf('%s+positivity_real', obj.proximal_name);
    elseif params.negativity_real
        obj.realProjector = @(x) -1.0 * boundRealValue(-1.0 * x, 0, true);
        obj.proximal_name = sprintf('%s+negativity_real', obj.proximal_name);
    else
        obj.realProjector = @(x) x;
    end
    if params.positivity_imag
        obj.imagProjector = @(x) boundRealValue(x, 0, true);
        obj.proximal_name = sprintf('%s+positivity_imag', obj.proximal_name);
    elseif params.negativity_imag
        obj.imagProjector = @(x) -1.0 * boundRealValue(-1.0 * x, 0, true);
        obj.proximal_name = sprintf('%s+negativity_imag', obj.proximal_name);
    else
        obj.imagProjector = @(x) x;
    end
    obj.computeCost = @(x) [];
    obj.computeProx = @(x) computeProxTV(obj, x);
    obj._computeProxReal = @(x, projector) computeProxRealTV(obj, x, projector);
    obj._filterD = @(x, axis_idx) filterD(obj, x, axis_idx);
    obj._filterDT = @(x) filterDT(obj, x);
    obj._computeTVNorm = @(x) computeTVNorm(x);
end

function x = computeProxTV(obj, x)
    if obj.pure_real
        x = computeProxRealTV(obj, real(x), obj.realProjector) + 1.0j * 0.0;
    elseif obj.pure_imag
        x = 1.0j * computeProxRealTV(obj, imag(x), obj.imagProjector);
    elseif obj.pure_amplitude
        x = computeProxRealTV(obj, abs(x), obj.realProjector) .* exp(1.0j * 0 * angle(x));
    elseif obj.pure_phase
        x = exp(1.0j * computeProxRealTV(obj, angle(x), obj.realProjector));
    else
        temp = computeProxRealTV(obj, real(x), obj.realProjector) + 1.0j * 0.0;
        original_param = obj.parameter;
        obj.parameter = obj.parameter / 1.0;
        x = temp + 1.0j * computeProxRealTV(obj, imag(x), obj.imagProjector);
        obj.parameter = original_param;
    end
end

function grad_u_hat = computeProxRealTV(obj, x, projector)
    t_k = 1.0;
    if ndims(x) == 2
        u_k = zeros([size(x), 2], 'single');
        u_k1 = zeros([size(x), 2], 'single');
    elseif ndims(x) == 3
        u_k = zeros([size(x), 3], 'single');
        u_k1 = zeros([size(x), 3], 'single');
    end
    for iteration = 1:obj.maxitr
        if iteration > 1
            if ndims(x) == 2
                DTu_hat = u_k1(:, :, 1) - circshift(u_k1(:, :, 1), [-1, 0]) + ...
                          u_k1(:, :, 2) - circshift(u_k1(:, :, 2), [0, -1]);
            elseif ndims(x) == 3
                DTu_hat = u_k1(:, :, :, 1) - circshift(u_k1(:, :, :, 1), [-1, 0, 0]) + ...
                          u_k1(:, :, :, 2) - circshift(u_k1(:, :, :, 2), [0, -1, 0]) + ...
                          u_k1(:, :, :, 3) - circshift(u_k1(:, :, :, 3), [0, 0, -1]);
            end
            grad_u_hat = x - obj.parameter * DTu_hat;
        else
            grad_u_hat = x;
        end
        grad_u_hat = projector(grad_u_hat);
        if ndims(x) == 2
            u_k1(:, :, 1) = u_k1(:, :, 1) + (1.0/(8.0^obj.order)/obj.parameter) * filterD(obj, grad_u_hat, 0);
            u_k1(:, :, 2) = u_k1(:, :, 2) + (1.0/(8.0^obj.order)/obj.parameter) * filterD(obj, grad_u_hat, 1);
            u_k1_norm = computeTVNorm(u_k1);
            u_k1(:, :, 1) = u_k1(:, :, 1) ./ u_k1_norm;
            u_k1(:, :, 2) = u_k1(:, :, 2) ./ u_k1_norm;
        elseif ndims(x) == 3
            u_k1(:, :, :, 1) = u_k1(:, :, :, 1) + (1.0/(12.0^obj.order)/obj.parameter) * filterD(obj, grad_u_hat, 0);
            u_k1(:, :, :, 2) = u_k1(:, :, :, 2) + (1.0/(12.0^obj.order)/obj.parameter) * filterD(obj, grad_u_hat, 1);
            u_k1(:, :, :, 3) = u_k1(:, :, :, 3) + (1.0/(12.0^obj.order)/obj.parameter) * filterD(obj, grad_u_hat, 2);
            u_k1_norm = computeTVNorm(u_k1);
            u_k1(:, :, :, 1) = u_k1(:, :, :, 1) ./ u_k1_norm;
            u_k1(:, :, :, 2) = u_k1(:, :, :, 2) ./ u_k1_norm;
            u_k1(:, :, :, 3) = u_k1(:, :, :, 3) ./ u_k1_norm;
        end
        t_k1 = 0.5 * (1.0 + sqrt(1.0 + 4.0 * t_k^2));
        beta = (t_k - 1.0) / t_k1;
        if ndims(x) == 2
            temp = u_k(:, :, 1);
            if iteration < obj.maxitr - 1
                u_k(:, :, 1) = u_k1(:, :, 1);
            end
            u_k1(:, :, 1) = (1.0 + beta) * u_k1(:, :, 1) - beta * temp;
            temp = u_k(:, :, 2);
            if iteration < obj.maxitr - 1
                u_k(:, :, 2) = u_k1(:, :, 2);
            end
            u_k1(:, :, 2) = (1.0 + beta) * u_k1(:, :, 2) - beta * temp;
        elseif ndims(x) == 3
            temp = u_k(:, :, :, 1);
            if iteration < obj.maxitr - 1
                u_k(:, :, :, 1) = u_k1(:, :, :, 1);
            end
            u_k1(:, :, :, 1) = (1.0 + beta) * u_k1(:, :, :, 1) - beta * temp;
            temp = u_k(:, :, :, 2);
            if iteration < obj.maxitr - 1
                u_k(:, :, :, 2) = u_k1(:, :, :, 2);
            end
            u_k1(:, :, :, 2) = (1.0 + beta) * u_k1(:, :, :, 2) - beta * temp;
            temp = u_k(:, :, :, 3);
            if iteration < obj.maxitr - 1
                u_k(:, :, :, 3) = u_k1(:, :, :, 3);
            end
            u_k1(:, :, :, 3) = (1.0 + beta) * u_k1(:, :, :, 3) - beta * temp;
        end
        t_k = t_k1;
    end
    if ndims(x) == 2
        DTu_hat = u_k1(:, :, 1) - circshift(u_k1(:, :, 1), [-1, 0]) + ...
                  u_k1(:, :, 2) - circshift(u_k1(:, :, 2), [0, -1]);
    elseif ndims(x) == 3
        DTu_hat = u_k1(:, :, :, 1) - circshift(u_k1(:, :, :, 1), [-1, 0, 0]) + ...
                  u_k1(:, :, :, 2) - circshift(u_k1(:, :, :, 2), [0, -1, 0]) + ...
                  u_k1(:, :, :, 3) - circshift(u_k1(:, :, :, 3), [0, 0, -1]);
    end
    grad_u_hat = x - obj.parameter * DTu_hat;
    grad_u_hat = projector(grad_u_hat);
end

function Dx = filterD(obj, x, axis_idx)
    assert(axis_idx < 3, 'This function only supports matrix up to 3 dimension!');
    if ndims(x) == 2
        if obj.order == 1
            if axis_idx == 0
                Dx = x - circshift(x, [1, 0]);
            else
                Dx = x - circshift(x, [0, 1]);
            end
        elseif obj.order == 2
            if axis_idx == 0
                Dx = x - 2*circshift(x, [1, 0]) + circshift(x, [2, 0]);
            else
                Dx = x - 2*circshift(x, [0, 1]) + circshift(x, [0, 2]);
            end
        elseif obj.order == 3
            if axis_idx == 0
                Dx = x - 3*circshift(x, [1, 0]) + 3*circshift(x, [2, 0]) - circshift(x, [3, 0]);
            else
                Dx = x - 3*circshift(x, [0, 1]) + 3*circshift(x, [0, 2]) - circshift(x, [0, 3]);
            end
        else
            error('filter orders larger than 3 are not implemented!');
        end
    elseif ndims(x) == 3
        if obj.order == 1
            if axis_idx == 0
                Dx = x - circshift(x, [1, 0, 0]);
            elseif axis_idx == 1
                Dx = x - circshift(x, [0, 1, 0]);
            else
                Dx = x - circshift(x, [0, 0, 1]);
            end
        elseif obj.order == 2
            if axis_idx == 0
                Dx = x - 2*circshift(x, [1, 0, 0]) + circshift(x, [2, 0, 0]);
            elseif axis_idx == 1
                Dx = x - 2*circshift(x, [0, 1, 0]) + circshift(x, [0, 2, 0]);
            else
                Dx = x - 2*circshift(x, [0, 0, 1]) + circshift(x, [0, 0, 2]);
            end
        elseif obj.order == 3
            if axis_idx == 0
                Dx = x - 3*circshift(x, [1, 0, 0]) + 3*circshift(x, [2, 0, 0]) - circshift(x, [3, 0, 0]);
            elseif axis_idx == 1
                Dx = x - 3*circshift(x, [0, 1, 0]) + 3*circshift(x, [0, 2, 0]) - circshift(x, [0, 3, 0]);
            else
                Dx = x - 3*circshift(x, [0, 0, 1]) + 3*circshift(x, [0, 0, 2]) - circshift(x, [0, 0, 3]);
            end
        else
            error('filter orders larger than 3 are not implemented!');
        end
    end
end

function DTx = filterDT(obj, x)
    if obj.order == 1
        if ndims(x) == 3
            DTx = x(:, :, 1) - circshift(x(:, :, 1), [-1, 0]) + ...
                  x(:, :, 2) - circshift(x(:, :, 2), [0, -1]);
        elseif ndims(x) == 4
            DTx = x(:, :, :, 1) - circshift(x(:, :, :, 1), [-1, 0, 0]) + ...
                  x(:, :, :, 2) - circshift(x(:, :, :, 2), [0, -1, 0]) + ...
                  x(:, :, :, 3) - circshift(x(:, :, :, 3), [0, 0, -1]);
        end
    elseif obj.order == 2
        if ndims(x) == 3
            DTx = x(:, :, 1) - 2*circshift(x(:, :, 1), [-1, 0]) + circshift(x(:, :, 1), [-2, 0]) + ...
                  x(:, :, 2) - 2*circshift(x(:, :, 2), [0, -1]) + circshift(x(:, :, 2), [0, -2]);
        elseif ndims(x) == 4
            DTx = x(:, :, :, 1) - 2*circshift(x(:, :, :, 1), [-1, 0, 0]) + circshift(x(:, :, :, 1), [-2, 0, 0]) + ...
                  x(:, :, :, 2) - 2*circshift(x(:, :, :, 2), [0, -1, 0]) + circshift(x(:, :, :, 2), [0, -2, 0]) + ...
                  x(:, :, :, 3) - 2*circshift(x(:, :, :, 3), [0, 0, -1]) + circshift(x(:, :, :, 3), [0, 0, -2]);
        end
    elseif obj.order == 3
        if ndims(x) == 3
            DTx = x(:, :, 1) - 3*circshift(x(:, :, 1), [-1, 0]) + 3*circshift(x(:, :, 1), [-2, 0]) - circshift(x(:, :, 1), [-3, 0]) + ...
                  x(:, :, 2) - 3*circshift(x(:, :, 2), [0, -1]) + 3*circshift(x(:, :, 2), [0, -2]) - circshift(x(:, :, 2), [0, -3]);
        elseif ndims(x) == 4
            DTx = x(:, :, :, 1) - 3*circshift(x(:, :, :, 1), [-1, 0, 0]) + 3*circshift(x(:, :, :, 1), [-2, 0, 0]) - circshift(x(:, :, :, 1), [-3, 0, 0]) + ...
                  x(:, :, :, 2) - 3*circshift(x(:, :, :, 2), [0, -1, 0]) + 3*circshift(x(:, :, :, 2), [0, -2, 0]) - circshift(x(:, :, :, 2), [0, -3, 0]) + ...
                  x(:, :, :, 3) - 3*circshift(x(:, :, :, 3), [0, 0, -1]) + 3*circshift(x(:, :, :, 3), [0, 0, -2]) - circshift(x(:, :, :, 3), [0, 0, -3]);
        end
    end
end

function x_norm = computeTVNorm(x)
    x_norm = sqrt(sum(abs(x).^2, ndims(x)));
    x_norm(x_norm < 1.0) = 1.0;
end

function obj = TotalVariationCPU(params)
    obj = TotalVariationGPU(params);
    obj.proximal_name = ['CPU_' obj.proximal_name];
end

function obj = Positivity(positivity_real, positivity_imag)
    obj = ProximalOperator('Positivity');
    obj.real_flag = positivity_real;
    obj.imag_flag = positivity_imag;
    obj.computeProx = @(x) computeProxPositivity(obj, x);
end

function x = computeProxPositivity(obj, x)
    if obj.real_flag
        real_part = max(real(x), 0);
    else
        real_part = real(x);
    end
    if obj.imag_flag
        imag_part = max(imag(x), 0);
    else
        imag_part = imag(x);
    end
    x = real_part + 1.0j * imag_part;
end

function obj = Negativity(negativity_real, negativity_imag)
    obj = Positivity(negativity_real, negativity_imag);
    obj.proximal_name = 'Negativity';
    obj.computeProx = @(x) -1.0 * computeProxPositivity(obj, -1.0 * x);
end

function obj = PureReal()
    obj = ProximalOperator('Pure real');
    obj.computeProx = @(x) real(x) + 1.0j * 0.0;
end

function obj = PureImag()
    obj = ProximalOperator('Pure imaginary');
    obj.computeProx = @(x) 1.0j * imag(x);
end

function obj = Lasso(parameter)
    obj = ProximalOperator('LASSO');
    obj.parameter = parameter;
    obj.setParameter = @(p) setLassoParameter(obj, p);
    obj.computeCost = @(x) norm(x(:), 1);
    obj.computeProx = @(x) computeProxLasso(obj, x);
    obj._softThreshold = @(x) softThreshold(obj, x);
end

function setLassoParameter(obj, parameter)
    obj.parameter = parameter;
end

function x = softThreshold(obj, x)
    x = sign(x) .* max(abs(x) - obj.parameter, 0);
end

function x = computeProxLasso(obj, x)
    x = softThreshold(obj, real(x)) + 1.0j * softThreshold(obj, imag(x));
end

function obj = PureAmplitude()
    obj = ProximalOperator('Purely Amplitude');
    obj.computeProx = @(x) abs(x) .* exp(1.0j * 0 * angle(x));
end

function obj = PurePhase()
    obj = ProximalOperator('Purely Phase');
    obj.computeProx = @(x) exp(1.0j * angle(x));
end
