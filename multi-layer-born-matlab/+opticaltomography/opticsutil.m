function util = opticsutil()
%OPTICSUTIL Optical utility functions
    util = struct();
    util.show3DStack = @show3DStack;
    util.compare3DStack = @compare3DStack;
    util.calculateNumericalGradient = @calculateNumericalGradient;
    util.cart2Pol = @cart2Pol;
    util.genZernikeAberration = @genZernikeAberration;
    util.genPupil = @genPupil;
    util.propKernel = @propKernel;
    util.genGrid = @genGrid;
    util.ImageCrop = @ImageCrop;
    util.EmptyClass = @EmptyClass;
end

function slider_obj = show3DStack(image_3d, axis_dim, cmap, clim, extent)
    if nargin < 2, axis_dim = 3; end
    if nargin < 3, cmap = 'gray'; end
    if nargin < 4, clim = [min(real(image_3d(:))), max(real(image_3d(:)))]; end
    if nargin < 5, extent = [0, 1, 0, 1]; end
    if axis_dim == 1
        image_fn = @(index) squeeze(image_3d(index, :, :));
    elseif axis_dim == 2
        image_fn = @(index) squeeze(image_3d(:, index, :));
    else
        image_fn = @(index) squeeze(image_3d(:, :, index));
    end
    current_idx = 1;
    figure('Position', [100, 100, 650, 500]);
    ax = axes;
    img_data = image_fn(current_idx);
    h_img = imagesc(extent(1:2), extent(3:4), img_data, clim);
    colormap(cmap);
    axis image off;
    title(sprintf('layer: %d', current_idx));
    colorbar;
    slider_obj = uicontrol('Style', 'slider', ...
        'Min', 1, 'Max', size(image_3d, axis_dim), 'Value', current_idx, ...
        'Units', 'normalized', 'Position', [0.15, 0.05, 0.7, 0.05], ...
        'Callback', @(src, ~) update_image(round(src.Value)));
    set(gcf, 'KeyPressFcn', @(~, event) arrow_key(event));
    function update_image(index)
        current_idx = index;
        set(slider_obj, 'Value', current_idx);
        img_data = image_fn(current_idx);
        set(h_img, 'CData', img_data);
        title(sprintf('layer: %d', current_idx));
        drawnow;
    end
    function arrow_key(event)
        if strcmp(event.Key, 'leftarrow')
            if current_idx > 1
                current_idx = current_idx - 1;
                update_image(current_idx);
            end
        elseif strcmp(event.Key, 'rightarrow')
            if current_idx < size(image_3d, axis_dim)
                current_idx = current_idx + 1;
                update_image(current_idx);
            end
        end
    end
end

function slider_obj = compare3DStack(stack_1, stack_2, axis_dim, cmap, clim, extent, colorbar_flag)
    if nargin < 3, axis_dim = 3; end
    if nargin < 4, cmap = 'gray'; end
    if nargin < 5, clim = [min(real(stack_1(:))), max(real(stack_1(:)))]; end
    if nargin < 6, extent = [0, 1, 0, 1]; end
    if nargin < 7, colorbar_flag = true; end
    assert(isequal(size(stack_1), size(stack_2)), 'shape of two input stacks should be the same!');
    if axis_dim == 1
        image_1 = @(index) squeeze(stack_1(index, :, :));
        image_2 = @(index) squeeze(stack_2(index, :, :));
    elseif axis_dim == 2
        image_1 = @(index) squeeze(stack_1(:, index, :));
        image_2 = @(index) squeeze(stack_2(:, index, :));
    else
        image_1 = @(index) squeeze(stack_1(:, :, index));
        image_2 = @(index) squeeze(stack_2(:, :, index));
    end
    current_idx = 1;
    figure('Position', [100, 100, 900, 500]);
    subplot(1, 2, 1);
    h_img1 = imagesc(extent(1:2), extent(3:4), image_1(current_idx), clim);
    colormap(cmap);
    axis image off;
    title(sprintf('stack 1, layer: %d', current_idx));
    if colorbar_flag, colorbar; end
    subplot(1, 2, 2);
    h_img2 = imagesc(extent(1:2), extent(3:4), image_2(current_idx), clim);
    colormap(cmap);
    axis image off;
    title(sprintf('stack 2, layer: %d', current_idx));
    if colorbar_flag, colorbar; end
    slider_obj = uicontrol('Style', 'slider', ...
        'Min', 1, 'Max', size(stack_1, axis_dim), 'Value', current_idx, ...
        'Units', 'normalized', 'Position', [0.15, 0.05, 0.7, 0.05], ...
        'Callback', @(src, ~) update_image(round(src.Value)));
    set(gcf, 'KeyPressFcn', @(~, event) arrow_key(event));
    function update_image(index)
        current_idx = index;
        set(slider_obj, 'Value', current_idx);
        subplot(1, 2, 1);
        set(h_img1, 'CData', image_1(current_idx));
        title(sprintf('stack 1, layer: %d', current_idx));
        subplot(1, 2, 2);
        set(h_img2, 'CData', image_2(current_idx));
        title(sprintf('stack 2, layer: %d', current_idx));
        drawnow;
    end
    function arrow_key(event)
        if strcmp(event.Key, 'leftarrow')
            if current_idx > 1
                current_idx = current_idx - 1;
                update_image(current_idx);
            end
        elseif strcmp(event.Key, 'rightarrow')
            if current_idx < size(stack_1, axis_dim)
                current_idx = current_idx + 1;
                update_image(current_idx);
            end
        end
    end
end

function gradient = calculateNumericalGradient(func, x, point, delta)
    if nargin < 4, delta = 1e-4; end
    function_value_0 = func(x);
    x_shift = x;
    x_shift(point) = x_shift(point) + delta;
    function_value_re = func(x_shift);
    grad_re = (function_value_re - function_value_0) / delta;
    x_shift = x;
    x_shift(point) = x_shift(point) + 1.0j * delta;
    function_value_im = func(x_shift);
    grad_im = (function_value_im - function_value_0) / delta;
    gradient = 0.5 * (grad_re + 1.0j * grad_im);
end

function [rho, theta] = cart2Pol(x, y)
    rho = sqrt(abs(x).^2 + abs(y).^2);
    theta = atan2(real(y), real(x));
end

function zernike_aberration = genZernikeAberration(shape, pixel_size, NA, wavelength, z_coeff, z_index_list)
    if nargin < 5, z_coeff = [1]; end
    if nargin < 6, z_index_list = [0]; end
    assert(length(z_coeff) == length(z_index_list), 'number of coefficients does not match with number of zernike indices!');
    pupil = genPupil(shape, pixel_size, NA, wavelength);
    fxlin = genGrid(shape(2), 1/pixel_size/shape(2), true);
    fylin = genGrid(shape(1), 1/pixel_size/shape(1), true);
    [fxgrid, fygrid] = meshgrid(fxlin, fylin);
    [rho, theta] = cart2Pol(fxgrid, fygrid);
    rho = rho / (NA/wavelength);
    zernike_aberration = zeros(shape, 'single');
    for z_coeff_index = 1:length(z_index_list)
        z_index = z_index_list(z_coeff_index);
        zernike_poly = zernikePolynomial(z_index, rho, theta);
        zernike_aberration = zernike_aberration + z_coeff(z_coeff_index) * zernike_poly;
    end
    zernike_aberration = zernike_aberration .* pupil;
end

function zernike_poly = zernikePolynomial(z_index, rho, theta)
    n = ceil((-3.0 + sqrt(9 + 8*z_index)) / 2.0);
    m = 2*z_index - n*(n+2);
    if abs(m) > 0
        normalization_coeff = sqrt(2 * (n+1));
    else
        normalization_coeff = sqrt(n+1);
    end
    if m < 0
        azimuthal_function = sin(abs(m)*theta);
    else
        azimuthal_function = cos(abs(m)*theta);
    end
    zernike_poly = zeros(size(rho), 'single');
    for k = 0:floor((n-abs(m))/2)
        coeff = ((-1)^k * factorial(n-k)) / (factorial(k)*factorial((n+m)/2-k)*factorial((n-m)/2-k));
        zernike_poly = zernike_poly + coeff * rho.^(n-2*k);
    end
    zernike_poly = normalization_coeff * zernike_poly .* azimuthal_function;
end

function pupil = genPupil(shape, pixel_size, NA, wavelength)
    assert(length(shape) == 2, 'pupil should be two dimensional!');
    fxlin = genGrid(shape(2), 1/pixel_size/shape(2), true);
    fylin = genGrid(shape(1), 1/pixel_size/shape(1), true);
    [fxgrid, fygrid] = meshgrid(fxlin, fylin);
    pupil_radius = NA/wavelength;
    pupil = single((fxgrid.^2 + fygrid.^2) <= pupil_radius^2);
end

function prop_kernel = propKernel(shape, pixel_size, wavelength, prop_distance, NA, RI, band_limited)
    if nargin < 6, RI = 1.0; end
    if nargin < 7, band_limited = true; end
    assert(length(shape) == 2, 'pupil should be two dimensional!');
    fxlin = genGrid(shape(2), 1/pixel_size/shape(2), true);
    fylin = genGrid(shape(1), 1/pixel_size/shape(1), true);
    [fxgrid, fygrid] = meshgrid(fxlin, fylin);
    if band_limited
        assert(~isempty(NA), 'need to provide numerical aperture of the system!');
        Pcrop = genPupil(shape, pixel_size, NA, wavelength);
    else
        Pcrop = 1.0;
    end
    prop_kernel = Pcrop .* exp(1.0j * 2.0 * pi * abs(prop_distance) .* Pcrop .* sqrt((RI/wavelength)^2 - fxgrid.^2 - fygrid.^2));
    if prop_distance < 0
        prop_kernel = conj(prop_kernel);
    end
end

function xlin = genGrid(size_arr, dx, flag_shift)
    if nargin < 3, flag_shift = false; end
    xlin = (single(0:size_arr-1) - floor(size_arr/2)) * dx;
    if flag_shift
        xlin = circshift(xlin, [0, -floor(size_arr/2)]);
    end
end

function obj = ImageCrop(shape, pad, pad_size)
    if nargin < 2, pad = true; end
    obj = struct();
    obj.shape = shape;
    obj.pad = pad;
    if obj.pad
        if nargin < 3 || isempty(pad_size)
            obj.pad_size = [floor(shape(1)/4), floor(shape(2)/4)];
        else
            obj.pad_size = pad_size;
        end
        obj.row_crop = (obj.pad_size(1)+1):(shape(1) - obj.pad_size(1));
        obj.col_crop = (obj.pad_size(2)+1):(shape(2) - obj.pad_size(2));
    else
        obj.pad_size = [0, 0];
        obj.row_crop = 1:shape(1);
        obj.col_crop = 1:shape(2);
    end
    obj.forward = @(field) field(obj.row_crop, obj.col_crop, :);
    obj.adjoint = @(residual) adjoint_crop(residual, obj.shape, obj.row_crop, obj.col_crop);
end

function field_pad = adjoint_crop(residual, shape, row_crop, col_crop)
    if ndims(residual) > 2
        field_pad = zeros([shape, size(residual, 3)], 'single');
        for z_idx = 1:size(residual, 3)
            field_pad(row_crop, col_crop, z_idx) = residual(:, :, z_idx);
        end
    else
        field_pad = zeros(shape, 'single');
        field_pad(row_crop, col_crop) = residual;
    end
end

function obj = EmptyClass()
    obj = struct();
    obj.forward = @(field, varargin) field;
    obj.adjoint = @(field, varargin) field;
end
