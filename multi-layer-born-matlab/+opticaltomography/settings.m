function s = settings()
%SETTINGS Data type settings
    s = struct();
    s.bit = 32;
    if s.bit == 32
        s.np_float_datatype = 'single';
        s.np_complex_datatype = 'single';
        s.af_float_datatype = 'single';
        s.af_complex_datatype = 'single';
    else
        s.np_float_datatype = 'double';
        s.np_complex_datatype = 'double';
        s.af_float_datatype = 'double';
        s.af_complex_datatype = 'double';
    end
end
