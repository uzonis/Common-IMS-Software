function run_reference(input_file, output_file)
% Test-only object adapter. peakdetect and all numerical helpers are unmodified.
addpath(fileparts(mfilename('fullpath')));
input = load(input_file);
cases = input.cases;
results = cell(size(cases));
for i = 1:numel(cases)
    c = cases{i};
    if size(c.data, 1) == 1
        obj = ChiSpectrum(c.data, c.axis);
        detection_signal = c.data;
    else
        obj = ChiImage(c.data, c.axis);
        detection_signal = mean(c.data, 1);
    end
    x = linspace(-c.gwindow/2, c.gwindow/2, c.gwindow);
    kernel = exp(-x.^2 / (2*c.gsigma^2));
    kernel = kernel / sum(kernel);
    smoothed = conv(detection_signal, kernel, 'same');
    derivative = utilities.secondderiv(c.axis, smoothed, c.d2window);
    peakdetect(obj, 'gwindow', c.gwindow, 'gsigma', c.gsigma, ...
               'd2window', c.d2window, 'numpeaks', c.numpeaks);
    results{i} = struct('name', c.name, 'table', obj.peaktable, ...
        'integrated', obj.data, 'mz', obj.xvals, 'smoothed', smoothed, ...
        'derivative', derivative, 'kernel', kernel);
end
matlab_version = version;
save(output_file, 'results', 'matlab_version', '-v7');
fprintf('MATLAB reference: %d cases executed using unmodified Henderson source.\n', numel(cases));
end
