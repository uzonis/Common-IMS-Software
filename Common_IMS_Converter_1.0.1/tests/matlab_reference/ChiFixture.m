classdef ChiFixture < handle
    properties
        data
        xvals
        iscentroided = false
        peaktable = []
    end
    properties (Dependent)
        mass
        numspectra
    end
    methods
        function obj = ChiFixture(data, axis)
            obj.data = data;
            obj.xvals = axis;
        end
        function value = get.mass(obj)
            value = obj.xvals;
        end
        function value = get.numspectra(obj)
            value = size(obj.data, 1);
        end
        function other = clone(obj)
            other = feval(class(obj), obj.data, obj.xvals);
        end
        function mean(obj)
            obj.data = mean(obj.data, 1);
        end
    end
end
