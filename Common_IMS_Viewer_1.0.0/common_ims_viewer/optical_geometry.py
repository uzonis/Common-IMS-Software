"""Independent optical stretching and registration-preserving crop geometry."""
import numpy as np


def _geometry(transform):
    values=np.asarray(transform,dtype=float)
    if values.shape!=(5,) or not np.isfinite(values).all() or min(values[2:4])<=0:
        raise ValueError('Optical position/rotation must be finite and dimensions must be positive.')
    return values


def registered_points(transform,fractions):
    x,y,w,h,angle=_geometry(transform);fractions=np.asarray(fractions,dtype=float)
    local=np.asarray([x,y])+fractions*np.asarray([w,h]);centre=np.asarray([x+w/2,y+h/2])
    theta=np.deg2rad(angle);rotation=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    return (local-centre)@rotation.T+centre


def point_fraction(transform,point):
    x,y,w,h,angle=_geometry(transform);centre=np.asarray([x+w/2,y+h/2]);theta=np.deg2rad(angle)
    inverse=np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])
    local=inverse@(np.asarray(point,dtype=float)-centre)+centre
    return (local-np.asarray([x,y]))/np.asarray([w,h])


def resized_transform(transform,handle,start,end):
    """Resize only the selected edges, keeping opposite edges fixed in world space."""
    x,y,w,h,angle=_geometry(transform)
    delta=(point_fraction(transform,end)-point_fraction(transform,start))*np.asarray([w,h])
    left,top,right,bottom=x,y,x+w,y+h
    if 'W' in handle:left=min(right-1e-6,left+delta[0])
    if 'E' in handle:right=max(left+1e-6,right+delta[0])
    if 'N' in handle:top=min(bottom-1e-6,top+delta[1])
    if 'S' in handle:bottom=max(top+1e-6,bottom+delta[1])
    nw,nh=right-left,bottom-top
    centre=registered_points(transform,[((left+right-2*x)/(2*w),(top+bottom-2*y)/(2*h))])[0]
    return tuple([centre[0]-nw/2,centre[1]-nh/2,nw,nh,angle])


def crop_pixel_bounds(shape,percentages):
    h,w=shape[:2];values=np.asarray(percentages,dtype=float)
    if values.shape!=(4,) or not np.isfinite(values).all() or np.any(values<0) or np.any(values>100):
        raise ValueError('Optical crop percentages must be finite values between 0 and 100.')
    left,right,top,bottom=values
    bounds=(int(round(w*left/100)),int(round(h*top/100)),int(round(w*(1-right/100))),int(round(h*(1-bottom/100))))
    x0,y0,x1,y1=bounds
    if not(0<=x0<x1<=w and 0<=y0<y1<=h):
        raise ValueError('Optical crop must retain at least one source pixel in each dimension.')
    return bounds


def cropped_transform(transform,old_bounds,new_bounds):
    """Retain pixel world positions; also allow expansion when resetting a crop."""
    x,y,w,h,angle=_geometry(transform)
    ox0,oy0,ox1,oy1=old_bounds;nx0,ny0,nx1,ny1=new_bounds
    if min(ox1-ox0,oy1-oy0,nx1-nx0,ny1-ny0)<=0:raise ValueError('Invalid optical crop bounds.')
    fraction=((nx0+nx1-2*ox0)/(2*(ox1-ox0)),(ny0+ny1-2*oy0)/(2*(oy1-oy0)))
    centre=registered_points(transform,[fraction])[0]
    nw=w*(nx1-nx0)/(ox1-ox0);nh=h*(ny1-ny0)/(oy1-oy0)
    return tuple([centre[0]-nw/2,centre[1]-nh/2,nw,nh,angle])


def moved_crop(selection,handle,delta,minimum):
    left,top,right,bottom=selection;dx,dy=delta;mw,mh=minimum
    if handle=='MOVE':
        dx=np.clip(dx,-left,1-right);dy=np.clip(dy,-top,1-bottom)
        return tuple([left+dx,top+dy,right+dx,bottom+dy])
    if 'W' in handle:left=float(np.clip(left+dx,0,right-mw))
    if 'E' in handle:right=float(np.clip(right+dx,left+mw,1))
    if 'N' in handle:top=float(np.clip(top+dy,0,bottom-mh))
    if 'S' in handle:bottom=float(np.clip(bottom+dy,top+mh,1))
    return left,top,right,bottom
