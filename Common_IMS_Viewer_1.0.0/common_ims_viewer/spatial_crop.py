"""Stream rectangular spatial crops, retaining the input HDF5 layout and axes."""
from pathlib import Path
from datetime import datetime, timezone
import os
import tempfile
import h5py
import numpy as np
from .constants import APP_TITLE


class SpatialCropCancelled(Exception):
    pass


def _check_cancel(event):
    if event is not None and event.is_set():
        raise SpatialCropCancelled('Spatial crop cancelled.')


def _attrs(source,target):
    for key,value in source.attrs.items():target.attrs[key]=value


def _dataset(parent,name,shape,dtype):
    if name in parent:del parent[name]
    options={}
    if all(shape):
        if len(shape)==2:options['chunks']=(min(shape[0],64),min(shape[1],2048))
        else:options['chunks']=(min(shape[0],4096),)
        options.update(compression='gzip',compression_opts=1,shuffle=True)
    return parent.create_dataset(name,shape=shape,dtype=dtype,**options)


def _finite(values,label):
    if not np.all(np.isfinite(values)):
        raise ValueError(f'{label} contains non-finite values or overflowed.')
    return values


def export_spatial_crop(reader,destination,x0,y0,x1,y1,*,progress=None,cancel_event=None,overwrite=False):
    """Crop [x0:x1, y0:y1], with exclusive upper bounds, all masses/layers.

    Original source sums and peak-detection tables remain reference metadata.
    Per-layer spectra/TICs and explicit crop totals are recomputed from retained
    pixels. The final path is published only after the complete HDF5 file closes.
    """
    from .hdf5_data import _axis_parts,_matrix_path
    bounds=(x0,y0,x1,y1)
    if any(isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,np.integer)) for v in bounds):
        raise ValueError('Crop bounds must be integer pixel coordinates.')
    x0,y0,x1,y1=map(int,bounds)
    if not(0<=x0<x1<=reader.xpixels and 0<=y0<y1<=reader.ypixels):
        raise ValueError(f'Crop must be inside 0..{reader.xpixels-1} by 0..{reader.ypixels-1} pixels and have positive width/height.')
    source_path=Path(reader.path).resolve();destination=Path(destination).resolve()
    if destination==source_path or (destination.exists() and os.path.samefile(source_path,destination)):
        raise ValueError('The source file cannot be overwritten by a spatial crop.')
    if destination.exists() and not overwrite:raise FileExistsError(str(destination))
    _check_cancel(cancel_event)
    width,height=x1-x0,y1-y0;count=width*height
    pixels=(np.arange(y0,y1,dtype=np.int64)[:,None]*reader.xpixels+np.arange(x0,x1)).ravel()
    temporary=None;reserved=None
    try:
        descriptor,temporary=tempfile.mkstemp(prefix='.'+destination.stem+'_',suffix='.partial.h5',dir=destination.parent)
        os.close(descriptor)
        with h5py.File(source_path,'r') as source,h5py.File(temporary,'w') as target:
            _attrs(source,target);target.attrs['export_complete']=0
            # Address maps also handle old hard-linked payload aliases.
            matrices={};layers=[]
            for kind in ('continuous','centroid'):
                parts=_axis_parts(source,kind)
                if not parts:continue
                axes=[np.asarray(source[path],dtype=np.float64) for _,path in parts]
                axis=np.concatenate(axes)
                for layer in sorted((key for key in source[f'{kind}/layer'] if key.isdigit()),key=int):
                    entries=[]
                    for part_index,(key,_) in enumerate(parts):
                        path=_matrix_path(source,kind,layer,key);ds=source[path]
                        if ds.ndim!=2 or ds.shape!=(reader.n_pixels,len(axes[part_index])):
                            raise ValueError(f'Invalid pixel matrix: {path}.')
                        matrices[h5py.h5o.get_info(ds.id).addr]=path
                        entries.append(path)
                    layers.append((kind,layer,axis,entries))
            if not layers:
                # Legacy V3 worker files contain one source layer.
                for kind,path,axis_path in [('continuous','spectra','mass'),('centroid','peaks/intensities','master/mzs')]:
                    if path in source and axis_path in source:
                        ds=source[path]
                        if ds.ndim!=2 or ds.shape[0]!=reader.n_pixels:raise ValueError(f'Invalid pixel matrix: {path}.')
                        matrices[h5py.h5o.get_info(ds.id).addr]=path
                        layers.append((kind,None,np.asarray(source[axis_path],dtype=np.float64),[path]))
            if not layers:raise ValueError('No supported pixel matrices to crop.')
            seen={h5py.h5o.get_info(source.id).addr:'/'}
            outputs={}
            def copy_group(src,dst):
                _attrs(src,dst)
                for name in src:
                    _check_cancel(cancel_event)
                    link=src.get(name,getlink=True)
                    if isinstance(link,h5py.ExternalLink):raise ValueError('Spatial cropping external HDF5 links is not supported.')
                    if isinstance(link,h5py.SoftLink):dst[name]=link;continue
                    obj=src[name];address=h5py.h5o.get_info(obj.id).addr
                    if address in seen:dst[name]=target[seen[address]];continue
                    if isinstance(obj,h5py.Group):
                        group=dst.create_group(name);seen[address]=group.name;copy_group(obj,group)
                    elif address in matrices:
                        out=_dataset(dst,name,(count,obj.shape[1]),obj.dtype)
                        _attrs(obj,out);seen[address]=out.name;outputs[address]=out.name
                    elif obj.name.endswith(('/tic_image','/exported_tic_image','/vendor_tic')) or '/tic_image/layer/' in obj.name:
                        if obj.shape==(reader.n_pixels,):
                            out=_dataset(dst,name,(count,),obj.dtype);_attrs(obj,out)
                            for start in range(0,count,4096):out[start:start+4096]=obj[pixels[start:start+4096]]
                            seen[address]=out.name
                        else:src.copy(name,dst,name=name);seen[address]=dst[name].name
                    else:
                        src.copy(name,dst,name=name);seen[address]=dst[name].name
            copy_group(source,target);target.attrs['export_complete']=0
            history=target.require_group('spatial_crop_history')
            number=max([int(k) for k in history if k.isdigit()]+[0])+1
            record=history.create_group(str(number))
            record.attrs['source_file']=str(source_path)
            record.attrs['source_dimensions_xy']=[reader.xpixels,reader.ypixels]
            record.attrs['bounds_xyxy_exclusive']=[x0,y0,x1,y1]
            record.attrs['created_utc']=datetime.now(timezone.utc).isoformat()
            record.attrs['software']=APP_TITLE
            target.attrs['spatial_crop_totals_path']=record.name
            record.attrs['peak_metadata_scope']='Original detection/reference tables, retained without redetection'
            total_work=sum(count*source[p].shape[1] for _,_,_,parts in layers for p in parts)
            done=0
            totals={}
            for kind,layer,axis,parts in layers:
                tic=np.zeros(count,dtype=np.float64);spectrum=np.zeros(len(axis),dtype=np.float64);offset=0
                for path in parts:
                    ds=source[path];out=target[outputs[h5py.h5o.get_info(ds.id).addr]];columns=ds.shape[1]
                    for start in range(0,count,64):
                        stop=min(count,start+64);rows=pixels[start:stop]
                        for col in range(0,columns,2048):
                            _check_cancel(cancel_event)
                            end=min(columns,col+2048)
                            block=ds[rows,col:end]
                            _finite(block,'Source pixel data');out[start:stop,col:end]=block
                            tic[start:stop]+=np.sum(block,axis=1,dtype=np.float64)
                            spectrum[offset+col:offset+end]+=np.sum(block,axis=0,dtype=np.float64)
                            done+=(stop-start)*(end-col)
                            if progress:progress(done,total_work)
                    offset+=columns
                _finite(tic,'Crop TIC');_finite(spectrum,'Crop spectrum')
                if layer is not None:
                    group=target[f'{kind}/layer/{layer}']
                    image=_dataset(group,'tic_image',(count,),np.float32)
                    image[:]=_finite(tic.astype(np.float32),'Stored crop TIC')
                    spectral=_dataset(group,'tic_spectra',(len(axis),),np.float64);spectral[:]=spectrum
                    old=f'{kind}/tic_image/layer/{layer}'
                    if old in target:target[old][:]=image[:]
                else:
                    if kind=='continuous':
                        for key in ('exported_tic_image','tic_image'):
                            if key in target and target[key].shape==(count,):target[key][:]=tic
                        if 'SumSpectra' in target and target['SumSpectra'].shape==spectrum.shape:
                            target['SumSpectra'][:]=spectrum
                previous=totals.get(kind)
                if previous is None:totals[kind]=(axis,spectrum.copy())
                else:previous[1][:]+=spectrum
            for kind,(axis,spectrum) in totals.items():
                group=record.create_group(kind)
                group.create_dataset('mz',data=axis)
                group.create_dataset('intensity',data=_finite(spectrum,'Crop total spectrum'))
            if 'sumspectra' in target:
                target['sumspectra'].attrs['meaning']='Original source sum spectrum retained as detection/index reference; crop totals are in spatial_crop_history and per-layer tic_spectra.'
                target.attrs['sumspectra_scope']='original_source_reference'
            target.attrs['xpixels']=width;target.attrs['ypixels']=height
            for key in ('n_pixels','total_pixels','pixels_per_layer'):
                if key in target.attrs:target.attrs[key]=count
            target.attrs['spatial_crop_bounds_xyxy']=[x0,y0,x1,y1]
            origin=np.asarray(source.attrs.get('spatial_crop_origin_source_pixel_xy',[0,0]),dtype=np.int64)
            target.attrs['spatial_crop_origin_source_pixel_xy']=origin+[x0,y0]
            target.attrs['stage_position_scope']='Original acquisition stage position; crop offset stored separately'
            for field,pixel_size,size in [('x',reader.pixel_size_x_um,width),('y',reader.pixel_size_y_um,height)]:
                if pixel_size is not None:
                    target.attrs[f'pixel_size_{field}_um']=pixel_size
                    target.attrs['image_width' if field=='x' else 'image_height']=pixel_size*size
                    target.attrs[f'fov_{field}']=pixel_size*size
            if 'attributes' in target:
                for key,value in [('xpixels',width),('ypixels',height)]:
                    if key in target['attributes']:
                        del target['attributes'][key];target['attributes'][key]=value
            for key in ('layer_quality','failed_pixel_count','empty_pixel_count'):
                if key in target.attrs:
                    record.attrs['source_'+key]=target.attrs[key];del target.attrs[key]
            target.attrs['completed_utc']=datetime.now(timezone.utc).isoformat()
            target.attrs['export_complete']=1
            _check_cancel(cancel_event)
        _check_cancel(cancel_event)
        if not overwrite:
            # Reserve only at commit, after the complete private HDF5 closes.
            fd=os.open(destination,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
            reserved=os.fstat(fd);os.close(fd)
        os.replace(temporary,destination);temporary=None;reserved=None
        return str(destination)
    finally:
        if temporary is not None:
            try:os.unlink(temporary)
            except FileNotFoundError:pass
        if reserved is not None:
            try:
                stat=destination.stat()
                if (stat.st_dev,stat.st_ino)==(reserved.st_dev,reserved.st_ino):destination.unlink()
            except FileNotFoundError:pass
