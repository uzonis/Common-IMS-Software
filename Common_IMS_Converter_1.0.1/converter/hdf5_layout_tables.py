"""Requested layer-TIC and column-table layout; separate from legacy validation."""
import json
import h5py
import numpy as np

LAYOUT_ID = 'imaging-ms-layer-tic-column-tables'
PEAK_COLUMNS = ('begins','ends','midpoint','centroid','areas')
LEGACY_INFO_COLUMNS = ('range','mz','peakwidth_bins','peakwidth_mz','mz_start','mz_end',
                'region_support','image_support','candidate_count','snr','intensity')
INFO_COLUMNS = (*LEGACY_INFO_COLUMNS, 'Deleted peak')
SOURCE_COLUMNS = ('peak_index','mz','image_index')


def axis_path(branch,number=None):
    if number is None:return f'{branch}/mass_range/mz'
    return (f'continuous/mass_range/range/{int(number)}' if branch=='continuous'
            else f'centroid/mass_range/range{int(number)}')


def intensity_path(branch,layer,number=None):
    base=f'{branch}/layer/{int(layer)}'
    return base+'/intensity' if number is None else base+f'/range/{int(number)}'


def header(dataset,columns):
    dataset.attrs['columns']=np.asarray(columns,dtype=h5py.string_dtype('utf-8'))
    dataset.attrs['header']=','.join(columns)


def _table(group,name,data,columns,writer):
    if name in group:del group[name]
    ds=group.create_dataset(name,data=data,
        compression=writer.comp if len(data) else None,
        compression_opts=writer.comp_opts if len(data) else None)
    header(ds,columns)
    return ds


def _source_tables(group,writer):
    count=len(writer.centroid_mz)
    details=writer.peak_source_details
    if details is None:details=[[] for _ in range(count)]
    if len(details)!=count:raise ValueError('Source-image provenance length must match peak rows.')
    registry={};identities={};links=[]
    # Reserve existing input IDs before assigning IDs to named legacy records.
    occupied=set()
    for row in details:
        for item in row:
            raw=item.get('image_index')
            if raw is not None:
                value=int(raw)
                if value<0 or value!=float(raw) or value>=2**53:
                    raise ValueError('Source image IDs must be nonnegative exact integers below 2^53.')
                occupied.add(value)
                name=str(item.get('name') or item.get('display_name') or item.get('path') or '')
                identity=str(item.get('path') or name)
                if value in registry and registry[value][1]!=identity:
                    raise ValueError(f'Conflicting source files share image_index {value}.')
                registry[value]=(name,identity)
                identities.setdefault(identity,value)
    next_id=0
    for peak_index,row in enumerate(details):
        seen=set()
        for item in row:
            name=str(item.get('name') or item.get('display_name') or item.get('path') or '')
            identity=str(item.get('path') or name)
            raw=item.get('image_index')
            if raw is None:
                if identity in identities:image_id=identities[identity]
                else:
                    while next_id in occupied:next_id+=1
                    image_id=next_id;occupied.add(image_id)
            else:image_id=int(raw)
            if image_id in registry and registry[image_id][1]!=identity:
                raise ValueError(f'Conflicting source files share image_index {image_id}.')
            registry[image_id]=(name,identity)
            identities[identity]=image_id
            if image_id not in seen:
                links.append((peak_index,float(writer.centroid_mz[peak_index]),image_id));seen.add(image_id)
    # Include selected files even when they have no independently detected peak.
    # Imported peak tables can refer to older source files: preserve those IDs,
    # assigning a fresh free ID to any colliding current-input registry entry.
    seeds=list(writer.source_image_index)
    for item in seeds:
        name=str(item.get('name') or item.get('display_name') or item.get('path') or '')
        identity=str(item.get('path') or name)
        if identity in identities:continue
        raw=item.get('image_index')
        image_id=int(raw) if raw is not None else None
        if image_id is not None and (image_id<0 or image_id!=float(raw) or image_id>=2**53):
            raise ValueError('Invalid input source-image ID.')
        if image_id is None or image_id in registry:
            while next_id in occupied:next_id+=1
            image_id=next_id
        occupied.add(image_id);registry[image_id]=(name,identity);identities[identity]=image_id
    source=group.require_group('source_image')
    dtype=np.dtype([('image_index','<i8'),('source_file',h5py.string_dtype('utf-8'))])
    index=np.empty(len(registry),dtype=dtype)
    for row,(image_id,(name,identity)) in enumerate(sorted(registry.items())):
        index[row]=(image_id,name)
    ds=source.create_dataset('image_index',data=index)
    header(ds,('image_index','source_file'))
    ds.attrs['index_base']=0
    ds=_table(source,'peaks',np.asarray(links,dtype=np.float64).reshape(-1,3),SOURCE_COLUMNS,writer)
    ds.attrs['index_base']=0
    ds.attrs['peak_index_axis']='/centroid/peakpicking/peaktable'
    source.attrs['meaning']='One row per independently supported peak/source-image association; empty means no recorded evidence.'


def finalize_layout(writer):
    """Move datasets without rewriting their payload, then publish new tables."""
    from .canonical_hdf5 import build_peak_records,_safe_json
    h5=writer.h5
    h5.attrs['layout_id']=LAYOUT_ID
    for branch, enabled in (
        ('continuous', writer.layout.continuous), ('centroid', writer.layout.centroid),
    ):
        if not enabled:
            continue
        if branch == 'continuous' and writer.layout.continuous_storage == 'individual_ranges':
            for number in writer._continuous_range_indices:
                old = f'continuous/mass_range/range{number}'
                temporary = f'continuous/mass_range/__axis_{number}'
                h5.move(old + '/mz', temporary)
                del h5[old]
                h5.require_group('continuous/mass_range/range')
                h5.move(temporary, axis_path(branch, number))
                for layer in range(1, writer.layers + 1):
                    old = f'continuous/layer/{layer}/range{number}'
                    h5.require_group(f'continuous/layer/{layer}/range')
                    h5.move(old + '/intensity', intensity_path(branch, layer, number))
                    del h5[old]
        for layer in range(1,writer.layers+1):
            values=writer._layer_spectra[(branch,layer)]
            if not np.all(np.isfinite(values)):raise ValueError('Non-finite layer tic_spectra.')
            ds=h5[f'{branch}/layer/{layer}'].create_dataset('tic_spectra',data=writer._storage_counts(values, 'Layer TIC spectrum'), dtype=writer.intensity_dtype,
                compression=writer.comp if len(values) else None,
                compression_opts=writer.comp_opts if len(values) else None)
            ds.attrs['meaning']='Sum across exported pixel rows at each exported mass/feature bin.'
            ds.attrs['axis_order']='combined m/z, or concatenated split axes in numerical range order'
    if not writer.layout.centroid:return
    picking=h5['centroid/peakpicking']
    # The working table contains the requested bin-index positions and areas.
    table=np.asarray(writer.master_peaktable,dtype=np.float64)
    ds=_table(picking,'peaktable',table[:,:5],PEAK_COLUMNS,writer)
    ds.attrs['index_base']=0;ds.attrs['end_inclusive']=1
    source_repr=str(writer.metadata.get('source_spectrum_representation','profile')).lower()
    ds.attrs['index_axis'] = '/centroid/mass_range/mz' if source_repr == 'centroid' else '/sumspectra/mz'
    ds.attrs['index_axis_concatenated'] = 0
    ds.attrs['position_units'] = 'bin indices on index_axis; centroid is the integer half-area position'
    ds.attrs['feature_mz_source'] = '/centroid/mass_range/mz'
    ds.attrs['row_order_matches'] = '/centroid/mass_range/mz'
    ds.attrs['area_units'] = 'counts, with baseline processing recorded in root metadata'
    reference = np.asarray(writer.centroid_mz if source_repr == 'centroid' else writer.sumspectrum_mz, dtype=np.float64)
    records = writer.peak_records
    if records is None:
        records = build_peak_records(table, writer.centroid_mz, reference, peak_ranges=writer.peak_ranges)
    info = _peakinfo_rows(table, writer.centroid_mz, reference, records, deleted=False)
    if writer.deleted_peaks:
        deleted_table = np.asarray([peak['row'] for peak in writer.deleted_peaks], dtype=np.float64)
        deleted_mz = np.asarray([peak['mz'] for peak in writer.deleted_peaks], dtype=np.float64)
        deleted_stats = [peak['stats'] for peak in writer.deleted_peaks]
        deleted_records = build_peak_records(deleted_table, deleted_mz, reference, deleted_stats, writer.peak_ranges)
        deleted_info = _peakinfo_rows(deleted_table, deleted_mz, reference, deleted_records, deleted=True)
        info = np.vstack((info, deleted_info))
    ds = _table(picking, 'peakinfo', info, INFO_COLUMNS, writer)
    ds.attrs['range_settings_json'] = _safe_json(writer.peak_ranges)
    ds.attrs['row_order_matches'] = '/centroid/peakpicking/peaktable for rows with Deleted peak = 0'
    for obsolete in ('range', 'source_images'):
        if obsolete in picking:
            del picking[obsolete]
    _source_tables(picking,writer)


def _peakinfo_rows(table, mz, reference, records, *, deleted):
    if len(records) != len(table):
        raise ValueError('Peakinfo records must match their peak rows.')
    begin = np.clip(np.rint(table[:, 0]).astype(int), 0, len(reference) - 1)
    end = np.clip(np.rint(table[:, 1]).astype(int), 0, len(reference) - 1)
    return np.column_stack((
        records['range'], mz, end - begin + 1, reference[end] - reference[begin],
        reference[begin], reference[end], records['region_support'], records['image_support'],
        records['candidate_count'], records['snr'], records['intensity'], np.full(len(table), int(deleted)),
    )).astype(np.float64)


def validate_layout(h5):
    """Validate the requested layout, including payload precision and table links."""
    from .canonical_hdf5 import (_require_float_precision,_require_increasing_mz,
        _precision_dtype_label,_read_metadata_value,_require_float32)
    precision=_precision_dtype_label(h5.attrs.get('numeric_precision','float32'))
    from .canonical_hdf5 import _schema_version_tuple, schema_identity, SCHEMA_VERSION_ATTRIBUTE
    identity = schema_identity(h5)
    version = _schema_version_tuple(identity[SCHEMA_VERSION_ATTRIBUTE])
    storage = None
    # Schema 1.3.2 combines the count storage options previously tagged 1.4 and 1.5.
    supports_extended_storage = version == (1, 3, 2) or version >= (1, 5)
    if supports_extended_storage or version >= (1, 4):
        storage = h5.attrs.get("intensity_dtype")
        allowed = {"uint32", "uint64", "float64"} if supports_extended_storage else {"uint32"}
        if storage not in allowed or h5.attrs.get("tic_dtype") != storage:
            if not supports_extended_storage:
                raise ValueError("Integer-count files must declare uint32 intensity/TIC storage.")
            raise ValueError(
                f"Schema {identity[SCHEMA_VERSION_ATTRIBUTE]} requires matching intensity/TIC "
                "storage (uint32, uint64 or float64)."
            )
    def check_counts(dataset, path):
        if storage is None:
            _require_float_precision(dataset, path, precision)
        elif dataset.dtype != np.dtype(storage):
            raise ValueError(f"{path} must use {storage}, found {dataset.dtype}.")
    for path in ('sumspectra/mz','sumspectra/intensity'):
        if path not in h5:raise ValueError(f'Missing /{path}.')
        if path.endswith('/mz'):_require_float_precision(h5[path],path,precision)
        else:check_counts(h5[path],path)
    sums=h5['sumspectra/mz'];_require_increasing_mz(sums,sums.name)
    if sums.ndim!=1 or h5['sumspectra/intensity'].shape!=sums.shape:
        raise ValueError('SUMSPECTRA arrays must have equal 1-D shapes.')
    dims=[int(_read_metadata_value(h5,k,0)) for k in ('xpixels','ypixels','layers')]
    if min(dims)<=0:raise ValueError('Image dimensions/layers must be positive.')
    xp,yp,layers=dims;n_pixels=xp*yp;feature_axis=None;peak_ranges=0
    if not any(branch in h5 for branch in ('continuous','centroid')):raise ValueError('No spectral branch.')
    for branch in ('continuous','centroid'):
        if branch not in h5:continue
        split=str(h5[branch].attrs.get('storage','combined'))=='individual_ranges'
        if split:
            group=h5[f'{branch}/mass_range']
            keys=(sorted(group['range'],key=int) if branch=='continuous' else
                  sorted((k for k in group if k.startswith('range') and k[5:].isdigit()),key=lambda k:int(k[5:])))
            numbers=[int(k) if branch=='continuous' else int(k[5:]) for k in keys]
            if not numbers:raise ValueError(f'No split axes for {branch}.')
            axes=[h5[axis_path(branch,n)] for n in numbers]
        else:numbers=[None];axes=[h5[axis_path(branch)]]
        for axis in axes:
            if not isinstance(axis,h5py.Dataset) or axis.ndim!=1:raise ValueError('Mass axes must be 1-D datasets.')
            _require_float_precision(axis,axis.name,precision);_require_increasing_mz(axis,axis.name)
        size=sum(len(a) for a in axes)
        if branch=='centroid':feature_axis=np.concatenate([a[:] for a in axes])
        for layer in range(1,layers+1):
            for number,axis in zip(numbers,axes):
                path=intensity_path(branch,layer,number)
                if path not in h5:raise ValueError(f'Missing /{path}.')
                ds=h5[path];check_counts(ds,path)
                if ds.shape!=(n_pixels,len(axis)):raise ValueError(f'Wrong matrix shape at /{path}.')
            image=f'{branch}/layer/{layer}/tic_image';spectrum=f'{branch}/layer/{layer}/tic_spectra'
            if image not in h5 or spectrum not in h5:raise ValueError('Missing layer TIC arrays.')
            if storage is not None:check_counts(h5[image],image)
            else:_require_float32(h5[image],image)
            if h5[image].shape!=(n_pixels,) or h5[spectrum].shape!=(size,):raise ValueError('Wrong layer TIC shape.')
            if storage is not None:check_counts(h5[spectrum],spectrum)
            elif h5[spectrum].dtype!=np.dtype('float64') or not np.all(np.isfinite(h5[spectrum][:])):
                raise ValueError('Layer tic_spectra must be finite float64.')
    if feature_axis is not None:
        picking=h5['centroid/peakpicking'];count=len(feature_axis)
        info_name = 'peakinfo' if 'peakinfo' in picking else 'pickinfo'
        info_columns = INFO_COLUMNS if info_name == 'peakinfo' else LEGACY_INFO_COLUMNS
        for name, columns in (('peaktable', PEAK_COLUMNS), (info_name, info_columns)):
            ds = picking[name]
            exact_count = name == 'peaktable' or info_name == 'pickinfo'
            if (ds.ndim != 2 or ds.shape[1] != len(columns) or ds.dtype != np.dtype('float64')
                    or (exact_count and ds.shape[0] != count)):
                raise ValueError(f'Wrong {name} table shape/dtype.')
            names = tuple(v.decode() if isinstance(v, bytes) else str(v) for v in ds.attrs.get('columns', ()))
            if names != columns:
                raise ValueError(f'Incorrect text header for {name}.')
        master = picking['peaktable'][:]
        info = picking[info_name][:]
        if not np.all(np.isfinite(master)):
            raise ValueError('Non-finite peak table.')
        finite_columns = [i for i, name in enumerate(info_columns) if name != 'snr']
        if not np.all(np.isfinite(info[:, finite_columns])) or np.any(np.isneginf(info[:, 9])):
            raise ValueError('Non-finite peakinfo values.')
        if (np.any(info[:, 0] < 1) or np.any(info[:, 0] != np.rint(info[:, 0]))
                or np.any(info[:, 2] < 1) or np.any(info[:, 2] != np.rint(info[:, 2]))
                or np.any(info[:, 4] > info[:, 5]) or not np.array_equal(info[:, 3], info[:, 5] - info[:, 4])):
            raise ValueError('Invalid peakinfo range numbers or widths.')
        if len(info):
            configured = json.loads(picking[info_name].attrs.get('range_settings_json', '[]'))
            peak_ranges = len(configured) or len(np.unique(info[:, 0]))
        if info_name == 'peakinfo':
            flags = info[:, -1]
            if not np.isin(flags, [0, 1]).all() or np.count_nonzero(flags == 0) != count:
                raise ValueError('Peakinfo must contain one undeleted row per exported centroid.')
            info = info[flags == 0]
        if split:
            for number,axis in zip(numbers,axes):
                if not np.array_equal(info[info[:,0]==number,1],axis[:]):raise ValueError('Peakinfo m/z does not match its split centroid axis.')
        elif not np.array_equal(info[:,1],feature_axis):raise ValueError('Peakinfo m/z does not match centroid axes.')
        source_repr=str(h5.attrs.get('source_spectrum_representation','profile')).lower()
        reference=info[:,1] if source_repr=='centroid' else sums[:]
        positions=master[:,:4]
        if np.any(positions!=np.rint(positions)) or np.any(positions<0) or np.any(positions>=len(reference)):
            raise ValueError('Peak positions must be valid bin indices.')
        if np.any(master[:,0]>master[:,1]) or np.any(master[:,2:4]<master[:,:1]) or np.any(master[:,2:4]>master[:,1:2]):
            raise ValueError('Peak positions lie outside their integration boundaries.')
        begins=master[:,0].astype(int);ends=master[:,1].astype(int)
        if not np.array_equal(info[:,2],ends-begins+1):raise ValueError('Peak bin widths do not match bounds.')
        if not np.array_equal(info[:,4],reference[begins]) or not np.array_equal(info[:,5],reference[ends]):
            raise ValueError('Peak m/z bounds do not match bin indices.')
        source=picking['source_image'];index=source['image_index'][:];links=source['peaks'][:]
        if links.ndim!=2 or links.shape[1]!=3:raise ValueError('Wrong source-image peak-link shape.')
        known=set(int(v) for v in index['image_index'])
        if len(known)!=len(index):raise ValueError('Duplicate image_index IDs.')
        for row in links:
            peak,mz,image=row
            if not np.all(np.isfinite(row)) or peak!=int(peak) or image!=int(image):raise ValueError('Invalid peak/source IDs.')
            if not 0<=peak<count or int(image) not in known:raise ValueError('Dangling source-image association.')
            if mz!=info[int(peak),1]:raise ValueError('Source peak m/z does not match its centroid.')
    return dict(**identity,
                layout_id=LAYOUT_ID,xpixels=xp,ypixels=yp,layers=layers,
                has_continuous='continuous' in h5,has_centroid='centroid' in h5,peak_range_count=peak_ranges)
