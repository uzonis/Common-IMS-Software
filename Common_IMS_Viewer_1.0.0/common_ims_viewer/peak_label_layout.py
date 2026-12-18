"""Place complete mass/identification labels as bounded text boxes.

No substring ellipsis or mass-only replacement is used. If the complete text
cannot fit above the peak inside a very small panel, the label is hidden; the
caller can continue to show its full text on hover. Axis limits are never changed.
"""
from __future__ import annotations

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.transforms import Bbox


def _wrap_pixels(text, width, renderer, properties):
    """Wrap at words when possible, retaining every non-whitespace character."""
    measure=lambda value: renderer.get_text_width_height_descent(value,properties,False)[0]
    lines=[]
    for paragraph in str(text).split('\n'):
        remaining=paragraph.strip()
        if not remaining:
            lines.append('');continue
        while remaining:
            if measure(remaining)<=width:
                lines.append(remaining);break
            low,high=1,len(remaining)
            while low<high:
                middle=(low+high+1)//2
                if measure(remaining[:middle])<=width:low=middle
                else:high=middle-1
            end=remaining.rfind(' ',0,low+1)
            if end<=0:end=low
            lines.append(remaining[:end].rstrip())
            remaining=remaining[end:].lstrip()
    return '\n'.join(lines)


def _box_bounds(artist,renderer):
    artist.update_bbox_position_size(renderer)
    patch=artist.get_bbox_patch()
    return patch.get_window_extent(renderer) if patch is not None else artist.get_window_extent(renderer)


def place_full_peak_label(artist,mz,intensity,mass_text,annotation,ax,renderer,*,
                          fontsize=7,occupied=None,gap=4):
    """Position a complete label and append its display-space box to occupied.

    The caller should reset a separate occupied list for each axis before laying
    out that axis's labels, preferably processing stronger peaks first. Existing
    Text artists can be reused. Short labels use one vertical line. Longer
    identifications can wrap. Font sizes are reduced down to six points only
    when the requested size cannot fit. Returns False for an off-screen peak, a
    collision or insufficient space; the artist then remains hidden.
    """
    full=str(mass_text)+(('  '+str(annotation)) if annotation else '')
    artist._peak_label_mz=float(mz)
    artist._peak_label_intensity=float(intensity)
    artist._full_peak_label_text=full
    artist.set_text(full);artist.set_visible(False)
    artist.set_parse_math(False)
    tip=np.asarray(ax.transData.transform((mz,intensity)),dtype=float)
    if not np.isfinite(tip).all():return False
    inner=Bbox.from_extents(ax.bbox.xmin+2,ax.bbox.ymin+2,ax.bbox.xmax-2,ax.bbox.ymax-2)
    if inner.width<=0 or inner.height<=0 or not ax.bbox.contains(*tip):return False
    bottom=float(tip[1]+gap)
    available=float(inner.ymax-bottom)
    minimum=renderer.get_text_width_height_descent(str(mass_text)+'  W',FontProperties(size=6),False)[0]+10
    full_height = renderer.get_text_width_height_descent(full, FontProperties(size=max(6, fontsize)), False)[0] + 8
    # Keep a short identification on one vertical line beside a tall peak.
    alongside = available < minimum or available < full_height <= inner.height
    artist._peak_label_alongside=alongside
    if alongside:
        # A vertical number cannot be wrapped into digits to fit a short gap.
        # Place the complete box beside a tall peak, within the plot instead.
        target_height = full_height if full_height <= inner.height else 100
        bottom=max(inner.ymin, inner.ymax - max(minimum, target_height))
        available=float(inner.ymax-bottom)
    if available<5:return False
    occupied=[] if occupied is None else occupied
    artist.set_bbox(dict(boxstyle='round,pad=0.12',facecolor=ax.get_facecolor(),
                         edgecolor='none',alpha=.88))
    artist.set_clip_on(True);artist.set_clip_path(ax.patch)
    artist.set_horizontalalignment('left');artist.set_verticalalignment('bottom')
    artist.set_multialignment('left');artist.set_rotation_mode('default')
    sizes=[max(6,float(fontsize))]
    while sizes[-1]>6:sizes.append(max(6,sizes[-1]-1))
    rotations=(90,)
    for rotation in rotations:
        for size in sizes:
            artist.set_fontsize(size);properties=FontProperties(size=size)
            wrap_space=(inner.width if rotation==0 else available)-8
            if wrap_space<4:continue
            # Reject clearly impossible boxes before wrapping thousands of
            # characters into a narrow gap. Whitespace-free width is a lower
            # bound; this leaves generous room for kerning and line spacing.
            ink=renderer.get_text_width_height_descent(''.join(full.split()),properties,False)[0]
            line_height=max(1,size*ax.figure.dpi/72)
            if ink>wrap_space*max(1,inner.width/line_height)*1.5:continue
            fractions = (1.,) if full_height <= inner.height else (1., .75, .5)
            for fraction in fractions:
                # Never wrap an m/z number into individual digits.
                if not annotation:
                    if renderer.get_text_width_height_descent(full,properties,False)[0]>wrap_space:continue
                    wrapped=full
                else:
                    line_width = wrap_space * fraction
                    if renderer.get_text_width_height_descent(str(mass_text),properties,False)[0] > line_width:
                        continue
                    wrapped = _wrap_pixels(full, line_width, renderer, properties)
                artist.set_text(wrapped);artist.set_rotation(rotation);artist.set_visible(True)
                anchor=tip.copy();anchor[1]=bottom
                artist.set_position(ax.transData.inverted().transform(anchor))
                bounds=_box_bounds(artist,renderer)
                width,height=bounds.width,bounds.height
                if width>inner.width or height>available:continue
                # Beside a tall peak, avoid a horizontal band of stacked text.
                if alongside and width > height:continue
                # Keep boxes close to their own peak, while shifting them around
                # another label when an equally high, nearby placement is free.
                x_positions=([tip[0]+gap,tip[0]-width-gap] if alongside
                             else [tip[0]-width/2,tip[0],tip[0]-width])
                for box in occupied:x_positions.extend((box.xmin-width-3,box.xmax+3))
                x_positions=[float(np.clip(x,inner.xmin,inner.xmax-width)) for x in x_positions]
                y_positions=[bottom]
                y_positions.extend(box.ymax+3 for box in occupied)
                y_positions.append(inner.ymax-height)
                positions=sorted(set((x,y) for y in y_positions for x in x_positions
                                     if bottom<=y<=inner.ymax-height),
                                 key=lambda item:(item[1]-bottom,abs(item[0]+width/2-tip[0])))
                for left,low in positions:
                    if alongside and left-2<=tip[0]<=left+width+2:continue
                    proposed=Bbox.from_bounds(left,low,width,height)
                    if any(proposed.overlaps(other.padded(1.5)) for other in occupied):continue
                    # Text's anchor and its rounded patch differ by a few pixels;
                    # correct using the measured box instead of assuming a font
                    # baseline or rotation-dependent alignment convention.
                    delta=np.array([left-bounds.xmin,low-bounds.ymin])
                    artist.set_position(ax.transData.inverted().transform(anchor+delta))
                    final=_box_bounds(artist,renderer)
                    if (final.xmin>=inner.xmin-.01 and final.xmax<=inner.xmax+.01
                            and final.ymin>=bottom-.01 and final.ymax<=inner.ymax+.01):
                        occupied.append(final.frozen());return True
    artist.set_text(full);artist.set_visible(False)
    return False
