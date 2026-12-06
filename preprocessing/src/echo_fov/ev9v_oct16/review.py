"""Compact QC and atomic references to primary processed videos."""
import os
import shutil
from pathlib import Path
import cv2
import numpy as np
from .crop import transform_frame
from .manifest import write_rows
from .models import atomic_json


def save_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_name(path.stem+'.tmp'+path.suffix)
    if not cv2.imwrite(str(temporary),image):
        raise IOError('Image write failed: '+str(path))
    if cv2.imread(str(temporary),cv2.IMREAD_UNCHANGED) is None:
        raise IOError('Image readback failed: '+str(path))
    os.replace(temporary,path)


def reference_video(source, destination, mode='auto', copy_fallback=False):
    source,destination = Path(source).resolve(),Path(destination)
    if not source.is_file(): raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True,exist_ok=True)
    temporary = destination.with_name(destination.name+'.tmp')
    if temporary.exists() or temporary.is_symlink(): temporary.unlink()
    methods = ['hardlink','symlink'] if mode=='auto' else [mode]
    if copy_fallback and 'copy' not in methods: methods.append('copy')
    error = None
    for method in methods:
        try:
            if method=='hardlink': os.link(source,temporary)
            elif method=='symlink': temporary.symlink_to(source)
            elif method=='copy': shutil.copy2(source,temporary)
            else: raise ValueError('Unknown link mode')
            os.replace(temporary,destination)
            return method
        except OSError as exc:
            error = exc
            if temporary.exists() or temporary.is_symlink(): temporary.unlink()
    raise OSError('Cannot create review reference') from error


def truth(value):
    return str(value).lower() in {'true','1'}


def sync_review(rows,cfg):
    selected = [r for r in rows if truth(r['review_required']) or truth(r['nonregular_shape'])]
    write_rows(Path(cfg['review_root'])/'nonregular_manifest.csv',selected)


def link_review(row,cfg):
    relative = Path(row['output_path']).relative_to(Path(cfg['output_root'])/'videos')
    return reference_video(row['output_path'],Path(cfg['review_root'])/'videos'/relative,
                           cfg['link_mode'],cfg['copy_fallback'])


def fit_panel_image(image, width=320, height=240):
    """Letterbox diagnostic images; never stretch square processed previews."""
    if image.ndim==2: image=cv2.cvtColor(image,cv2.COLOR_GRAY2BGR)
    h,w=image.shape[:2]
    scale=min(width/w,height/h)
    out_w,out_h=max(1,round(w*scale)),max(1,round(h*scale))
    resized=cv2.resize(image,(out_w,out_h),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    canvas=np.zeros((height,width,3),np.uint8)
    x,y=(width-out_w)//2,(height-out_h)//2
    canvas[y:y+out_h,x:x+out_w]=resized
    return canvas


def contact_sheet(frames,indices,segments,masks,diagnostics,crop,cfg,path,detailed=False):
    tiles = []
    def panel(image,title):
        image=fit_panel_image(image)
        canvas=np.zeros((290,320,3),np.uint8); canvas[:240]=image
        for i,line in enumerate([title[j:j+48] for j in range(0,len(title),48)][:3]):
            cv2.putText(canvas,line,(3,253+i*13),cv2.FONT_HERSHEY_SIMPLEX,.32,(255,255,255),1)
        return canvas
    for pos in sorted({0,len(frames)//2,len(frames)-1}):
        frame,index=frames[pos],indices[pos]
        sid=next(i for i,s in enumerate(segments) if s['start_frame']<=index<s['end_frame_exclusive'])
        mask=masks[sid]; d=diagnostics[sid]; info=segments[sid]['geometry']
        overlay=frame.copy()
        contours,_=cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay,contours,-1,(0,255,0),1)
        cv2.rectangle(overlay,(crop['crop_left'],crop['crop_top']),(crop['crop_right']-1,crop['crop_bottom']-1),(0,255,255),1)
        title=f"{info['selected_geometry']} score={info['score']:.3f} margin={info['geometry_score_margin']}"
        row=[panel(frame,f'Original sample {index}'),panel(overlay,title),panel(transform_frame(frame,mask,crop),'224 x 224 preview')]
        if detailed:
            selected=d['selected'].get(index)
            selected=np.zeros_like(mask) if selected is None else selected
            row=[panel(frame,f'Original sample {index}'),panel((d['dynamic']*255).astype('uint8'),'Normalized dynamics'),
                 panel(selected.astype('uint8')*255,'Selected FastSAM; black = unavailable'),
                 panel(d['geometry'].astype('uint8')*255,title),panel(mask.astype('uint8')*255,'Final binary mask'),
                 panel(overlay,'Final boundary + crop square'),
                 panel(transform_frame(frame,mask,crop),';'.join(segments[sid]['review_reasons']))]
        tiles.append(np.hstack(row))
    save_image(path,np.vstack(tiles))
