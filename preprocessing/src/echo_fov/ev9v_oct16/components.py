"""Read-only component diagnostics. Never changes a mask or a crop plan."""
import cv2
import numpy as np


def component_diagnostics(mask):
    binary=np.asarray(mask,dtype=bool)
    count,labels,stats,_=cv2.connectedComponentsWithStats(binary.astype('uint8'),connectivity=8)
    order=sorted(range(1,count),key=lambda i:(-int(stats[i,cv2.CC_STAT_AREA]),i))
    areas=[int(stats[i,cv2.CC_STAT_AREA]) for i in order]
    largest=labels==order[0] if order else np.zeros_like(binary)
    def bbox(m):
        y,x=np.nonzero(m)
        return [int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)] if len(x) else None
    total=sum(areas); detached=sum(areas[1:])
    # Diagnostic review criterion only: an island >=16 pixels and >=0.1% of
    # total foreground is meaningful. All smaller islands are still reported.
    threshold=max(16,int(np.ceil(.001*total)))
    result=dict(connected_component_count=len(areas),largest_component_area=areas[0] if areas else 0,
                second_largest_component_area=areas[1] if len(areas)>1 else 0,
                detached_component_area=detached,detached_component_fraction=detached/max(1,total),
                detached_component_present=bool(detached),
                meaningful_detached_component=any(a>=threshold for a in areas[1:]),
                meaningful_component_threshold_pixels=threshold,
                detached_component_affects_crop_bbox=bbox(binary)!=bbox(largest),
                mask_bbox=bbox(binary),largest_component_bbox=bbox(largest),
                mask_area_ratio=float(binary.mean()),component_areas=areas)
    return result,largest
