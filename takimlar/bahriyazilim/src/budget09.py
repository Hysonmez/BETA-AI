"""Convert a user-specified angular tolerance into a nominal RMS rate budget."""
import math
def rate_limit(angle_deg,blocks):
    if (not math.isfinite(angle_deg) or angle_deg<=0 or not isinstance(blocks,int)
        or isinstance(blocks,bool) or not 1<=blocks<=10):raise ValueError('angle and duration')
    return angle_deg/(blocks*.1)
def classify(row,angle_deg,blocks):
    if row['state']!='selected':return 'pending'
    if row['fallback']:return 'withhold'
    return 'within' if row['upper']<=rate_limit(angle_deg,blocks) else 'withhold'
