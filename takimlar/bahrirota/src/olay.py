"""Separate event onsets from frame counts. A warning anticipates one crossing."""
from statistics import fmean


def events(rows,limit):
    episodes=[]
    crosses=[]
    below=False
    # A continuous rising state can bridge two near segments, but cannot
    # itself count as a warning. Do not bridge missing video or a dry interval.
    inactive=None
    rising=False
    last=None
    dry=False
    # Older untyped fixtures use None for a wholly negative clip. With
    # explicit labels, obscured frames are never evidence of a dry tank.
    all_missing=all('su_yok' not in r and r['referans_cm'] is None for r in rows)
    split=False
    for r in rows:
        t,v=r['t'],r['referans_cm']
        was_dry=dry
        dry=r.get('su_yok',False)
        gap=last is None or t-last>3 or dry!=was_dry
        last=t
        split=split or gap
        if dry:below=False
        if v is not None:
            if v>=limit and below:
                crosses.append(t)
                below=False
            elif v<limit-.05:
                below=True
        if r['state'] not in ('near','limit'):
            if inactive is None:
                inactive=t
                rising=True
            rising=rising and not gap and not dry and r['state']=='rising'
            continue
        bridge=(rising and episodes and episodes[-1][2]=='near' and r['state']=='near'
                and t-episodes[-1][0]<=180 and not any(x>=episodes[-1][1] for x in crosses))
        if split or not episodes or ((inactive is not None and t-inactive>=3
                                    or t-episodes[-1][1]>3) and not bridge):
            episodes.append([t,t,r['state'],dry])
        split=False
        episodes[-1][1]=t
        rising=False
        inactive=None
    # Match once, without credit for merely detecting an already high level.
    used=set()
    leads=[]
    late=0
    previous=-float('inf')
    for x in crosses:
        candidates=[i for i,(a,b,state,dry) in enumerate(episodes)
                    if i not in used and not dry and previous<a and b>=x-3 and 2<=x-a<=180 and state=='near']
        if candidates:
            i=candidates[-1]
            used.add(i)
            leads.append(round(x-episodes[i][0],3))
        else:
            end=next((r['t'] for r in rows if r['t']>x and r['referans_cm'] is not None
                      and r['referans_cm']<limit-.05),float('inf'))
            for i,(a,b,state,dry) in enumerate(episodes):
                if i not in used and not dry and previous<a and x-2<=a<end and b>=x-3:
                    late+=1
                    used.add(i)
                    break
        previous=x
    pending=false=0
    for i,(a,b,state,dry) in enumerate(episodes):
        if i in used:continue
        if not dry and not all_missing and rows[-1]['t']-a<15 and not any(x>=a for x in crosses):
            pending+=1
        else:
            false+=1
    out=dict(uyari_olayi=len(episodes),gecis=len(crosses),erken_uyari=len(leads),
             gec_uyari=late,kacan=len(crosses)-len(leads),uyarisiz=len(crosses)-len(leads)-late,
             yanlis=false,acik=pending,on_sure_sn=leads)
    for seconds in (5,15,30):
        errors=[]
        for t in crosses:
            r=min(rows,key=lambda v:abs(v['t']-(t-seconds)))
            if abs(r['t']-(t-seconds))<=.16 and r['eta'] is not None:
                errors.append(abs(r['eta']-(t-r['t'])))
        out[f'eta_{seconds}_n']=len(errors)
        if errors:out[f'eta_{seconds}_mae']=round(fmean(errors),4)
    return out
