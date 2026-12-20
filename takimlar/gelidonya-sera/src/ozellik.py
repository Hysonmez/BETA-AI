"""Çevrimdışı özellikler: yalnızca sensörün GEÇMİŞ ölçümleri + saat/ay. İnternet gerekmez."""
import numpy as np, pandas as pd
GECMIS=(1,2,3,6,12,24)
def ozellik_cikar(zaman, sicaklik):
    z=pd.to_datetime(pd.Series(zaman)).reset_index(drop=True); t=pd.Series(sicaklik,dtype=float).reset_index(drop=True)
    X=pd.DataFrame({'t0':t})
    for k in GECMIS:
        X[f'fark_{k}']=t-t.shift(k)
    for w in (6,12,24):
        X[f'min_{w}']=t.rolling(w,min_periods=w).min(); X[f'max_{w}']=t.rolling(w,min_periods=w).max(); X[f'ort_{w}']=t.rolling(w,min_periods=w).mean()
    X['dun_ayni_saat']=t.shift(24)
    s=z.dt.hour; a=z.dt.dayofyear
    X['saat_sin']=np.sin(2*np.pi*s/24); X['saat_cos']=np.cos(2*np.pi*s/24)
    X['gun_sin']=np.sin(2*np.pi*a/365.25); X['gun_cos']=np.cos(2*np.pi*a/365.25)
    return X
