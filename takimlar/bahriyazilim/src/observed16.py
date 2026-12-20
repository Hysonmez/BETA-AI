"""A write-once metadata gate for a continuously logging payload, never a command."""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class Check:
    request: int
    target: int
    lead_approval: bool
    recorded: bool
    reason: str

class Recorder:
    """One active ticket. IDs are increasing block numbers from one clock epoch."""
    def __init__(self):
        self._open=None
        self._last=-1

    def commit(self,request,slot,approved):
        if self._open is not None:
            raise RuntimeError('unresolved target')
        if type(request) is not int or request<=self._last or type(slot) is not int or not 0<=slot<=9:
            raise ValueError('request')
        if type(approved) is not bool:raise ValueError('approval')
        self._open=(request,request+slot+2,approved)
        self._last=request

    def close(self,index,rms,delay_s):
        """delay_s is target end minus earliest candidate end, measured on the sensor clock."""
        if self._open is None:raise RuntimeError('no committed target')
        req,target,approved=self._open
        if type(index) is not int or index<target:
            raise ValueError('target not complete')
        self._open=None
        if index!=target:why='missed'
        elif any(type(v) not in (float,int) or not math.isfinite(v) or v<0 for v in (rms,delay_s)):
            why='invalid'
        elif delay_s>.9000001:why='late'
        elif rms>1.5:why='motion'
        else:why='observed'
        return Check(req,target,approved,why=='observed',why)
