"""Optional local JSON Lines feed. The caller serializes writes under the panel lock."""
import json


def packet(seq, session, source, limit, result, conditional, latched=None):
    state = result['state']
    measured = result['cm'] is not None and state != 'unseen'
    if not measured:
        state = 'unseen'
    return dict(sim_pump=result.get('pompa'), motion=result.get('hareket'),
                forecast=result.get('ongoru') if measured else None, paired=bool(result.get('paired',False)), schema='aqua/1', seq=seq, stream=session, source=source,
                t_s=result['t'], valid=measured, limit_cm=limit,
                level_cm=result['cm'] if measured else None,
                rate_cm_s=result['speed'] if measured else None,
                eta_s=result['eta'] if measured else None, state=state,
                conditional=bool(conditional and state=='near'),
                above=bool(measured and result['cm'] >= limit),
                # True: eşik kilidi açık. Ölçüm kaybında da alıcı alarmı unutmasın.
                latched=None if latched is None else bool(latched))


class Feed:
    def __init__(self, stream):
        self.stream = stream
        self.count = 0

    def write(self, session, source, limit, result, conditional, latched=None):
        message = packet(self.count+1, session, source, limit, result, conditional, latched)
        self.stream.write(json.dumps(message, separators=(',', ':'), allow_nan=False)+'\n')
        self.stream.flush()
        self.count += 1
