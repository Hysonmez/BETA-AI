"""Additional causal evidence for oscillating and intermittent filling."""
from statistics import median


def window(q, now, seconds):
    """Return oldest sample first. Reject large gaps even with dense bursts."""
    result = []
    previous = now
    for t, level in reversed(q):
        if now-t > seconds:
            break
        if previous-t > .65:
            return []
        previous = t
        result.append((t, level))
    result.reverse()
    return result


def swell(q, now):
    """Require repeated excursions and a consistent change in block averages."""
    trace = window(q, now, 12)
    if len(trace) < 30 or now-trace[0][0] < 11.5:
        return None
    bins = [[] for _ in range(6)]
    peak = trace[0][1]
    dips = 0
    declining = False
    for t, value in trace:
        bins[min(5, int((now-t)/2))].append(value)
        if declining:
            peak = min(value, peak)
            if value-peak >= .24:
                declining, peak = False, value
        else:
            peak = max(value, peak)
            if peak-value >= .24:
                dips += 1
                declining, peak = True, value
    if dips < 3 or min(map(len,bins)) < 4:
        return None
    means = [sum(g)/len(g) for g in bins]
    slopes = [(means[i]-means[i+2])/4 for i in range(4)]
    rate = median(slopes)
    if rate < .08 or min(slopes) < .45*rate or max(slopes) > 1.65*rate:
        return None
    # Each mean is about one second behind its block's right endpoint.
    center = median(m+rate*(2*i+1) for i,m in enumerate(means))
    if abs(means[0]+rate-center) > .3:
        return None
    return rate, max(.12*rate, max(abs(s-rate) for s in slopes)), center


def pulses(q, now, limit):
    """Estimate only the next fill from at least three similar completed rises."""
    trace = window(q, now, 55)
    if len(trace) < 40 or now-trace[0][0] < 15:
        return None
    # Average out small variations. Distinguish short rises from long ramps.
    cells = {}
    for t,z in trace:
        cells.setdefault(int((now-t)*2 + 1e-7), []).append(z)
    means = [(now-k*.5, median(v)) for k,v in cells.items()]
    bursts = []
    for (s,a),(t,b) in zip(means, means[1:]):
        if b-a < -.14:
            bursts.clear()
        if b-a < .06:
            continue
        if bursts and s-bursts[-1][1] < 1.:
            bursts[-1][1], bursts[-1][3] = t,b
        else:
            bursts.append([s,t,a,b])
    complete = [b for b in bursts if b[3]-b[2] >= .35 and now-b[1] >= 1.]
    if len(complete) < 3:
        return None
    a,b,c = complete[-3:]
    # The last bin of an incline can still be moving. Measure the plateau
    # from settled samples available now, before estimating the next rise.
    for burst in (a,b,c):
        end = burst[1]
        burst[3] = median(z for stamp,z in means if end <= stamp <= end+1.5)
    periods = (b[1]-a[1], c[1]-b[1])
    cycle = median(periods)
    steps = (b[3]-a[3], c[3]-b[3])
    gain = median(steps)
    if (not 4 <= cycle <= 20 or abs(periods[0]-periods[1]) > .18*cycle
            or min(steps) < .35 or abs(steps[0]-steps[1]) > .25*gain):
        return None
    for start,end,low,high in (a,b,c):
        if not .5 <= end-start <= .65*cycle or abs(high-low-gain) > .25*gain:
            return None
    remaining = limit-c[3]
    # Allow up to 0.15 cm of level error in the *forecast* only.
    # The measured threshold in Tracker remains strict.
    if not 0 < remaining <= gain + min(.15, .2*gain) or trace[-1][1] < c[3]-.1:
        return None
    duration = median(end-start for start,end,_,_ in (a,b,c))
    eta = cycle-(now-c[1])-duration*max(0.,1-remaining/gain)
    # Don't refresh a countdown past a missed cycle.
    if not 0 < eta <= 15 or (now-c[1] > cycle-duration+.8 and trace[-1][1] <= c[3]+.06):
        return None
    return gain/cycle, eta, max(1., abs(periods[0]-periods[1]))
