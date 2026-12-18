"""Local photometric comparison for ambiguous dark bands only."""
import numpy as np

def shadow_fit(b,c,x):
    """Test a centred penumbra against a displaced, smooth interface.

    b holds the RGB neighbourhoods of usable strips, c the peak rows and
    x the strip numbers. Estimate tilt from integrated light per column.
    The two fits share baseline, tilt refinement and a dark Gaussian ridge.
    Only the smooth interface allows a separate centre of refraction.
    """
    v=b.mean(-1).transpose(0,2,1).reshape(-1,33)
    xn=x[:,None]*16+np.arange(16)
    xn=xn.flatten()
    xn=(xn-xn.mean())/80
    y=np.repeat(c,16)
    y=y-y.mean()
    h=v[:,:7].mean(1);l=v[:,-7:].mean(1)
    loss=(h-l).mean()
    if loss<3.:
        return False
    height=y+((v[:,7:26]-l[:,None]).sum(1)-9.5*(h-l))/loss
    slope=(xn@height)/(xn@xn)
    dt=np.arange(-7,8)+y[:,None]-slope*xn[:,None]
    # interpolate baseline trend from flat regions
    du=(np.arange(7)-3)
    trend=((v[:,:7]+v[:,-7:])@du).mean()/56
    loss+=26*trend
    if loss<3.:
        return False
    light=(v[:,9:24]-h[:,None]-trend*(np.arange(-7,8)+13)).flatten()
    d=dt.flatten()
    xcol=np.repeat(xn,15)
    hi=b[:,:5].mean((0,1,2));lo=b[:,-5:].mean((0,1,2))
    hue=hi-lo; hue-=hue.mean()
    f=(hi-b.mean((0,2)))@hue/(hue@hue+.001)
    center=7.5-np.sum(f[9:24].clip(0,1))
    # seed at centroid after removal of hue contribution
    resid=-(v[:,9:24]-h[:,None]).mean(0)-loss*f[9:24]
    dep=np.maximum(resid-2,0)
    ridge=dep@np.arange(-7,8)/max(dep.sum(),1)
    peak=max(5,dep.max())

    # Fit centered penumbra and compare with a smooth, freely displaced edge.
    def solve(shadow,width):
        a=center if shadow else ridge
        s=0.
        r=1.3
        amp=peak
        offset=0. if shadow else center-ridge
        best=1e9
        # Bounded, damped Gauss-Newton steps. Keep the best residual.
        for j in range(8):
            t=d-a-s*xcol
            k=t/r
            g=np.exp(-.5*k*k)
            if shadow:
                u=t/width
                transition=np.clip(u+.5,0,1)
                m=(abs(u)<.5)*(loss/width)
            else:
                u=(t-offset)/width
                transition=.5+.5*np.tanh(u)
                m=2*loss*transition*(1-transition)/width
            res=light+loss*transition+amp*g
            mse=res@res/len(res)
            best=min(best,mse)
            da=m-amp*g*k/r
            J=[da,xcol*da,-amp*g*k*k/r,-g,m*u]
            if not shadow:J.append(m)
            J=np.array(J)
            step=np.linalg.solve(J@J.T+np.eye(len(J))*.01,J@res)
            a+=np.clip(step[0],-.7,.7)
            s+=np.clip(step[1],-.5,.5)
            r=np.clip(r+step[2],.4,3.5)
            amp=np.clip(amp+step[3],3,80)
            width=np.clip(width+step[4],.3,9)
            if not shadow:
                offset=np.clip(offset+step[5],-3.,3.)
        return best
    dark=min(solve(True,1.2),solve(True,2.5),solve(True,4.5))
    water=min(solve(False,.35),solve(False,.85),solve(False,1.5))
    if dark <= water:
        return True
    # Break near ties only with independent evidence of multiplicative
    # attenuation. All channels must lose contrast, with a measurable
    # tint and similar reductions of signal and texture per channel.
    if dark > 1.02*water or np.ptp(hue)<5:
        return False
    above,below=b[:,:7],b[:,-7:]
    scale=below.mean((0,1,2))/np.maximum(above.mean((0,1,2)),1.)
    gradients=np.diff(above,axis=2).std((0,1,2))
    if np.min(gradients)<.25:
        return False
    contrast=np.diff(below,axis=2).std((0,1,2))/gradients
    return bool(np.max(contrast)<.90 and np.max(abs(scale-contrast))<.08
                and scale.argmin()==contrast.argmin())
