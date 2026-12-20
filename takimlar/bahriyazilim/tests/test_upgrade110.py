"""Decision parity, contact with real recordings and the release boundary."""
import unittest
from unittest.mock import Mock
import numpy as np
from src.upgrade110 import Team,Delivery,blocks,extend
from src.realtime110 import Realtime,Delivery as Timely
from src.pipeline110 import Delivery as Joined
from training.replay110 import cases,signals,verify
from training.continuous110 import continuous

class Upgrade(unittest.TestCase):
    def test_lock(self):self.assertEqual(len(verify()),64)

    def test_margin_veto(self):
        r=dict(mix=1.30,q=1.,veto=1,base_yes=0)
        blocks(r,1.20,1.35)
        self.assertEqual(r['decision'],'temkinli')
        r['veto']=0
        blocks(r,1.20,1.35)
        self.assertEqual(r['decision'],'oner')
        r['q']=2.
        blocks(r,1.20,1.35)
        self.assertEqual(r['decision'],'temkinli')

    def test_entry_and_bound(self):
        original=dict(decision='temkinli',veto=0,wave=1.3,hf_mu=1.2,hf_prob=.7)
        net=Mock()
        net.infer.return_value=dict(mu=1.01,upper=1.35,prob=.91)
        x=np.zeros((200,6))
        x[:,0]=np.repeat([5.]*16+[4.,3.,1.6,1.25],10)
        for changes in ({'veto':1},{'wave':1.501},{'hf_mu':1.501},{'hf_prob':.499}):
            d={**original,**changes}
            extend(d,x,net)
            self.assertEqual(d['decision'],'temkinli')
        net.infer.assert_not_called()
        d=original.copy()
        extend(d,x,net)
        self.assertEqual(d['decision'],'oner')
        for previous,upper in [(1.5,1.35),(1.49,1.35),(1.6,1.501)]:
            d=original.copy()
            x[-20:-10,0]=previous
            net.infer.return_value.update(upper=upper)
            extend(d,x,net)
            self.assertEqual(d['decision'],'temkinli')
            self.assertEqual(d['watch'],1)

    def test_disconnect_and_fault(self):
        k,ix,t,x=next(continuous())
        app=Delivery(clock_ns=lambda:int(t[-1]))
        app.push_imu(0,t[9],x[:10],False)
        self.assertEqual(app.push_samples(1,t[19],x[10:20,:3],False)['state'],'reset')
        for sample in (np.zeros((9,6)),np.full((10,6),np.nan),np.full((10,6),3000)):
            self.assertEqual(app.push_imu(0,t[9],sample,False)['state'],'reset')
        self.assertFalse(app.imu)

    def test_no_changes_without_full_evidence(self):
        a=Team()
        k,ix,g,y,t=next(cases('prior'))
        raw,six=signals('prior',k,ix,g,y,t)
        with self.assertRaises(ValueError):
            a.step(g[0,:20],0,raw[0][0,:80],six[1,:200])
        self.assertFalse(a.active)
        a.step(g[0,:20],0,raw[0][0,:80],six[0,:200])
        with self.assertRaises(ValueError):a.step(g[0,1:21],1,raw[0][0,10:90])
        self.assertFalse(a.active)

    def test_unavailable_until_closed(self):
        k,ix,g,y,t=next(cases('external'))
        a=Team()
        for j in range(9):
            a.step(g[0,j:j+20],j)
            self.assertEqual(len(a.unc.res),0)
            if all(a.decisions):break
        slots=[x['slot'] for x in a.decisions]
        a.finish(y[0,slots],t[0,slots])
        self.assertEqual(len(a.unc.res),1)

    def test_realtime_parity(self):
        reference,live=Team(),Realtime()
        for group in ('prior','seen','holdout','external'):
            for k,ix,g,y,t in cases(group):
                raw,six=signals(group,k,ix,g,y,t)
                n=len(ix) if group=='prior' else min(42,len(ix))
                reference.reset()
                live.reset()
                for i in range(n):
                    if i and ix[i]-ix[i-1]!=50:
                        reference.reset()
                        live.reset()
                    for j in range(9):
                        h=raw[0][i,j*10:j*10+80] if raw else None
                        v=six[i,j*10:j*10+200] if six is not None else None
                        a,b=[net.step(g[i,j:j+20],j,h,v) for net in (reference,live)]
                        for fld in ('state','decision','slot','reason','watch'):
                            self.assertEqual(a.get(fld),b.get(fld))
                        if a['state']=='selected':
                            self.assertAlmostEqual(a['upper'],b['upper'],places=9)
                        if all(reference.decisions):break
                    slots=[x['slot'] for x in reference.decisions]
                    self.assertEqual(slots,[x['slot'] for x in live.decisions])
                    for net in (reference,live):net.finish(y[i,slots],t[i,slots])
                    np.testing.assert_allclose(live.unc.res,reference.unc.res,atol=1e-9)

    def test_delivery_clock(self):
        key,ix,t,x=next(continuous())
        now=[0]
        with Timely(clock_ns=lambda:now[0]) as app:
            for j in range(570):
                now[0]=int(t[10*j+9])
                r=app.push_imu(j,now[0],x[10*j:10*j+10],j in ix)
            self.assertEqual(r['decision'],'oner')
            now[0]=r['release_by_ns']+1
            self.assertFalse(app.take(r))
            self.assertFalse(app.take(r))
        self.assertIsNone(app.slot.current)

    def test_no_future(self):
        k,ix,g,y,t=next(cases('prior'))
        raw,six=signals('prior',k,ix,g,y,t)
        i=list(ix).index(569)
        a=six[i].copy()
        b=a.copy()
        b[200:]=100.
        first=Team().step(g[i,:20],0,six=a[:200])
        second=Team().step(g[i,:20],0,six=b[:200])
        self.assertEqual(first,second)
        self.assertEqual(first['reason'],7)

    def test_pipeline_reproduces_all_173(self):
        ref=Delivery
        now=[0]
        stamp=lambda:now[0]
        serial=ref(clock_ns=stamp)
        with Joined(clock_ns=stamp) as pipe:
            checked=positive=0
            for k,ix,t,x in continuous():
                serial.reset()
                pipe.reset()
                starts=set(ix.tolist())
                for i,end in enumerate(t[9::10]):
                    now[0]=int(end)
                    r,s=[a.push_imu(i,now[0],x[i*10:(i+1)*10],i in starts)
                         for a in (serial,pipe)]
                    for field in ('state','slot','decision','reason','release_by_ns','target_seq'):
                        self.assertEqual(r.get(field),s.get(field))
                    if s['state']=='selected':
                        checked+=1
                        self.assertAlmostEqual(r['estimate'],s['estimate'],places=8)
                    if s.get('decision')=='oner':
                        positive+=1
                        self.assertTrue(pipe.take(s))
                        self.assertFalse(pipe.take(s))
                np.testing.assert_allclose(serial.team.unc.res,pipe.team.unc.res,atol=1e-8)
        self.assertEqual((checked,positive),(173,2))

    def test_pipeline_resets(self):
        with Joined(clock_ns=lambda:10**10) as app:
            block=np.arange(60).reshape(10,6)/8
            for i in range(4):
                e=app.push_imu(i,100000000*i,block,False)
            self.assertEqual(e['reason'],'repeated_block')
            self.assertEqual(app.push_imu(0,0,np.full((10,6),np.inf))['state'],'reset')
            self.assertEqual(app.push(0,0,block[0,:3],0.)['reason'],'mixed')
            self.assertFalse(app.imu)
            for i in range(8):
                x=block.copy()
                x[:,:3]=0.
                x[0,0]=i
                app.push_imu(i,100000000*i,x,False)
            self.assertEqual(app.push_imu(10,1000000000,block)['reason'],'discontinuity')
        with self.assertRaises(RuntimeError):app.push_imu(0,0,block)
