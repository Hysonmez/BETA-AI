"""Native camera and synchronized YOLO evidence, side by side."""
import time
from threading import Thread

import gi
import numpy as np
gi.require_version("Gtk","3.0")
gi.require_version("Gdk","3.0")
gi.require_version("GdkPixbuf","2.0")
from gi.repository import Gdk, GdkPixbuf, GLib, Gtk, Pango

from youthx.inspection import _regions, _mean_along
from youthx.review import PreviewDetector, caption

CSS = b"""
window.live {background: #101419;}
.live label {color:#edf1f4; font: 15px Sans;}
.live .brand {font-size:22px; font-weight:bold;}
.live .small {font-size:14px; color:#aebdc8;}
.live .green {color:#5de2b2; font-weight:bold;}
.live .orange {color:#ffbf64; font-weight:bold;}
.live .red {color:#ff786c; font-weight:bold;}
.live .tile {background:#1c232b; border:1px solid #2a353e; border-radius:10px; padding:12px;}
.live button {background:#2d3946; border:0; color:white; padding:7px 16px; border-radius:6px;}
.live button label {font-weight:bold;}
.live button:hover {background:#43576a;}
.live button.stop {background:#b23430;}
.live button:disabled {opacity:0.45;}
"""
W,H = 432,444


def label(value,style="",limit=None):
    widget = Gtk.Label(label=value,xalign=0)
    if style:
        widget.get_style_context().add_class(style)
    if limit:
        widget.set_ellipsize(Pango.EllipsizeMode.END)
        widget.set_max_width_chars(limit)
    return widget


def change(widget,value):
    if widget.get_text()!=value:
        widget.set_text(value)


def hints(area,uncertain=False):
    # Cheap local brightness differences, never a class score or stop signal.
    a = area[::2,::2,1].astype(np.float32)
    avg = _mean_along(_mean_along(a,10,0),10,1)
    diff = np.minimum(avg-a,np.median(a[::3,::3])-a)
    if uncertain and np.median(a[::3,::3])<90:
        return []
    found = _regions(diff>24,diff,42) if uncertain else _regions(diff>14,diff,22)
    return [(2*b.left,2*b.top,2*b.right,2*b.bottom,"")
            for b in sorted(found,key=lambda b:-b.contrast)
            if (b.right-b.left)*(b.bottom-b.top)<a.size*.4
            and (not uncertain or (min(b.left,b.top)>0 and
                 b.right<a.shape[1] and b.bottom<a.shape[0]))][:6]


class View:
    def __init__(self,root,roi,title,tone,*,generic=False):
        self.roi = roi
        self.generic = generic
        self.key = self.image = None
        self.boxes = ()
        card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=9)
        card.get_style_context().add_class("tile")
        root.pack_start(card,True,True,0)
        head = Gtk.Box(spacing=10)
        head.pack_start(label(title,tone),True,True,0)
        self.age = label("","small")
        head.pack_end(self.age,False,False,0)
        card.pack_start(head,False,False,0)
        self.canvas = Gtk.DrawingArea()
        self.canvas.set_size_request(W,H)
        self.canvas.set_halign(Gtk.Align.CENTER)
        self.canvas.set_valign(Gtk.Align.CENTER)
        self.canvas.connect("draw",self.draw)
        card.pack_start(self.canvas,True,True,0)
        self.detail = label("Kamera bekleniyor","",45)
        card.pack_end(self.detail,False,False,0)

    def display(self,frame,hits=(),locate=False):
        key = (frame.number if frame else None,tuple(hits),locate)
        if self.key==key:
            return
        self.key = key
        self.image = None
        self.boxes = []
        if frame:
            x,y,w,h = self.roi
            area = frame.pixels[y:y+h,x:x+w]
            self.image = GdkPixbuf.Pixbuf.new_from_bytes(
                GLib.Bytes.new(area.tobytes()),GdkPixbuf.Colorspace.RGB,False,8,w,h,w*3
            ).scale_simple(W,H,GdkPixbuf.InterpType.NEAREST)
            if locate:
                self.boxes = hints(area,frame.surface!="fabric")
            for hit in hits:
                b = hit.region
                self.boxes.append((b.left-x,b.top-y,b.right-x,b.bottom-y,"HATA" if self.generic else caption(hit)))
        self.canvas.queue_draw()

    def draw(self,widget,cr):
        cr.set_source_rgb(.04,.06,.08)
        cr.paint()
        if self.image is None:
            cr.set_source_rgb(.70,.76,.81)
            cr.set_font_size(17)
            cr.move_to(117,H/2)
            cr.show_text("Kare bekleniyor…")
            return True
        Gdk.cairo_set_source_pixbuf(cr,self.image,0,0)
        cr.paint()
        _,_,w,h = self.roi
        tags = []
        cr.select_font_face("Sans",0,1)
        cr.set_font_size(17)
        for l,t,r,b,text in self.boxes:
            x,y = round(l*W/w),round(t*H/h)
            width,height = round((r-l)*W/w),round((b-t)*H/h)
            cr.rectangle(x,y,width,height)
            cr.set_line_width(5)
            cr.set_source_rgba(0,0,0,.68)
            cr.stroke_preserve()
            cr.set_line_width(3)
            cr.set_source_rgb(1,.24,.17) if text else cr.set_source_rgb(1,.74,.18)
            cr.stroke()
            if text:
                tw = int(cr.text_extents(text)[4])+18
                tx = max(0,min(W-tw,x))
                choices = [y-28,y+2,y+height+2,y+height-28,*range(0,H-27,29)]
                ty = next((p for p in choices if 0<=p<=H-27 and
                           not any(abs(p-ay)<28 and ax<tx+tw and tx<ax+aw for ax,ay,aw,_ in tags)),0)
                tags.append((tx,ty,tw,text))
        for tx,ty,tw,text in tags:
            cr.rectangle(tx,ty,tw,27)
            cr.set_source_rgb(.70,.07,.05)
            cr.fill()
            cr.set_source_rgb(1,1,1)
            cr.move_to(tx+9,ty+20)
            cr.show_text(text)
        return True


class LivePanel:
    def __init__(self,args,station,worker,closing,preview):
        self.station,self.closing,self.args = station,closing,args
        self.exit_code = 0
        self.auto_start = args.auto_start
        self.start_time = time.monotonic()
        self.next_report = self.next_tick = 0
        self.last_status = self.held = self.shown = None
        self.preview = PreviewDetector(preview,station,closing)
        self.inference = Thread(target=self.preview.run,name="YOLO-live",daemon=True)
        self.window = Gtk.Window(title="YouthX · Kumaş denetimi")
        self.window.set_position(Gtk.WindowPosition.CENTER)
        self.window.get_style_context().add_class("live")
        self.window.set_border_width(18)
        self.window.connect("delete-event",self.close)
        css = Gtk.CssProvider()
        css.load_from_data(CSS)
        Gtk.StyleContext.add_provider_for_screen(Gdk.Screen.get_default(),css,600)
        root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=14)
        self.window.add(root)
        header = Gtk.Box(spacing=18)
        header.pack_start(label("YouthX   /   Kumaş denetimi","brand"),True,True,0)
        self.status = label("Bağlanıyor")
        header.pack_end(self.status,False,False,0)
        root.pack_start(header,False,False,0)
        row = Gtk.Box(spacing=14,homogeneous=True)
        self.live = View(row,station.roi,"●   CANLI","green")
        self.result = View(row,station.roi,"MODEL SONUCU","orange",
                           generic=getattr(args, "generic_defects", False))
        root.pack_start(row,True,True,0)
        bar = Gtk.Box(spacing=10)
        bar.pack_start(label("IMX477  →  Gemstone O1", "small"), True, True, 0)
        self.freeze = Gtk.ToggleButton(label="Sonucu tut")
        self.freeze.connect("toggled",self.toggle)
        bar.pack_start(self.freeze,False,False,0)
        self.control = Gtk.Button(label="Denetimi başlat")
        self.control.connect("clicked",self.command)
        bar.pack_end(self.control,False,False,0)
        root.pack_end(bar,False,False,0)
        self.window.show_all()
        for view in (self.live,self.result):
            view.canvas.get_window().ensure_native()
        worker.start()
        self.inference.start()
        GLib.timeout_add(33,self.refresh)

    def toggle(self,button):
        self.held = self.shown if button.get_active() else None
        button.set_label("Devam et" if self.held else "Sonucu tut")

    def close(self,*_):
        self.closing.set()
        self.window.hide()
        Gtk.main_quit()
        return True

    def command(self,button):
        try:
            self.station.command(self.action)
        except ValueError as exc:
            print(exc,flush=True)

    def refresh(self):
        s = self.station.snapshot()
        now = time.monotonic()
        frame = s["live"] if s["fresh"] else None
        status = s["status"]
        if self.auto_start and status=="ready":
            self.auto_start = False
            try:
                self.station.command("start")
            except ValueError:
                self.auto_start = True
            return True
        self.live.display(frame,locate=bool(frame and (frame.alarm or frame.surface=="unknown")))
        if status==self.last_status and now<self.next_tick:
            return True
        self.next_tick = now+.12
        self.last_status = status
        if status=="stop":
            defect_stop = s["evidence"] is not None and s["evidence"].alarm
            msg,tone = ("HATA" if self.result.generic and defect_stop else "DURDUR  ·  "+s["reason"]),"red"
        elif not frame:
            msg,tone = s["fault"] or "Kamera bekleniyor","orange"
        elif frame.surface!="fabric":
            msg,tone = "Kumaş doğrulanmadı  ·  Önizleme","orange"
        elif frame.alarm:
            msg,tone = ("HATA" if self.result.generic else "Kusur adayı  ·  Kontrol et"),"red"
        else:
            msg,tone = ("Denetimde" if status=="run" else "Temiz kare"),"green"
        change(self.status,msg)
        style = self.status.get_style_context()
        for name in ("red","green","orange"):
            if name!=tone and style.has_class(name):
                style.remove_class(name)
        if not style.has_class(tone):
            style.add_class(tone)
        change(self.live.age,f"{s['fps']:.0f} FPS" if frame else "Bağlantı yok")
        change(self.live.detail, "Sarı kutu  ·  Kontrast farkı" if self.live.boxes else
               "Kusur adayı  ·  Konum belirsiz" if frame and frame.alarm else
               "Kumaşı düz tutup alanı doldurun" if not frame or frame.surface!="fabric" else
               "Kumaş algılandı")
        if (status=="stop" or not frame) and self.freeze.get_active():
            self.freeze.set_active(False)
        review = s["review"]
        latest = self.preview.result
        result = review or self.held or (latest if frame else None)
        if review and not review.done and latest and latest.frame is review.frame:
            result = latest
        if result and not review and not self.held and now-result.frame.captured>3:
            result = None
        self.shown = result
        self.freeze.set_sensitive(bool(result and not review and status!="stop"))
        display = result.frame if result else s["evidence"]
        self.result.display(display,result.hits if result else (),
                            locate=bool(review and not review.done and not result.hits))
        age = now-display.captured if display else 0
        kind = "Duruş" if review else "Sabit" if self.held else "Kare"
        change(self.result.age,f"{kind} #{display.number}  ·  {age:.1f} sn önce" if display else "")
        if not result:
            detail = "İnceleniyor…" if frame and status!="stop" else "Sonuç bekleniyor"
        elif review and not review.done and not result.hits:
            detail = "Duruş karesi ayrıntılı inceleniyor…"
        elif result.hits:
            detail = "HATA" if self.result.generic else f"{len(result.hits)} kutu  ·  % model güven puanı"
        elif result.text.startswith(("Model hatası","İnceleme başarısız")):
            detail = "İnceleme başarısız"
        else:
            detail = "Kutu bulunamadı"
        if display and display.surface!="fabric":
            detail += "  ·  Yüzey belirsiz"
        change(self.result.detail,detail)
        self.action,button = {"stop":("reset","Duruşu onayla"),"run":("stop","Duruş bildir")}.get(
            status,("start","Denetimi başlat"))
        if self.control.get_label()!=button:
            self.control.set_label(button)
        self.control.set_sensitive(status=="run" or s["ready"])
        if now>=self.next_report:
            self.next_report = now+5
            print(f"Panel {status} #{frame.number if frame else 0} {s['fps']} FPS {msg} | {detail}",flush=True)
        if self.args.check_frames:
            if frame and frame.number>=self.args.check_frames and result:
                self.close()
                return False
            if now-self.start_time>20:
                self.exit_code = 1
                self.close()
                return False
        return True


class PairPanel:
    """A visual inspection aid. Only the two independent model decisions are shown."""
    def __init__(self,args,station,worker,closing):
        from youthx.pair import PairDetector
        self.station,self.closing,self.args = station,closing,args
        self.exit_code = 0
        self.started = self.report = time.monotonic()
        self.held = self.shown = None
        self.generic = getattr(args, "generic_defects", False)
        self.preview = PairDetector(args.models/"dual",station,closing,generic=self.generic)
        self.inference = Thread(target=self.preview.run,name="Delik-Boya",daemon=True)
        self.window = Gtk.Window(title="YouthX · Kumaş denetimi" if self.generic else "YouthX · Delik ve boya")
        self.window.set_position(Gtk.WindowPosition.CENTER)
        self.window.get_style_context().add_class("live")
        self.window.set_border_width(18)
        self.window.connect("delete-event",self.close)
        css = Gtk.CssProvider()
        css.load_from_data(CSS+b"""
        .live .verdict {font-size:22px; font-weight:bold; border-radius:8px; padding:14px; color:#c9d3dc; background:#1c232b;}
        .live .verdict.yes {color:#ffada1; background:#4c2021;}
        .live .verdict.no {color:#98edc8; background:#14382f;}
        """)
        Gtk.StyleContext.add_provider_for_screen(Gdk.Screen.get_default(),css,600)
        root=Gtk.Box(orientation=Gtk.Orientation.VERTICAL,spacing=12)
        self.window.add(root)
        header=Gtk.Box(spacing=12)
        header.pack_start(label("YouthX   /   Kumaş kontrolü","brand"),True,True,0)
        self.freeze=Gtk.ToggleButton(label="Sonucu tut")
        self.freeze.set_sensitive(False)
        self.freeze.connect("toggled",self.toggle)
        header.pack_end(self.freeze,False,False,0)
        self.status=label("Başlatılıyor")
        header.pack_end(self.status,False,False,8)
        root.pack_start(header,False,False,0)
        row=Gtk.Box(spacing=14,homogeneous=True)
        self.live=View(row,station.roi,"●   CANLI","green")
        self.result=View(row,station.roi,"İNCELENEN KARE","orange",generic=self.generic)
        root.pack_start(row,True,True,0)
        bar=Gtk.Box(spacing=14,homogeneous=True)
        self.labels=[]
        for name in (("Hata",) if self.generic else ("Delik","Boya")):
            item=label(name+"   —","verdict")
            item.set_xalign(.5)
            bar.pack_start(item,True,True,0)
            self.labels.append(item)
        root.pack_end(bar,False,False,0)
        change(self.live.detail, "IMX477  →  Gemstone O1")
        self.window.show_all()
        for view in (self.live,self.result):
            view.canvas.get_window().ensure_native()
        worker.start()
        self.inference.start()
        GLib.timeout_add(33,self.refresh)

    def close(self,*_):
        self.closing.set()
        self.window.hide()
        Gtk.main_quit()
        return True

    def toggle(self,button):
        self.held=self.shown if button.get_active() else None
        button.set_label("Devam et" if self.held else "Sonucu tut")

    def refresh(self):
        s=self.station.snapshot()
        now=time.monotonic()
        frame=s["live"] if s["fresh"] else None
        self.live.display(frame)
        if not frame and self.held:
            self.freeze.set_active(False)
        d=self.held or (self.preview.result if frame else None)
        if d and not self.held and now-d.frame.captured>3.5:
            d=None
        change(self.live.age,f"{s['fps']:.0f} FPS" if frame else "Kamera bekleniyor")
        if d:
            age=now-d.frame.captured
            tag="Sabit" if self.held else "Kare"
            change(self.result.age,f"{tag} #{d.frame.number}  ·  {age:.1f} sn önce")
        else:
            change(self.result.age,"")
        if d is not self.shown or not d:
            self.shown=d
            ok=bool(d and not d.error)
            self.freeze.set_sensitive(ok)
            self.result.display(d.frame if d else None,d.hits if ok else ())
            if ok:
                if self.generic:
                    message = "HATA" if d.hits else "Hata bulunamadı"
                else:
                    message = "DURDUR" if any(d.flags) else "Delik ve boya görülmedi"
                if d.frame.surface=="unknown":
                    message+="  ·  Yüzeyi kontrol et"
                detail="Kutu yaklaşık konumu gösterir" if d.hits else ""
            else:
                message=d.error if d else "İnceleniyor…" if frame else "Kamera bekleniyor"
                detail="Kumaşı düz tutup kadrajı doldurun"
            change(self.status,message)
            change(self.result.detail,detail)
            names = ("HATA",) if self.generic else ("DELİK","BOYA")
            flags = (bool(d.hits),) if self.generic and ok else d.flags if ok else ()
            for i,(name,item) in enumerate(zip(names,self.labels)):
                style=item.get_style_context()
                for tone in ("yes","no"):
                    if style.has_class(tone):
                        style.remove_class(tone)
                verdict="—"
                if ok:
                    style.add_class("yes" if flags[i] else "no")
                    verdict="VAR" if flags[i] else "YOK"
                change(item, ("HATA" if ok and flags[0] else "") if self.generic else f"{name}    {verdict}")
        if now>=self.report:
            self.report=now+5
            print(f"Canlı #{frame.number if frame else 0} {s['fps']} FPS {self.status.get_text()}",flush=True)
        if self.args.check_frames:
            if frame and frame.number>=self.args.check_frames and d and not d.error:
                self.close()
                return False
            if now-self.started>20:
                self.exit_code=1
                self.close()
                return False
        return True
