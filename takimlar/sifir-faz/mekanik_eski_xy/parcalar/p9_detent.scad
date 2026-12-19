// P9 – Detent tırnağı (2 adet: sağ Y-kızağı rafında ve P4'ün +Y yüzünde). det_t = 1.2 / 1.6 / 2.0 varyant.
// PETG yaprak yay (det_len × det_t × det_w), ucunda Ø det_nose_d yuvarlak burun. Burun cetvel çentiğine
// det_preload ön yükle basar. Taban 2 × M3 (kılavuzlu) ile vidalanır.
// Tırnak çerçevesi: yay +X boyunca, kalınlık Y∈[0, t], en Z∈[0, w]; taban montaj yüzü y = det_base_t, burun −Y.
// Baskı: yan yatık (Z = en): katmanlar yay boyunca uzanır, burun dikey silindir.
include <../lib.scad>

dt = det_t;

module p9(t = dt) {
    difference() {
        union() {
            box([-det_base_len, 0, 0], [eps, det_base_t, det_w]);
            box([0, 0, 0], [det_len, t, det_w]);
            translate([det_nose_cx, det_nose_d / 2 - det_nose_proj, 0]) cylinder(d = det_nose_d, h = det_w, $fn = fn_coarse);
        }
        for (lx = det_holes_lx) translate([lx, -eps, det_w / 2]) rotate([-90, 0, 0]) cylinder(d = m3_tap_d, h = det_base_t + 2 * eps, $fn = fn_coarse);
    }
}
module print_p9(t = dt) { p9(t); }
print_p9();
