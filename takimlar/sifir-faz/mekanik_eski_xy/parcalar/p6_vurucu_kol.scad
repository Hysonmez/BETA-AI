// P6 – Vurucu kol (1 adet; flex_t = 1.2 / 1.6 / 2.0 varyantları). SG90 horn'una 2 vidayla bağlanır.
// Kol çerçevesi: mil ekseni orijinde, kol +X boyunca, kalınlık Z (montajda Y), bilye +Y tarafında açıkta.
// Son flex_len kısmı ince PETG yaprak yay: servo, bilye panele hammer_stop_gap kala durur; uç esneyip vurur.
// Baskı: yatık (Z = kol kalınlığı), yaprak yayın katmanları boyuna uzanır.
include <../lib.scad>

ft = flex_t;   // -D ft=1.2 ile varyant

module p6(t = ft) {
    x_flex0 = arm_len - ball_hold_len / 2 - flex_len;
    x_hold0 = arm_len - ball_hold_len / 2;
    difference() {
        union() {
            // göbek + rijit kol
            translate([0, 0, -arm_th / 2]) cylinder(d = arm_hub_d, h = arm_th, $fn = fn_fine);
            box([0, -arm_h / 2, -arm_th / 2], [x_flex0 + eps, arm_h / 2, arm_th / 2]);
            // yaprak yay
            box([x_flex0, -t / 2, -flex_w / 2], [x_hold0 + eps, t / 2, flex_w / 2]);
            // bilye tutucu (bilyenin −Y yarısını sarar, +Y tarafı açık)
            box([x_hold0, -ball_hold_back, -arm_th / 2], [x_hold0 + ball_hold_len, ball_hold_front, arm_th / 2]);
        }
        translate([arm_len, 0, 0]) sphere(d = ball_d + tol_ball, $fn = fn_fine);
        // horn bağlantısı: orta erişim deliği + 2 vida (kolun +Z yüzü horn'a oturur)
        translate([0, 0, -arm_th / 2 - eps]) cylinder(d = horn_center_d, h = arm_th + 2 * eps, $fn = fn_coarse);
        for (r = [horn_hole_r1, horn_hole_r2]) translate([r, 0, -arm_th / 2 - eps]) cylinder(d = horn_screw_d, h = arm_th + 2 * eps, $fn = fn_coarse);
    }
}
// Kafa çerçevesine yerleştirme: açı = yataydan aşağı (vuruş) ya da yukarı (eksi) derece
module at_arm(down_deg) {
    translate([hammer_shaft_x, 0, hammer_shaft_z]) rotate([0, 180 - down_deg, 0]) rotate([90, 0, 0]) children();
}
module print_p6(t = ft) { translate([0, 0, arm_th / 2]) p6(t); }
print_p6();
