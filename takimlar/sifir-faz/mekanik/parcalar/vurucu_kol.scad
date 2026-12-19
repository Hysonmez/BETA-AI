// Vurucu kol (1 adet; flex_t = 1.2 / 1.6 / 2.0 varyantları). SG90 horn'una 2 vidayla bağlanır.
// Kol çerçevesi: mil ekseni orijinde, kol +X boyunca, kalınlık Z; bilye +Y tarafında açıkta.
// Son flex_len kısmı ince yaprak yay: servo, bilye panele hammer_stop_gap kala durur; uç esneyip vurur.
// Baskı: yatık (Z = kalınlık); yaprak yay katmanları boyuna uzanır.
include <../lib.scad>

ft = flex_t;

module vurucu_kol(t = ft) {
    x_hold0 = arm_len - ball_hold_len / 2;
    x_flex0 = x_hold0 - flex_len;
    difference() {
        union() {
            translate([0, 0, -arm_th / 2]) cylinder(d = arm_hub_d, h = arm_th, $fn = fn_fine);
            box([0, -arm_h / 2, -arm_th / 2], [x_flex0 + eps, arm_h / 2, arm_th / 2]);
            box([x_flex0, -t / 2, -flex_w / 2], [x_hold0 + eps, t / 2, flex_w / 2]);
            box([x_hold0, -ball_hold_back, -arm_th / 2], [x_hold0 + ball_hold_len, ball_hold_front, arm_th / 2]);
        }
        translate([arm_len, 0, 0]) sphere(d = ball_d + tol_ball, $fn = fn_fine);
        translate([0, 0, -arm_th / 2 - eps]) cylinder(d = horn_center_d, h = arm_th + 2 * eps, $fn = fn_coarse);
        for (r = [horn_hole_r1, horn_hole_r2]) translate([r, 0, -arm_th / 2 - eps]) cylinder(d = horn_screw_d, h = arm_th + 2 * eps, $fn = fn_coarse);
    }
}
module print_vurucu_kol(t = ft) { translate([0, 0, arm_th / 2]) vurucu_kol(t); }
print_vurucu_kol();
