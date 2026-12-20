// P11 – Kablo kelepçesi (2 adet, P4 üstünde) ve Arduino tablası (1 adet, taban levhasının arka sol köşesi).
include <../lib.scad>

part = "kelepce";   // kelepce | tabla

module p11_clamp() {   // kelepçe çerçevesi: merkez x=y=0, alt yüz z=0 (P4 üst yüzüne oturur)
    difference() {
        translate([-clamp_size[0] / 2, -clamp_size[1] / 2, 0]) cube(clamp_size);
        translate([-clamp_channel[0] / 2, -clamp_size[1] / 2 - eps, -eps]) cube([clamp_channel[0], clamp_size[1] + 2 * eps, clamp_channel[1] + eps]);
        for (s = [-1, 1]) translate([s * clamp_hole_dx, 0, -eps]) {
            cylinder(d = m3_hole_d, h = clamp_size[2] + 2 * eps, $fn = fn_coarse);
            translate([0, 0, clamp_size[2] - m3_head_h]) cylinder(d = m3_head_d + tol_screw, h = m3_head_h + 2 * eps, $fn = fn_coarse);
        }
    }
}
module p11_tray() {   // global çerçevede (tabla sol-ön köşesi tray_pos)
    translate([tray_pos[0], tray_pos[1], 0]) difference() {
        union() {
            cube(tray_size);
            for (h = uno_holes) translate([tray_margin + h[0], tray_margin + h[1], 0])
                cylinder(d = tray_standoff[0], h = tray_size[2] + tray_standoff[1], $fn = fn_coarse);
        }
        for (h = uno_holes) translate([tray_margin + h[0], tray_margin + h[1], -eps])
            cylinder(d = m3_tap_d, h = tray_size[2] + tray_standoff[1] + 2 * eps, $fn = fn_coarse);
        // taban vidaları (M4, köşelerde)
        for (i = [0, 1], j = [0, 1]) translate([tray_margin / 2 + i * (tray_size[0] - tray_margin), tray_margin / 2 + j * (tray_size[1] - tray_margin), -eps])
            cylinder(d = m4_hole_d, h = tray_size[2] + 2 * eps, $fn = fn_coarse);
        // 5 V adaptör + servo güç klemensi bölgesi: kablo geçiş penceresi
        translate([tray_size[0] - tray_margin - tray_term_box[0], tray_size[1] / 2 - tray_term_box[1] / 2, -eps])
            cube([tray_term_box[0], tray_term_box[1], tray_size[2] + 2 * eps]);
    }
}
module print_p11() {
    if (part == "kelepce") for (k = [0, 1]) translate([0, k * (clamp_size[1] + print_gap), clamp_size[2]]) rotate([180, 0, 0]) p11_clamp();
    else translate([-tray_pos[0], -tray_pos[1], 0]) p11_tray();
}
print_p11();
