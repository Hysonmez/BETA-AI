// P3 – Y-kızağı (2 adet, ayna simetrik). Köprü çerçevesi (global, Y'de bridge_y kaydırılmış).
// Sağ: Y detent tırnağı rafı + NEMA17 yüzü (ileride X motoru). Sol: GT2 avara deliği.
// Baskı: +Y yukarı bakacak şekilde dik (rulman yuvası dikey, X mili yuvaları damla uçlu).
include <../lib.scad>

side = 1;   // 1: sağ (+X), -1: sol

module p3_canon(right) {
    yl = p3_len / 2;
    hx = (p3_in_x + p3_out_x) / 2;
    difference() {
        union() {
            box([p3_low_x[0], -yl, p3_zmin], [p3_low_x[1], yl, p3_up_z[0] + eps]);      // rulman gövdesi
            box([p3_in_x, -yl, p3_up_z[0]], [p3_out_x, yl, p3_up_z[1]]);                // X mili tutucu
            box([p3_in_x + (p3_out_x - p3_in_x - p3_lug[0]) / 2, p3_lug_y0, p3_up_z[0]],
                [p3_in_x + (p3_out_x - p3_in_x + p3_lug[0]) / 2, p3_lug_y0 + p3_lug[1], p3_up_z[0] + p3_lug[2]]);   // X cetveli kulağı
            // tutamak (yarım silindir, boydan boya, kaymaz oluklu)
            translate([hx, -yl, p3_up_z[1] - eps]) rotate([-90, 0, 0]) difference() {
                cylinder(r = p3_handle_r, h = p3_len, $fn = fn_fine);
                translate([-p3_handle_r, -eps, -eps]) cube([2 * p3_handle_r, p3_handle_r + eps, p3_len + 2 * eps]);
                for (k = [1 : p3_knurl_n]) rotate(-k * 180 / (p3_knurl_n + 1))
                    translate([p3_handle_r, 0, -eps]) cylinder(d = p3_knurl_d, h = p3_len + 2 * eps, $fn = hex_fn);
            }
            if (right) box([p3_low_x[1] - eps, -yl, p3_zmin], [yr_xc + det_w / 2 + p3_shelf[0], yl, p3_zmin + p3_shelf[1]]);   // Y tırnağı rafı
        }
        // rulman yuvası: iki LM8UU, ortada durdurma halkası, altta kelepçe yarığı
        translate([y_rod_x, -yl - eps, y_rod_z]) rotate([-90, 0, 0]) cylinder(d = lm_hole_d, h = p3_len + 2 * eps, $fn = fn_fine);
        box([y_rod_x - p3_slit_w / 2, -yl - eps, p3_zmin - eps], [y_rod_x + p3_slit_w / 2, yl + eps, y_rod_z]);
        // yarığı sıkan 2 adet yatay M3 (rulmanların altında)
        for (s = [-1, 1]) translate([p3_low_x[0] - eps, s * p3_ziptie_y, (p3_zmin + y_rod_z - lm_hole_d / 2) / 2]) rotate([0, 90, 0]) {
            cylinder(d = m3_hole_d, h = p3_low_w + 2 * eps, $fn = fn_coarse);
            translate([0, 0, p3_low_w - m3_nut_h + eps]) rotate(90) hex_pocket(m3_nut_af + tol_screw, m3_nut_h + eps);
        }
        // X mili yuvaları + M3 sıkıştırma (üstten)
        for (s = [-1, 1]) {
            translate([p3_in_x - eps, s * x_rod_dy, x_rod_z]) rotate([0, 90, 0]) rotate(-90) tear_cyl(rod_hole_d, x_rod_embed + eps);
            translate([p3_in_x + x_rod_embed / 2, s * x_rod_dy, x_rod_z]) cylinder(d = m3_tap_d, h = p3_up_h, $fn = fn_coarse);
        }
        // X cetveli uç vidası
        translate([xr_x[1] - ruler_end_inset, xr_yc, p3_up_z[0] - eps]) cylinder(d = m3_tap_d, h = p3_lug[2] + 2 * eps, $fn = fn_coarse);
        // GT2 kayış ucu sıkıştırma (ileride Y motoru): üstten yarık + dişler
        translate([p3_in_x + gt2_slot_w, -yl - eps, p3_up_z[1] - gt2_slot_w]) difference() {
            cube([gt2_slot_t, gt2_len + eps, gt2_slot_w + eps]);
            for (k = [0 : gt2_pitch : gt2_len - gt2_pitch]) translate([gt2_slot_t - gt2_tooth, k + eps, -eps]) cube([gt2_tooth + eps, gt2_pitch / 2, gt2_slot_w + 2 * eps]);
        }
        if (right) {
            // Y tırnağı rafı vida delikleri
            for (lx = det_holes_lx) translate([yr_xc, ydet_T[1] + lx, p3_zmin - eps]) cylinder(d = m3_hole_d, h = p3_shelf[1] + 2 * eps, $fn = fn_coarse);
            // NEMA17 deseni (dış yüz)
            for (i = [-1, 1], j = [-1, 1]) translate([p3_out_x + eps, i * nema_pattern / 2, p3_nema_center_z + j * nema_pattern / 2])
                rotate([0, -90, 0]) cylinder(d = m3_tap_d, h = nema_hole_depth + eps, $fn = fn_coarse);
        } else {
            translate([p3_in_x + (x_rod_embed - idler_d) / 2, 0, p3_up_z[0] - eps]) cylinder(d = idler_d, h = p3_up_h + 2 * eps, $fn = fn_coarse);
        }
    }
    // durdurma halkası
    translate([y_rod_x, -lm_gap / 2, y_rod_z]) rotate([-90, 0, 0]) difference() {
        cylinder(d = lm_hole_d + eps, h = lm_gap, $fn = fn_fine);
        translate([0, 0, -eps]) cylinder(d = lm_stop_d, h = lm_gap + 2 * eps, $fn = fn_fine);
        translate([-p3_slit_w / 2, 0, -eps]) cube([p3_slit_w, lm_d, lm_gap + 2 * eps]);
    }
}
module p3(s = side) { if (s > 0) p3_canon(true); else mirror([1, 0, 0]) p3_canon(false); }
module print_p3(s = side) {
    translate([0, 0, p3_len / 2]) rotate([90, 0, 0]) translate([-s * y_rod_x, 0, -y_rod_z]) p3(s);
}
print_p3();
