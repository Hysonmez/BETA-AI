// P1 – Y mili uç bloğu (4 adet: ön-sol, ön-sağ, arka-sol, arka-sağ). Global çerçeve.
// Ön bloklar: NEMA17 montaj yüzü. Arka bloklar: GT2 avara deliği. Sağ bloklar: Y cetveli kulağı.
include <../lib.scad>

variant = "arka_sag";   // on_sol | on_sag | arka_sol | arka_sag  (komut satırından -D ile)

function p1_sx(v) = (v == "on_sag" || v == "arka_sag") ? 1 : -1;
function p1_sy(v) = (v == "arka_sol" || v == "arka_sag") ? 1 : -1;

y_in  = y_rod_len / 2 - p1_socket;          // iç yüz (185)
y_out = y_in + p1_len;                       // dış yüz (215)
top_z = y_rod_z + p1_top_extra;

// +X / +Y çeyreğinde kanonik blok; front=ön blok mu, ear=sağ blok mu
module p1_canon(front, ear) {
    difference() {
        union() {
            box([y_rod_x - p1_col_w / 2, y_in, 0], [y_rod_x + p1_col_w / 2, y_out, top_z]);
            box([y_rod_x - p1_base[0] / 2, y_in, 0], [y_rod_x + p1_base[0] / 2, y_out, p1_base[1]]);
            if (front)
                box([y_rod_x - p1_front_wall[0] / 2, y_out - p1_front_wall[1], 0], [y_rod_x + p1_front_wall[0] / 2, y_out, p1_front_wall_h]);
            if (ear) {
                ex0 = y_rod_x + p1_col_w / 2;
                ey0 = (y_in + y_out) / 2 - p1_ear[1] / 2;
                box([ex0 - eps, ey0, yr_z[0] - p1_ear[2]], [ex0 + p1_ear[0], ey0 + p1_ear[1], yr_z[0]]);
                // 45° destek kaması (desteksiz baskı)
                translate([ex0 - eps, ey0, yr_z[0] - p1_ear[2]]) rotate([90, 0, 0]) mirror([0, 0, 1])
                    linear_extrude(p1_ear[1]) polygon([[0, 0], [p1_ear[0], 0], [0, -p1_ear[0]]]);
            }
        }
        // mil yuvası (Y ekseninde, damla uçlu)
        translate([y_rod_x, y_rod_len / 2, y_rod_z]) rotate([90, 0, 0]) tear_cyl(rod_hole_d, p1_socket + eps);
        // kelepçe yarığı + M3 vida + somun
        box([y_rod_x - p1_slot_w / 2, y_in - eps, y_rod_z], [y_rod_x + p1_slot_w / 2, y_rod_len / 2, top_z + eps]);
        sz = y_rod_z + rod_d / 2 + (top_z - y_rod_z - rod_d / 2) / 2;
        translate([y_rod_x - p1_col_w / 2 - eps, y_in + p1_socket / 2, sz]) rotate([0, 90, 0]) cylinder(d = m3_hole_d, h = p1_col_w + 2 * eps, $fn = fn_coarse);
        translate([y_rod_x + p1_col_w / 2 - m3_nut_h, y_in + p1_socket / 2, sz]) rotate([0, 90, 0]) rotate(90) hex_pocket(m3_nut_af + tol_screw, m3_nut_h + eps);
        // M4 taban vidaları
        for (s = [-1, 1]) translate([y_rod_x + s * p1_m4_dx, (y_in + y_out) / 2, -eps]) cylinder(d = m4_hole_d, h = p1_base[1] + 2 * eps, $fn = fn_coarse);
        if (front) {   // NEMA17: 31 mm kare M3 deseni + merkez göbek girintisi (ileride Y motoru)
            for (i = [-1, 1], j = [-1, 1]) translate([y_rod_x + i * nema_pattern / 2, y_out + eps, nema_center_z + j * nema_pattern / 2])
                rotate([90, 0, 0]) cylinder(d = m3_tap_d, h = p1_front_wall[1] + eps, $fn = fn_coarse);
        } else {       // GT2 avara mili deliği (X ekseninde)
            translate([y_rod_x - p1_col_w / 2 - eps, (y_in + y_out) / 2, idler_z]) rotate([0, 90, 0]) rotate(90)
                tear_cyl(idler_d, p1_col_w + 2 * eps);
        }
        if (ear) translate([yr_xc, sign_y_slot(), yr_z[0] - p1_ear[2] - eps])
            cylinder(d = m3_tap_d, h = p1_ear[2] + 2 * eps, $fn = fn_coarse);
    }
}
function sign_y_slot() = yr_y[1] - ruler_end_inset;

module p1(v = variant) {
    multmatrix([[p1_sx(v), 0, 0, 0], [0, p1_sy(v), 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) p1_canon(p1_sy(v) < 0, p1_sx(v) > 0);
}
module print_p1(v = variant) {   // dik basılır (taban flanşı tablada)
    translate([-p1_sx(v) * y_rod_x, -p1_sy(v) * (y_in + y_out) / 2, 0]) p1(v);
}
print_p1();
