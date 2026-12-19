// P8a – İndeks cetvelleri (X için 2 parça, Y için 2 parça). Her eksende 8 adet 90° V çentik, aralık 35 mm.
// Çentik konumu = hücre merkezi + det_offset (tırnak burnu kafa/köprü merkezinden bu kadar ötede).
// X cetveli: köprünün arka tarafında, çentikler ön (−Y) yüzde, etiketler (A…H) üstte.
// Y cetveli: sağ Y milinin dışında, çentikler üstte, etiketler (1…8) dış (+X) yüzde.
// Kesit 12 × 15 dolu dikdörtgen (I-profil yerine: desteksiz basılır, sarkmaya daha dayanıklı).
// Ortada kırlangıç kuyruklu yarım bindirme + M3; uçlarda ±3 mm ayar yuvaları.
// Cetvel çerçevesi: boy X'te [a, b], kesit y∈[0, w], z∈[0, h]; y=0 yüzü "ön".
include <../lib.scad>

axis  = "x";   // x | y
piece = "a";   // a | b

function r_from(ax) = ax == "x" ? xr_x[0] : yr_y[0];
function r_to(ax)   = ax == "x" ? xr_x[1] : yr_y[1];
function r_split(ax)= ax == "x" ? xr_split : yr_split;
function notch_pos(i) = cell_c[i] + det_offset;

module ruler_full(ax) {
    a = r_from(ax); b = r_to(ax);
    names = ax == "x" ? col_names : row_names;
    difference() {
        union() {
            box([a, 0, 0], [b, ruler_w, ruler_h]);
            for (i = [0 : grid_n - 1]) {
                if (ax == "x")   // üst yüzde etiket
                    translate([notch_pos(i), ruler_w / 2, ruler_h - eps]) linear_extrude(label_relief + eps)
                        text(names[i], size = label_h, font = label_font, halign = "center", valign = "center");
                else             // ön (dış) yüzde etiket
                    translate([notch_pos(i), eps, ruler_h / 2]) rotate([90, 0, 0]) linear_extrude(label_relief + eps)
                        text(names[i], size = label_h, font = label_font, halign = "center", valign = "center");
            }
        }
        for (i = [0 : grid_n - 1]) {
            if (ax == "x")   // ön yüzde dikey V çentik
                translate([notch_pos(i), 0, -eps]) linear_extrude(ruler_h + 2 * eps)
                    polygon([[-notch_depth - eps, -eps], [notch_depth + eps, -eps], [0, notch_depth]]);
            else             // üst yüzde enine V çentik
                translate([notch_pos(i), -eps, ruler_h]) rotate([-90, 0, 0]) linear_extrude(ruler_w + 2 * eps)
                    polygon([[-notch_depth - eps, -eps], [notch_depth + eps, -eps], [0, notch_depth]]);
        }
        // uç ayar yuvaları
        for (x = [a + ruler_end_inset, b - ruler_end_inset]) translate([x, ruler_w / 2, -eps])
            linear_extrude(ruler_h + 2 * eps) slot2d(m3_hole_d, 2 * slot_adjust);
        // birleşim vidası
        translate([r_split(ax), ruler_w / 2, -eps]) cylinder(d = m3_tap_d, h = ruler_h / 2 + eps, $fn = fn_coarse);
        translate([r_split(ax), ruler_w / 2, ruler_h / 2]) cylinder(d = m3_hole_d, h = ruler_h, $fn = fn_coarse);
        translate([r_split(ax), ruler_w / 2, ruler_h - m3_head_h]) cylinder(d = m3_head_d + tol_screw, h = m3_head_h + label_relief + eps, $fn = fn_coarse);
    }
}
module dove2d(s, grow) {   // kırlangıç dili (plan), kök a tarafında
    polygon([[s - lap_len / 2, ruler_w / 2 - dove_root_w / 2 - grow], [s + lap_len / 2, ruler_w / 2 - dove_tip_w / 2 - grow],
             [s + lap_len / 2, ruler_w / 2 + dove_tip_w / 2 + grow], [s - lap_len / 2, ruler_w / 2 + dove_root_w / 2 + grow]]);
}
module ruler_piece(ax, pc) {
    s = r_split(ax); a = r_from(ax); b = r_to(ax);
    big = ruler_h + label_relief + 1;
    intersection() {
        ruler_full(ax);
        if (pc == "a") union() {
            box([a - big, -big, -big], [s - lap_len / 2, ruler_w + big, big]);
            translate([0, 0, -eps]) linear_extrude(ruler_h / 2 - tol_joint / 2 + eps) dove2d(s, 0);
        } else difference() {
            box([s - lap_len / 2, -big, -big], [b + big, ruler_w + big, big]);
            translate([0, 0, -big]) linear_extrude(big + ruler_h / 2) dove2d(s, tol_joint);
            box([s - lap_len / 2 - eps, -big, -big], [s + lap_len / 2, ruler_w + big, 0]);
        }
    }
}
// Yerleşim: X cetveli köprü çerçevesinde, Y cetveli global çerçevede
module at_ruler(ax) {
    if (ax == "x") translate([0, xr_y0, xr_z[0]]) children();
    else multmatrix([[0, -1, 0, yr_x0 + ruler_w], [1, 0, 0, 0], [0, 0, 1, yr_z[0]], [0, 0, 0, 1]]) children();
}
module p8(ax = axis, pc = piece) { at_ruler(ax) ruler_piece(ax, pc); }
module print_p8(ax = axis, pc = piece) {   // doğal konumda (alt yüz tablada)
    translate([-(pc == "a" ? r_from(ax) : r_split(ax) - lap_len / 2), 0, 0]) ruler_piece(ax, pc);
}
print_p8();
