// Tıklatma kafası (1 adet): ince U plaka + SG90 duvarı. Kafa çerçevesinde.
//  • Ortada piezo kartının cebi; diskin altındaki delikten temas başlığı panele değer (3. ayak).
//  • Arka çubukta iki yapışkanlı lastik ayak; sol şeritte M8 somun karşı ağırlık pimi (servoyu dengeler).
//  • Önde (x=0) ve solda (y=0) 90° V hizalama çentikleri: paneldeki kalem çizgilerine hizalanır.
//  • Ortadaki pencereden bilye vuruş noktasına (orijin) iner.
// Baskı: plaka tablada, duvar ve pimler dik; destek gerekmez.
include <../lib.scad>

module kafa() {
    disk_c = [sensor_disk_off[0], probe_offset_y + sensor_disk_off[1]];
    difference() {
        union() {
            box([-pad_x, pad_y[0], plate_z0], [pad_x, pad_y[1], plate_z1]);                     // kart ped'i
            box([left_strip_x[0], plate_y0, plate_z0], [left_strip_x[1] + eps, pad_y[1], plate_z1]);
            box([right_strip_x[0] - eps, plate_y0, plate_z0], [right_strip_x[1], pad_y[1], plate_z1]);
            box([left_strip_x[0], plate_y0, plate_z0], [right_strip_x[1], plate_y0 + back_bar_w, plate_z1]);   // arka çubuk (ayaklar)
            box([wall_x[0], wall_y[0], plate_z0], [wall_x[1], wall_y[1], wall_top]);           // servo duvarı
            for (p = pegs) translate([p[0], p[1], plate_z1 - eps]) cylinder(d = peg_d, h = peg_h, $fn = fn_coarse);
        }
        // kart cebi + disk cebi + temas başlığı deliği + kart vidaları
        box([-sensor_board[0] / 2 - tol_fit / 2, probe_offset_y - sensor_board[1] / 2 - tol_fit / 2, board_bottom_z],
            [sensor_board[0] / 2 + tol_fit / 2, probe_offset_y + sensor_board[1] / 2 + tol_fit / 2, plate_z1 + eps]);
        translate([disk_c[0], disk_c[1], board_bottom_z - disk_pocket]) cylinder(d = sensor_disk_d + tol_fit * 2, h = disk_pocket + eps, $fn = fn_fine);
        translate([disk_c[0], disk_c[1], plate_z0 - eps]) cylinder(d = dome_hole_d, h = plate_t, $fn = fn_coarse);
        for (s = [-1, 1]) translate([s * sensor_hole_spacing / 2, probe_offset_y + sensor_hole_dy, plate_z0 - eps])
            cylinder(d = m3_tap_d, h = plate_t, $fn = fn_coarse);
        // SG90 gövde penceresi + kulak vidaları
        at_hammer_servo() { sg90_body_cut(eps, sg_ear_z + eps); sg90_ear_holes(wall_t + eps); }
        // hizalama çentikleri (90° V): ön kenarda x = 0, sol kenarda y = 0
        translate([0, pad_y[1], plate_z0 - eps]) linear_extrude(plate_t + 2 * eps)
            polygon([[-mark_depth, eps], [mark_depth, eps], [0, -mark_depth]]);
        translate([left_strip_x[0], 0, plate_z0 - eps]) linear_extrude(plate_t + 2 * eps)
            polygon([[-eps, -mark_depth], [-eps, mark_depth], [mark_depth, 0]]);
    }
}
module print_kafa() { translate([0, 0, -plate_z0]) kafa(); }
print_kafa();
