// P7 – Sensör kızağı (1 adet). Kafa çerçevesi, AŞAĞI konumda (temas başlığı panele değiyor).
// DFR0052 kartı piezo diski aşağı bakacak şekilde cebe oturur, 2 M3 ile bağlanır. Diskin altındaki deliğden
// temas başlığı (P10) panele değer. Arka blokta kalem yayı cebi, yanda kamın kaldırdığı pim, arkada T-dili.
// Baskı: dik (taban tablada). Pim altı 45° pahlı (desteksiz).
include <../lib.scad>

module p7() {
    disk_c = [sensor_disk_off[0], probe_offset_y + sensor_disk_off[1]];
    ztop = slide_floor_z + slide_wall_h;
    difference() {
        union() {
            box([-slide_half_x, slide_y0, slide_floor_z], [slide_half_x, slide_back_y[0] + eps, ztop]);       // kart cebi gövdesi
            box([-slide_half_x, slide_back_y[0], slide_floor_z], [slide_half_x, slide_back_y[1], slide_top_z]);   // arka blok
            // T-dili
            box([-tongue_neck_w / 2, slide_back_y[1] - eps, slide_floor_z], [tongue_neck_w / 2, front_wall_y[0] + tongue_neck_t, slide_top_z]);
            box([-tongue_head_w / 2, front_wall_y[0] + tongue_neck_t, slide_floor_z], [tongue_head_w / 2, front_wall_y[0] + tongue_neck_t + tongue_head_t, slide_top_z]);
            // kam pimi (X ekseninde, altı 45° pahlı)
            translate([slide_half_x - eps, slide_mid_y, pin_z_down]) rotate([0, 90, 0]) linear_extrude(pin_len + eps)
                rotate(-90) tear2d_flat();
        }
        // kart cebi (konnektör tarafı açık)
        box([-sensor_board[0] / 2 - tol_fit / 2 - (sensor_conn_side < 0 ? slide_wall + eps : 0), probe_offset_y - sensor_board[1] / 2 - tol_fit / 2, board_bottom_z],
            [sensor_board[0] / 2 + tol_fit / 2 + (sensor_conn_side > 0 ? slide_wall + eps : 0), board_y1, ztop + eps]);
        // disk cebi + temas başlığı deliği
        translate([disk_c[0], disk_c[1], board_bottom_z - slide_disk_pocket]) cylinder(d = sensor_disk_d + tol_fit * 2, h = slide_disk_pocket + eps, $fn = fn_fine);
        translate([disk_c[0], disk_c[1], slide_floor_z - eps]) cylinder(d = dome_hole_d, h = slide_floor_t + eps, $fn = fn_coarse);
        // kart vidaları
        for (s = [-1, 1]) translate([s * sensor_hole_spacing / 2, probe_offset_y + sensor_hole_dy, slide_floor_z - eps])
            cylinder(d = m3_tap_d, h = slide_floor_t + 2 * eps, $fn = fn_coarse);
        // yay cebi
        translate([0, slide_mid_y, slide_top_z - spring_pocket_h]) cylinder(d = spring_pocket_d, h = spring_pocket_h + eps, $fn = fn_coarse);
    }
}
// Pim kesiti: daire + aşağı 45° pah, uç düz (kam düz yüzle temas eder)
module tear2d_flat() {
    intersection() {
        tear2d(pin_d);
        translate([-pin_d / 2, -pin_d / 2]) square([pin_d * 2, pin_d]);
    }
}
module print_p7() { translate([0, -(slide_y0 + slide_back_y[1]) / 2, -slide_floor_z]) p7(); }
print_p7();
