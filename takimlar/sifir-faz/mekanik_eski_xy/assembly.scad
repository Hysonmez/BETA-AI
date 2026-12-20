// Sıfır Faz – tarama düzeneği montajı. Baskı parçaları + satın alınan parça maketleri.
// Kafa hücresi, sensör ve vurucu durumu params.scad'daki show_* değerleriyle (ya da -D ile) seçilir.
include <lib.scad>
use <parcalar/p1_y_uc_blogu.scad>
use <parcalar/p2_kose_destegi.scad>
use <parcalar/p3_y_kizagi.scad>
use <parcalar/p4_kafa_tasiyici.scad>
use <parcalar/p5_takim_plakasi.scad>
use <parcalar/p6_vurucu_kol.scad>
use <parcalar/p7_sensor_kizagi.scad>
use <parcalar/p8_cetvel.scad>
use <parcalar/p8_sg90_kam.scad>
use <parcalar/p9_detent.scad>
use <parcalar/p10_temas_basligi.scad>
use <parcalar/p11_kelepce_tabla.scad>

cell      = show_cell;
sensor_up = show_sensor_up;
hammer    = show_hammer;

C_PRINT  = "orange";
C_PRINT2 = "darkorange";
C_FLEX   = "tomato";

// ---------------- Gruplar (kontrol betiği de bunları kullanır) ----------------
module static_printed() {
    color(C_PRINT) for (v = ["on_sol", "on_sag", "arka_sol", "arka_sag"]) p1(v);
    color(C_PRINT2) for (k = [0 : corner_n - 1]) p2(k);
    color(C_PRINT) for (pc = ["a", "b"]) p8("y", pc);
    color(C_PRINT2) p11_tray();
}
module static_bought() {
    color("burlywood") translate([-base_size / 2, -base_size / 2, -base_t]) cube([base_size, base_size, base_t]);
    color("dimgray", panel_alpha) translate([-panel_size / 2, -panel_size / 2, panel_bottom_z]) cube([panel_size, panel_size, panel_t]);
    color("black") for (i = [-1, 1], j = [-1, 1]) translate([i * (panel_size / 2 - ped_inset), j * (panel_size / 2 - ped_inset), p2_top_z - ped_pocket])
        cylinder(d = ped_d, h = ped_t, $fn = fn_coarse);
    for (s = [-1, 1]) translate([s * y_rod_x, -y_rod_len / 2, y_rod_z]) rotate([-90, 0, 0]) rod_dummy(y_rod_len);
}
module bridge_printed() {
    color(C_PRINT) { p3(1); p3(-1); }
    color(C_PRINT) for (pc = ["a", "b"]) p8("x", pc);
    color(C_FLEX) at_ydet() p9();
}
module bridge_bought() {
    for (s = [-1, 1]) translate([-x_rod_len / 2, s * x_rod_dy, x_rod_z]) rotate([0, 90, 0]) rod_dummy(x_rod_len);
    for (s = [-1, 1], e = [-1, 1]) translate([s * y_rod_x, e > 0 ? lm_gap / 2 : -lm_gap / 2 - lm_l, y_rod_z]) rotate([-90, 0, 0]) lm8uu_dummy();
}
module head_printed(up = sensor_up, hm = hammer) {
    lift = up ? sensor_lift : 0;
    color(C_PRINT) p4();
    color(C_PRINT2) p5();
    color(C_FLEX) at_arm(hm == "strike" ? arm_strike_ang : -arm_rest_ang) p6();
    color(C_PRINT) translate([0, 0, lift]) p7();
    color(C_FLEX) at_lift_servo() cam_in_servo(up ? 90 : 0);
    color(C_FLEX) at_xdet() p9();
    color("white") translate([0, probe_offset_y, lift + dome_h]) mirror([0, 0, 1]) p10();
    color(C_PRINT2) for (c = clamp_pos) translate([c[0], c[1], p4_zmax]) p11_clamp();
}
module head_bought(up = sensor_up, hm = hammer) {
    lift = up ? sensor_lift : 0;
    at_hammer_servo() sg90_dummy();
    at_lift_servo() sg90_dummy();
    color("silver") at_arm(hm == "strike" ? arm_strike_ang : -arm_rest_ang) translate([arm_len, 0, 0]) sphere(d = ball_d, $fn = fn_coarse);
    translate([0, probe_offset_y, board_bottom_z + lift]) sensor_board_dummy();
    for (s = [-1, 1], e = [-1, 1]) translate([e > 0 ? lm_gap / 2 : -lm_gap / 2 - lm_l, s * x_rod_dy, x_rod_z - panel_top_z]) rotate([0, 90, 0]) lm8uu_dummy();
}
module at_bridge(r) { translate([0, cell_c[r], 0]) children(); }
module at_head(c, r) { translate([cell_c[c], cell_c[r], panel_top_z]) children(); }

module assembly(c = cell[0], r = cell[1], up = sensor_up, hm = hammer) {
    static_printed(); static_bought();
    at_bridge(r) { bridge_printed(); bridge_bought(); }
    at_head(c, r) { head_printed(up, hm); head_bought(up, hm); }
}
assembly();
