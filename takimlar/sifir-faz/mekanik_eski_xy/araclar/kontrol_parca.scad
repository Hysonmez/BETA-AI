// Kontrol betiği için: tek bir nesneyi kendi çerçevesinde (global / köprü / kafa) üretir. obj -D ile verilir.
include <../lib.scad>
use <../parcalar/p1_y_uc_blogu.scad>
use <../parcalar/p2_kose_destegi.scad>
use <../parcalar/p3_y_kizagi.scad>
use <../parcalar/p4_kafa_tasiyici.scad>
use <../parcalar/p5_takim_plakasi.scad>
use <../parcalar/p6_vurucu_kol.scad>
use <../parcalar/p7_sensor_kizagi.scad>
use <../parcalar/p8_cetvel.scad>
use <../parcalar/p8_sg90_kam.scad>
use <../parcalar/p9_detent.scad>
use <../parcalar/p10_temas_basligi.scad>
use <../parcalar/p11_kelepce_tabla.scad>

obj = "p4";
k   = 0;
// global
if (obj == "p1") p1(["on_sol", "on_sag", "arka_sol", "arka_sag"][k]);
if (obj == "p2") p2(k);
if (obj == "yr") p8("y", k == 0 ? "a" : "b");
if (obj == "tray") p11_tray();
if (obj == "panel") translate([-panel_size / 2, -panel_size / 2, panel_bottom_z]) cube([panel_size, panel_size, panel_t]);
if (obj == "yrod") translate([(k == 0 ? -1 : 1) * y_rod_x, -y_rod_len / 2, y_rod_z]) rotate([-90, 0, 0]) cylinder(d = rod_d - tol_rod, h = y_rod_len, $fn = fn_coarse);
// köprü
if (obj == "p3") p3(k == 0 ? 1 : -1);
if (obj == "xr") p8("x", k == 0 ? "a" : "b");
if (obj == "ydet") at_ydet() p9();
if (obj == "xrod") translate([-x_rod_len / 2, (k == 0 ? -1 : 1) * x_rod_dy, x_rod_z]) rotate([0, 90, 0]) cylinder(d = rod_d - tol_rod, h = x_rod_len, $fn = fn_coarse);
// kafa (k: 0 = aşağı/vuruş, 1 = yukarı/dinlenme)
if (obj == "p4") p4();
if (obj == "p5") p5();
if (obj == "p6") at_arm(k == 0 ? arm_strike_ang : -arm_rest_ang) p6();
if (obj == "ball") at_arm(k == 0 ? arm_strike_ang : -arm_rest_ang) translate([arm_len, 0, 0]) sphere(d = ball_d, $fn = fn_coarse);
if (obj == "p7") translate([0, 0, k * sensor_lift]) p7();
if (obj == "dome") translate([0, probe_offset_y, k * sensor_lift + dome_h]) mirror([0, 0, 1]) p10();
if (obj == "board") translate([0, probe_offset_y, board_bottom_z + k * sensor_lift]) sensor_board_dummy();
if (obj == "cam") at_lift_servo() cam_in_servo(k * 90);
if (obj == "xdet") at_xdet() p9();
if (obj == "clamp") translate([clamp_pos[k][0], clamp_pos[k][1], p4_zmax]) p11_clamp();
if (obj == "sg_hammer") at_hammer_servo() sg90_dummy();
if (obj == "sg_lift") at_lift_servo() sg90_dummy();
// sayısal değerler
if (obj == "echo") echo(str("DEGER ", "strike_stop_deg=", asin((hammer_shaft_z - ball_d / 2 - hammer_stop_gap) / arm_len),
    " spring_up_len=", spring_free - spring_preload - sensor_lift, " cap_z=", cap_z, " yr_z=", yr_z, " xr_z=", xr_z,
    " p4_z=", [p4_zmin, p4_zmax], " lift_shaft=", [lift_body_bottom_x, lift_shaft_y, lift_shaft_z]));
