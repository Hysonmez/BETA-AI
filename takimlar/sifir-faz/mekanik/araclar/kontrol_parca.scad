// Kontrol betiği için: tek nesneyi kafa çerçevesinde üretir (k: 0 vuruş anı, 1 dinlenme).
include <../lib.scad>
use <../parcalar/kafa.scad>
use <../parcalar/vurucu_kol.scad>
use <../parcalar/temas_basligi.scad>

obj = "kafa";
k   = 0;
ang = k == 0 ? arm_strike_ang : -arm_rest_ang;
if (obj == "kafa") kafa();
if (obj == "kol") at_arm(ang) vurucu_kol();
if (obj == "bilye") at_arm(ang) translate([arm_len, 0, 0]) sphere(d = ball_d, $fn = fn_coarse);
if (obj == "servo") at_hammer_servo() sg90_dummy();
if (obj == "kart") translate([0, probe_offset_y, board_bottom_z]) sensor_board_dummy();
if (obj == "baslik") translate([0, probe_offset_y, dome_h]) mirror([0, 0, 1]) temas_basligi();
if (obj == "ayak") for (f = feet) translate([f[0], f[1], 0]) cylinder(d = foot_d, h = plate_z0, $fn = fn_coarse);
if (obj == "somun") for (p = pegs, i = [0 : nut_count - 1]) translate([p[0], p[1], plate_z1 + i * nut_h]) difference() {
    cylinder(d = nut_d, h = nut_h, $fn = hex_fn); translate([0, 0, -eps]) cylinder(d = peg_d + tol_fit, h = nut_h + 2 * eps, $fn = fn_coarse); }
if (obj == "panel") translate([-panel_size, -panel_size, -panel_t]) cube([2 * panel_size, 2 * panel_size, panel_t]);
if (obj == "echo") echo(str("DEGER vurus_durma_acisi_deg=", asin((hammer_shaft_z - ball_d / 2 - hammer_stop_gap) / arm_len),
    " servo_mili=", [hammer_shaft_x, hammer_shaft_z], " temas_ucu_boyu=", dome_h, " ayaklar=", feet, " pim=", pegs));
