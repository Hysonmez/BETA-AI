// Türetilmiş konumlar, yardımcılar ve satın alınan parça maketleri. Ölçüler params.scad'da.
include <params.scad>

// ---------- Vurucu servo yerleşimi ----------
hammer_shaft_x = arm_len * cos(arm_strike_ang);                 // ≈ 30.3
hammer_shaft_z = ball_d / 2 + arm_len * sin(arm_strike_ang);    // 22.5
sg_spline_s    = sg_h + sg_top_h;
sg_horn_face_s = sg_spline_s + horn_t;
hammer_body_bottom_y = -arm_th / 2 - sg_horn_face_s;            // servo gövde altı (Y)
hammer_ear_y   = hammer_body_bottom_y + sg_ear_z;               // kulak alt yüzü = duvarın +Y yüzü
wall_y         = [hammer_ear_y - wall_t, hammer_ear_y];
wall_x         = [hammer_shaft_x - sg_w / 2 - wall_margin, hammer_shaft_x + sg_w / 2 + wall_margin];
sg_body_center_z = hammer_shaft_z + sg_l / 2 - sg_shaft_off;
wall_top       = sg_body_center_z + sg_ear_span / 2 + wall_top_extra;

// ---------- Plaka ----------
plate_z1       = plate_z0 + plate_t;
board_bottom_z = plate_z1 - board_pocket;
dome_h         = board_bottom_z - sensor_disk_t;               // temas ucunun boyu (diskten panele)
pad_x          = sensor_board[0] / 2 + tol_fit / 2 + wall_frame;
pad_y          = [probe_offset_y - sensor_board[1] / 2 - tol_fit / 2 - wall_frame,
                  probe_offset_y + sensor_board[1] / 2 + tol_fit / 2 + wall_frame + pad_front_extra];
left_strip_x   = [-pad_x - arm_strip_w, -pad_x];
right_strip_x  = [pad_x, max(wall_x[1], pad_x + arm_strip_w)];
feet           = [[-foot_xy[0], foot_xy[1]], [foot_xy[0], foot_xy[1]]];
pegs           = [[(left_strip_x[0] + left_strip_x[1]) / 2, peg_y]];

// ---------- Yardımcılar ----------
module box(p0, p1) { translate(p0) cube([p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]]); }

// SG90 maketi (servo çerçevesi: mil ekseni x=y=0, gövde altı z=0, mil +Z)
module sg90_dummy() {
    color("royalblue") {
        translate([-(sg_l - sg_shaft_off), -sg_w / 2, 0]) cube([sg_l, sg_w, sg_h]);
        translate([-sg_ear_span / 2 - (sg_l / 2 - sg_shaft_off), -sg_w / 2, sg_ear_z]) cube([sg_ear_span, sg_w, sg_ear_t]);
        translate([0, 0, sg_h]) cylinder(d = sg_top_d / 2, h = sg_top_h, $fn = fn_coarse);
    }
    color("white") translate([0, 0, sg_spline_s]) cylinder(r = horn_r, h = horn_t, $fn = fn_coarse);
}
module sg90_body_cut(below, above) {
    translate([-(sg_l - sg_shaft_off) - tol_fit / 2, -sg_w / 2 - tol_fit / 2, -below]) cube([sg_l + tol_fit, sg_w + tol_fit, below + above]);
}
module sg90_ear_holes(len) {
    for (s = [-1, 1]) translate([s * sg_ear_hole / 2 - (sg_l / 2 - sg_shaft_off), 0, sg_ear_z - len])
        cylinder(d = m2_tap_d, h = len + sg_ear_t, $fn = fn_coarse);
}
// servo çerçevesi -> kafa çerçevesi (z_s -> +Y, x_s -> -Z, y_s -> -X)
module at_hammer_servo() {
    multmatrix([[0, -1, 0, hammer_shaft_x], [0, 0, 1, hammer_body_bottom_y], [-1, 0, 0, hammer_shaft_z], [0, 0, 0, 1]]) children();
}
// kol çerçevesi -> kafa çerçevesi; açı yataydan aşağı (eksi = yukarı)
module at_arm(down_deg) {
    translate([hammer_shaft_x, 0, hammer_shaft_z]) rotate([0, 180 - down_deg, 0]) rotate([90, 0, 0]) children();
}
module sensor_board_dummy() {   // kart merkezi x=y=0, alt yüz z=0, disk aşağıda
    color("darkgreen") translate([-sensor_board[0] / 2, -sensor_board[1] / 2, 0]) cube([sensor_board[0], sensor_board[1], sensor_board_t]);
    color("gold") translate([sensor_disk_off[0], sensor_disk_off[1], -sensor_disk_t]) cylinder(d = sensor_disk_d, h = sensor_disk_t, $fn = fn_coarse);
}
