// Ortak yardımcılar ve satın alınan parça maketleri. Sabit sayı yok: ölçüler params.scad'dan.
include <params.scad>

// ---------- Kafa çerçevesi yerleşimleri (P5, P7, P8b ve servolar bunları paylaşır) ----------
slide_half_x   = sensor_board[0] / 2 + tol_fit / 2 + slide_wall;               // 17.2
slide_y0       = probe_offset_y - sensor_board[1] / 2 - tol_fit / 2 - slide_wall;   // 6.8
board_y1       = probe_offset_y + sensor_board[1] / 2 + tol_fit / 2;            // 31.2
slide_back_y   = [board_y1, board_y1 + slide_back_t];                           // 31.2 … 39
slide_mid_y    = (slide_back_y[0] + slide_back_y[1]) / 2;                       // yay / pim / kam ekseni
slide_floor_z  = dome_h + sensor_disk_t - slide_floor_t;                        // aşağıda taban altı (kafa z)
board_bottom_z = slide_floor_z + slide_floor_t;
front_wall_y   = [slide_back_y[1] + slide_gap_wall, slide_back_y[1] + slide_gap_wall + p5_t + tongue_head_t];
pin_x          = [slide_half_x, slide_half_x + pin_len];
lift_horn_x    = pin_x[1] + cam_pin_gap;                                       // horn dış yüzü
lift_cam_x     = [lift_horn_x - cam_t, lift_horn_x];
lift_body_bottom_x = lift_horn_x + sg_horn_face_s;
lift_shaft_y   = slide_mid_y;
lift_shaft_z   = pin_z_down - pin_d / 2 - cam_clear - cam_rb;
lift_wall_x    = [lift_body_bottom_x - sg_ear_z, lift_body_bottom_x - sg_ear_z + p5_t];
hammer_wall_y  = [hammer_ear_y - p5_t, hammer_ear_y];
cap_z          = slide_top_z + spring_free - spring_preload - spring_pocket_h;   // yay kapağının alt yüzü
cam_rmax       = cam_rb + cam_clear + sensor_lift;
p5_flange_z    = p4_zmin - p5_flange_t;
p5_flange_y    = [hammer_wall_y[0], front_wall_y[1]];

// ---------- Hücre ----------
function cell_xy(c, r) = [cell_c[c], cell_c[r]];

// ---------- Genel şekiller ----------
module rbox(size, r) {   // dikey kenarları yuvarlatılmış kutu, köşesi orijinde
    hull() for (i = [0, 1], j = [0, 1])
        translate([r + i * (size[0] - 2 * r), r + j * (size[1] - 2 * r), 0])
            cylinder(r = r, h = size[2], $fn = fn_coarse);
}
module box(p0, p1) { translate(p0) cube([p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]]); }

// Z eksenli silindir, +Y yönünde 45° damla ucu (yatay basılan büyük delikler için).
module tear_cyl(d, h, center = false) {
    linear_extrude(h, center = center) tear2d(d);
}
module tear2d(d) {
    circle(d = d, $fn = fn_fine);
    rotate(overhang_ang) square(d / 2);
}
module hex_pocket(af, h) { cylinder(d = af / cos(180 / hex_fn), h = h, $fn = hex_fn); }
module slot2d(d, len) { hull() for (s = [-1, 1]) translate([s * len / 2, 0]) circle(d = d, $fn = fn_coarse); }

// GT2 kayış ucu sıkıştırma: Z ekseni boyunca kayış yarığı + dişler (ileride motor için)
module gt2_clamp_cut(depth) {
    translate([-gt2_slot_t / 2, -gt2_slot_w / 2, -eps]) cube([gt2_slot_t, gt2_slot_w, depth + eps]);
}
module gt2_teeth(depth) {
    for (k = [0 : gt2_pitch : depth - gt2_pitch])
        translate([gt2_slot_t / 2 - gt2_tooth, -gt2_slot_w / 2, k]) cube([gt2_tooth, gt2_slot_w, gt2_pitch / 2]);
}

// ---------- SG90 maketi (servo çerçevesi: mil ekseni x=y=0, gövde altı z=0, mil +Z) ----------
module sg90_dummy(with_horn = true) {
    color("royalblue") {
        translate([-(sg_l - sg_shaft_off), -sg_w / 2, 0]) cube([sg_l, sg_w, sg_h]);
        translate([-sg_ear_span / 2 - (sg_l / 2 - sg_shaft_off), -sg_w / 2, sg_ear_z])
            cube([sg_ear_span, sg_w, sg_ear_t]);
        translate([0, 0, sg_h]) cylinder(d = sg_top_d / 2, h = sg_top_h, $fn = fn_coarse);
    }
    if (with_horn) color("white") translate([0, 0, sg_spline_s]) cylinder(r = horn_r, h = horn_t, $fn = fn_coarse);
}
// Gövde geçiş boşluğu (servo çerçevesinde), kulaklar dışarıda kalır
module sg90_body_cut(depth_below, depth_above) {
    translate([-(sg_l - sg_shaft_off) - tol_fit / 2, -sg_w / 2 - tol_fit / 2, -depth_below])
        cube([sg_l + tol_fit, sg_w + tol_fit, depth_below + depth_above]);
}
module sg90_ear_holes(len) {
    for (s = [-1, 1]) translate([s * sg_ear_hole / 2 - (sg_l / 2 - sg_shaft_off), 0, sg_ear_z - len])
        cylinder(d = m2_tap_d, h = len + sg_ear_t, $fn = fn_coarse);
}

// Vurucu servo: servo çerçevesi -> kafa çerçevesi (z_s -> +Y, x_s -> -Z, y_s -> -X)
module at_hammer_servo() {
    multmatrix([[0, -1, 0, hammer_shaft_x], [0, 0, 1, hammer_body_bottom_y], [-1, 0, 0, hammer_shaft_z], [0, 0, 0, 1]])
        children();
}
// Kaldırma servosu: z_s -> -X, x_s -> +Y, y_s -> -Z
module at_lift_servo() {
    multmatrix([[0, 0, -1, lift_body_bottom_x], [1, 0, 0, lift_shaft_y], [0, -1, 0, lift_shaft_z], [0, 0, 0, 1]])
        children();
}

// ---------- Diğer maketler ----------
module lm8uu_dummy() { color("silver") difference() {
    cylinder(d = lm_d, h = lm_l, $fn = fn_coarse);
    translate([0, 0, -eps]) cylinder(d = lm_id, h = lm_l + 2 * eps, $fn = fn_coarse); } }
module rod_dummy(len) { color("lightgray") cylinder(d = rod_d, h = len, $fn = fn_coarse); }
module sensor_board_dummy() {   // kart çerçevesi: kart merkezi x=y=0, alt yüz z=0, disk aşağıda
    color("darkgreen") translate([-sensor_board[0] / 2, -sensor_board[1] / 2, 0]) cube([sensor_board[0], sensor_board[1], sensor_board_t]);
    color("gold") translate([sensor_disk_off[0], sensor_disk_off[1], -sensor_disk_t]) cylinder(d = sensor_disk_d, h = sensor_disk_t, $fn = fn_coarse);
}

// ---------- Köprü / cetvel türetilmiş konumları ----------
p3_zmin        = y_rod_z - lm_d / 2 - lm_wall;                 // 97.5
p3_up_z        = [x_rod_z - p3_up_h / 2, x_rod_z + p3_up_h / 2];  // 123 … 147
p3_low_x       = [y_rod_x - p3_low_w / 2, y_rod_x + p3_low_w / 2];
xr_z           = [p3_up_z[0] + p3_lug[2], p3_up_z[0] + p3_lug[2] + ruler_h];   // X cetveli (global z)
yr_z           = [p3_zmin - det_reach + det_preload - ruler_h, p3_zmin - det_reach + det_preload];
yr_xc          = yr_x0 + ruler_w / 2;
xr_yc          = xr_y0 + ruler_w / 2;
det_nose_cx    = det_len - det_nose_d / 2;
// Y tırnağı (köprü çerçevesi): yerel X->+Y, Y->+Z, Z->+X
ydet_T         = [yr_xc - det_w / 2, det_offset - det_nose_cx, p3_zmin - det_base_t];
// X tırnağı (kafa çerçevesi): yerel X->+X, Y->-Y, Z->-Z
xdet_T         = [det_offset - det_nose_cx, p4_size[1] / 2 + det_base_t, (xr_z[0] + xr_z[1]) / 2 - panel_top_z + det_w / 2];
module at_ydet() { multmatrix([[0, 0, 1, ydet_T[0]], [1, 0, 0, ydet_T[1]], [0, 1, 0, ydet_T[2]], [0, 0, 0, 1]]) children(); }
module at_xdet() { multmatrix([[1, 0, 0, xdet_T[0]], [0, -1, 0, xdet_T[1]], [0, 0, -1, xdet_T[2]], [0, 0, 0, 1]]) children(); }
det_holes_lx   = det_hole_lx;
