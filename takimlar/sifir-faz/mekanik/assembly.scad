// Montaj: masa üstünde 4 lastik pedde duran panel, kalemle çizilmiş hücre çizgileri ve bir hücredeki kafa.
include <lib.scad>
use <parcalar/kafa.scad>
use <parcalar/vurucu_kol.scad>
use <parcalar/temas_basligi.scad>

cell   = show_cell;
hammer = show_hammer;
panel_top = ped_t + panel_t;

module head_printed(hm = hammer) {
    color("orange") kafa();
    color("tomato") at_arm(hm == "strike" ? arm_strike_ang : -arm_rest_ang) vurucu_kol();
    color("white") translate([0, probe_offset_y, dome_h]) mirror([0, 0, 1]) temas_basligi();
}
module head_bought(hm = hammer) {
    at_hammer_servo() sg90_dummy();
    color("silver") at_arm(hm == "strike" ? arm_strike_ang : -arm_rest_ang) translate([arm_len, 0, 0]) sphere(d = ball_d, $fn = fn_coarse);
    translate([0, probe_offset_y, board_bottom_z]) sensor_board_dummy();
    color("black") for (f = feet) translate([f[0], f[1], 0]) cylinder(d = foot_d, h = plate_z0, $fn = fn_coarse);
    color("silver") for (p = pegs, k = [0 : nut_count - 1]) translate([p[0], p[1], plate_z1 + k * nut_h]) cylinder(d = nut_d, h = nut_h, $fn = hex_fn);
}
module panel_setup() {
    color("dimgray", panel_alpha) translate([-panel_size / 2, -panel_size / 2, ped_t]) cube([panel_size, panel_size, panel_t]);
    color("black") for (i = [-1, 1], j = [-1, 1]) translate([i * (panel_size / 2 - ped_inset), j * (panel_size / 2 - ped_inset), 0])
        cylinder(d = ped_d, h = ped_t, $fn = fn_coarse);
    color("white") for (v = cell_c) {   // kalem çizgileri (hücre merkezlerinden)
        translate([v - pencil_w / 2, -panel_size / 2, panel_top]) cube([pencil_w, panel_size, eps]);
        translate([-panel_size / 2, v - pencil_w / 2, panel_top]) cube([panel_size, pencil_w, eps]);
    }
}
module assembly(c = cell[0], r = cell[1], hm = hammer) {
    panel_setup();
    translate([cell_c[c], cell_c[r], panel_top]) { head_printed(hm); head_bought(hm); }
}
assembly();
