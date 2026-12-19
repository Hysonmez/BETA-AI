// P5 – Takım plakası (1 adet). Kafa çerçevesi. P4'ün altına 4 M3 ile bağlanır, aşağı sarkar.
//  • Arka duvar (−Y): vurucu SG90 – mil Y'ye paralel, kol Y=0 düzleminde salınır, gövde −Y tarafında.
//  • Ön duvar (+Y): sensör kızağının (P7) dikey T-kanalı + kalem yayı kapağı.
//  • Kaldırma duvarı (+X): sensör kaldırma SG90'ı, mili X'e paralel, kamı (P8b) kızağın pimini kaldırır.
// Baskı: ters çevrilmiş, flanş tablada; bütün duvarlar flanştan yukarı yükselir (desteksiz).
include <../lib.scad>

module p5() {
    top = p4_zmin;
    difference() {
        union() {
            // flanş
            box([p5_flange_x[0], p5_flange_y[0], p5_flange_z], [p5_flange_x[1], p5_flange_y[1], top]);
            // arka duvar (vurucu servo)
            box([p5_back_x[0], hammer_wall_y[0], p5_back_zmin], [p5_back_x[1], hammer_wall_y[1], top]);
            // ön duvar (kızak kılavuzu)
            box([p5_front_x[0], front_wall_y[0], p5_min_z], [p5_front_x[1], front_wall_y[1], top]);
            // kaldırma servo duvarı
            box([lift_wall_x[0], p5_lift_y[0], p5_min_z], [lift_wall_x[1], front_wall_y[1], top]);
            // ön duvar – kaldırma duvarı köprüsü (kam süpürme alanının üstünde)
            box([p5_front_x[1] - eps, front_wall_y[0], p5_bridge_z], [lift_wall_x[0] + eps, front_wall_y[1], top]);
            // yay kapağı + 45° payanda
            box([-cap_half_w, slide_mid_y - cap_half_w, cap_z], [cap_half_w, front_wall_y[0] + eps, cap_z + cap_t]);
            translate([cap_half_w, 0, 0]) rotate([0, -90, 0]) linear_extrude(2 * cap_half_w)
                polygon([[cap_z + cap_t - eps, slide_mid_y - cap_half_w], [cap_z + cap_t - eps, front_wall_y[0] + eps],
                         [cap_z + cap_t + front_wall_y[0] - slide_mid_y + cap_half_w, front_wall_y[0] + eps]]);
            // yay merkezleme çıkıntısı
            translate([0, slide_mid_y, cap_z - spring_preload]) cylinder(d = spring_d - tol_fit * 2, h = spring_preload + eps, $fn = fn_coarse);
        }
        // P4 vidaları
        for (i = [-1, 1], j = [-1, 1]) translate([i * p5_mount_hole[0], j * p5_mount_hole[1], p5_flange_z - eps])
            cylinder(d = m3_hole_d, h = p5_flange_t + 2 * eps, $fn = fn_coarse);
        // vurucu SG90: gövde geçişi + kulak vidaları
        at_hammer_servo() { sg90_body_cut(eps, sg_ear_z + eps); sg90_ear_holes(p5_t + eps); }
        // kaldırma SG90
        at_lift_servo() { sg90_body_cut(eps, sg_ear_z + eps); sg90_ear_holes(p5_t + eps); }
        // T-kanalı (kızak dili): boyun + baş
        sl_top = slide_top_z + sensor_lift + tol_slide * 2 + spring_preload;
        box([-(tongue_neck_w + tol_slide) / 2, front_wall_y[0] - eps, p5_min_z - eps],
            [(tongue_neck_w + tol_slide) / 2, front_wall_y[0] + tongue_neck_t + eps, sl_top]);
        box([-(tongue_head_w + tol_slide) / 2, front_wall_y[0] + tongue_neck_t - tol_slide / 2, p5_min_z - eps],
            [(tongue_head_w + tol_slide) / 2, front_wall_y[0] + tongue_neck_t + tongue_head_t + tol_slide / 2, sl_top]);
    }
}
module print_p5() { translate([0, 0, p4_zmin]) rotate([180, 0, 0]) p5(); }
print_p5();
