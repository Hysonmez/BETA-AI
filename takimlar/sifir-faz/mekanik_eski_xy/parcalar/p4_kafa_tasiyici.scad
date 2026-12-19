// P4 – Takım kafası taşıyıcısı (1 adet). Kafa çerçevesi (orijin = vuruş noktası, z=0 panel üst yüzü).
// İki X milinde 4 LM8UU; altta P5 için 4 M3; +Y yüzünde X detent tırnağı; üstte 2 kelepçe yuvası,
// önde hedef üçgeni, GT2 kayış ucu yarığı. Baskı: X ekseni yukarı (rulman yuvaları dikey).
include <../lib.scad>

module p4() {
    hx = p4_size[0] / 2;
    hy = p4_size[1] / 2;
    rz = x_rod_z - panel_top_z;
    difference() {
        union() {
            box([-hx, -hy, p4_zmin], [hx, hy, p4_zmax]);
            // hedef üçgeni (üst yüz ön kenarı, vuruş noktasını gösterir)
            translate([0, -hy, p4_zmax - eps]) linear_extrude(target_relief + eps)
                polygon([[-target_size / 2, target_size], [target_size / 2, target_size], [0, 0]]);
            // aynı üçgen ön yüzde, aşağıyı gösterir
            translate([0, -hy + eps, p4_zmax]) rotate([90, 0, 0]) linear_extrude(target_relief + eps)
                polygon([[-target_size / 2, 0], [target_size / 2, 0], [0, -target_size]]);
        }
        for (s = [-1, 1]) {
            // rulman yuvaları (X ekseninde), ortada durdurma halkası bırakılır
            for (e = [-1, 1]) translate([e * (hx + eps), s * x_rod_dy, rz]) rotate([0, e * -90, 0])
                cylinder(d = lm_hole_d, h = hx - lm_gap / 2 + eps, $fn = fn_fine);
            translate([-hx - eps, s * x_rod_dy, rz]) rotate([0, 90, 0]) cylinder(d = lm_stop_d, h = p4_size[0] + 2 * eps, $fn = fn_fine);
        }
        // P5 bağlantısı: 4 × M3 kılavuz deliği (alttan)
        for (i = [-1, 1], j = [-1, 1]) translate([i * p5_mount_hole[0], j * p5_mount_hole[1], p4_zmin - eps])
            cylinder(d = m3_tap_d, h = p4_tap_depth, $fn = fn_coarse);
        // X detent tırnağı vidaları (+Y yüzü)
        for (lx = det_holes_lx) translate([xdet_T[0] + lx, hy + eps, xdet_T[2] - det_w / 2]) rotate([90, 0, 0])
            cylinder(d = m3_tap_d, h = det_tap_depth + eps, $fn = fn_coarse);
        // kablo kelepçesi (P11) yuvaları: üstte 2 × 2 M3
        for (c = clamp_pos, s = [-1, 1]) translate([c[0] + s * clamp_hole_dx, c[1], p4_zmax - det_tap_depth])
            cylinder(d = m3_tap_d, h = det_tap_depth + eps, $fn = fn_coarse);
        // zip-tie geçişleri (kelepçelerin yanında, üst yüzde tünel)
        for (c = clamp_pos) translate([c[0] - clamp_size[0] / 2 - ziptie_w * 2, c[1] - clamp_size[1] / 2 - eps, p4_zmax - ziptie_h * 2])
            cube([ziptie_w, clamp_size[1] + 2 * eps, ziptie_h]);
        for (c = clamp_pos) for (s = [0, 1]) translate([c[0] - clamp_size[0] / 2 - ziptie_w * 2, c[1] - clamp_size[1] / 2 + s * (clamp_size[1] - ziptie_h), p4_zmax - ziptie_h * 2])
            cube([ziptie_w, ziptie_h, ziptie_h * 2 + eps]);
        // GT2 kayış ucu (ileride X motoru): üstten, X boyunca yarık + dişler
        translate([hx - gt2_len, -gt2_slot_t / 2, p4_zmax - gt2_slot_w]) difference() {
            cube([gt2_len + eps, gt2_slot_t, gt2_slot_w + eps]);
            for (k = [0 : gt2_pitch : gt2_len - gt2_pitch]) translate([k, gt2_slot_t - gt2_tooth, -eps]) cube([gt2_pitch / 2, gt2_tooth + eps, gt2_slot_w + 2 * eps]);
        }
    }
}
module print_p4() { translate([0, 0, p4_size[0] / 2]) rotate([0, -90, 0]) translate([0, 0, -(p4_zmin + p4_zmax) / 2]) p4(); }
print_p4();
