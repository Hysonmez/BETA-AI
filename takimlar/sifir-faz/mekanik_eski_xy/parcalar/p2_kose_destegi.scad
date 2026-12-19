// P2 – Panel köşe desteği (4 adet, aynı parça 90° döndürülerek). Global çerçeve.
// Panel yalnızca 4 lastik pede yerçekimiyle oturur; üstte kelepçe yok. L çit paneli yanlardan tutar.
include <../lib.scad>

corner = 0;   // 0: (+X,+Y), 1: (-X,+Y), 2: (-X,-Y), 3: (+X,-Y)

pc  = panel_size / 2 - ped_inset;                    // ped merkezi (135)
f0  = panel_size / 2 + p2_fence_gap;                 // çit iç yüzü (150.5)
f1  = f0 + p2_fence_t;                               // çit dış yüzü / blok dış kenarı
b0  = f1 - p2_size;                                  // blok iç kenarı
fence_top = panel_top_z + p2_fence_above;

module p2_canon() {
    difference() {
        union() {
            box([b0, b0, 0], [f1, f1, p2_top_z]);
            box([f0, f1 - p2_fence_len, 0], [f1, f1, fence_top]);
            box([f1 - p2_fence_len, f0, 0], [f1, f1, fence_top]);
        }
        translate([pc, pc, p2_top_z - ped_pocket]) cylinder(d = ped_d + tol_fit, h = ped_pocket + eps, $fn = fn_fine);
        for (q = p2_m4_pos) translate([pc + q[0], pc + q[1], 0]) {
            translate([0, 0, -eps]) cylinder(d = m4_hole_d, h = p2_top_z + 2 * eps, $fn = fn_coarse);
            translate([0, 0, p2_cbore_floor]) cylinder(d = p2_cbore_d, h = p2_top_z, $fn = fn_coarse);
        }
    }
}
module p2(k = corner) { rotate(k * 90) p2_canon(); }
module print_p2() { translate([-b0, -b0, 0]) p2_canon(); }
print_p2();
