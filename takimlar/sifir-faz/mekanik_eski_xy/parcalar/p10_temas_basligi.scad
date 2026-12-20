// P10 – Temas başlığı (1 + 5 yedek). Piezo diskin merkezine yalnızca ortadan yapıştırılır.
// Taban Ø dome_base_d × dome_base_h, kubbe yarıçapı dome_r, toplam yükseklik dome_h.
include <../lib.scad>

copies = dome_copies;
module p10() {
    cylinder(d = dome_base_d, h = dome_base_h, $fn = fn_fine);
    translate([0, 0, dome_h - dome_r]) intersection() {
        sphere(r = dome_r, $fn = fn_fine);
        translate([-dome_r, -dome_r, dome_base_h - (dome_h - dome_r)]) cube([2 * dome_r, 2 * dome_r, dome_r * 2]);
    }
}
module print_p10() { for (k = [0 : copies - 1]) translate([k * (dome_base_d + print_gap), 0, 0]) p10(); }
print_p10();
