// Temas başlığı (1 + 5 yedek). Piezo diskin merkezine yalnızca ortadan yapıştırılır; kafanın 3. ayağıdır.
// Taban Ø dome_base_d × dome_base_h, gövde Ø dome_stem_d, yuvarlak uç (yarıçap dome_tip_r). Boy: dome_h.
include <../lib.scad>

copies = dome_copies;
module temas_basligi() {
    cylinder(d = dome_base_d, h = dome_base_h, $fn = fn_fine);
    cylinder(d = dome_stem_d, h = dome_h - dome_tip_r + eps, $fn = fn_fine);   // uçla birleşsin
    translate([0, 0, dome_h - dome_tip_r]) intersection() {
        sphere(r = dome_tip_r, $fn = fn_fine);
        translate([-dome_tip_r, -dome_tip_r, 0]) cube([2 * dome_tip_r, 2 * dome_tip_r, dome_tip_r]);
    }
}
module print_temas_basligi() { for (k = [0 : copies - 1]) translate([k * (dome_base_d + dome_base_d), 0, 0]) temas_basligi(); }
print_temas_basligi();
