// P8b – SG90 kamı (1 adet). Kaldırma SG90'ının horn'una 2 vidayla bağlanır.
// 0°: pim kamın taban dairesinin cam_clear üstünde, serbest (sensör aşağıda, panele değiyor).
// 90°: pim sensor_lift kadar yukarıda (rampa cam_ramp°, ardından cam_dwell° tepe bekleme).
// Servo ters yönde dönüyorsa p8_sg90_kam_ayna.stl basılır.
// Kam çerçevesi: mil ekseni orijinde, plaka XY'de, z∈[0, cam_t] (z=0 yüzü horn'a oturur). φ=0 +X'te.
include <../lib.scad>

mirrored = false;

function cam_r(phi) = phi <= cam_ramp ? cam_rb + (cam_rmax - cam_rb) * phi / cam_ramp
                    : phi <= cam_ramp + cam_dwell ? cam_rmax : cam_rb;
module cam2d() {
    n = cam_steps;
    pts = concat(
        [for (k = [0 : n]) let(phi = (cam_ramp + cam_dwell) * k / n) [cam_r(phi) * cos(phi), cam_r(phi) * sin(phi)]],
        [for (k = [0 : n]) let(phi = cam_ramp + cam_dwell + (360 - cam_ramp - cam_dwell) * k / n) [cam_rb * cos(phi), cam_rb * sin(phi)]]);
    polygon(pts);
}
module p8b_local() {
    difference() {
        linear_extrude(cam_t) cam2d();
        translate([0, 0, -eps]) cylinder(d = horn_center_d, h = cam_t + 2 * eps, $fn = fn_coarse);
        for (r = [horn_hole_r1, horn_hole_r2]) rotate(cam_horn_dir) translate([r, 0, -eps]) cylinder(d = horn_screw_d, h = cam_t + 2 * eps, $fn = fn_coarse);
    }
}
// Servo çerçevesinde kam, servo açısı th (0 = sensör aşağıda). Temas yönü servo çerçevesinde −Y.
module cam_in_servo(th) { translate([0, 0, sg_horn_face_s]) rotate(-90 - th) p8b_local(); }
module print_p8b() { if (mirrored) mirror([1, 0, 0]) p8b_local(); else p8b_local(); }
print_p8b();
