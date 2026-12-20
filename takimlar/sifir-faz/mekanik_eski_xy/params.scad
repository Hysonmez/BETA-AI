// =====================================================================================
// Sıfır Faz – Kompozit Panel Tarama Düzeneği : TÜM ÖLÇÜLER (mm, derece)
// Diğer .scad dosyalarında sabit sayı yoktur; yalnızca buradaki adlar kullanılır.
// [ÖLÇ] işaretli değerler satın alınan parça gelince kumpasla ölçülüp güncellenmelidir.
//
// Koordinatlar: orijin taban levhası üst yüzü merkezi. X sağa, Y ileri (+Y arka), Z yukarı.
// Üç çerçeve kullanılır:
//   global  : sabit parçalar (P1, P2, P8 Y cetveli, P11 tabla)
//   köprü   : global'in Y'de bridge_y kadar kaydırılmışı (P3, X cetveli, Y detent tırnağı)
//   kafa    : orijin = vuruş noktası (bilyenin panele değdiği nokta), z=0 panel üst yüzü
//             (P4, P5, P6, P7, P8b, X detent tırnağı, P10, kelepçeler, servolar)
// =====================================================================================

// ---------------- Genel / yazıcı ----------------
eps            = 0.01;     // boolean taşırma payı
fn_fine        = 64;       // yuvarlak çözünürlüğü
fn_coarse      = 32;
hex_fn         = 6;        // somun altıgeni
overhang_ang   = 45;       // desteksiz baskı sınırı
bed_x          = 220;      // şartname baskı alanı (Bambu A1/P1 256 mm'dir, 220 güvenli sınır)
bed_y          = 220;
bed_z          = 200;
print_gap      = 6;        // aynı plakada çoklu parça aralığı

// ---------------- Toleranslar (ayarlanabilir) ----------------
tol_screw      = 0.3;      // vida delikleri
tol_bearing    = 0.2;      // rulman yuvaları (sıkı geçme)
tol_rod        = 0.15;     // mil yuvaları
tol_fit        = 0.4;      // servo gövdesi / kart cebi
tol_slide      = 0.3;      // kayar geçme (sensör kızağı kılavuzu)
tol_ball       = -0.1;     // bilye yuvası (eksi = sıkı)
tol_joint      = 0.2;      // cetvel kırlangıç kuyruğu

// ---------------- Vidalar ----------------
m2_tap_d       = 1.8;      // SG90 kulak vidası (kendinden kılavuzlu)
m3_d           = 3;
m3_hole_d      = m3_d + tol_screw;   // 3.3 geçiş
m3_tap_d       = 2.6;      // plastiğe kılavuz açan M3
m3_head_d      = 6;
m3_head_h      = 3;
m3_nut_af      = 5.5;      // anahtar ağzı
m3_nut_h       = 2.4;
m4_d           = 4;
m4_hole_d      = m4_d + tol_screw;   // 4.3
m4_head_d      = 8;
m4_head_h      = 4;

// ---------------- Taban ve panel ----------------
base_size      = 450;
base_t         = 12;
panel_size     = 300;
panel_t        = 4;        // [ÖLÇ] kompozit panelin gerçek kalınlığı
panel_bottom_z = 20;
panel_top_z    = panel_bottom_z + panel_t;   // 24
grid_n         = 8;
pitch          = 35;
cell_c         = [for (i = [0 : grid_n - 1]) (i - (grid_n - 1) / 2) * pitch];  // ±17.5 … ±122.5
col_names      = ["A","B","C","D","E","F","G","H"];
row_names      = ["1","2","3","4","5","6","7","8"];

// ---------------- Miller ----------------
rod_d          = 8;
rod_hole_d     = rod_d + tol_rod;
y_rod_x        = 195;
y_rod_z        = 110;
y_rod_len      = 420;
x_rod_z        = 135;
x_rod_dy       = 22;
x_rod_len      = 380;
x_rod_embed    = 20;       // X milinin Y-kızağına gömülü boyu

// ---------------- LM8UU ----------------
lm_d           = 15;       // [ÖLÇ] 14.9–15.1 arası değişir
lm_l           = 24;
lm_id          = 8;
lm_gap         = 6;        // iki rulman arası
lm_hole_d      = lm_d + tol_bearing;
lm_stop_d      = 11;       // rulmanlar arası durdurma halkası iç çapı
lm_wall        = 5;        // yuva etrafı min. duvar

// ---------------- SG90 (iki adet: vurucu + sensör kaldırma) ----------------
sg_l           = 22.8;     // [ÖLÇ] gövde boyu
sg_w           = 12.2;     // [ÖLÇ] gövde eni
sg_h           = 22.7;     // [ÖLÇ] gövde yüksekliği (alt yüz -> gövde üst yüzü)
sg_ear_span    = 32.2;     // [ÖLÇ] kulak uçtan uca
sg_ear_hole    = 27.8;     // [ÖLÇ] kulak delik aralığı
sg_ear_z       = 15.9;     // [ÖLÇ] kulak alt yüzü, gövde altından
sg_ear_t       = 2.5;      // [ÖLÇ] kulak kalınlığı
sg_shaft_off   = 5.9;      // [ÖLÇ] mil merkezi – gövde ucu
sg_top_h       = 4.0;      // [ÖLÇ] gövde üstünden spline ucuna
sg_top_d       = 11.6;     // dişli kapak çapı (maket)
horn_t         = 2.0;      // [ÖLÇ] horn plaka kalınlığı
horn_r         = 10;       // [ÖLÇ] horn yarıçapı (çakışma maketi)
horn_hub_d     = 7;        // [ÖLÇ] horn göbeği
horn_hole_r1   = 9.5;      // [ÖLÇ] horn delik yarıçapı 1
horn_hole_r2   = 13.5;     // [ÖLÇ] horn delik yarıçapı 2
horn_screw_d   = 2.2;      // horn'a giden vida deliği
horn_center_d  = 6;        // orta vida erişim deliği
sg_spline_s    = sg_h + sg_top_h;           // spline ucu (servo z)
sg_horn_face_s = sg_spline_s + horn_t;      // horn dış yüzü (servo z)

// ---------------- DFR0052 piezo sensör kartı ----------------
sensor_board   = [30, 22]; // [ÖLÇ] kart (X uzun kenar, Y kısa kenar)
sensor_board_t = 1.6;      // [ÖLÇ]
sensor_hole_d  = 3;        // [ÖLÇ] montaj deliği çapı
sensor_hole_spacing = 15;  // [ÖLÇ] iki delik aralığı (X yönünde)
sensor_hole_dy = 0;        // [ÖLÇ] deliklerin kart merkezine göre Y kaçıklığı
sensor_disk_d  = 20;       // [ÖLÇ] piezo disk çapı
sensor_disk_t  = 0.6;      // [ÖLÇ] piezo disk kalınlığı
sensor_disk_off= [0, 0];   // [ÖLÇ] disk merkezinin kart merkezine göre konumu
sensor_conn_side = -1;     // [ÖLÇ] konnektör kartın -X (−1) / +X (+1) ucunda
sensor_comp_h  = 4;        // [ÖLÇ] kart üstündeki bileşen yüksekliği (cep derinliği payı)
probe_offset_y = 20;       // sensör temas noktası, vuruş noktasına göre +Y

// ---------------- Kalem yayı ----------------
spring_d       = 4.5;      // [ÖLÇ]
spring_free    = 20;       // [ÖLÇ] serbest boy
spring_pocket_d= 5.5;
spring_pocket_h= 6;
spring_preload = 1;        // aşağı konumda sıkışma (≈0.5–1 N); yukarıda boy = free - preload - lift

// ---------------- Vurucu kol (P6) ----------------
ball_d         = 10;
arm_len        = 45;       // mil merkezi -> bilye merkezi
arm_strike_ang = 30;       // vuruş anı: yataydan aşağı
arm_rest_ang   = 30;       // dinlenme: yataydan yukarı
arm_th         = 8;        // kol kalınlığı (montajda Y), baskıda Z
arm_h          = 6;        // rijit kol yüksekliği
arm_hub_d      = 20;
flex_len       = 15;       // bilyeden önceki esnek bölüm
flex_t         = 1.6;      // PETG yaprak yay kalınlığı (1.2 / 1.6 / 2.0 varyant)
flex_variants  = [1.2, 1.6, 2.0];
flex_w         = 8;
ball_hold_len  = 12;       // bilye tutucu blok boyu
ball_hold_back = 6.5;      // bilye merkezinin arkasındaki malzeme
ball_hold_front= 1.5;      // bilye merkezinin önünde yakalama (snap) payı
hammer_stop_gap= 2.5;      // servo, rijit kolda bilye panele bu kadar kala durur

// Vurucu servo yerleşimi (kafa çerçevesi)
hammer_shaft_x = arm_len * cos(arm_strike_ang);                    // ≈ 39
hammer_shaft_z = ball_d / 2 + arm_len * sin(arm_strike_ang);       // 27.5
hammer_horn_face_y = -arm_th / 2;                                  // horn dış yüzü
hammer_body_bottom_y = hammer_horn_face_y - sg_horn_face_s;        // servo gövde altı
hammer_ear_y   = hammer_body_bottom_y + sg_ear_z;                  // kulak alt yüzü (plaka +Y yüzü)

// ---------------- Sensör kızağı (P7) ----------------
slide_wall     = 2;
slide_floor_t  = 2.2;      // kart altındaki taban (disk cebi dahil)
slide_disk_pocket = sensor_disk_t + 0.4;
dome_base_d    = 6;
dome_base_h    = 1;
dome_r         = 3;
dome_h         = 4;
dome_hole_d    = 6.4;      // tabandaki delik (başlık geçer)
dome_copies    = 6;        // 1 + 5 yedek
slide_back_t   = 7.8;      // arka blok (yay cebi + pim + kılavuz dili)
slide_top_z    = 32;       // arka blok üstü (aşağı konumda, kafa z)
slide_wall_h   = 8;        // kart cebinin duvar yüksekliği (tabandan)
pin_d          = 4;
pin_len        = 8;
pin_z_down     = 28;       // pim ekseni (aşağı konumda)
tongue_neck_w  = 5;
tongue_neck_t  = 1.6;
tongue_head_w  = 10;
tongue_head_t  = 3;
slide_gap_wall = 0.8;      // kızak ile ön duvar arası
sensor_lift    = 12;       // SG90 kamı pimi bu kadar kaldırır (yukarı konum)

// ---------------- SG90 kamı (P8b) ----------------
cam_rb         = 6;        // taban yarıçapı (pim serbest)
cam_clear      = 1;        // 0°'de pim ile kam arası boşluk
cam_ramp       = 80;       // rampa açısı
cam_dwell      = 15;       // tepe bekleme açısı
cam_t          = 4;
cam_steps      = 48;
cam_pin_gap    = 0.5;      // kam ile horn arası

// ---------------- Takım plakası (P5) ----------------
p5_t           = 5;        // duvar kalınlığı
p5_min_z       = 8;        // plakanın panel üstünden min. yüksekliği
p5_flange_t    = 5;
p5_back_x      = [-10, 52];
p5_back_zmin   = 12;
p5_front_x     = [-14, 20];
p5_lift_y      = [12, 48];
p5_bridge_z    = 40;       // ön duvar ile kaldırma duvarı arasındaki köprünün alt kenarı
p5_flange_x    = [-30, 52];
cap_t          = 4;
cap_half_w     = 8;
p5_mount_hole  = [22, 8];  // P4 altındaki 4 delik: (±x, ±y)

// ---------------- Takım kafası taşıyıcısı (P4) ----------------
p4_size        = [60, 70];
p4_zmin        = x_rod_z - panel_top_z - lm_d / 2 - lm_wall - eps;   // kafa çerçevesinde alt yüz
p4_zmax        = x_rod_z - panel_top_z + lm_d / 2 + lm_wall + eps;
p4_tap_depth   = 10;
ziptie_w       = 4;
ziptie_h       = 2;
target_size    = 6;        // hedef üçgeni
target_relief  = 1;

// ---------------- Detent tırnağı (P9) ----------------
det_len        = 25;
det_t          = 1.6;      // 1.2 / 1.6 / 2.0 varyant
det_variants   = [1.2, 1.6, 2.0];
det_w          = 8;
det_nose_d     = 4;
det_nose_proj  = 3;        // burun ucunun yaydan çıkıntısı
det_base_len   = 20;
det_base_t     = 8;
det_preload    = 1.5;
det_offset     = 35;       // burun, kafa/köprü merkezinden bu kadar +X/+Y'de (çentik = hücre + 35)
det_reach      = det_base_t + det_nose_proj;   // montaj yüzü -> burun ucu
det_tap_depth  = 5;
det_hole_lx    = [-5, -15];   // taban vida delikleri (tırnak yerel X)

// ---------------- İndeks cetvelleri (P8a) ----------------
ruler_w        = 12;
ruler_h        = 15;
notch_depth    = 2;        // 90° V
label_h        = 6;
label_relief   = 0.8;
label_font     = "Liberation Sans:style=Bold";
slot_adjust    = 3;        // ±3 mm ayar
ruler_end_inset= 8;        // uç vida yuvasının uçtan mesafesi
lap_len        = 15;       // kırlangıç bindirme boyu
dove_root_w    = 6;
dove_tip_w     = 9;
// X cetveli (köprüde, arka tarafta)
xr_y0          = p4_size[1] / 2 + det_reach - det_preload;   // ön yüz (köprü çerçevesi) = 44.5
xr_x           = [-195, 195];
xr_split       = 0;
// Y cetveli (sağ Y milinin dışında)
yr_x0          = 209;      // iç yüz
yr_y           = [-205, 205];
yr_split       = 0;

// ---------------- Y mili uç bloğu (P1) ----------------
p1_len         = 30;       // Y boyu
p1_socket      = 25;
p1_col_w       = 24;
p1_base        = [50, 8];  // X eni, flanş kalınlığı
p1_top_extra   = 15;       // mil üstünde kalan malzeme
p1_slot_w      = 2;
p1_m4_dx       = 18;
p1_front_wall  = [44, 6];  // NEMA17 yüzü (X eni, Y kalınlığı)
p1_front_wall_h= 104;
nema_pattern   = 31;
nema_boss_d    = 22.5;
nema_center_z  = 70;
nema_hole_depth= 5;
idler_d        = 5.2;      // GT2 avara mili (5 mm)
idler_z        = 80;
p1_ear         = [16, 24, 8];   // Y cetveli kulağı (X, Y, Z)
gt2_slot_w     = 7;
gt2_slot_t     = 1.6;
gt2_pitch      = 2;
gt2_tooth      = 0.75;
gt2_len        = 14;

// ---------------- Y-kızağı (P3) ----------------
p3_len         = 64;       // Y boyu
p3_low_w       = 26;       // rulman gövdesi X eni
p3_in_x        = x_rod_len / 2 - x_rod_embed;   // üst parçanın iç yüzü (170)
p3_out_x       = y_rod_x + p3_low_w / 2;                  // dış yüz (208)
p3_up_h        = 24;       // üst parça yüksekliği (X milleri)
p3_lug         = [34, 34, 8];   // X cetveli taşıyıcı kulak (X, Y, Z)
p3_lug_y0      = 26;
p3_shelf       = [2, 8];   // Y detent tırnağı rafı (tırnaktan taşma, Z kalınlığı)
p3_handle_r    = 9;
p3_handle_len  = 40;
p3_knurl_n     = 9;
p3_knurl_d     = 1.6;
p3_nema_center_z = 128;
p3_ziptie_y    = 15;       // rulman zip-tie kanalları ±
p3_slit_w      = 2;
clamp_pos      = [[0, -12], [0, 12]];   // P4 üstünde iki kelepçe (kafa çerçevesi)
clamp_hole_dx  = 10;
cam_horn_dir   = 70;       // kamda horn deliklerinin açısı    // sağ kızak dış yüzündeki NEMA17 deseni merkezi (global)

// ---------------- Köşe desteği (P2) ----------------
ped_d          = 15;
ped_t          = 3;
ped_pocket     = 1.5;
ped_inset      = 15;       // ped merkezi panel kenarından içeride
p2_top_z       = panel_bottom_z - ped_t + ped_pocket;   // 18.5
p2_size        = 34.5;     // kare taban
p2_fence_t     = 4;
p2_fence_gap   = 0.5;
p2_fence_above = 1.5;      // panel üstünden çıkıntı (≤ 2)
p2_fence_len   = 30;
p2_m4_pos      = [[-9, 10], [10, -9]];   // köşe ped merkezine göre (iç taraf eksi)
p2_cbore_d     = 8.5;
p2_cbore_floor = 5;

// ---------------- Kablo kelepçesi ve Arduino tablası (P11) ----------------
clamp_size     = [30, 12, 8];
clamp_channel  = [14, 5];
uno_holes      = [[14, 2.5], [15.3, 50.7], [66.1, 7.6], [66.1, 35.5]];
uno_size       = [68.6, 53.4];
tray_size      = [110, 70, 3];
tray_standoff  = [6, 8];   // çap, yükseklik
tray_margin    = 8;
tray_term_box  = [24, 16];
tray_pos       = [-160, 160];   // arka sol köşe (tablanın sol-ön köşesi, global)

// ---------------- Montaj görüntüsü ----------------
show_cell      = [3, 3];   // D4
show_sensor_up = false;
show_hammer    = "rest";   // "rest" | "strike"
corner_n       = 4;
panel_alpha    = 0.9;
