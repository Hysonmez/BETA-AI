// =====================================================================================
// Sıfır Faz – basit tıklatma kafası : TÜM ÖLÇÜLER (mm, derece)
// Diğer .scad dosyalarında sabit sayı yoktur. [ÖLÇ] = parça gelince kumpasla ölçüp güncelle.
//
// Kafa çerçevesi: orijin = vuruş noktası (bilyenin panele değdiği nokta), z = 0 panel üst yüzü,
// X sağa, Y ileri (sensör +Y'de), Z yukarı. Kafa panelin üstünde 3 noktaya basar:
// iki lastik ayak + sensörün temas ucu.
// =====================================================================================

eps            = 0.01;
fn_fine        = 64;
fn_coarse      = 32;
bed            = [220, 220, 200];   // şartname baskı alanı

// ---------------- Toleranslar ----------------
tol_screw      = 0.3;
tol_fit        = 0.6;      // servo gövdesi / kart cebi (FDM delikleri dar çıkar)
tol_ball       = -0.1;     // bilye yuvası (eksi = sıkı)

// ---------------- Vidalar ----------------
m2_tap_d       = 1.8;      // SG90 kulak vidası
m3_tap_d       = 2.6;      // plastiğe kılavuz açan M3

// ---------------- Panel ve ızgara ----------------
panel_size     = 200;
panel_t        = 4;        // [ÖLÇ]
grid_n         = 6;
pitch          = 30;
cell_c         = [for (i = [0 : grid_n - 1]) (i - (grid_n - 1) / 2) * pitch];   // ±15, ±45, ±75
pencil_w       = 0.6;      // montaj görüntüsünde kalem çizgisi
ped_d          = 15;       // lastik ped (panel altı ve kafa ayakları aynı ped)
ped_t          = 3;        // [ÖLÇ]
ped_inset      = 15;

// ---------------- SG90 (vurucu) ----------------
sg_l           = 22.8;     // [ÖLÇ] gövde boyu
sg_w           = 12.2;     // [ÖLÇ] gövde eni
sg_h           = 22.7;     // [ÖLÇ] gövde yüksekliği
sg_ear_span    = 32.2;     // [ÖLÇ] kulak uçtan uca
sg_ear_hole    = 27.8;     // [ÖLÇ] kulak delik aralığı
sg_ear_z       = 15.9;     // [ÖLÇ] kulak alt yüzü, gövde altından
sg_ear_t       = 2.5;      // [ÖLÇ]
sg_shaft_off   = 5.9;      // [ÖLÇ] mil merkezi – gövde ucu
sg_top_h       = 4.0;      // [ÖLÇ] gövde üstünden spline ucuna
sg_top_d       = 11.6;
horn_t         = 2.0;      // [ÖLÇ]
horn_r         = 10;       // [ÖLÇ] (çakışma maketi)
horn_hole_r1   = 9.5;      // [ÖLÇ]
horn_hole_r2   = 13.5;     // [ÖLÇ]
horn_screw_d   = 2.2;
horn_center_d  = 6;

// ---------------- DFR0052 piezo kartı ----------------
sensor_board   = [30, 22]; // [ÖLÇ] (X, Y)
sensor_board_t = 1.6;      // [ÖLÇ]
sensor_hole_spacing = 15;  // [ÖLÇ] iki delik aralığı (X)
sensor_hole_dy = 0;        // [ÖLÇ]
sensor_disk_d  = 20;       // [ÖLÇ]
sensor_disk_t  = 0.6;      // [ÖLÇ]
sensor_disk_off= [0, 0];   // [ÖLÇ] disk merkezi, kart merkezine göre
probe_offset_y = 20;       // temas ucu, vuruş noktasına göre +Y

// ---------------- Kafa plakası ----------------
plate_z0       = ped_t;    // plaka altı = ayak pedinin kalınlığı
plate_t        = 3.5;
board_pocket   = 1;        // kart cebi derinliği
disk_pocket    = sensor_disk_t + 0.4;
dome_hole_d    = 8;        // başlık tabanı Ø6 deliğe sürtmesin
wall_frame     = 2;        // kart cebi etrafı
pad_front_extra= 3;        // ön hizalama çentiği için pay
arm_strip_w    = 16;       // sol/sağ şerit eni
plate_y0       = -25;      // arka çubuğun arka kenarı
back_bar_w     = 13;       // arka çubuk eni (ayaklar burada)
foot_d         = 10;       // [ÖLÇ] yapışkanlı lastik ayak
foot_xy        = [19, -19];   // ayaklar (±x, y): her hücrede panelin içinde kalır
mark_depth     = 2.5;      // V hizalama çentiği derinliği (90°)
wall_t         = 5;        // servo duvarı
wall_margin    = 3;        // servo kulaklarının yanında duvar payı
wall_top_extra = 2;
peg_d          = 6.4;      // M8 somun karşı ağırlık pimi (sol şeritte)
peg_h          = 15;
peg_y          = 0;
nut_mass       = 5;        // [ÖLÇ] g, bir M8 somun
nut_count      = 2;
nut_d          = 14.4;     // somun maketi (köşeden köşeye)
nut_h          = 6.5;
hex_fn         = 6;        // pime takılan somun sayısı (denge için)
sg90_mass      = 9;        // g
board_mass     = 5;        // [ÖLÇ] g
ball_mass      = 4.1;      // g
pla_density    = 1.24;     // g/cm³
infill_factor  = 0.55;     // dolu hacme göre yaklaşık baskı kütlesi oranı

// ---------------- Vurucu kol ----------------
ball_d         = 10;
arm_len        = 34;       // mil -> bilye merkezi (rijit kol dış horn deliğini ≥ 3 mm geçmeli)
arm_strike_ang = 30;       // vuruş: yataydan aşağı
arm_rest_ang   = 30;       // dinlenme: yataydan yukarı
arm_th         = 8;
arm_h          = 6;
arm_hub_d      = 16;
flex_len       = 10;
flex_t         = 1.6;      // 1.2 / 1.6 / 2.0 varyant
flex_w         = 8;
ball_hold_len  = 12;
ball_hold_back = 6.5;
ball_hold_front= 1.5;
hammer_stop_gap= 2.5;      // servo, rijit kolda bilye panele bu kadar kala durur

// ---------------- Temas başlığı ----------------
dome_base_d    = 6;
dome_base_h    = 1;
dome_tip_r     = 2;        // uç yarıçapı
dome_stem_d    = 4;
dome_copies    = 6;        // 1 + 5 yedek

// ---------------- Görüntü ----------------
show_cell      = [2, 2];
show_hammer    = "rest";   // "rest" | "strike"
corner_n       = 4;
panel_alpha    = 0.9;
