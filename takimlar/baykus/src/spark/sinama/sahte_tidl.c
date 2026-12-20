// Sahte libvx_tidl_rt: gerçek TIDL yerine Rust'ın kayıtlı model çıkışlarını (cikis_K.bin) döndürür.
// Her çağrıda yapıların alanlarını denetler; sorun görürse stderr'e "SAHTE HATA" yazar ve -1 döner.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stddef.h>
#include <unistd.h>

typedef struct {
  char name[512]; int32_t element_type, num_dim, dim_values[6], pitch[5], pad_values[4];
  void *ptr; int32_t data_offset; uint32_t layout; int32_t zero_point; float scale; uint32_t mem_type; int32_t buffer_size;
} Tensor;
typedef int (*OkuFn)(const char*, void*, int, int);
typedef struct {
  void *net_ptr, *io_buf_desc_ptr; int32_t net_capacity, io_capacity; uint32_t flow_ctrl;
  int32_t trace_log_level, trace_write_level, dump; char trace_base_name[512];
  float q1, q2, q3; void *vprintf_, *write_bin; OkuFn read_bin; void *stats;
  int target_priority; uint32_t core_num; int32_t core_start_idx, release_io; char trace_subgraph_name[512];
  uint32_t force_negative_test; char temp_buffer_dir[512];
} Params;
_Static_assert(sizeof(Tensor)==616,"t"); _Static_assert(offsetof(Tensor,ptr)==584,"t");
_Static_assert(offsetof(Tensor,buffer_size)==612,"t"); _Static_assert(sizeof(Params)==1648,"p");
_Static_assert(offsetof(Params,stats)==592,"p"); _Static_assert(offsetof(Params,trace_subgraph_name)==616,"p");
_Static_assert(offsetof(Params,temp_buffer_dir)==1132,"p");

static int hata = 0, cagri = 0, tutamac_canli = 0;
#define DENETLE(k, ...) do { if (!(k)) { fprintf(stderr, "SAHTE HATA: " __VA_ARGS__); fputc('\n', stderr); hata++; return -1; } } while (0)
static const char *ADLAR[9] = {"kutu8","guven8","sinif8","kutu16","guven16","sinif16","kutu32","guven32","sinif32"};
static const int UZUN[9] = {4*6400,6400,6400,4*1600,1600,1600,4*400,400,400};

int TIDLRT_setParamsDefault(Params *p) {
  // Gerçek kütüphane gibi bazı alanları doldur; geri kalanlar çağıranın sıfırladığı gibi kalmalı.
  p->trace_log_level = 0; p->flow_ctrl = 0; p->core_num = 1; p->target_priority = 0;
  strcpy(p->temp_buffer_dir, "/dev/shm"); p->q1 = 1.0f; p->q2 = 0.1f;
  return 0;
}
int TIDLRT_create(Params *p, void **h) {
  DENETLE(p->net_ptr && p->net_capacity > 1000, "net_ptr/net_capacity (%d)", p->net_capacity);
  DENETLE(p->io_buf_desc_ptr && p->io_capacity > 100, "io (%d)", p->io_capacity);
  DENETLE(p->stats != NULL, "stats boş");
  DENETLE(p->read_bin != NULL, "read_bin boş");
  DENETLE(strcmp(p->trace_subgraph_name, "subgraph_0") == 0, "trace_subgraph_name '%s'", p->trace_subgraph_name);
  DENETLE(strcmp(p->temp_buffer_dir, "/dev/shm") == 0, "temp_buffer_dir bozulmuş");
  DENETLE(p->vprintf_ == NULL && p->write_bin == NULL && p->force_negative_test == 0, "sıfırlanmamış alan");
  // geri çağırmanın çalıştığını dene: ağ dosyasının ilk 16 baytını oku, bellektekiyle aynı mı
  const char *ag = getenv("SAHTE_AG"); char tampon[16] = {0};
  if (ag) { DENETLE(p->read_bin(ag, tampon, 1, 16) == 0, "read_bin dönüşü"); DENETLE(memcmp(tampon, p->net_ptr, 16) == 0, "read_bin içeriği"); }
  // ağın baytları gerçekten dosya mı (ilk 16 bayt sıfır olmamalı)
  *h = (void*)0x1234; tutamac_canli = 1;
  fprintf(stderr, "SAHTE: create tamam (ağ %d bayt, io %d bayt)\n", p->net_capacity, p->io_capacity);
  return 0;
}
int TIDLRT_setTensorDefault(Tensor *t) { t->num_dim = 4; t->scale = 1.0f; t->data_offset = 0; t->mem_type = 0; return 0; }
int TIDLRT_invoke(void *h, Tensor **gir, Tensor **cik) {
  DENETLE(h == (void*)0x1234 && tutamac_canli, "tutamaç");
  Tensor *g = gir[0];
  DENETLE(strcmp(g->name, "images") == 0, "giriş adı '%s'", g->name);
  DENETLE(g->element_type == 6 && g->layout == 0, "giriş türü %d düzen %u", g->element_type, g->layout);
  DENETLE(g->buffer_size == 3*640*640, "giriş boyutu %d", g->buffer_size);
  float *x = (float*)g->ptr; double top = 0; int dolgu = 0;
  for (int i = 0; i < 3*640*640; i++) { DENETLE(x[i] >= 0 && x[i] <= 255, "giriş değeri %f", x[i]); top += x[i]; if (x[i] == 114.0f) dolgu++; }
  const char *dok = getenv("SAHTE_GIRIS_DOK");
  if (dok) { char ad[600]; snprintf(ad, sizeof ad, "%s_%d.bin", dok, cagri); FILE *f = fopen(ad, "wb"); fwrite(x, 4, 3*640*640, f); fclose(f); }
  const char *kl = getenv("SAHTE_CIKIS"); char ad[600]; snprintf(ad, sizeof ad, "%s/cikis_%d.bin", kl, cagri % 3);
  FILE *f = fopen(ad, "rb"); DENETLE(f, "%s açılamadı", ad);
  for (int k = 0; k < 9; k++) {
    Tensor *c = cik[k];
    DENETLE(strcmp(c->name, ADLAR[k]) == 0, "çıkış %d adı '%s' (beklenen %s)", k, c->name, ADLAR[k]);
    DENETLE(c->element_type == 6 && c->buffer_size == -1 && c->ptr, "çıkış %d alanları", k);
    DENETLE(fread(c->ptr, 4, UZUN[k], f) == (size_t)UZUN[k], "cikis dosyası kısa");
  }
  fclose(f);
  const char *bek = getenv("SAHTE_BEKLE_SN"); if (bek && cagri == 1) { int n = atoi(bek); for (int s = 0; s < n * 10; s++) usleep(100000); }
  const char *yav = getenv("SAHTE_YAVAS_MS"); if (yav) usleep(1000 * atoi(yav));
  cagri++;
  return 0;
}
int TIDLRT_delete(void *h) {
  fprintf(stderr, "SAHTE: delete çağrıldı (hızlandırıcı serbest), %d invoke, %d hata\n", cagri, hata);
  tutamac_canli = 0; return 0;
}
