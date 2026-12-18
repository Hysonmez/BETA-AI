// KörBant / Kartın yerleşik ivmeölçerinden yaklaşık 100 Hz örnek alır.
// Yalnızca IMU kullanma izni verilen O1 oturumlarında çalıştırılır.
#define _POSIX_C_SOURCE 200809L
#include "icm20948.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <signal.h>
static volatile sig_atomic_t dur = 0;
static void bitir(int n) {(void)n; dur = 1;}
static long long saat(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec*1000000000LL+t.tv_nsec;
}
int main(int argc,char **argv){
    int sn = argc==2 ? atoi(argv[1]) : 0;
    if(sn<2 || sn>900){fprintf(stderr,"Kullanım: ./oku 120  (saniye)\n");return 1;}
    signal(SIGINT,bitir);
    icm20948_data_t d;
    icm20948_handle_t h=icm20948_create(&d,"#O1");
    if(!h) return 2;
    if(icm20948_spi_bus_init(h,"/dev/spidev0.3")) return 3;
    icm20948_config_t c;
    icm20948_config_default(&c);
    c.enable_mag=false;
    if(icm20948_configure(h,&c)){icm20948_delete(h);return 4;}
    puts("s,z_mg");
    long long ilk=saat()+100000000LL;
    int hata=0;
    for(int i=0;i<100*sn && !dur;i++){
        long long ns=ilk+10000000LL*i;
        struct timespec hedef={ns/1000000000LL,ns%1000000000LL};
        int r;
        do {r=clock_nanosleep(CLOCK_MONOTONIC,TIMER_ABSTIME,&hedef,NULL);} while(r==EINTR && !dur);
        if(dur || r || icm20948_get_agmt(h)){hata=5;break;}
        printf("%.6f,%.7f\n",(saat()-ilk)*1e-9,1000.0*d.az);
        if(i%25==24) fflush(stdout);
    }
    icm20948_delete(h);
    if(fflush(stdout) || ferror(stdout)) return 6;
    return dur ? 130 : hata;
}
