/*
 * imu_record.c - record the O1's on-board ICM-20948 (accelerometer + gyroscope) at the chip's output rate.
 *
 * Polls the raw-data-ready flag about four times per sample period and stores every new sample with a
 * CLOCK_MONOTONIC time stamp, so missed samples show up as gaps instead of being hidden. Samples are kept in memory
 * and written at the end (or on Ctrl-C), so file I/O cannot disturb the timing.
 *
 * Build on the board (driver from the o1-simulink package, MIT):
 *   gcc -O2 -Wall -I . imu_record.c o1_icm20948.c -lm -o imu_record
 * Run (root, or with cap_sys_nice for real-time priority; works without it, with more jitter):
 *   sudo ./imu_record -o kayit.phr -s 60 -l "healthy, throttle 50%"
 * Options: -s seconds (default 30)  -d rate divider (default 0: 1125 Hz)  -a accel range 0..3 = 2/4/8/16 g (default 2)
 *          -g gyro range 0..3 = 250/500/1000/2000 dps (default 2)  -A / -G on-chip low-pass 0..7 (default 7: 473 / 361 Hz)
 *          -c CPU to pin (default 1; ArduPilot on the O1 uses CPUs 2-3)  -l free-text label stored in the header
 * File: one JSON header line, then little-endian records {int64 t_ns; int16 ax, ay, az, gx, gy, gz, temp} (22 bytes).
 * Read with o1/read_record.py. MIT licence.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <math.h>
#include <sched.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "o1_icm20948.h"

#pragma pack(push, 1)
typedef struct {
    int64_t t_ns;
    int16_t raw[7];
} rec_t;
#pragma pack(pop)

static volatile sig_atomic_t stop = 0;
static void on_signal(int sig) { (void)sig; stop = 1; }

static int64_t now_ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000000LL + t.tv_nsec;
}

static void json_escape(const char *in, char *out, size_t n)
{
    size_t j = 0;
    for (; *in && j + 2 < n; in++) {
        if (*in == '"' || *in == '\\') out[j++] = '\\';
        if ((unsigned char)*in >= 0x20) out[j++] = *in;
    }
    out[j] = 0;
}

int main(int argc, char **argv)
{
    const char *out = NULL, *label = "";
    double seconds = 30;
    int div = 0, afs = 2, gfs = 2, adlpf = 7, gdlpf = 7, cpu = 1, opt;
    while ((opt = getopt(argc, argv, "o:s:d:a:g:A:G:c:l:")) != -1) {
        switch (opt) {
        case 'o': out = optarg; break;
        case 's': seconds = atof(optarg); break;
        case 'd': div = atoi(optarg); break;
        case 'a': afs = atoi(optarg); break;
        case 'g': gfs = atoi(optarg); break;
        case 'A': adlpf = atoi(optarg); break;
        case 'G': gdlpf = atoi(optarg); break;
        case 'c': cpu = atoi(optarg); break;
        case 'l': label = optarg; break;
        default: fprintf(stderr, "see the comment at the top of imu_record.c\n"); return 2;
        }
    }
    if (!out || seconds <= 0) {
        fprintf(stderr, "usage: imu_record -o file.phr [-s seconds] [-l label] (see the source for more)\n");
        return 2;
    }
    const double odr = 1125.0 / (1 + div);
    const size_t cap = (size_t)(seconds * odr * 1.05) + 1000;
    rec_t *buf = calloc(cap, sizeof(rec_t));
    if (!buf) { fprintf(stderr, "out of memory\n"); return 1; }

    /* real-time setup: best effort */
    int rt = 0;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    sched_setaffinity(0, sizeof set, &set);
    struct sched_param sp = {.sched_priority = 80};
    if (sched_setscheduler(0, SCHED_FIFO, &sp) == 0) rt = 1;
    else fprintf(stderr, "note: no SCHED_FIFO (%s); timing will be looser\n", strerror(errno));
    mlockall(MCL_CURRENT | MCL_FUTURE);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);

    int h = o1_imu_open("/dev/spidev0.3", 7000000, afs, gfs, adlpf, gdlpf, div);
    if (h < 0) { fprintf(stderr, "IMU open failed (%d)\n", h); return 1; }
    if (o1_imu_enable_drdy(h) != 0) { fprintf(stderr, "cannot enable data-ready\n"); return 1; }

    char wall[64];
    time_t tw = time(NULL);
    strftime(wall, sizeof wall, "%Y-%m-%dT%H:%M:%S%z", localtime(&tw));
    char host[64] = "";
    gethostname(host, sizeof host - 1);

    /* poll about four times per sample period */
    const int64_t poll_ns = (int64_t)(1e9 / odr / 4);
    struct timespec due;
    clock_gettime(CLOCK_MONOTONIC, &due);
    const int64_t t_end = now_ns() + (int64_t)(seconds * 1e9);
    size_t n = 0;
    long errors = 0;
    int16_t raw[7];
    while (!stop && n < cap && now_ns() < t_end) {
        due.tv_nsec += poll_ns;
        while (due.tv_nsec >= 1000000000) { due.tv_nsec -= 1000000000; due.tv_sec++; }
        clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &due, NULL);
        int rc = o1_imu_read_raw_if_ready(h, raw);
        if (rc == 1) {
            buf[n].t_ns = now_ns();
            memcpy(buf[n].raw, raw, sizeof raw);
            n++;
        } else if (rc < 0) {
            errors++;
        }
    }
    const double acc_scale = o1_imu_acc_scale(h), gyro_scale = o1_imu_gyro_scale(h);
    o1_imu_close(h);

    /* summary: rate, gaps (> 1.5 sample periods), mean |a| */
    long gaps = 0;
    double max_dt = 0, sum_a = 0;
    for (size_t i = 0; i < n; i++) {
        if (i) {
            double dt = (buf[i].t_ns - buf[i - 1].t_ns) * 1e-9;
            if (dt > 1.5 / odr) gaps++;
            if (dt > max_dt) max_dt = dt;
        }
        double ax = buf[i].raw[0] * acc_scale, ay = buf[i].raw[1] * acc_scale, az = buf[i].raw[2] * acc_scale;
        sum_a += sqrt(ax * ax + ay * ay + az * az);
    }
    double dur = n > 1 ? (buf[n - 1].t_ns - buf[0].t_ns) * 1e-9 : 0;

    FILE *f = fopen(out, "wb");
    if (!f) { fprintf(stderr, "cannot write %s (%s)\n", out, strerror(errno)); return 1; }
    char lab[512];
    json_escape(label, lab, sizeof lab);
    fprintf(f, "{\"format\":\"PHR1\",\"record_bytes\":22,\"fields\":[\"t_ns\",\"ax\",\"ay\",\"az\",\"gx\",\"gy\",\"gz\",\"temp\"],"
               "\"sensor\":\"ICM-20948 on T3 Gemstone O1, /dev/spidev0.3\",\"odr_hz\":%.4f,\"rate_div\":%d,"
               "\"accel_fs_sel\":%d,\"gyro_fs_sel\":%d,\"accel_dlpf\":%d,\"gyro_dlpf\":%d,"
               "\"acc_scale_m_s2_per_lsb\":%.10g,\"gyro_scale_rad_s_per_lsb\":%.10g,"
               "\"temp\":\"raw/333.87+21 degC\",\"clock\":\"CLOCK_MONOTONIC ns\",\"started\":\"%s\",\"host\":\"%s\","
               "\"realtime\":%s,\"cpu\":%d,\"samples\":%zu,\"read_errors\":%ld,\"gaps\":%ld,\"label\":\"%s\"}\n",
            odr, div, afs, gfs, adlpf, gdlpf, acc_scale, gyro_scale, wall, host, rt ? "true" : "false", cpu, n, errors,
            gaps, lab);
    fwrite(buf, sizeof(rec_t), n, f);
    fclose(f);
    printf("%zu samples in %.2f s = %.1f Hz (chip %.1f Hz), gaps %ld, max interval %.2f ms, read errors %ld, "
           "|a| mean %.3f m/s^2 -> %s\n",
           n, dur, dur > 0 ? (n - 1) / dur : 0, odr, gaps, max_dt * 1e3, errors, n ? sum_a / n : 0, out);
    free(buf);
    return (n > 0 && errors == 0) ? 0 : 1;
}
